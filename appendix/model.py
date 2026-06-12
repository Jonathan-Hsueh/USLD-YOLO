# one at a time!

import torch
import torch.nn as nn
from torchvision import models
import torch.utils.model_zoo as model_zoo
from bagnets.bagnets.pytorchnet import bagnet33

# This is to force the model to go onto cpu. Comment this out on GPU devices. 

original_load_url = model_zoo.load_url
def cpu_load_url(url, **kwargs):
    kwargs['map_location'] = 'cpu'
    return original_load_url(url, **kwargs)
model_zoo.load_url = cpu_load_url

import torch.nn.functional as F
from visual_feature_maps import visualize_feature_maps_with_fusion

from tensor_transform import (
    get_original_img,
    print_tensor_transform
)
from attention_maps import (
    MultiHeadSpatialAttention,
    SqueezeExcite,
    best_channel_overlay
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
img_path = "../../public/images/melanoma.jpg"
original_img, x = get_original_img(img_path, device)
print_tensor_transform(x, original_img)
# Balance change: Improved Backbone and Classifier Using the Backbone Directly for Efficiency

class ImprovedDualBackbone(nn.Module):
    def __init__(self):
        super(ImprovedDualBackbone, self).__init__()
        
        # ResNet50: remove avgpool + fc → keep up to layer4
        resnet = models.resnet50(pretrained=True)
        self.resnet_backbone = nn.Sequential(*list(resnet.children())[:-2])  # Output: [B, 2048, 7, 7]

        # BagNet33: pretrained with local receptive fields
        bagnet = bagnet33(pretrained=True)
        self.bagnet_backbone = nn.Sequential(*list(bagnet.children())[:-2])  # Output: [B, 2048, 14, 14]
        
        # Feature normalization layers to balance contributions
        self.resnet_norm = nn.BatchNorm2d(2048)
        self.bagnet_norm = nn.BatchNorm2d(2048)
        
        # Learnable fusion weights (this means I'm doing learned attention)
        self.fusion_weights = nn.Parameter(torch.tensor([0.5, 0.5]))
        
    def forward(self, x):
        res_feat = self.resnet_backbone(x)    # Global features [B, 2048, 7, 7]
        bag_feat = self.bagnet_backbone(x)    # Local features [B, 2048, 14, 14]
        
        # Normalize features to prevent one backbone from dominating
        res_feat = self.resnet_norm(res_feat)
        bag_feat = self.bagnet_norm(bag_feat)
    
        # Upsample ResNet features to match BagNet resolution
        if res_feat.shape[-2:] != bag_feat.shape[-2:]:
            res_feat = F.interpolate(res_feat, size=bag_feat.shape[-2:], 
                                   mode='bilinear', align_corners=False)
        
        # Normalize fusion weights
        weights = F.softmax(self.fusion_weights, dim=0)
        # Fusion Weights using L2
        #weights = F.normalize(self.fusion_weights, p=2, dim=0)
        
        # Weighted fusion instead of simple averaging
        fused_feat = weights[0] * res_feat + weights[1] * bag_feat
        print(fused_feat.shape)
        
        return res_feat, bag_feat, fused_feat

class SkinCancerClassifier(nn.Module):
    def __init__(self, num_classes=5): # ohhhh logits are the raw classifications of each class, how do I give it a class
        super().__init__()

        # Improved dual backbone
        self.backbone = ImprovedDualBackbone()
        
        # Attention blocks
        self.attn = MultiHeadSpatialAttention(in_channels=2048)
        self.se = SqueezeExcite(in_channels=2048)

        # Enhanced pooling strategy
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.max_pool = nn.AdaptiveMaxPool2d((1, 1))
        
        # Classifier with feature combination
        self.classifier = nn.Sequential(
            nn.Linear(2048 * 2, 1024),  # 2x because we concat avg + max pool
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(1024, num_classes)
        )
        
        # Solo Classifier in case you change your mind
        self.solo_classifier = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

        # Branch-specific classifiers for auxiliary loss (optional)
        self.resnet_classifier = nn.Linear(2048, num_classes)
        self.bagnet_classifier = nn.Linear(2048, num_classes)

    def forward(self, x, return_branch_outputs=False):
        res_feat, bag_feat, fused_feat = self.backbone(x)

        # Apply attention to fused features (Fused Features should be size 2048) Also, wait it looks like the fusion has to occur, lets go, otherwise the results are off. 
        # attn_feat, attention_map = self.attn(res_feat)
        # attn_feat, attention_map = self.attn(bag_feat)
        # Train one without all this and then with it, on 3 epochs
        attn_feat, attention_map = self.attn(fused_feat)
        refined_feat = self.se(attn_feat)

        # Enhanced pooling
        avg_pooled = self.global_pool(refined_feat).squeeze(-1).squeeze(-1)
        max_pooled = self.max_pool(refined_feat).squeeze(-1).squeeze(-1)
        
        # Combine pooled features
        combined_feat = torch.cat([avg_pooled, max_pooled], dim=1)
        
        # 
        # Main_logits = self.solo_classifier(max_pooled)
        # Main_logits = self.solo_classifier(avg_pooled)
        main_logits = self.classifier(combined_feat) # Combined Pooling
        
        if return_branch_outputs:
            # Individual branch outputs for auxiliary loss
            res_pooled = self.global_pool(res_feat).squeeze(-1).squeeze(-1)
            bag_pooled = self.global_pool(bag_feat).squeeze(-1).squeeze(-1)
            
            res_logits = self.resnet_classifier(res_pooled)
            bag_logits = self.bagnet_classifier(bag_pooled)
            
            return main_logits, res_logits, bag_logits, fused_feat 
        
        # careful, this outputs a tuple, so logits is the tensor we want
        return main_logits, fused_feat, attention_map

# I want to build my own custom trainer. 
# I want to have a softmax loss function with the logsumexp trick, and then I can use SGD to backpropagate and update the weights. Finally, this will be used to train the model iteratively. 
# How do I save the weights?

model = SkinCancerClassifier(num_classes=4).to(device)

#state_dict = torch.load('results/weights.pt', map_location=torch.device('cpu'))

#model.load_state_dict(state_dict)
    
#print(logits)
#print(fused_feature)
#print(attn_map)

model.eval()
with torch.no_grad():
    logits, fused_feature, attn_map = model(x)

print(logits)
# The logits is a 2D object, so use the second dimension Dim=1
probabilities = F.softmax(logits, dim=1)


#print(fused_feature)
#print(attn_map)
best_channel_overlay(fused_feature.squeeze(0).cpu(), original_img, title="Best Channel Attention")
visualize_feature_maps_with_fusion(fused_feature, fused_feature, num_channels=4) # definitely promising results
"""
model.eval()
with torch.no_grad():
    logits, fused_feature, attn_map = model(x)



best_channel_overlay(fused_feature.squeeze(0).cpu(), original_img, title="Best Channel Attention")
visualize_feature_maps_with_fusion(fused_feature, fused_feature, num_channels=4) # definitely promising results
"""