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

from tensor_transform import (
    get_original_img,
    print_tensor_transform
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
img_path = "../../public/images/melanoma.jpg"
original_img, x = get_original_img(img_path, device)
print_tensor_transform(x, original_img)
# Balance change: Improved Backbone and Classifier Using the Backbone Directly for Efficiency

class ImprovedEnsembleBackbone(nn.Module):
    def __init__(self):
        super(ImprovedEnsembleBackbone, self).__init__()
        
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
        self.fusion_weights = nn.Parameter(torch.tensor([0.33, 0.67]))
        
    def forward(self, x):
        res_feat = self.resnet_backbone(x)    # Global features [B, 2048, 7, 7]
        bag_feat = self.bagnet_backbone(x)    # Local features [B, 2048, 14, 14]
        
        res_feat = self.resnet_norm(res_feat)
        bag_feat = self.bagnet_norm(bag_feat)
    
        if res_feat.shape[-2:] != bag_feat.shape[-2:]:
            res_feat = F.interpolate(res_feat, size=bag_feat.shape[-2:], 
                                   mode='bilinear', align_corners=False)
        
        weights = F.softmax(self.fusion_weights, dim=0)
        
        fused_feat = weights[0] * res_feat + weights[1] * bag_feat
        
        return res_feat, bag_feat, fused_feat

class SkinCancerClassifier(nn.Module):
    def __init__(self, num_classes=5): # ohhhh logits are the raw classifications of each class, how do I give it a class
        super().__init__()

        self.backbone = ImprovedEnsembleBackbone()
    
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.max_pool = nn.AdaptiveMaxPool2d((1, 1))
        
        self.classifier = nn.Sequential(
            nn.Linear(2048 * 2, 1024),  # 2x because we concat avg + max pool
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(1024, num_classes)
        )
        
        self.solo_classifier = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )
        
    def forward(self, x):
        res_feat, bag_feat, fused_feat = self.backbone(x)
        
        avg_pooled = self.global_pool(fused_feat).squeeze(-1).squeeze(-1)
        max_pooled = self.max_pool(fused_feat).squeeze(-1).squeeze(-1)
        
        combined_feat = torch.cat([avg_pooled, max_pooled], dim=1)
        
        # Main_logits = self.solo_classifier(max_pooled)
        main_logits = self.classifier(combined_feat)
        #main_logits = self.classifier(combined_feat) # Combined Pooling
        
        return main_logits, fused_feat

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
    logits, fused_feature = model(x)

# The logits is a 2D object, so use the second dimension Dim=1
probabilities = F.softmax(logits, dim=1)
print(probabilities)
