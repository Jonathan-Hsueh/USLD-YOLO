# one at a time!

import torch
import torch.nn as nn
from torchvision import models
from bagnets.bagnets.pytorchnet import bagnet33

# This is to force the model to go onto cpu. Comment this out on GPU devices. 
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

from tensor_transform import (
    get_original_img,
    print_tensor_transform
)

from attention_maps import (
    MultiHeadSpatialAttention,
    SqueezeExcite,
    best_channel_overlay
)

img_path = "../../public/images/melanoma.jpg"
original_img, x = get_original_img(img_path, device)
#print_tensor_transform(x, original_img)

class ImprovedEnsembleBackbone(nn.Module):
    def __init__(self):
        super(ImprovedEnsembleBackbone, self).__init__()

        # Top 3 Best Models Resnet
        resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        self.resnet_backbone = nn.Sequential(*list(resnet.children())[:-2])  # Output: [B, 2048, 11, 11]

        # Efficient Net
        effnet = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.DEFAULT)
        #self.effnet_backbone = nn.Sequential(*list(effnet.children())[:-2])  # Output: [B, 1280, 11, 11]
        self.effnet_backbone = effnet.features
        
        densenet = models.densenet201(weights=models.DenseNet201_Weights.DEFAULT) # [B, 1280, 10, 10]
        #self.densenet_backbone = nn.Sequential(*list(densenet.children())[:-2])
        self.densenet_backbone = densenet.features
        
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Feature normalization layers to balance contributions
        self.channels = 2048
        
        self.resnet_norm = nn.BatchNorm2d(2048)
        self.effnet_norm = nn.BatchNorm2d(1280)
        self.densenet_norm = nn.BatchNorm2d(1920)

        
        self.effnet_project = nn.Conv2d(1280, 2048, kernel_size=1)
        self.densenet_project = nn.Conv2d(1920, 2048, kernel_size=1)
        
        # Learnable fusion weights (this means I'm doing learned attention)
        
    def forward(self, x):
        res_feat = self.resnet_backbone(x) 
        eff_feat = self.effnet_backbone(x)
        dense_feat = self.densenet_backbone(x)
        
        dense_feat = F.relu(dense_feat)
                
        res_feat = self.resnet_norm(res_feat)
        eff_feat = self.effnet_norm(eff_feat)
        dense_feat = self.densenet_norm(dense_feat)
        
        target_hw = res_feat.shape[-2:]
        res_feat = F.interpolate(res_feat, size=target_hw, mode='bilinear', align_corners=False) # [1, 2048, 11, 11]
        eff_feat = F.interpolate(eff_feat, size=target_hw, mode='bilinear', align_corners=False) # [1, 1280, 11, 11]
        dense_feat = F.interpolate(dense_feat, size=target_hw, mode='bilinear', align_corners=False) # [1, 1920, 11, 11]
        
        print(f"Resnet output shape: {res_feat.shape}")
        print(f"Effnet output shape: {eff_feat.shape}")
        print(f"Densenet output shape: {dense_feat.shape}")
    
        fused_feat = torch.cat([res_feat, eff_feat, dense_feat], dim=1) # [1, 5248, 11, 11]
        #print(f"Concat output shape: {fused_feat.shape}")
        return fused_feat

class SkinCancerClassifier(nn.Module):
    def __init__(self, num_classes=5): # ohhhh logits are the raw classifications of each class, how do I give it a class
        super().__init__()

        self.backbone = ImprovedEnsembleBackbone()
        self.attn = MultiHeadSpatialAttention(in_channels=5248)
        self.se = SqueezeExcite(in_channels=5248)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.max_pool = nn.AdaptiveMaxPool2d((1, 1))
        
        self.classifier = nn.Sequential(
            nn.Linear(5248 * 2, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(1024, num_classes)
        )
        
        self.solo_classifier = nn.Sequential(
            nn.Linear(5248, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(1024, num_classes)
        )
        
    def forward(self, x):
        fused_feat = self.backbone(x)
        attn_feat, attention_map = self.attn(fused_feat)
        attn_feat = self.se(attn_feat)
        
        avg_pool = self.global_pool(attn_feat).squeeze(-1).squeeze(-1)
        max_pool = self.max_pool(attn_feat).squeeze(-1).squeeze(-1)
        
        combined_feat = torch.cat([avg_pool, max_pool], dim=1)
        attn_logits = self.classifier(combined_feat)
            
        avg_fused = self.global_pool(fused_feat).squeeze(-1).squeeze(-1)
        fused_logits = self.solo_classifier(avg_fused)
                
        #return logits, attn_logits, attention_map, fused_feat
        return attn_logits, fused_logits, attention_map, fused_feat

model = SkinCancerClassifier(num_classes=4).to(device)

model.eval()
with torch.no_grad():
    #logits, attn_logits, attention_map, fused_feature = model(x)
    attn_logits, fused_logits, attention_map, fused_feature = model(x)
    
# It works! Hallelujah

#from visual_feature_maps import visualize_feature_maps_with_fusion
#best_channel_overlay(fused_feature.squeeze(0).cpu(), original_img, title="Best Channel Attention")
#visualize_feature_maps_with_fusion(fused_feature, fused_feature, num_channels=4) # definitely promising results
