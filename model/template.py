# one at a time! Yessir

import torch
import torch.nn as nn
from torchvision import models
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
from attention_maps import (
    MultiHeadSpatialAttention,
    SqueezeExcite
)

class ImprovedTriBackbone(nn.Module):
    def __init__(self):
        super(ImprovedTriBackbone, self).__init__()

        # Top 3 Best Models Swin
        swin = models.swin_t(weights=models.Swin_T_Weights.DEFAULT)
        self.swin_backbone = swin.features  # Output: [B, 11, 11, 768]

        # Efficient Net
        effnet = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.DEFAULT)
        #self.effnet_backbone = nn.Sequential(*list(effnet.children())[:-2])  # Output: [B, 1280, 11, 11]
        self.effnet_backbone = effnet.features
        
        densenet = models.densenet201(weights=models.DenseNet201_Weights.DEFAULT) # [B, 1920, 10, 10]
        #self.densenet_backbone = nn.Sequential(*list(densenet.children())[:-2])
        self.densenet_backbone = densenet.features
        
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Feature normalization layers to balance contributions
        self.total_channels = 3968
        
        self.swin_norm = nn.BatchNorm2d(768)
        self.effnet_norm = nn.BatchNorm2d(1280)
        self.densenet_norm = nn.BatchNorm2d(1920)
        
        # Learnable fusion weights (this means I'm doing learned attention)
        
    def forward(self, x):
        swin_feat = self.swin_backbone(x) 
        eff_feat = self.effnet_backbone(x)
        dense_feat = self.densenet_backbone(x)
        
        dense_feat = F.relu(dense_feat)
        
        swin_feat = swin_feat.permute(0, 3, 1, 2)                
        swin_feat = self.swin_norm(swin_feat)
        eff_feat = self.effnet_norm(eff_feat)
        dense_feat = self.densenet_norm(dense_feat)
        
        target_hw = swin_feat.shape[-2:]
        swin_feat = F.interpolate(swin_feat, size=target_hw, mode='bilinear', align_corners=False) # [1, 768, 11, 11]
        eff_feat = F.interpolate(eff_feat, size=target_hw, mode='bilinear', align_corners=False) # [1, 1280, 11, 11]
        dense_feat = F.interpolate(dense_feat, size=target_hw, mode='bilinear', align_corners=False) # [1, 1920, 11, 11]
    
        fused_feat = torch.cat([swin_feat, eff_feat, dense_feat], dim=1) # [1, 5248, 11, 11]
        return fused_feat

class SkinTriClassifier(nn.Module):
    def __init__(self, seBool=False, attnBool = False, combined = False, num_classes=5): # ohhhh logits are the raw classifications of each class, how do I give it a class
        super().__init__()

        self.backbone = ImprovedTriBackbone()
        self.attn = MultiHeadSpatialAttention(in_channels=3968)
        self.se = SqueezeExcite(in_channels=3968)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.max_pool = nn.AdaptiveMaxPool2d((1, 1))
        
        self.seBool = seBool
        self.attnBool = attnBool
        self.combined = combined
        
        self.classifier = nn.Sequential(
            nn.Linear(3968 * 2, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(1024, num_classes)
        )
        
        self.solo_classifier = nn.Sequential(
            nn.Linear(3968, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(1024, num_classes)
        )
        
    def forward(self, x):
        fused_feat = self.backbone(x) # [1, 3968, 11, 11]
        if self.seBool == False and self.attnBool == False and self.combined == False:
            fused_pool = self.global_pool(fused_feat).squeeze(-1).squeeze(-1)
            fused_logits = self.solo_classifier(fused_pool)
            return fused_logits
        
        if self.seBool == False and self.combined == False:
            attn_feat, attention_map = self.attn(fused_feat)
            attn_pool = self.global_pool(attn_feat).squeeze(-1).squeeze(-1)
            attn_logits = self.solo_classifier(attn_pool)
            return attn_logits
        
        if self.seBool == False and self.attnBool == False:
            avg_pool = self.global_pool(fused_feat).squeeze(-1).squeeze(-1)
            max_pool = self.max_pool(fused_feat).squeeze(-1).squeeze(-1)
            combined_feat = torch.cat([avg_pool, max_pool], dim=1)
            comb_logits = self.classifier(combined_feat)
            return comb_logits
        
        attn_feat, attention_map = self.attn(fused_feat)
        attn_feat = self.se(attn_feat)
        
        avg_pool = self.global_pool(attn_feat).squeeze(-1).squeeze(-1)
        max_pool = self.max_pool(attn_feat).squeeze(-1).squeeze(-1)
        
        all_feat = torch.cat([avg_pool, max_pool], dim=1)
        all_logits = self.classifier(all_feat)
        
        return all_logits

"""
IMG_PATH = "../../public/images/melanoma.jpg"

from tensor_transform import get_transform

x = get_transform(IMG_PATH, device)

model = SkinTriClassifier(num_classes=5).to(device)

model.eval()

with torch.no_grad():
    logits = model(x)
    
print(logits)

probabilities = F.softmax(logits, dim=1)
print(probabilities)
"""