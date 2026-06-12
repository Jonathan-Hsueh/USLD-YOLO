import matplotlib.pyplot as plt
import torch.nn.functional as F
import torch
from PIL import Image
import numpy as np
    
def visualize_feature_maps_with_fusion(resnet_feat, bagnet_feat, title_prefix="Features", num_channels=4):
    """
    Visualize ResNet, BagNet, and merged (avg-pooled) feature maps side by side.
    """
    # Make the Resnet and Bagnet Features the same Shape
    if resnet_feat.shape[-2:] != bagnet_feat.shape[-2:]:
        # Resize ResNet to BagNet's resolution
        resnet_feat = F.interpolate(resnet_feat, size=bagnet_feat.shape[-2:], mode='bilinear', align_corners=False)

    # Remove batch dim
    resnet_feat = resnet_feat.squeeze(0)  # [C, H, W]
    bagnet_feat = bagnet_feat.squeeze(0)

    num_features = resnet_feat.shape[0]
    step = max(1, num_features // num_channels)
    channels_to_show = list(range(0, num_channels * step, step))
    plt.figure(figsize=(15, 6))

    for i, c in enumerate(channels_to_show):
        # Process ResNet channel
        res_fmap = F.interpolate(resnet_feat[c].unsqueeze(0).unsqueeze(0),
                                 size=(224, 224), mode='bilinear', align_corners=False).squeeze().detach().cpu()
        res_fmap -= res_fmap.min()
        res_fmap /= (res_fmap.max() + 1e-5)

        # Process BagNet channel
        bag_fmap = F.interpolate(bagnet_feat[c].unsqueeze(0).unsqueeze(0),
                                 size=(224, 224), mode='bilinear', align_corners=False).squeeze().detach().cpu()
        bag_fmap -= bag_fmap.min()
        bag_fmap /= (bag_fmap.max() + 1e-5)

        # Fused channel: average
        fused_fmap = (res_fmap + bag_fmap) / 2.0

        # Plot ResNet
        plt.subplot(3, num_channels, i + 1)
        plt.imshow(res_fmap, cmap='viridis')
        plt.title(f"{title_prefix} ResNet-{c}")
        plt.axis("off")

        # Plot BagNet
        plt.subplot(3, num_channels, num_channels + i + 1)
        plt.imshow(bag_fmap, cmap='viridis')
        plt.title(f"{title_prefix} BagNet-{c}")
        plt.axis("off")

        # Plot Fused
        plt.subplot(3, num_channels, 2 * num_channels + i + 1)
        plt.imshow(fused_fmap, cmap='magma')
        plt.title(f"{title_prefix} Fused-{c}")
        plt.axis("off")

    plt.tight_layout()
    plt.show()
    
def fuse_map(feat_resnet, feat_bagnet): 
    if feat_resnet.shape[-2:] != feat_bagnet.shape[-2:]:
        feat_resnet = nn.functional.interpolate(feat_resnet, size=feat_bagnet.shape[-2:], mode='bilinear', align_corners=False)

    fused_map = (feat_resnet + feat_bagnet) / 2
    return fused_map


