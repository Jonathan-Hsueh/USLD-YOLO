import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
import torch.nn.functional as F


class MultiHeadSpatialAttention(nn.Module):
    def __init__(self, in_channels, num_heads=4):
        super(MultiHeadSpatialAttention, self).__init__()
        self.num_heads = num_heads
        self.query = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.key = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.value = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        B, C, H, W = x.shape
        Q = self.query(x).view(B, self.num_heads, C // self.num_heads, -1)
        K = self.key(x).view(B, self.num_heads, C // self.num_heads, -1)
        V = self.value(x).view(B, self.num_heads, C // self.num_heads, -1)

        attn_scores = torch.matmul(Q.transpose(-2, -1), K) / (C ** 0.5)
        attn_weights = self.softmax(attn_scores)
        out = torch.matmul(attn_weights, V.transpose(-2, -1))
        out = out.view(B, C, H, W)
        return out, attn_weights.mean(dim=1)  # Return average attention across heads


class SqueezeExcite(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super(SqueezeExcite, self).__init__()
        self.fc1 = nn.Linear(in_channels, in_channels // reduction)
        self.fc2 = nn.Linear(in_channels // reduction, in_channels)

    def forward(self, x):
        B, C, H, W = x.shape
        squeeze = x.view(B, C, -1).mean(dim=2)
        excite = F.relu(self.fc1(squeeze))
        excite = torch.sigmoid(self.fc2(excite)).view(B, C, 1, 1)
        return x * excite

def best_channel_overlay(feature_tensor, original_img, title="Attention Overlay"):
    """
    Overlays the best channel from feature_tensor onto the original PIL image.

    Args:
        feature_tensor (Tensor): [C, H, W] or [1, C, H, W] feature map
        original_img (PIL.Image): original image as PIL.Image
    """
    if feature_tensor.dim() == 4:
        feature_tensor = feature_tensor.squeeze(0)  # [C, H, W]

    # Find most active channel
    channel_means = feature_tensor.mean(dim=[1, 2])  # [C]
    best_idx = torch.argmax(channel_means).item()
    fmap = feature_tensor[best_idx]  # [H, W]

    # Resize to match original image size
    target_size = original_img.size[::-1]  # PIL: (W, H) → Tensor: (H, W)
    fmap_resized = F.interpolate(
        fmap.unsqueeze(0).unsqueeze(0), size=target_size, mode='bilinear', align_corners=False
    ).squeeze().detach().cpu().numpy()

    # Normalize feature map
    fmap_resized -= fmap_resized.min()
    fmap_resized /= (fmap_resized.max() + 1e-5)

    # Convert original PIL image to normalized numpy
    img_np = np.array(original_img).astype(np.float32) / 255.0

    # Apply colormap
    cmap = plt.get_cmap('jet')
    heatmap = cmap(fmap_resized)[:, :, :3]  # drop alpha

    # Blend heatmap and original image
    overlay = 0.6 * img_np + 0.4 * heatmap
    overlay = np.clip(overlay, 0, 1)

    # Plot
    plt.figure(figsize=(6, 6))
    plt.imshow(overlay)
    plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    plt.show()

