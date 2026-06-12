import torch
import torch.nn as nn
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