
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None

def grad_reverse(x, lambd=1.0):
    return GradReverse.apply(x, lambd)

class ResidualBlock3D(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = None
        if stride != 1 or in_ch != out_ch:
            self.downsample = nn.Sequential(
                nn.Conv3d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm3d(out_ch),
            )

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        out = self.relu(out)
        return out

class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, d, h, w = x.shape
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1, 1)
        return x * y

class HybridEncoder3D(nn.Module):
    """3D CNN stem + Transformer encoder."""
    def __init__(self, in_channels=4, base_channels=32, dim=256, depth=8, num_heads=4, dropout=0.1):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, base_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm3d(base_channels),
            nn.ReLU(inplace=True),
            ResidualBlock3D(base_channels, base_channels * 2, stride=2),
            ResidualBlock3D(base_channels * 2, base_channels * 4, stride=2),
        )
        self.channel_att = ChannelAttention(base_channels * 4)

        self.proj = nn.Conv3d(base_channels * 4, dim, kernel_size=1)
        self.pos_embedding = None  # added dynamically based on input size

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=num_heads,
            dim_feedforward=dim * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)

    def _build_pos_embedding(self, x, device):
        b, c, d, h, w = x.shape
        n_tokens = d * h * w
        if self.pos_embedding is None or self.pos_embedding.shape[1] != n_tokens:
            self.pos_embedding = nn.Parameter(torch.zeros(1, n_tokens, c, device=device))
            nn.init.trunc_normal_(self.pos_embedding, std=0.02)

    def forward(self, x):
        # x: [B, 4, D, H, W]
        x = self.stem(x)
        x = self.channel_att(x)
        x = self.proj(x)  # [B, C, D, H, W]
        b, c, d, h, w = x.shape
        x = x.view(b, c, d * h * w).permute(0, 2, 1)  # [B, N, C]
        self._build_pos_embedding(x, x.device)
        x = x + self.pos_embedding  # broadcast
        x = self.transformer(x)  # [B, N, C]
        return x  # tokens

class ClassificationHead(nn.Module):
    def __init__(self, dim, num_classes):
        super().__init__()
        self.fc = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(dim, num_classes),
        )

    def forward(self, tokens):
        # global average over tokens
        x = tokens.mean(dim=1)
        return self.fc(x)

class SegmentationHead3D(nn.Module):
    def __init__(self, dim, out_channels, upsample_shape):
        super().__init__()
        self.upsample_shape = upsample_shape
        self.conv1 = nn.Conv3d(dim, dim // 2, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm3d(dim // 2)
        self.conv2 = nn.Conv3d(dim // 2, out_channels, kernel_size=1)

    def forward(self, tokens):
        # tokens: [B, N, C]; reshape back to 3D grid
        b, n, c = tokens.shape
        d, h, w = self.upsample_shape
        x = tokens.permute(0, 2, 1).contiguous().view(b, c, d, h, w)
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.conv2(x)
        return x  # [B, out_channels, D, H, W]

class DomainDiscriminator(nn.Module):
    def __init__(self, dim, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 2),
        )

    def forward(self, tokens, lambd=1.0):
        x = tokens.mean(dim=1)
        x = grad_reverse(x, lambd)
        return self.net(x)

class ProjectionHead(nn.Module):
    def __init__(self, dim, proj_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(inplace=True),
            nn.Linear(dim, proj_dim),
        )

    def forward(self, tokens):
        x = tokens.mean(dim=1)
        x = self.net(x)
        x = F.normalize(x, dim=-1)
        return x

class DA_MLM(nn.Module):
    def __init__(
        self,
        in_channels=4,
        base_channels=32,
        num_classes_cls=3,
        num_classes_seg=4,
        transformer_dim=256,
        transformer_layers=8,
        transformer_heads=4,
        dropout=0.1,
        patch_size=(32, 32, 32),
    ):
        super().__init__()
        self.encoder = HybridEncoder3D(
            in_channels=in_channels,
            base_channels=base_channels,
            dim=transformer_dim,
            depth=transformer_layers,
            num_heads=transformer_heads,
            dropout=dropout,
        )
        self.cls_head = ClassificationHead(transformer_dim, num_classes_cls)
        self.seg_head = SegmentationHead3D(
            transformer_dim, num_classes_seg, upsample_shape=patch_size
        )
        self.domain_disc = DomainDiscriminator(transformer_dim)
        self.proj_head = ProjectionHead(transformer_dim)

    def forward(self, x, lambd_adv=1.0):
        tokens = self.encoder(x)
        logits_cls = self.cls_head(tokens)
        logits_seg = self.seg_head(tokens)
        logits_dom = self.domain_disc(tokens, lambd=lambd_adv)
        proj = self.proj_head(tokens)
        return logits_cls, logits_seg, logits_dom, proj
