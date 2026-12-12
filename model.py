"""Simplified MCC-YOLOv7 architecture based on the manuscript description."""
import torch
from torch import nn
from torch.nn import functional as F


def conv(cin, cout, kernel=1, stride=1, groups=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel, stride, kernel // 2, groups=groups, bias=False),
        nn.BatchNorm2d(cout), nn.Hardswish(),
    )


class ECA(nn.Module):
    def __init__(self, kernel=3):
        super().__init__()
        self.filter = nn.Conv1d(1, 1, kernel, padding=kernel // 2, bias=False)

    def forward(self, x):
        weights = x.mean((2, 3)).unsqueeze(1)
        weights = self.filter(weights).sigmoid().squeeze(1)
        return x * weights[:, :, None, None]


class ImprovedBneck(nn.Module):
    """Split, preserve one branch, transform the other, concatenate and shuffle."""
    def __init__(self, channels, expansion=3):
        super().__init__()
        if channels % 2:
            raise ValueError('Bneck channels must be even')
        half = channels // 2
        hidden = half * expansion
        self.branch = nn.Sequential(
            conv(half, hidden), conv(hidden, hidden, 3, groups=hidden), ECA(),
            nn.Conv2d(hidden, half, 1, bias=False), nn.BatchNorm2d(half),
        )

    def forward(self, x):
        identity, features = x.chunk(2, dim=1)
        x = torch.cat((identity, self.branch(features)), dim=1)
        batch, channels, height, width = x.shape
        return x.reshape(batch, 2, channels // 2, height, width).transpose(1, 2).reshape_as(x)


class CBAM(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.mlp = nn.Sequential(nn.Conv2d(channels, hidden, 1), nn.ReLU(),
                                 nn.Conv2d(hidden, channels, 1))
        self.spatial = nn.Conv2d(2, 1, 7, padding=3, bias=False)

    def forward(self, x):
        channel = self.mlp(x.mean((2, 3), keepdim=True))
        channel = channel + self.mlp(x.amax((2, 3), keepdim=True))
        x = x * channel.sigmoid()
        spatial = torch.cat((x.mean(1, keepdim=True), x.amax(1, keepdim=True)), 1)
        return x * self.spatial(spatial).sigmoid()


class CARAFE(nn.Module):
    """Group-one content-aware reassembly with learned normalized kernels."""
    def __init__(self, channels, scale=2, kernel=5):
        super().__init__()
        self.scale, self.kernel = scale, kernel
        self.encoder = nn.Sequential(
            nn.Conv2d(channels, max(channels // 4, 8), 1), nn.ReLU(),
            nn.Conv2d(max(channels // 4, 8), scale * scale * kernel * kernel, 3, padding=1),
            nn.PixelShuffle(scale),
        )

    def forward(self, x):
        batch, channels, height, width = x.shape
        weights = self.encoder(x).softmax(1)
        patches = F.unfold(x, self.kernel, padding=self.kernel // 2)
        patches = patches.reshape(batch, channels * self.kernel ** 2, height, width)
        patches = F.interpolate(patches, scale_factor=self.scale, mode='nearest')
        patches = patches.reshape(batch, channels, self.kernel ** 2,
                                  height * self.scale, width * self.scale)
        return (patches * weights.unsqueeze(1)).sum(2)


class MCCYOLOv7(nn.Module):
    """Compact reference network. Raw heads use [B, anchors, H, W, 5 + classes]."""
    strides = (4, 8, 16)

    def __init__(self, classes=1, anchors=3, width=32):
        super().__init__()
        if classes < 1 or anchors < 1 or width < 2 or width % 2:
            raise ValueError('Use positive classes/anchors and an even width >= 2')
        self.classes, self.anchors = classes, anchors
        self.stem = conv(3, width, 3, 2)
        self.stages = nn.ModuleList([
            nn.Sequential(conv(width, width, 3, 2), ImprovedBneck(width)),
            nn.Sequential(conv(width, width * 2, 3, 2), ImprovedBneck(width * 2)),
            nn.Sequential(conv(width * 2, width * 4, 3, 2), ImprovedBneck(width * 4)),
        ])
        self.lateral = nn.ModuleList([conv(width * factor, width) for factor in (1, 2, 4)])
        self.upsample = nn.ModuleList([CARAFE(width), CARAFE(width)])
        self.fuse = nn.ModuleList([conv(width * 2, width, 3) for _ in range(4)])
        self.downsample = nn.ModuleList([conv(width, width, 3, 2) for _ in range(2)])
        self.attention = nn.ModuleList([CBAM(width) for _ in range(3)])
        self.heads = nn.ModuleList([nn.Conv2d(width, anchors * (classes + 5), 1) for _ in range(3)])

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != 3 or min(x.shape[-2:]) < 16 or any(s % 16 for s in x.shape[-2:]):
            raise ValueError('Expected Bx3xHxW, H and W positive multiples of 16')
        x = self.stem(x)
        features = []
        for stage, lateral in zip(self.stages, self.lateral):
            x = stage(x)
            features.append(lateral(x))
        p2, p3, p4 = features
        p3 = self.fuse[0](torch.cat((p3, self.upsample[0](p4)), 1))
        p2 = self.fuse[1](torch.cat((p2, self.upsample[1](p3)), 1))
        p3 = self.fuse[2](torch.cat((p3, self.downsample[0](p2)), 1))
        p4 = self.fuse[3](torch.cat((p4, self.downsample[1](p3)), 1))
        outputs = []
        for feature, attention, head in zip((p2, p3, p4), self.attention, self.heads):
            prediction = head(attention(feature))
            batch, _, height, width = prediction.shape
            prediction = prediction.reshape(batch, self.anchors, self.classes + 5, height, width)
            outputs.append(prediction.permute(0, 1, 3, 4, 2).contiguous())
        return outputs
