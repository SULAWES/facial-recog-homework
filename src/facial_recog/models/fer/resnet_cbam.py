from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )

    def forward(self, features: Tensor) -> Tensor:
        average = self.mlp(F.adaptive_avg_pool2d(features, 1))
        maximum = self.mlp(F.adaptive_max_pool2d(features, 1))
        return features * torch.sigmoid(average + maximum)


class SpatialAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)

    def forward(self, features: Tensor) -> Tensor:
        average = features.mean(dim=1, keepdim=True)
        maximum = features.amax(dim=1, keepdim=True)
        return features * torch.sigmoid(self.conv(torch.cat((average, maximum), dim=1)))


class CBAM(nn.Sequential):
    def __init__(self, channels: int) -> None:
        super().__init__(ChannelAttention(channels), SpatialAttention())


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels: int, channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.cbam = CBAM(channels)
        self.shortcut = (
            nn.Identity()
            if stride == 1 and in_channels == channels
            else nn.Sequential(
                nn.Conv2d(in_channels, channels, 1, stride, bias=False),
                nn.BatchNorm2d(channels),
            )
        )

    def forward(self, features: Tensor) -> Tensor:
        residual = self.shortcut(features)
        output = F.relu(self.bn1(self.conv1(features)), inplace=True)
        output = self.cbam(self.bn2(self.conv2(output)))
        return F.relu(output + residual, inplace=True)


class ResNetCBAM(nn.Module):
    """48x48-native ResNet-18/34: 3x3 stride-1 stem and no initial max pool."""

    DEPTHS = {18: (2, 2, 2, 2), 34: (3, 4, 6, 3)}

    def __init__(
        self,
        depth: int = 18,
        in_channels: int = 1,
        num_classes: int = 7,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if depth not in self.DEPTHS:
            raise ValueError(f"Supported depths are {tuple(self.DEPTHS)}; got {depth}")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be within [0, 1)")
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.in_channels = 64
        self.stages = nn.Sequential(
            self._stage(64, self.DEPTHS[depth][0], stride=1),
            self._stage(128, self.DEPTHS[depth][1], stride=2),
            self._stage(256, self.DEPTHS[depth][2], stride=2),
            self._stage(512, self.DEPTHS[depth][3], stride=2),
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(512, num_classes)
        self.apply(self._initialize)

    def _stage(self, channels: int, blocks: int, stride: int) -> nn.Sequential:
        layers = [BasicBlock(self.in_channels, channels, stride)]
        self.in_channels = channels
        layers.extend(BasicBlock(channels, channels) for _ in range(1, blocks))
        return nn.Sequential(*layers)

    @staticmethod
    def _initialize(module: nn.Module) -> None:
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
        elif isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, images: Tensor) -> Tensor:
        features = self.stages(self.stem(images))
        pooled = F.adaptive_avg_pool2d(features, 1).flatten(1)
        return self.classifier(self.dropout(pooled))


class EffectiveNumberCrossEntropy(nn.Module):
    def __init__(
        self,
        class_counts: list[int] | Tensor,
        beta: float = 0.9999,
        label_smoothing: float = 0.1,
    ) -> None:
        super().__init__()
        counts = torch.as_tensor(class_counts, dtype=torch.float32)
        if torch.any(counts <= 0):
            raise ValueError("All classes must have at least one training sample")
        effective = (1.0 - beta) / (1.0 - torch.pow(beta, counts))
        weights = effective / effective.sum() * len(counts)
        self.register_buffer("weights", weights)
        self.label_smoothing = label_smoothing

    def forward(self, logits: Tensor, labels: Tensor) -> Tensor:
        return F.cross_entropy(
            logits,
            labels,
            weight=self.weights,
            label_smoothing=self.label_smoothing,
        )
