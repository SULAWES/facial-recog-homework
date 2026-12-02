from __future__ import annotations

import torch
from torch import Tensor, nn
from torchvision.models import ResNet34_Weights, resnet34


class ImageNetResNet34FER(nn.Module):
    """ImageNet ResNet-34 adapted to 112x112 single-channel FER inputs."""

    def __init__(
        self,
        *,
        num_classes: int = 7,
        dropout: float = 0.35,
        pretrained_weights: str = "none",
    ) -> None:
        super().__init__()
        if pretrained_weights == "none":
            weights = None
        elif pretrained_weights == "imagenet1k_v1":
            weights = ResNet34_Weights.IMAGENET1K_V1
        else:
            raise ValueError(f"Unsupported ResNet-34 weights: {pretrained_weights}")
        network = resnet34(weights=weights)
        rgb_conv = network.conv1
        gray_conv = nn.Conv2d(
            1,
            rgb_conv.out_channels,
            kernel_size=rgb_conv.kernel_size,
            stride=rgb_conv.stride,
            padding=rgb_conv.padding,
            bias=False,
        )
        if weights is not None:
            with torch.no_grad():
                gray_conv.weight.copy_(rgb_conv.weight.sum(dim=1, keepdim=True))
        else:
            nn.init.kaiming_normal_(gray_conv.weight, mode="fan_out", nonlinearity="relu")
        network.conv1 = gray_conv
        features = network.fc.in_features
        network.fc = nn.Identity()
        self.backbone = network
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(features, num_classes)
        self.backbone_frozen = False

    def forward(self, images: Tensor) -> Tensor:
        return self.classifier(self.dropout(self.backbone(images)))

    def set_backbone_trainable(self, trainable: bool) -> None:
        self.backbone_frozen = not trainable
        self.backbone.requires_grad_(trainable)
        if self.backbone_frozen:
            self.backbone.eval()

    def train(self, mode: bool = True) -> ImageNetResNet34FER:
        super().train(mode)
        if mode and self.backbone_frozen:
            self.backbone.eval()
        return self
