from typing import Any

from torch import nn

from facial_recog.models.fer.pretrained import ImageNetResNet34FER
from facial_recog.models.fer.resnet_cbam import EffectiveNumberCrossEntropy, ResNetCBAM


def build_fer_model(
    config: dict[str, Any], *, initialize_pretrained: bool = False
) -> nn.Module:
    architecture = config["architecture"]
    if architecture == "resnet_cbam":
        return ResNetCBAM(
            depth=int(config["depth"]),
            in_channels=int(config["in_channels"]),
            num_classes=int(config["num_classes"]),
            dropout=float(config["dropout"]),
        )
    if architecture == "torchvision_resnet34":
        return ImageNetResNet34FER(
            num_classes=int(config["num_classes"]),
            dropout=float(config["dropout"]),
            pretrained_weights=(
                str(config["weights"]) if initialize_pretrained else "none"
            ),
        )
    raise ValueError(f"Unsupported FER architecture: {architecture}")


__all__ = [
    "EffectiveNumberCrossEntropy",
    "ImageNetResNet34FER",
    "ResNetCBAM",
    "build_fer_model",
]
