from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision.models import ResNet50_Weights, resnet50


class ResNet50Embedding(nn.Module):
    """ResNet-50 backbone with a unit-normalized 512-D face embedding."""

    def __init__(
        self,
        embedding_dim: int = 512,
        pretrained_weights: str = "none",
    ) -> None:
        super().__init__()
        if pretrained_weights == "none":
            weights = None
        elif pretrained_weights == "imagenet1k_v2":
            weights = ResNet50_Weights.IMAGENET1K_V2
        else:
            raise ValueError(f"Unsupported ResNet-50 weights: {pretrained_weights}")
        network = resnet50(weights=weights)
        features = network.fc.in_features
        network.fc = nn.Identity()
        self.backbone = network
        self.embedding = nn.Sequential(
            nn.Linear(features, embedding_dim, bias=False),
            nn.BatchNorm1d(embedding_dim),
        )
        self.feature_extractor_frozen = False

    def forward(self, images: Tensor) -> Tensor:
        return F.normalize(self.embedding(self.backbone(images)), dim=1)

    def set_feature_extractor_trainable(self, trainable: bool) -> None:
        """Freeze only the pretrained CNN; keep the new embedding projection trainable."""
        self.feature_extractor_frozen = not trainable
        self.backbone.requires_grad_(trainable)
        if self.feature_extractor_frozen:
            self.backbone.eval()

    def train(self, mode: bool = True) -> ResNet50Embedding:
        super().train(mode)
        if mode and self.feature_extractor_frozen:
            self.backbone.eval()
        return self


class ArcFaceHead(nn.Module):
    """Numerically stable additive angular-margin classification head."""

    def __init__(
        self,
        embedding_dim: int,
        num_classes: int,
        scale: float = 32.0,
        margin: float = 0.5,
    ) -> None:
        super().__init__()
        self.scale = float(scale)
        self.set_margin(margin)
        self.weight = nn.Parameter(torch.empty(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)

    def set_margin(self, margin: float) -> None:
        if not 0.0 <= margin < math.pi / 2:
            raise ValueError("ArcFace margin must be within [0, pi/2)")
        self.margin = float(margin)
        self.cos_margin = math.cos(margin)
        self.sin_margin = math.sin(margin)
        self.threshold = math.cos(math.pi - margin)
        self.margin_correction = math.sin(math.pi - margin) * margin

    def forward(self, embeddings: Tensor, labels: Tensor | None = None) -> Tensor:
        # Angular-margin trigonometry is sensitive to FP16 rounding near |cos|=1.
        # Keep only this small head in FP32 while the backbone remains under AMP.
        with torch.amp.autocast(device_type=embeddings.device.type, enabled=False):
            cosine = F.linear(
                F.normalize(embeddings.float()), F.normalize(self.weight.float())
            ).clamp(-1.0, 1.0)
        if labels is None:
            return cosine * self.scale
        sine = torch.sqrt(torch.clamp(1.0 - cosine.square(), min=1e-7))
        margin_cosine = cosine * self.cos_margin - sine * self.sin_margin
        margin_cosine = torch.where(
            cosine > self.threshold,
            margin_cosine,
            cosine - self.margin_correction,
        )
        one_hot = F.one_hot(labels, num_classes=cosine.shape[1]).to(dtype=cosine.dtype)
        return (one_hot * margin_cosine + (1.0 - one_hot) * cosine) * self.scale


class FaceIdentityArcFaceModel(nn.Module):
    def __init__(
        self,
        embedding_dim: int = 512,
        num_classes: int = 105,
        scale: float = 32.0,
        margin: float = 0.5,
        pretrained_weights: str = "none",
    ) -> None:
        super().__init__()
        self.backbone = ResNet50Embedding(
            embedding_dim=embedding_dim,
            pretrained_weights=pretrained_weights,
        )
        self.head = ArcFaceHead(embedding_dim, num_classes, scale=scale, margin=margin)

    def forward(self, images: Tensor, labels: Tensor | None = None) -> Tensor:
        embeddings = self.backbone(images)
        return self.head(embeddings, labels)

    def embed(self, images: Tensor) -> Tensor:
        return self.backbone(images)

    def set_feature_extractor_trainable(self, trainable: bool) -> None:
        self.backbone.set_feature_extractor_trainable(trainable)
