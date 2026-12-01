from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision.models import ResNet50_Weights, resnet50


class ResNet50Embedding(nn.Module):
    """ResNet-50 backbone with a unit-normalized 512-D face embedding."""

    def __init__(self, embedding_dim: int = 512, pretrained: bool = False) -> None:
        super().__init__()
        weights = ResNet50_Weights.DEFAULT if pretrained else None
        network = resnet50(weights=weights)
        features = network.fc.in_features
        network.fc = nn.Identity()
        self.backbone = network
        self.embedding = nn.Sequential(
            nn.Linear(features, embedding_dim, bias=False),
            nn.BatchNorm1d(embedding_dim),
        )

    def forward(self, images: Tensor) -> Tensor:
        return F.normalize(self.embedding(self.backbone(images)), dim=1)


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
        self.margin = float(margin)
        self.cos_margin = math.cos(margin)
        self.sin_margin = math.sin(margin)
        self.threshold = math.cos(math.pi - margin)
        self.margin_correction = math.sin(math.pi - margin) * margin
        self.weight = nn.Parameter(torch.empty(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, embeddings: Tensor, labels: Tensor | None = None) -> Tensor:
        cosine = F.linear(F.normalize(embeddings), F.normalize(self.weight)).clamp(-1.0, 1.0)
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
