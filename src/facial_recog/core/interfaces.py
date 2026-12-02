from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from PIL import Image

ImageLike = Image.Image | np.ndarray


@dataclass(frozen=True)
class IdentityPrediction:
    embedding: np.ndarray
    logits: np.ndarray | None = None


@dataclass(frozen=True)
class ExpressionPrediction:
    probabilities: np.ndarray

    @property
    def label(self) -> int:
        return int(np.argmax(self.probabilities))


class IdentityRecognizer(ABC):
    @abstractmethod
    def predict_identity(self, image: ImageLike) -> IdentityPrediction:
        """Return a unit-normalized identity embedding and optional class logits."""


class Anonymizer(ABC):
    @abstractmethod
    def anonymize(
        self,
        image: ImageLike,
        *,
        strength: float,
        face_mask: np.ndarray | None = None,
        face_box: tuple[int, int, int, int] | None = None,
    ) -> Image.Image:
        """Return the final post-processed RGB image that will be evaluated."""


class ExpressionClassifier(ABC):
    @abstractmethod
    def predict_expression(self, image: ImageLike) -> ExpressionPrediction:
        """Return seven expression probabilities in the canonical class order."""
