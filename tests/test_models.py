import torch

from facial_recog.models.face_id.arcface import ArcFaceHead
from facial_recog.models.fer.resnet_cbam import ResNetCBAM


def test_arcface_shape_and_inference_logits() -> None:
    embeddings = torch.randn(4, 16)
    labels = torch.tensor([0, 1, 2, 3])
    head = ArcFaceHead(16, 5)
    assert head(embeddings, labels).shape == (4, 5)
    assert head(embeddings).shape == (4, 5)


def test_fer_model_accepts_native_48_gray() -> None:
    model = ResNetCBAM(depth=18)
    logits = model(torch.randn(2, 1, 48, 48))
    assert logits.shape == (2, 7)
