import torch

from facial_recog.models.face_id.arcface import ArcFaceHead
from facial_recog.models.fer import ImageNetResNet34FER, ResNetCBAM


def test_arcface_shape_and_inference_logits() -> None:
    embeddings = torch.randn(4, 16)
    labels = torch.tensor([0, 1, 2, 3])
    head = ArcFaceHead(16, 5)
    assert head(embeddings, labels).shape == (4, 5)
    assert head(embeddings).shape == (4, 5)
    head.set_margin(0.0)
    np_margin_logits = head(embeddings, labels)
    torch.testing.assert_close(np_margin_logits, head(embeddings))


def test_fer_model_accepts_native_48_gray() -> None:
    model = ResNetCBAM(depth=18, dropout=0.35)
    logits = model(torch.randn(2, 1, 48, 48))
    assert logits.shape == (2, 7)
    assert model.dropout.p == 0.35


def test_pretrained_fer_architecture_accepts_112_gray_without_downloading() -> None:
    model = ImageNetResNet34FER(pretrained_weights="none")
    logits = model(torch.randn(2, 1, 112, 112))
    assert logits.shape == (2, 7)
    assert model.backbone.conv1.in_channels == 1


def test_pretrained_fer_backbone_can_be_frozen() -> None:
    model = ImageNetResNet34FER(pretrained_weights="none")
    model.set_backbone_trainable(False)
    model.train()
    assert not model.backbone.training
    assert not any(parameter.requires_grad for parameter in model.backbone.parameters())
