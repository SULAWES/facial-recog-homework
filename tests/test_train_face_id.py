import torch

from facial_recog.cli.train_face_id import _build_optimizer
from facial_recog.models.face_id import FaceIdentityArcFaceModel


def test_pretrained_optimizer_assigns_projection_to_head_learning_rate() -> None:
    model = FaceIdentityArcFaceModel(embedding_dim=16, num_classes=5)
    optimizer = _build_optimizer(
        model,
        {
            "name": "adamw",
            "backbone_lr": 5e-5,
            "head_lr": 5e-4,
            "weight_decay": 5e-4,
        },
    )
    feature_ids = {id(parameter) for parameter in model.backbone.backbone.parameters()}
    adaptation_ids = {
        id(parameter) for parameter in model.backbone.embedding.parameters()
    } | {id(parameter) for parameter in model.head.parameters()}
    assert {id(parameter) for parameter in optimizer.param_groups[0]["params"]} == feature_ids
    assert {id(parameter) for parameter in optimizer.param_groups[1]["params"]} == adaptation_ids
    assert optimizer.param_groups[0]["lr"] == 5e-5
    assert optimizer.param_groups[1]["lr"] == 5e-4
    assert feature_ids.isdisjoint(adaptation_ids)
    assert isinstance(optimizer, torch.optim.AdamW)
