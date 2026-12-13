import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from facial_recog.core.config import load_runtime_config, load_yaml
from facial_recog.datasets.ferplus import CLASSES, CONFIG, distributions
from facial_recog.datasets.manifest import ImageRecord
from facial_recog.trainers.ferplus import fit, run_epoch
from scripts.preprocess.audit_ferplus import HEADER, align, name_audit, read_panels

ROOT = Path(__file__).resolve().parents[1]


def test_ferplus_recipe_is_isolated():
    plus = load_runtime_config(ROOT / CONFIG, "ferplus")
    base = load_runtime_config(ROOT / "configs/fer/pretrained_r34_imagenet.yaml", "fer")
    assert plus["model"] == dict(base["model"], num_classes=9)
    for k in ("seed", "precision", "augmentation", "preprocessing", "optimizer",
              "scheduler", "epochs", "batch_size"):
        assert plus[k] == base[k]
    assert plus["loss"] == {"name": "soft_target_cross_entropy"}
    assert "early_stopping" not in plus
    with pytest.raises(ValueError):
        load_runtime_config(ROOT / CONFIG, "fer")


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("epochs", 39), ("seed", True), ("batch_size", 1.5), ("precision", "bf16"),
        ("model.in_channels", True), ("model.num_classes", 7), ("model.input_size", [48, 48]),
        ("model.dropout", 1), ("model.weights", "none"), ("model.architecture", "resnet_cbam"),
        ("loss.label_smoothing", 0.1), ("loss.beta", 0.9), ("early_stopping", {}),
        ("optimizer.head_lr", float("nan")), ("optimizer.name", "sgd"),
        ("scheduler.name", "linear"), ("augmentation.translation_ratio", 0.5),
        ("preprocessing.clahe_tile_grid_size", [1, 0]), ("preprocessing.extra", 1),
    ],
)
def test_ferplus_rejects_invalid_config(tmp_path, field, bad):
    config = load_yaml(ROOT / CONFIG)
    target = config
    *keys, last = field.split(".")
    for k in keys:
        target = target[k]
    target[last] = bad
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError):
        load_runtime_config(path, "ferplus")


def fixtures(tmp_path, specs):
    records = []
    original, plus = tmp_path / "original.csv", tmp_path / "fer2013new.csv"
    with original.open("w", newline="") as src, plus.open("w", newline="") as out:
        fer, ann = csv.writer(src), csv.writer(out)
        fer.writerow(["emotion", "pixels", "Usage"])
        ann.writerow(HEADER)
        for i, (image_id, split, usage, nf) in enumerate(specs):
            pixels = np.random.default_rng(image_id).integers(256, size=(48, 48), dtype=np.uint8)
            fer.writerow([4, " ".join(map(str, pixels.flat)), usage])
            ann.writerow([usage, "" if i == 1 else "fer0000555.png", 2, 1, 0, 2, 0, 1, 0, 1, 2, nf])
            path = f"{usage}_{50 - i}.jpg"
            Image.fromarray(pixels).save(tmp_path / path, quality=95)
            records.append(ImageRecord(path, split, CLASSES.index("sad"), "sad"))
    return original, plus, records


def test_row_alignment_ignores_filenames_keeps_all_vote_modes_and_guards_splits(tmp_path):
    original, plus, records = fixtures(tmp_path, [
        (1, "train", "Training", 1), (2, "val", "Training", 0),
        (3, "test", "PublicTest", 0), (4, "test", "PrivateTest", 2),
        (1, "train", "Training", 0), (1, "test", "PrivateTest", 0),
        (5, "train", "Training", 0), (5, "val", "Training", 0),
    ])
    panels = read_panels(original, plus)
    assert panels[0].votes == (0, 1, 0, 1, 2, 2, 0, 1, 2)
    assert name_audit(panels)["duplicate_nonempty"] == {"fer0000555.png": 7}
    stats, ledger, samples = align(panels, list(reversed(records)), tmp_path)
    assert stats["decisions"] == {
        "kept": 4, "nf_gt_1": 1, "test_seen_in_train_or_val": 1, "ambiguous_train_val": 2,
    }
    assert stats["actual"]["train"]["tied_max"] == 2
    assert stats["actual"]["train"]["max_share_below_half"] == 2
    assert ledger[1]["path"] == records[1].path and ledger[1]["ferplus_name"] == ""
    assert ledger[6]["path"] == ledger[7]["path"] == ""
    assert {r["row_id"] for r in samples} == {0, 1, 2, 4}
    assert all(r["label"] == 5 for r in samples)
    assert stats["cross_split_groups_after"] == 0
    with pytest.raises(ValueError, match="multiset"):
        align(panels, records[1:], tmp_path)
    with pytest.raises(ValueError, match="Duplicate project path"):
        align(panels, records + records[:1], tmp_path)
    with pytest.raises(ValueError, match="split"):
        align(panels, [replace(records[0], split="test"), *records[1:]], tmp_path)
    (tmp_path / records[1].path).write_bytes((tmp_path / records[0].path).read_bytes())
    with pytest.raises(ValueError, match="multiset"):
        align(panels, records, tmp_path)
    plus.write_text(plus.read_text().replace("Training", "PublicTest", 1))
    with pytest.raises(ValueError, match="Usage"):
        read_panels(original, plus)


def test_normalize_actual_votes_without_smoothing():
    counts = np.array([[0, 0, 0, 1, 1, 2, 0, 1, 4], [1, 2, 1, 1, 1, 1, 1, 1, 1]])
    targets = distributions(counts)
    np.testing.assert_allclose(targets, counts / np.array([[9], [10]]))
    np.testing.assert_allclose(targets.mean(0), (counts[0] / 9 + counts[1] / 10) / 2)
    assert not np.allclose(targets.mean(0), counts.sum(0) / counts.sum())
    for invalid in (np.zeros_like(counts), -counts, counts[:, :7]):
        with pytest.raises(ValueError):
            distributions(invalid)


def test_soft_ce_counts_images_even_with_ragged_final_batch():
    logits = torch.arange(27, dtype=torch.float32).reshape(3, 9)
    target = torch.eye(9)[[2, 4, 0]] * 0.6 + 0.4 / 9
    loader = DataLoader(TensorDataset(logits, target), batch_size=2)
    result = run_epoch(
        nn.Identity(), loader, torch.device("cpu"), torch.amp.GradScaler("cuda", enabled=False)
    )
    assert result["soft_ce"] == pytest.approx(float(F.cross_entropy(logits, target)))
    assert result["samples"] == 3 and result["optimizer_steps"] == 0


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Linear(4, 5)
        self.classifier = nn.Linear(5, 9)

    def set_backbone_trainable(self, trainable):
        self.backbone.requires_grad_(trainable)

    def forward(self, x):
        return self.classifier(self.backbone(x))


def test_soft_training_and_minimum_validation_ce(tmp_path, monkeypatch):
    config = load_runtime_config(ROOT / CONFIG, "ferplus")
    config["epochs"] = 3
    directory = tmp_path / "run"
    x, y = torch.randn(5, 4), torch.randn(5, 9).softmax(1)
    loader = DataLoader(TensorDataset(x, y), batch_size=3)
    losses = iter((1.0, 0.9999, 1.1))

    def epoch(model, data, device, scaler, optimizer=None):
        if optimizer is None:
            return {"soft_ce": next(losses), "seconds": 0.0}
        return run_epoch(model, data, device, scaler, optimizer)

    monkeypatch.setattr("facial_recog.trainers.ferplus.run_epoch", epoch)
    model = TinyModel()
    initial = model.backbone.weight.detach().clone()
    args = (model, loader, loader, config, torch.device("cpu"), directory, {})
    history = fit(*args)
    assert len(history) == 3
    assert history[0]["train"]["optimizer_steps"] == 2
    assert not torch.equal(model.backbone.weight, initial)
    for tag, expected in (("best", 2), ("last", 3)):
        state = torch.load(directory / f"{tag}.pt", weights_only=True)
        assert state["epoch"] == expected
        assert state["best_val_soft_ce"] == 0.9999
        assert state["scheduler"]["last_epoch"] == expected
        assert "best_val_accuracy" not in state
    with pytest.raises(FileExistsError):
        fit(*args)
