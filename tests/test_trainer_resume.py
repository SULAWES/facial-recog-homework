from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from facial_recog.trainers import ClassificationTrainer


def _trainer(checkpoint_dir: Path) -> ClassificationTrainer:
    model = nn.Linear(4, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=2)
    return ClassificationTrainer(
        model,
        nn.CrossEntropyLoss(),
        optimizer,
        scheduler=scheduler,
        device=torch.device("cpu"),
        checkpoint_dir=checkpoint_dir,
        use_amp=False,
    )


def test_checkpoint_resume_preserves_history_and_epoch(tmp_path: Path) -> None:
    dataset = TensorDataset(torch.randn(8, 4), torch.tensor([0, 1, 0, 1, 0, 1, 0, 1]))
    loader = DataLoader(dataset, batch_size=4)
    first = _trainer(tmp_path)
    first.fit(loader, loader, epochs=1)

    resumed = _trainer(tmp_path)
    resumed.resume(tmp_path / "last.pt")
    history = resumed.fit(loader, loader, epochs=2)
    assert [record["epoch"] for record in history] == [1, 2]
    assert resumed.start_epoch == 2


def test_early_stopping_halts_after_validation_stalls(tmp_path: Path) -> None:
    trainer = _trainer(tmp_path)
    trainer.scheduler = None
    trainer.early_stopping_patience = 2
    trainer.early_stopping_min_epochs = 1
    validation_accuracies = iter((0.6, 0.5, 0.4, 0.3))

    def fake_epoch(_loader: DataLoader, *, training: bool) -> dict[str, float]:
        accuracy = 0.8 if training else next(validation_accuracies)
        return {
            "loss": 1.0,
            "accuracy": accuracy,
            "samples": 8.0,
            "seconds": 0.0,
            "optimizer_steps": 1.0 if training else 0.0,
        }

    trainer.run_epoch = fake_epoch  # type: ignore[method-assign]
    dataset = TensorDataset(torch.randn(8, 4), torch.zeros(8, dtype=torch.long))
    loader = DataLoader(dataset, batch_size=4)
    history = trainer.fit(loader, loader, epochs=4)
    assert [record["epoch"] for record in history] == [1, 2, 3]
    checkpoint = torch.load(tmp_path / "last.pt", weights_only=False)
    assert checkpoint["epoch"] == 3
    assert checkpoint["epochs_without_improvement"] == 2
