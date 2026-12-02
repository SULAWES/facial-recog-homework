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
