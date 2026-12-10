import json
from copy import deepcopy

import pytest
import torch
from test_cgan_conditioning import trainer_for_test

from facial_recog.trainers.cgan_diagnostics import EpochDiagnosticGate


def validation(mid_source=.7, high_au=.03, total=10., non_adv=5.):
    by_alpha = {
        alpha: dict(samples=3, source_cosine=source, target_cosine=.7, au=au)
        for alpha, source, au in (("0.0", .8, .02), ("0.5", mid_source, .025), ("1.0", .2, high_au))
    }
    return dict(source_samples=3, samples=9, by_alpha=by_alpha, total=total, non_adv_total=non_adv)


def gate():
    return EpochDiagnosticGate(
        dict(epoch=3, baseline_config="v6.yaml", max_mid_source_cosine=.85, max_high_au_ratio=1.1),
        [dict(epoch=i, validation=validation()) for i in range(1, 4)],
        {"baseline_history_sha256": "test"},
    )


def mock_epochs(trainer, monkeypatch, metric):
    def train(_):
        trainer.generator_optimizer.step()
        trainer.discriminator_optimizer.step()
        trainer.global_step += 1
        return dict(total=1., discriminator=1., identity=.1, expression=.1,
                    reconstruction=.1, au=.01, au_weighted=.08)

    def validate(_):
        row = deepcopy(metric(trainer.global_step))
        row["target_cosine"] = .7
        row["by_alpha"] = {
            a: {**r, "total": row["total"], "non_adv_total": row["non_adv_total"]}
            for a, r in row["by_alpha"].items()
        }
        return row

    monkeypatch.setattr(trainer, "run_train_epoch", train)
    monkeypatch.setattr(trainer, "run_validation", validate)
    monkeypatch.setattr(trainer, "save_preview", lambda *args, **kwargs: None)


def test_best_checkpoint_ignores_adversarial_drift(tmp_path, monkeypatch):
    trainer = trainer_for_test(tmp_path, selection_metric="non_adv_total")
    mock_epochs(trainer, monkeypatch, lambda step: validation(
        total=-100. if step == 1 else 100., non_adv=10. if step == 1 else 5.,
    ))
    trainer.fit(None, None, 2, metadata={})
    state = torch.load(tmp_path / "best.pt", weights_only=False)
    assert state["epoch"] == 2 and state["best_validation_loss"] == 5.
    assert state["selection_metric"] == "non_adv_total"


@pytest.mark.parametrize("mid_source,high_au,passed", [
    (.85, .033, True), (.850001, .03, False), (.7, .033001, False),
])
def test_third_epoch_always_pauses_and_only_passing_resume_continues(
    tmp_path, monkeypatch, mid_source, high_au, passed,
):
    trainer = trainer_for_test(tmp_path, selection_metric="non_adv_total", diagnostic_gate=gate())
    trainer.generator_scheduler.T_max = trainer.discriminator_scheduler.T_max = 30
    def metric(step):
        return validation(mid_source=mid_source, high_au=high_au)

    mock_epochs(trainer, monkeypatch, metric)
    trainer.fit(None, None, 30, metadata={})
    assert [r["epoch"] for r in trainer.history] == [1, 2, 3]
    state = torch.load(tmp_path / "last.pt", weights_only=False)
    assert state["epoch"] == 3 and state["generator_scheduler"]["T_max"] == 30
    report = json.loads((tmp_path / "diagnostic_gate.json").read_text())
    assert report["passed"] is passed and len(report["checkpoints"]) == 3
    assert (tmp_path / "diagnostic_epoch_003.pt").is_file()
    restored = trainer_for_test(tmp_path, selection_metric="non_adv_total", diagnostic_gate=gate())
    restored.resume(tmp_path / "last.pt")
    mock_epochs(restored, monkeypatch, metric)
    if passed:
        restored.fit(None, None, 4, metadata={})
        assert restored.history[-1]["epoch"] == 4
    else:
        # Editing the report cannot bypass the gate: actual history is re-evaluated.
        report["passed"] = True
        (tmp_path / "diagnostic_gate.json").write_text(json.dumps(report))
        with pytest.raises(ValueError, match="continuation.*forbidden"):
            restored.fit(None, None, 30, metadata={})
        assert restored.global_step == 3


@pytest.mark.parametrize("change", ["nan", "count", "missing_alpha", "missing_epoch"])
def test_missing_or_invalid_evidence_blocks_gate(change):
    history = [dict(epoch=3, validation=validation())]
    if change == "nan":
        history[0]["validation"]["by_alpha"]["1.0"]["au"] = float("nan")
    elif change == "count":
        history[0]["validation"]["by_alpha"]["1.0"]["samples"] = 2
    elif change == "missing_alpha":
        del history[0]["validation"]["by_alpha"]["0.5"]
    else:
        history[0]["epoch"] = 2
    with pytest.raises(ValueError):
        gate().require_pass(history)


def test_resume_rejects_changed_gate_contract(tmp_path):
    trainer = trainer_for_test(tmp_path, diagnostic_gate=gate())
    torch.save(trainer._checkpoint_state(1, {}), tmp_path / "last.pt")
    changed = gate()
    changed.contract = {**changed.contract, "baseline_history_sha256": "changed"}
    with pytest.raises(ValueError, match="diagnostic gate differs"):
        trainer_for_test(tmp_path / "new", diagnostic_gate=changed).resume(tmp_path / "last.pt")
