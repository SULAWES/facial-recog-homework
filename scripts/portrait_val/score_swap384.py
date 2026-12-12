"""Post-freeze evaluation and opportunity accounting, never a selection API."""

import csv
import time
from pathlib import Path

import numpy as np
import torch

from . import score_motion384 as ref
from . import swap384 as gen
from .protocol import digest, read, write
from .score_adaptive384 import OLD_SEAL, archived_predictions
from .swap_rules import PAIRS, POOLS, ledger_counts

OUT = gen.REPORT / "evaluation"


def counts(mask, w):
    return dict(
        n=int(mask.sum()), weight=float(w[mask].sum()), contribution=float(w[mask].sum() / w.sum())
    )


def diagnose(match, passed, slots, w):
    """Only describe already locked choices. Weighted contributions use the full denominator."""
    w = np.asarray(w, float)
    if (
        match.shape != (len(w), 8)
        or passed.shape != match.shape
        or match.dtype != bool
        or passed.dtype != bool
        or not np.isfinite(w).all()
        or (w <= 0).any()
    ):
        raise ValueError("Unaligned diagnostic data")
    idx = np.arange(len(w))
    chosen = {}
    for k, v in POOLS.items():
        col = np.asarray(slots[k])
        if col.shape != idx.shape or not np.isin(col, v).all():
            raise ValueError("Invalid frozen slot")
        chosen[k] = match[idx, col]
    a = chosen["A"]
    hard = ~match[:, :4].any(1)
    missed = ~a & ~hard
    surviving = (match & passed)[:, :4].any(1)
    result = {
        k: counts(m, w)
        for k, m in dict(
            A_retained=a,
            A_missed=~a,
            no_L_match=hard,
            L_match_missed=missed,
            L_blocked=missed & ~surviving,
            L_ranked_out=missed & surviving,
        ).items()
    }
    for name in ("S4", "Mix4"):
        ids = POOLS[name]
        keep = chosen[name]
        any_match = match[:, ids].any(1)
        ok = (match & passed)[:, ids].any(1)
        stats = dict(
            any_match=hard & any_match,
            passed_match=hard & ok,
            final=hard & keep,
            lost_on_A=a & ~keep,
            rescue=~a & keep,
            rescue_on_85=missed & keep,
        )
        result[name] = {k: counts(m, w) for k, m in stats.items()}
    # On the old no-match rows only S can rescue. Attribute each missed opportunity once.
    present = match[:, 4:].any(1)
    included = match[:, 6:].any(1)
    viable = (match & passed)[:, 6:].any(1)
    missed_s = hard & present & ~chosen["Mix4"]
    reasons = dict(
        no_S=hard & ~present,
        excluded=missed_s & ~included,
        blocked=missed_s & included & ~viable,
        ranked_out=missed_s & viable,
        retained=hard & chosen["Mix4"],
    )
    if not np.array_equal(sum(reasons.values()), hard.astype(int)):
        raise ValueError("Incomplete attribution")
    result["hard_mix"] = {k: counts(m, w) for k, m in reasons.items()}
    return result, hard


def views_and_indices(items):
    views = []
    slots = {name: [] for name in POOLS}
    for t in items:
        choices = {}
        for name, choice in t["choices"].items():
            col = choice["column"]
            if col is not None and t["candidates"][col]["sha256"] != choice["sha256"]:
                raise ValueError("Selected hash mismatch")
            choices[name] = dict(slot=col)
            slots[name].append(-1 if col is None else col)
        views.append(
            dict(
                input=t["input"],
                box=t["box"],
                five=t["five"],
                candidates=t["candidates"],
                choices=choices,
            )
        )
    return views, {k: np.array(v, int) for k, v in slots.items()}


def replay_baselines(pred, truth, slots, w):
    y = truth[:, 0]
    same = pred["pred_cls"][:, :, 0] == y[:, None]
    rates = [np.average(same[ref.INDEX, slots[k]], weights=w) for k in ("A", "L0")]
    np.testing.assert_allclose(rates, [0.5712, 0.4986], rtol=0, atol=0.000051)
    if same[ref.INDEX, slots["A"]].sum() != 195 or (~same[:, :4].any(1)).sum() != 104:
        raise ValueError("Historical partition changed")
    print("Verified A and L0", rates, flush=True)


def tables(arms, pairs):
    with (OUT / "weighted.csv").open("x") as f:
        writer = csv.writer(f)
        writer.writerow(["arm", "metric", "estimate", "lower", "upper", "valid_draws"])
        for name, arm in arms.items():
            for k, v in arm["metrics"].items():
                writer.writerow(
                    [name, k, v["mean"], *(v["ci95"] or [None, None]), v["valid_draws"]]
                )
    with (OUT / "paired.csv").open("x") as f:
        writer = csv.writer(f)
        writer.writerow(["contrast", "metric", "difference", "lower", "upper", "valid_draws"])
        for name, metrics in pairs.items():
            for k, v in metrics.items():
                writer.writerow(
                    [name, k, v["mean"], *(v["ci95"] or [None, None]), v["valid_draws"]]
                )


def vectors(pred, original, take, boot, det):
    # Slot-zero arms include every rendered image, even if auxiliary features were missing.
    y = original["probabilities"].argmax(-1)
    z = pred["pred_cls"][take]
    v = {k: boot.ratio(x) for k, x in ref.per_image_metrics(pred, original, take).items()}
    same = z[:, 0] == y[:, 0]
    v["nonneutral"] = boot.ratio(same, y[:, 0] != ref.NEUTRAL)
    for j, m in enumerate(ref.MODELS):
        v[m] = boot.ratio(z[:, j] == y[:, j])
    rates = [boot.ratio(same, y[:, 0] == k) for k in range(len(ref.CLASSES))]
    v.update(zip(ref.CLASSES, rates, strict=True))
    v["scratch_macro"] = np.mean(rates, axis=0)
    detected = np.zeros(len(y), bool)
    hits = np.zeros(len(y), bool)
    detected[det["indices"]] = True
    hits[det["indices"]] = np.array(det["cosine"]) >= ref.TAU
    v["detected"] = boot.ratio(detected)
    v["realigned_tar"] = boot.ratio(hits, detected)
    v["verified_over_all"] = boot.ratio(hits)
    return v


def evaluate(views, records, slots, pred, original, w, m1, gallery):
    labels = original["labels"]
    y = original["probabilities"].argmax(-1)[:, 0]
    boot = ref.Paired(labels, w)
    arms, estimates, outputs = {}, {}, {}
    with ref.MediaPipeFaceLandmarker(ref.DETECTOR) as detector:
        for name, col in slots.items():
            if (col < 0).any():
                # Preserve the denominator in coverage.json. No success-only scores.
                continue
            take = ref.INDEX, col
            rec, _ = ref.arm(
                name,
                views,
                records,
                pred,
                original,
                m1,
                gallery,
                detector,
                candidates=Path("."),
                output=OUT,
            )
            det = rec["redetection"]
            write(OUT / name / "redetection.json", det)
            aligned = ref.redetection(det, w)
            outputs[name] = pred["pred_cls"][take][:, 0]
            v = vectors(pred, original, take, boot, det)
            estimates[name] = v
            metrics = {k: ref.estimate(x) for k, x in v.items()}
            if aligned["tar_detected"] is not None:
                np.testing.assert_allclose(
                    aligned["tar_detected"], metrics["realigned_tar"]["mean"]
                )
            arms[name] = dict(
                n=len(col),
                detected=det["detected"],
                metrics=metrics,
                top1_under_10=bool(metrics["top1"]["mean"] < 0.1),
                classes={
                    c: dict(
                        **counts(y == k, w), retained=int(((y == k) & (outputs[name] == y)).sum())
                    )
                    for k, c in enumerate(ref.CLASSES)
                },
            )
            print(
                name,
                det["detected"],
                metrics["top1"]["mean"],
                metrics["scratch"]["mean"],
                flush=True,
            )
    pairs, flow = {}, {}
    for left, right in PAIRS:
        if left not in arms or right not in arms:
            continue
        key = left + "_minus_" + right
        pairs[key] = {k: ref.estimate(v - estimates[right][k]) for k, v in estimates[left].items()}
        good = outputs[left] == y
        before = outputs[right] == y
        flow[key] = dict(rescues=counts(good & ~before, w), losses=counts(~good & before, w))
        np.testing.assert_allclose(
            pairs[key]["scratch"]["mean"],
            flow[key]["rescues"]["contribution"] - flow[key]["losses"]["contribution"],
            atol=1e-12,
        )
    return arms, pairs, flow


@torch.inference_mode()
def main():
    start = time.time()
    items = gen.replay()
    data, full, ix, _ = ref.audit_inputs()
    rows = data["items"]
    original = ref.references(full, ix, rows)
    strata, w = ref.design(read(ref.SUBSET))
    for t, r in zip(items, rows, strict=True):
        if t["input"] != r["input"] or t["full_index"] != r["full_index"]:
            raise ValueError("Old and new rows differ")
    # Reuse only authenticated, unmodified L draft predictions, never an old selection.
    old = archived_predictions(rows, original, strata, w)
    truth = original["probabilities"].argmax(-1)
    views, slots = views_and_indices(items)
    replay_baselines(old, truth, slots, w)
    coverage = ledger_counts(items)
    complete = all(d["delivered"] == gen.N for d in coverage.values())
    torch.cuda.reset_peak_memory_stats()
    raw = [dict(r, candidates=r["candidates"][4:]) for r in views]
    fresh, m1, gallery = ref.predictions(raw, original, candidates=Path("."))
    if len(gallery) != 105:
        raise ValueError("Expected 105 M1 classes")
    pred = {k: np.concatenate([old[k], v], axis=1) for k, v in fresh.items()}
    sha = np.array([[c.get("sha256", "") for c in t["candidates"]] for t in items])
    valid = np.array([[c["valid"] for c in t["candidates"]] for t in items])
    passed = np.array([[c["valid"] and c["passed"] for c in t["candidates"]] for t in items])
    for col in slots.values():
        ok = col >= 0
        if not (sha[ref.INDEX[ok], col[ok]] != "").all():
            raise ValueError("Missing selected PNG")
    OUT.mkdir(exist_ok=False)
    write(OUT / "coverage.json", coverage)
    diagnostic = None
    if complete:
        match = (pred["pred_cls"][:, :, 0] == truth[:, 0, None]) & (sha != "")
        diagnostic, _ = diagnose(match, passed, slots, w)
    np.savez_compressed(
        OUT / "predictions.npz",
        **pred,
        **slots,
        paths=old["paths"],
        labels=original["labels"],
        original_classes=truth,
        models=ref.MODELS,
        threshold=ref.TAU,
        strata=strata,
        weights=w,
        columns=["L0", "L1", "L2", "L3", "S0", "S1", "S2", "S3"],
        valid=valid,
        passed=passed,
        proxy=[r["proxies"] * 2 for r in rows],
        png_sha256=sha,
        has_png=sha != "",
    )
    arms, pairs, flow = evaluate(
        views, [full[i] for i in ix], slots, pred, original, w, m1, gallery
    )
    stages = {
        f: read(gen.REPORT / (f + ".json"))
        for f in ("ten_render", "ten_screen", "rest_render", "rest_screen")
    }
    timing = dict(
        stages=stages,
        evaluation=time.time() - start,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        evaluated_s=int((sha[:, 4:] != "").sum()),
        render_ms=1000 * float(np.mean([t["render_seconds"] for t in items])),
        screen_ms=1000 * float(np.mean([t["screen_seconds"] for t in items])),
    )
    result = dict(
        samples=len(items),
        identities=len(np.unique(original["labels"])),
        gallery=len(gallery),
        classes=ref.CLASSES,
        threshold=ref.TAU,
        complete=complete,
        coverage=coverage,
        arms=arms,
        paired=pairs,
        transitions=flow,
        diagnostics=diagnostic,
        timing=timing,
        mix_s=counts(slots["Mix4"] >= 4, w),
    )
    write(OUT / "results.json", result)
    tables(arms, pairs)
    write(
        OUT / "completion.json",
        dict(
            frozen=digest(gen.REPORT / "frozen.json"),
            archive=OLD_SEAL,
            code={p.name: digest(p) for p in Path(__file__).parent.glob("*.py")},
            sha256={
                str(f.relative_to(OUT)): digest(f)
                for f in OUT.rglob("*")
                if f.is_file() and not f.is_symlink()
            },
        ),
    )
    print("Complete", complete, timing["evaluation"], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    main()
