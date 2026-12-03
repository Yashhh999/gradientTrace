from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def _nan() -> float:
    return float("nan")


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.clip(np.digitize(probs, edges[1:-1]), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = bin_ids == b
        if not mask.any():
            continue
        ece += mask.mean() * abs(y_true[mask].mean() - probs[mask].mean())
    return float(ece)


def binary_detection_metrics(
    y_true, probs, target_fprs: tuple[float, ...] = (0.01, 0.05)
) -> dict[str, float]:
    y = np.asarray(y_true).astype(int).ravel()
    p = np.asarray(probs, dtype=float).ravel()
    out: dict[str, float] = {"n": int(y.size), "pos_rate": float(y.mean()) if y.size else _nan()}
    for t in target_fprs:
        out[f"tpr_at_fpr_{t:g}"] = _nan()
    if y.size == 0 or y.min() == y.max():
        out.update(auroc=_nan(), auprc=_nan(), accuracy=_nan(), best_threshold=_nan(), ece=_nan())
        return out

    out["auroc"] = float(roc_auc_score(y, p))
    out["auprc"] = float(average_precision_score(y, p))
    out["accuracy"] = float(((p >= 0.5) == y).mean())

    fpr, tpr, thresholds = roc_curve(y, p)
    for t in target_fprs:
        mask = fpr <= t
        out[f"tpr_at_fpr_{t:g}"] = float(tpr[mask].max()) if mask.any() else 0.0

    youden = tpr - fpr
    best = int(np.argmax(youden))
    out["best_threshold"] = float(thresholds[best])
    out["ece"] = expected_calibration_error(y, p)
    return out


def sliced_report(y_true, probs, slices: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    """Overall metrics plus metrics for each value of every metadata slice."""
    y = np.asarray(y_true)
    p = np.asarray(probs, dtype=float)
    report: dict[str, dict[str, float]] = {"overall": binary_detection_metrics(y, p)}
    for name, values in slices.items():
        values = np.asarray(values)
        for value in sorted(set(values.tolist())):
            mask = values == value
            report[f"{name}:{value}"] = binary_detection_metrics(y[mask], p[mask])
    return report



def _attack_block(pairs: list[tuple[float, float]], threshold: float) -> dict:
    """One attack slice: pairs are (original AI probability, rewritten probability).

    tpr_at_cut is measured at the gate's own fixed threshold, so it is directly comparable to
    the clean TPR reported for the same slice. survival_at_cut conditions on the originals the
    detector caught: it asks what fraction of a caught passage stays caught after the rewrite.
    Attack success is its complement, and it is only meaningful where survival is defined.
    """
    n = len(pairs)
    if n == 0:
        return {
            "n": 0, "tpr_at_cut": None, "survival_at_cut": None,
            "mean_original": None, "mean_paraphrase": None, "mean_drop": None,
        }
    orig = [o for o, _ in pairs]
    para = [p for _, p in pairs]
    caught = [(o, p) for o, p in pairs if o >= threshold]
    return {
        "n": n,
        "tpr_at_cut": float(sum(p >= threshold for p in para) / n),
        "survival_at_cut": (
            float(sum(p >= threshold for _, p in caught) / len(caught)) if caught else None
        ),
        "mean_original": float(np.mean(orig)),
        "mean_paraphrase": float(np.mean(para)),
        "mean_drop": float(np.mean(orig) - np.mean(para)),
    }


def attack_metrics(originals: dict[str, float], paraphrases: list[dict], threshold: float) -> dict:
    """Score a paraphrase attack slice against the frozen gate's operating threshold.

    originals maps gate row id -> detector probability on the untouched AI text. Each
    paraphrase row carries para_of (the original id) and prob (the rewritten text's
    probability); genre is optional and slices the table the same way the gate does. A
    rewrite whose original is absent is counted as missing, never guessed: an unpaired row
    must not silently enter the attack table as a success or a failure.
    """
    pooled: list[tuple[float, float]] = []
    by_genre: dict[str, list[tuple[float, float]]] = {}
    missing = 0
    for row in paraphrases:
        parent = row.get("para_of")
        prob = row.get("prob")
        if not isinstance(parent, str) or parent not in originals or prob is None:
            missing += 1
            continue
        pair = (float(originals[parent]), float(prob))
        pooled.append(pair)
        genre = row.get("genre")
        if isinstance(genre, str):
            by_genre.setdefault(genre, []).append(pair)
    out = {"threshold": float(threshold), "n_missing_original": missing}
    out.update(_attack_block(pooled, threshold))
    out["slices"] = {name: _attack_block(ps, threshold) for name, ps in sorted(by_genre.items())}
    return out

