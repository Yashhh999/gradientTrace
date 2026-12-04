"""Compare length-aware fusion variants on cached detector scores.

The first v3 pass (detector logit + stylometry + log_words, essays in the pool) fixed the false
positives and broke the true positives: at the 1% v1 cut it flagged 0.0% of human essays and
0.0% of long-news humans, but only 74.5% of news AI and 4.7% of long-news AI. A length main
effect shifts every long passage toward human, so it lowers the FPR by lowering the scores that
matter. This cell asks whether the slope on the detector, rather than the intercept, should move
with length, and whether the cut is being set by degenerate one-word rows.

It reads hybrid_fusion_v3/scores.json (written by fit_fusion_v3.py) and refits the head only, so
it runs in seconds. Variants:

    v2form     det + stylometry without log_words      (what stylo-ext is)
    v3a        det + stylometry                        (the length main effect)
    v3b        det + stylometry + det x log_words      (the slope moves with length)

Each is fitted with StratifiedGroupKFold on the prompt pairs and cut at the 1% quantile of the
v1 humans, then reported on the held-out long-news slice. A second cut excludes passages under
MIN_WORDS words from calibration, which tests whether the 1% quantile is set by rows the product
would never see.
"""

import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
ROOT = os.path.dirname(HERE) if os.path.basename(HERE) == "colab" else HERE
sys.path.insert(0, ROOT)

from gradienttrace.hybrid import STATIC_NAMES, STYLO_NAMES, Fusion, assemble, stylometry_matrix  # noqa: E402
from gradienttrace.metrics import binary_detection_metrics  # noqa: E402

DATA_DIR = os.environ.get("DATA_DIR", "")
SCORES = os.environ.get("SCORES", os.path.join(ROOT, "hybrid_fusion_v3", "scores.json"))
MIN_WORDS = int(os.environ.get("MIN_WORDS", "20"))
CUT_FPR = 0.01
NO_LEN = [name for name in STYLO_NAMES if name != "log_words"]


def load_rows(name):
    if DATA_DIR:
        hits = glob.glob(os.path.join(DATA_DIR, "**", name + ".jsonl"), recursive=True)
        if not hits:
            return []
        path = max(hits, key=os.path.getmtime)
    else:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download("Yashhh999/gradientTrace", name + ".jsonl", repo_type="model")
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def fit_oof(X, y, groups, strat, C=1.0, folds=5):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.preprocessing import StandardScaler

    probs = np.zeros(len(y))
    for tr, te in StratifiedGroupKFold(folds, shuffle=True, random_state=0).split(X, strat, groups):
        scaler = StandardScaler().fit(X[tr])
        clf = LogisticRegression(C=C, max_iter=4000).fit(scaler.transform(X[tr]), y[tr])
        probs[te] = clf.predict_proba(scaler.transform(X[te]))[:, 1]
    scaler = StandardScaler().fit(X)
    clf = LogisticRegression(C=C, max_iter=4000).fit(scaler.transform(X), y)
    return probs, lambda Z: clf.predict_proba(StandardScaler().fit(X).transform(Z))[:, 1]


def main():
    with open(SCORES, encoding="utf-8") as fh:
        cache = json.load(fh)
    prob_by_text = dict(zip(cache["texts"], cache["probs"]))

    v1 = load_rows("external_gate_v1")
    essays = load_rows("external_gate_essays")
    long_news = load_rows("external_gate_news_long")
    pool = v1 + essays
    texts = [row["text"] for row in pool]
    y = np.asarray([int(row["label"]) for row in pool])
    genres = np.asarray([row["genre"] for row in pool])
    words = np.asarray([len(text.split()) for text in texts])
    group_ids = {}
    groups = np.asarray(
        [group_ids.setdefault(str(row.get("pair_id") or row.get("id") or i), len(group_ids))
         for i, row in enumerate(pool)],
        dtype=np.int64,
    )
    strat = np.char.add(np.char.add(y.astype(str), "_"), genres)
    in_v1 = np.asarray([row.get("genre") in ("news", "reviews") for row in pool])

    # Feature columns. Detector logit from the cache, stylometry recomputed once.
    p = np.clip(np.asarray([prob_by_text[t] for t in texts], dtype=float), 1e-6, 1 - 1e-6)
    det = np.log(p / (1 - p))
    stylo = stylometry_matrix(texts)
    cols = {"det_logit": det}
    for i, name in enumerate(STYLO_NAMES):
        cols[name] = stylo[:, i]
    cols["det_x_len"] = det * (cols["log_words"] - cols["log_words"].mean())

    long_texts = [row["text"] for row in long_news]
    p_long = np.clip(np.asarray([prob_by_text[t] for t in long_texts], dtype=float), 1e-6, 1 - 1e-6)
    stylo_long = stylometry_matrix(long_texts)
    cols_long = {"det_logit": np.log(p_long / (1 - p_long))}
    for i, name in enumerate(STYLO_NAMES):
        cols_long[name] = stylo_long[:, i]
    cols_long["det_x_len"] = cols_long["det_logit"] * (cols_long["log_words"] - cols["log_words"].mean())
    y_long = np.asarray([int(row["label"]) for row in long_news])

    fixed_cut = float(os.environ.get("FIXED_CUT", "0.8809608438437703"))
    v2_path = os.environ.get("V2_FUSION", "")
    X_all = np.column_stack([cols[name] for name in STATIC_NAMES])
    X_long_all = np.column_stack([cols_long[name] for name in STATIC_NAMES])
    if v2_path and os.path.exists(v2_path):
        with open(v2_path, encoding="utf-8") as fh:
            shipped = Fusion.from_json(json.load(fh)["fusion"])
        ship_pool = shipped.predict(assemble(shipped.names, X_all, np.zeros((len(X_all), 0))))
        ship_long = shipped.predict(assemble(shipped.names, X_long_all, np.zeros((len(X_long_all), 0))))
        print(f"\nshipped stylo-ext ({len(shipped.names)} cols, cut {shipped.threshold:.4f}) at {fixed_cut:.4f}:")
        for name in ("news", "reviews", "essays"):
            mask = genres == name
            print(f"  {name:<8} TPR {float((ship_pool[mask][y[mask] == 1] >= fixed_cut).mean()):.3f} "
                  f"FPR {float((ship_pool[mask][y[mask] == 0] >= fixed_cut).mean()):.3f}")
        print(f"  long_news TPR {float((ship_long[y_long == 1] >= fixed_cut).mean()):.3f} "
              f"FPR {float((ship_long[y_long == 0] >= fixed_cut).mean()):.3f}")

    variants = [
        ("v2form", ["det_logit"] + NO_LEN, 1.0),
        ("v3a", ["det_logit"] + STYLO_NAMES, 1.0),
        ("v3a-C0.3", ["det_logit"] + STYLO_NAMES, 0.3),
        ("v3b", ["det_logit"] + STYLO_NAMES + ["det_x_len"], 1.0),
        ("v3b-C0.3", ["det_logit"] + STYLO_NAMES + ["det_x_len"], 0.3),
    ]

    humans = (y == 0) & in_v1
    print(f"pool {len(pool)} rows ({int(in_v1.sum())} v1, {len(essays)} essays); "
          f"v1 humans {int(humans.sum())}, under {MIN_WORDS} words {int((words[humans] < MIN_WORDS).sum())}")
    raw_long = 1.0 / (1.0 + np.exp(-cols_long["det_logit"]))
    print(f"raw detector on held-out long news: AUROC "
          f"{binary_detection_metrics(y_long, raw_long)['auroc']:.4f}")

    for label, names, C in variants:
        X = np.column_stack([cols[name] for name in names])
        probs, predict = fit_oof(X, y, groups, strat, C=C)
        cut = float(np.quantile(probs[humans], 1.0 - CUT_FPR))
        cut_long_humans = float(np.quantile(probs[humans & (words >= MIN_WORDS)], 1.0 - CUT_FPR))
        X_long = np.column_stack([cols_long[name] for name in names])
        long_score = predict(X_long)
        print(f"\n{label} (nfeat {len(names)}, C={C}): cut {cut:.4f} | cut>= {MIN_WORDS}w "
              f"{cut_long_humans:.4f}")
        for name in ("news", "reviews", "essays"):
            mask = genres == name
            m = binary_detection_metrics(y[mask], probs[mask])
            print(f"  {name:<8} n_h {int((y[mask] == 0).sum()):>4} AUROC {m['auroc']:.4f} "
                  f"TPR@1% {m['tpr_at_fpr_0.01']:.3f} | at cut: TPR "
                  f"{float((probs[mask][y[mask] == 1] >= cut).mean()):.3f} FPR "
                  f"{float((probs[mask][y[mask] == 0] >= cut).mean()):.3f} | at cut>=: TPR "
                  f"{float((probs[mask][y[mask] == 1] >= cut_long_humans).mean()):.3f} FPR "
                  f"{float((probs[mask][y[mask] == 0] >= cut_long_humans).mean()):.3f}")
        m = binary_detection_metrics(y_long, long_score)
        print(f"  long_news n_h 150 AUROC {m['auroc']:.4f} TPR@1% {m['tpr_at_fpr_0.01']:.3f} | "
              f"at cut: TPR {float((long_score[y_long == 1] >= cut).mean()):.3f} FPR "
              f"{float((long_score[y_long == 0] >= cut).mean()):.3f} | at cut>=: TPR "
              f"{float((long_score[y_long == 1] >= cut_long_humans).mean()):.3f} FPR "
              f"{float((long_score[y_long == 0] >= cut_long_humans).mean()):.3f}")
        cells = []
        for name in ("news", "reviews", "essays"):
            mask = genres == name
            cells.append(f"{name} {float((probs[mask][y[mask] == 1] >= fixed_cut).mean()):.2f}/"
                         f"{float((probs[mask][y[mask] == 0] >= fixed_cut).mean()):.2f}")
        cells.append(f"long {float((long_score[y_long == 1] >= fixed_cut).mean()):.2f}/"
                     f"{float((long_score[y_long == 0] >= fixed_cut).mean()):.2f}")
        print("  at 0.881 TPR/FPR: " + " ".join(cells))


main()
