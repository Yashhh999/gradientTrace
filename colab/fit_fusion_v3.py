"""Fit and ship the length-aware fusion head (v3).

The shipped head (fusions/stylo-ext) was fitted on the short gate only: 1,600 news/review
rows, 40-130 words. Two measured failures follow from that. Human essays (300-640 words) are
flagged 59-62% of the time at the deployed cut, and the fused false-positive rate on 581-word
articles is 3.3% while their 343-word prefixes spend 13.3% of the same 1% budget. This cell
refits the same logistic form with two changes:

* the 150 essay pairs join the training pool (external_gate_essays.jsonl), and
* log_words joins the feature list, so the cut prices length directly instead of inferring it
  from per-word rates.

The essay bank and the long-news slice stay held out end to end. The training pool is scored
out-of-fold with the human/AI pair kept on one side of every fold (StratifiedGroupKFold),
because a plain split lets the head see the scored row's topic twin.

Run after the gate cell (the clone is reused) or standalone: the script bootstraps the repo.
Paste as one Kaggle cell:

    import os, urllib.request
    URL = "https://raw.githubusercontent.com/Yashhh999/gradientTrace/main/colab/fit_fusion_v3.py"
    exec(compile(urllib.request.urlopen(URL).read(), "fit_fusion_v3.py", "exec"))

Knobs (environment): MODEL_ID, FUSION_REPO, SUBFOLDER, OUT_DIR, DATA_DIR, PUSH, BANK, MAX_ROWS.
"""

import glob
import importlib.util
import json
import os
import subprocess
import sys
import time

import numpy as np

MODEL_ID = os.environ.get("MODEL_ID", "Yashhh999/gradientTrace-v2-pilot")
GATE_REPO = os.environ.get("GATE_REPO", "Yashhh999/gradientTrace")
REPO_URL = "https://github.com/Yashhh999/gradientTrace.git"
SUBFOLDER = os.environ.get("SUBFOLDER", "fusions/stylo-len-v3")
OUT_DIR = os.environ.get("OUT_DIR", "hybrid_fusion_v3")
DATA_DIR = os.environ.get("DATA_DIR", "")          # local search root; empty = pull from the Hub
DETECTOR_DIR = os.environ.get("DETECTOR_DIR", MODEL_ID)
PUSH = os.environ.get("PUSH", "1") not in ("", "0", "false", "False")
BANK = os.environ.get("BANK", "external_gate_essays_bank")   # second essay bank; skipped if absent
MAX_ROWS = int(os.environ.get("MAX_ROWS", "0"))    # smoke: keep the first N rows of each file
CUT_FPR = 0.01

T0 = time.time()


def stage(message):
    print(f"\n[v3 +{time.time() - T0:5.0f}s] {message}", flush=True)


HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
ROOT = os.path.dirname(HERE) if os.path.basename(HERE) == "colab" else HERE
if os.path.isdir(os.path.join(ROOT, "gradienttrace")):
    sys.path.insert(0, ROOT)
if importlib.util.find_spec("gradienttrace") is None:  # running as a bare cell
    clone = "/kaggle/working/gradientTrace" if os.path.isdir("/kaggle/working") else "/content/gradientTrace"
    if not os.path.isdir(os.path.join(clone, ".git")):
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, clone], check=True)
    os.chdir(clone)
    sys.path.insert(0, clone)

import torch  # noqa: E402

from gradienttrace.evaluate import load_model_and_tokenizer, predict_probs_and_embeddings  # noqa: E402
from gradienttrace.hybrid import (  # noqa: E402
    STATIC_NAMES,
    Fusion,
    assemble,
    build_static,
    oof_fusion,
    save_fusion,
    stratify,
)
from gradienttrace.data import Sample  # noqa: E402
from gradienttrace.metrics import binary_detection_metrics  # noqa: E402


def load_rows(name):
    """Read one frozen gate file locally (DATA_DIR) or from the Hub, then cap it for a smoke run."""
    if DATA_DIR:
        hits = glob.glob(os.path.join(DATA_DIR, "**", name + ".jsonl"), recursive=True)
        if not hits:
            return None
        path = max(hits, key=os.path.getmtime)
    else:
        from huggingface_hub import hf_hub_download

        try:
            path = hf_hub_download(GATE_REPO, name + ".jsonl", repo_type="model")
        except Exception as exc:
            print(f"[v3] {name}: {type(exc).__name__}: {exc}", flush=True)
            return None
    with open(path, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    if MAX_ROWS:  # smoke: whole pairs, one label each, so the fit still sees both classes
        keep, seen = [], set()
        for row in rows:
            pair = row.get("pair_id") or row.get("id") or len(keep)
            if pair not in seen and len(seen) >= MAX_ROWS // 2:
                continue
            seen.add(pair)
            keep.append(row)
        rows = keep
    for row in rows:
        row["_set"] = name
    print(f"[v3] {name}: {len(rows)} rows ({path})", flush=True)
    return rows


def operating(scores, labels, target_fpr):
    """The gate's own rule: the cut is the (1 - target) quantile of human scores."""
    return float(np.quantile(np.asarray(scores)[np.asarray(labels) == 0], 1.0 - target_fpr))


def block(y, score, cut):
    y = np.asarray(y).astype(int)
    score = np.asarray(score, dtype=float)
    out = {"n_h": int((y == 0).sum()), "n_ai": int((y == 1).sum())}
    if out["n_h"] and out["n_ai"]:
        metrics = binary_detection_metrics(y, score)
        out["auroc"] = float(metrics["auroc"])
        out["tpr_at_1"] = float(metrics["tpr_at_fpr_0.01"])
        out["mean_human"] = float(score[y == 0].mean())
        out["mean_ai"] = float(score[y == 1].mean())
    else:
        out.update(auroc=float("nan"), tpr_at_1=float("nan"), mean_human=float("nan"), mean_ai=float("nan"))
    out["fpr_at_cut"] = float((score[y == 0] >= cut).mean()) if out["n_h"] else float("nan")
    out["tpr_at_cut"] = float((score[y == 1] >= cut).mean()) if out["n_ai"] else float("nan")
    return out


def show(title, rows):
    print(f"\n{title}", flush=True)
    print(f"{'set':<14}{'system':<9}{'n_h':>5}{'n_ai':>6}{'AUROC':>8}{'TPR@1%':>8}"
          f"{'FPR@cut':>9}{'TPR@cut':>9}{'mean_h':>8}{'mean_ai':>8}", flush=True)
    for name, system, m in rows:
        print(f"{name:<14}{system:<9}{m['n_h']:>5}{m['n_ai']:>6}{m['auroc']:>8.4f}{m['tpr_at_1']:>8.3f}"
              f"{m['fpr_at_cut']:>9.4f}{m['tpr_at_cut']:>9.4f}{m['mean_human']:>8.3f}{m['mean_ai']:>8.3f}",
              flush=True)


def main():
    token = os.environ.get("HF_TOKEN") or ""
    if not token:
        try:
            from kaggle_secrets import UserSecretsClient

            token = UserSecretsClient().get_secret("HF_TOKEN") or ""
        except Exception as exc:
            print("[v3] Kaggle secret unavailable:", exc, flush=True)
    if token:
        os.environ["HF_TOKEN"] = token
    if PUSH and not token:
        raise SystemExit("[v3] HF_TOKEN missing; the fusion cannot be pushed")

    os.makedirs(OUT_DIR, exist_ok=True)
    stage("loading frozen slices")
    sets = {}
    for name in ("external_gate_v1", "external_gate_essays", "external_gate_news_long", BANK):
        if name in sets:
            continue
        rows = load_rows(name)
        if rows:
            sets[name] = rows
    for required in ("external_gate_v1", "external_gate_essays"):
        if required not in sets:
            raise SystemExit(f"[v3] training slice {required} is missing")
    if BANK not in sets:
        print(f"[v3] {BANK} not available; the essay estimate stays out-of-fold only", flush=True)

    unique, index = [], {}
    for rows in sets.values():
        for row in rows:
            text = row["text"]
            if text not in index:
                index[text] = len(unique)
                unique.append(text)
    # The detector pass dominates the runtime, so keep its output keyed by text. A refit that
    # only changes the head (a different cut, an interaction, fewer columns) then costs seconds.
    cache_path = os.environ.get("CACHE_IN", "") or os.path.join(OUT_DIR, "scores.json")
    probs = None
    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as fh:
            cached = json.load(fh)
        if cached.get("texts") == unique:
            probs = np.asarray(cached["probs"], dtype=np.float64).ravel()
            print(f"[v3] cached detector probabilities: {len(unique)} texts", flush=True)
    if probs is None:
        stage(f"scoring {len(unique)} unique texts with {MODEL_ID}")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, tokenizer = load_model_and_tokenizer(DETECTOR_DIR)
        model.to(device).eval()
        samples = [Sample(text=text, label=0, generator="", source="v3") for text in unique]
        probs, _ = predict_probs_and_embeddings(
            model, tokenizer, samples, device, max_length=512, batch_size=32, chunk=True, desc="v3"
        )
        with open(cache_path, "w", encoding="utf-8") as fh:
            json.dump({"texts": unique, "probs": probs.tolist()}, fh)
    if not np.isfinite(probs).all():
        raise SystemExit("[v3] non-finite detector probability")
    X_static = build_static(probs, unique)

    def matrix(rows):
        return X_static[[index[row["text"]] for row in rows]]

    pool = sets["external_gate_v1"] + sets["external_gate_essays"]
    X_pool = matrix(pool)
    y = np.asarray([int(row["label"]) for row in pool])
    genres = np.asarray([row["genre"] for row in pool])
    group_ids = {}
    groups = np.asarray(
        [group_ids.setdefault(str(row.get("pair_id") or row.get("id") or i), len(group_ids))
         for i, row in enumerate(pool)],
        dtype=np.int64,
    )
    in_v1 = np.asarray([row["_set"] == "external_gate_v1" for row in pool])

    strat = stratify(y, genres)
    # A tiny smoke pool cannot fill five folds per class; the real pool always can.
    folds = max(2, min(5, min(int((strat == name).sum()) for name in np.unique(strat))))
    stage(f"fitting {len(STATIC_NAMES)} columns on {len(pool)} rows, {len(group_ids)} pairs, {folds} folds")
    oof, coefs, fusion, _ = oof_fusion(
        STATIC_NAMES, X_pool, None, y, groups, strat, cv_groups=groups, folds=folds
    )
    cut = operating(oof[in_v1], y[in_v1], CUT_FPR)
    fusion.threshold = cut
    print(f"[v3] cut {cut:.6f} = {CUT_FPR:.0%} of the {int(((y == 0) & in_v1).sum())} v1 humans"
          " (out-of-fold)", flush=True)

    v2_path = os.environ.get("V2_FUSION", "")
    if not v2_path:
        if DATA_DIR:
            hits = glob.glob(os.path.join(DATA_DIR, "**", "fusions", "stylo-ext", "fusion.json"), recursive=True)
            v2_path = hits[0] if hits else ""
        if not v2_path:
            from huggingface_hub import hf_hub_download

            v2_path = hf_hub_download(MODEL_ID, "fusions/stylo-ext/fusion.json")
    with open(v2_path, encoding="utf-8") as fh:
        v2 = Fusion.from_json(json.load(fh)["fusion"])
    print(f"[v3] baseline v2 head: {len(v2.names)} columns, cut {v2.threshold}", flush=True)

    def score_with(fusion_, X):
        return fusion_.predict(assemble(fusion_.names, X, np.zeros((len(X), 0))))

    rows_out = []
    for name in ("news", "reviews", "essays"):
        mask = (genres == name)
        if mask.sum():
            rows_out.append((f"oof:{name}", "v3", block(y[mask], oof[mask], cut)))
    for name in ("external_gate_news_long", BANK):
        if name not in sets:
            continue
        rows = sets[name]
        X = matrix(rows)
        yy = np.asarray([int(row["label"]) for row in rows])
        rows_out.append((name.replace("external_gate_", ""), "raw", block(yy, 1.0 / (1.0 + np.exp(-X[:, 0])), cut)))
        rows_out.append((name.replace("external_gate_", ""), "v2", block(yy, score_with(v2, X), cut)))
        rows_out.append((name.replace("external_gate_", ""), "v3", block(yy, score_with(fusion, X), cut)))
    show(f"held-out and out-of-fold, all at the v3 cut {cut:.4f}", rows_out)

    # The comparison the essay decision needs: each head at its own 1% human cut.
    own = []
    for name in ("external_gate_news_long", BANK):
        if name not in sets:
            continue
        rows = sets[name]
        X = matrix(rows)
        yy = np.asarray([int(row["label"]) for row in rows])
        own.append((name.replace("external_gate_", ""), "v2", block(yy, score_with(v2, X), v2.threshold)))
    show("same slices at the v2 cut 0.88096", own)

    os.makedirs(OUT_DIR, exist_ok=True)
    save_fusion(OUT_DIR, fusion, np.zeros((len(y), 1), dtype=np.float32), y, groups, MODEL_ID)
    with open(os.path.join(OUT_DIR, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump({"cut": cut, "rows": [[n, s, m] for n, s, m in rows_out],
                   "coefs_mean": dict(zip(STATIC_NAMES, coefs.mean(axis=0).round(4).tolist()))},
                  fh, indent=1)
    print(f"\n[v3] saved {OUT_DIR}/fusion.json and bank.npz", flush=True)

    if not PUSH:
        print("[v3] PUSH=0: nothing uploaded", flush=True)
        return
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    for name in ("fusion.json", "bank.npz"):
        api.upload_file(
            path_or_fileobj=os.path.join(OUT_DIR, name),
            path_in_repo=f"{SUBFOLDER}/{name}",
            repo_id=MODEL_ID,
            commit_message=f"v3 length-aware fusion ({name})",
        )
        print(f"[v3] uploaded {SUBFOLDER}/{name}", flush=True)
    print(f"\n[v3] point the gate at it with FUSION_DIR = \"{MODEL_ID}/{SUBFOLDER}\"", flush=True)


main()
