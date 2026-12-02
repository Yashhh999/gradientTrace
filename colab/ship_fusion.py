"""Publish a saved fusion so the acceptance gate can pull it instead of a local path.

The gate cell takes `FUSION_DIR` as a local directory or, since the 2026-12-02 harness round,
as a Hub repo id with an optional subfolder (`owner/name/fusions/stylo-ext`). Anything that has
to be reproduced on another machine - the `-ext` numbers AGENTS.md 7.5 quotes, a reviewer
re-running the frozen gate - therefore needs the artifact on the Hub. This cell uploads one,
checks it survives the round trip, and prints the string to paste into `FUSION_DIR`.

Run after `huggingface_hub.login()` (or with a token in the environment); nothing here is
needed to fit or to score a local directory.
"""

import hashlib
import json
import os
import sys
import tempfile

import numpy as np

FUSION_DIR = os.environ.get("FUSION_DIR", "hybrid_fusion_external")
REPO_ID = os.environ.get("REPO_ID", "Yashhh999/gradientTrace-v2-pilot")
SUBFOLDER = os.environ.get("SUBFOLDER", "fusions/stylo-ext")
PUSH = os.environ.get("PUSH", "1") not in ("", "0", "false", "False")

FILES = ("fusion.json", "bank.npz")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_local(directory):
    """Refuse to publish an artifact that cannot be loaded, before spending the upload."""
    with open(os.path.join(directory, "fusion.json"), encoding="utf-8") as fh:
        blob = json.load(fh)
    for key in ("fusion", "detector", "k", "features"):
        if key not in blob:
            raise SystemExit(f"[ship] fusion.json has no {key!r}")
    fusion = blob["fusion"]
    names = fusion["names"]
    widths = {len(fusion["mean"]), len(fusion["scale"]), len(fusion["coef"])}
    if widths != {len(names)}:
        raise SystemExit(f"[ship] {len(names)} feature names but coefficient lengths {sorted(widths)}")
    threshold = fusion.get("threshold")
    if threshold is not None and not 0.0 < float(threshold) < 1.0:
        raise SystemExit(f"[ship] threshold {threshold!r} is not a probability; the gate would flag everything or nothing")
    if not str(blob["detector"]).strip():
        raise SystemExit("[ship] fusion.json does not name the detector it was fitted for")
    with np.load(os.path.join(directory, "bank.npz")) as bank:
        missing = {"embeddings", "labels", "groups"} - set(bank.files)
        if missing:
            raise SystemExit(f"[ship] bank.npz is missing {sorted(missing)}")
        n = {len(bank["embeddings"]), len(bank["labels"]), len(bank["groups"])}
        if len(n) != 1:
            raise SystemExit(f"[ship] bank.npz rows disagree: {sorted(n)}")
        labels = np.unique(bank["labels"])
        if not set(labels.tolist()) <= {0, 1}:
            raise SystemExit(f"[ship] bank labels are {labels.tolist()}, expected 0/1")
    print(f"[ship] fusion: {len(names)} features, threshold {threshold}, detector {blob['detector']}", flush=True)
    print(f"[ship] bank: {n.pop()} rows, labels {labels.tolist()}", flush=True)
    return blob


def main():
    local = FUSION_DIR if os.path.isdir(FUSION_DIR) else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", FUSION_DIR)
    if not os.path.isdir(local):
        raise SystemExit(f"[ship] no artifact directory at {FUSION_DIR!r}")
    check_local(local)

    local_hash = {name: sha256(os.path.join(local, name)) for name in FILES}
    for name, digest in local_hash.items():
        size = os.path.getsize(os.path.join(local, name))
        print(f"[ship] {name}: {size:,} bytes sha256 {digest[:16]}", flush=True)

    target = f"{SUBFOLDER}/" if SUBFOLDER else ""
    print(f"[ship] target {REPO_ID} :: {target}{{fusion.json,bank.npz}}", flush=True)
    if not PUSH:
        print("[ship] PUSH=0: validated only, nothing uploaded", flush=True)
        return

    from huggingface_hub import HfApi

    api = HfApi()
    for name in FILES:
        api.upload_file(
            path_or_fileobj=os.path.join(local, name),
            path_in_repo=target + name,
            repo_id=REPO_ID,
            commit_message=f"gradientTrace shipped fusion ({name})",
        )
        print(f"[ship] uploaded {target}{name}", flush=True)

    # The gate pulls by repo id, so prove the bytes it will pull are these bytes.
    from huggingface_hub import snapshot_download

    with tempfile.TemporaryDirectory() as tmp:
        root = snapshot_download(
            REPO_ID, allow_patterns=[f"{target}{name}" for name in FILES], local_dir=tmp
        )
        for name in FILES:
            back = sha256(os.path.join(root, target, name))
            if back != local_hash[name]:
                raise SystemExit(f"[ship] {name} round-tripped as {back[:16]}, not {local_hash[name][:16]}")
    print("[ship] round trip matches: the Hub copy is byte-identical", flush=True)

    knob = REPO_ID + ("/" + SUBFOLDER if SUBFOLDER else "")
    print(f"\n[ship] point the gate at it with:\n    FUSION_DIR = \"{knob}\"", flush=True)
    print(f"[ship] report page: https://huggingface.co/{REPO_ID}/tree/main/{target.rstrip(chr(47))}", flush=True)


main()
