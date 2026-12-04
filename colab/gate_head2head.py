# gradientTrace - hosted-detector head-to-head (paste this whole file into one cell)
# ZeroGPT and GPTZero are API-only, so the open-checkpoint table in AGENTS 7.10 could only
# proxy them. This cell sends the frozen gate rows to the providers themselves and reports the
# project's own metric: TPR at a human-calibrated 1% FPR, pooled and per register, beside each
# provider's default decision. Rows are cached per provider, so a killed run resumes and a paid
# call is never repeated. Needs GPTZERO_API_KEY and/or ZEROGPT_API_KEY (never printed).
#
# Kaggle: Internet > On, Add-ons > Secrets: HF_TOKEN (read), GPTZERO_API_KEY, ZEROGPT_API_KEY.
# Pilot: H2H_LIMIT_PER_GENRE=25 first (fractions of a dollar), then 0 for the whole gate.
# Offline smoke test: H2H_MOCK=1 (synthetic scores; never report those numbers).

import hashlib
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

GATE_REPO = "Yashhh999/gradientTrace"
GATE_NAME = os.environ.get("GATE_NAME", "external_gate_v1")
H2H_NAME = os.environ.get("H2H_NAME", GATE_NAME + "_head2head")
PROVIDERS = [p.strip().lower() for p in os.environ.get("PROVIDERS", "gptzero,zerogpt").split(",") if p.strip()]
LIMIT_PER_GENRE = int(os.environ.get("H2H_LIMIT_PER_GENRE", "0"))  # 0 = every frozen row
SLEEP_SECONDS = float(os.environ.get("H2H_SLEEP", "0.6"))
RETRIES = int(os.environ.get("H2H_RETRIES", "3"))
PUSH = os.environ.get("PUSH", "1") == "1"
MOCK = os.environ.get("H2H_MOCK", "0") == "1"
TARGET_FPR = 0.01

ENDPOINTS = {
    "gptzero": "https://api.gptzero.me/v2/predict/text",
    "zerogpt": "https://api.zerogpt.com/api/detect/detectText",
}
KEY_ENV = {"gptzero": "GPTZERO_API_KEY", "zerogpt": "ZEROGPT_API_KEY"}
FATAL_CODES = {401, 402, 403}
PROBE_TEXT = "This one sentence exists only to check that the detector API answers and is funded."


class ProviderError(RuntimeError):
    """A refusal the provider wrapped in HTTP 200: ZeroGPT reports an empty balance this way."""

    def __init__(self, provider, code, message):
        self.provider = provider
        self.code = code
        self.message = message
        super().__init__(f"{provider} error {code}: {message}")


def check_envelope(provider, payload):
    """Raise before parsing when the body is an error, so a refusal is never read as a score."""
    if not isinstance(payload, dict):
        return
    code = payload.get("code")
    if payload.get("success") is False or (isinstance(code, int) and code >= 400):
        raise ProviderError(provider, code, str(payload.get("message") or "")[:200])

T0 = time.time()


def log(message):
    print(f"[h2h {time.time() - T0:5.0f}s] {message}", flush=True)


import numpy as np  # noqa: E402  (imported after the knobs so the file reads top-down)


def _headers(provider, key):
    if provider == "gptzero":
        return {"x-api-key": key, "Content-Type": "application/json", "Accept": "application/json"}
    return {"ApiKey": key, "Content-Type": "application/json", "Accept": "application/json"}


def _body(provider, text):
    if provider == "gptzero":
        return {"document": text}
    return {"input_text": text}


def parse_gptzero(payload):
    """(P(AI) in 0..1, metadata). GPTZero splits the doc; the first document is the whole text."""
    check_envelope("gptzero", payload)
    documents = payload.get("documents") or []
    doc = documents[0] if documents else payload
    probs = doc.get("class_probabilities") or payload.get("class_probabilities") or {}
    if "ai" not in probs:
        raise ValueError("GPTZero payload has no class_probabilities.ai: " + json.dumps(payload)[:200])
    meta = {
        "classification": doc.get("document_classification") or payload.get("document_classification"),
        "version": payload.get("version") or doc.get("version"),
        "neat_version": payload.get("neatVersion"),
    }
    return float(probs["ai"]), meta


def parse_zerogpt(payload):
    """(P(AI) in 0..1, metadata). ZeroGPT reports fakePercentage as a 0-100 share."""
    check_envelope("zerogpt", payload)
    data = payload.get("data") or {}
    pct = data.get("fakePercentage", payload.get("fakePercentage"))
    if pct is None:
        raise ValueError("ZeroGPT payload has no data.fakePercentage: " + json.dumps(payload)[:200])
    pct = float(pct)
    if not 0.0 <= pct <= 100.0:
        raise ValueError(f"ZeroGPT fakePercentage out of range: {pct}")
    meta = {"is_human": data.get("isHuman"), "ai_words": data.get("aiWords")}
    return pct / 100.0, meta


def default_flag(provider, meta):
    """The provider's own verdict, for the default-decision row. None when it did not say."""
    if provider == "gptzero":
        cls = (meta.get("classification") or "").upper()
        if not cls:
            return None
        return cls != "HUMAN_ONLY"  # the product flags MIXED as partially AI
    is_human = meta.get("is_human")
    return None if is_human is None else (not is_human)


def _post(provider, key, text, timeout=60):
    request = urllib.request.Request(
        ENDPOINTS[provider],
        data=json.dumps(_body(provider, text)).encode("utf-8"),
        headers=_headers(provider, key),
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def mock_payload(provider, text):
    """Deterministic, label-blind scores so the whole loop can run without keys or money."""
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    score = 0.15 + 0.7 * (int(digest[:8], 16) / 0xFFFFFFFF)
    if provider == "gptzero":
        return {"documents": [{"class_probabilities": {"ai": score}, "document_classification": "MIXED"}],
                "version": "mock"}
    return {"data": {"fakePercentage": score * 100.0, "isHuman": score < 0.5}}


def score_text(provider, key, text):
    """One paid call with retries. Returns (p_ai, meta, flag)."""
    if MOCK:
        payload = mock_payload(provider, text)
    else:
        last = None
        for attempt in range(RETRIES):
            try:
                payload = _post(provider, key, text)
                break
            except urllib.error.HTTPError as exc:
                status = exc.code
                detail = exc.read().decode("utf-8", "replace")[:300]
                if status in (401, 403):
                    raise SystemExit(
                        f"[h2h] {provider} rejected the key ({status}). Set {KEY_ENV[provider]} "
                        f"to a valid key. Response: {detail}"
                    ) from exc
                if status == 402:
                    raise SystemExit(
                        f"[h2h] {provider} says the balance is empty (402). Top up the account, "
                        f"then re-run; scored rows are cached and will not be billed again. Response: {detail}"
                    ) from exc
                if status == 429 or 500 <= status < 600:
                    last = exc
                    time.sleep(min(60.0, 5.0 * (attempt + 1)))
                    continue
                raise RuntimeError(f"{provider} HTTP {status}: {detail}") from exc
            except (TimeoutError, urllib.error.URLError) as exc:
                last = exc
                time.sleep(min(30.0, 3.0 * (attempt + 1)))
        else:
            raise RuntimeError(f"{provider} unreachable after {RETRIES} attempts: {last}")
    if provider == "gptzero":
        score, meta = parse_gptzero(payload)
    else:
        score, meta = parse_zerogpt(payload)
    return score, meta, default_flag(provider, meta)


def preflight(provider, key):
    """One cheap sentence first: an unfunded account must fail here, not 1,600 times."""
    try:
        score, _, _ = score_text(provider, key, PROBE_TEXT)
    except ProviderError as exc:
        raise SystemExit(
            f"[h2h] {provider} refused a one-sentence probe ({exc.code}: {exc.message}). "
            "Check the key and the account balance; nothing was scored or billed."
        ) from exc
    log(f"{provider}: preflight ok (probe score {score:.3f})")


def load_gate_rows():
    path = os.environ.get("GATE_JSONL", "")
    if path:
        log(f"frozen rows from local {path}")
    else:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(
            GATE_REPO, f"{GATE_NAME}.jsonl", repo_type="model", token=os.environ.get("HF_TOKEN") or None
        )
        log(f"frozen rows from the Hub: {GATE_NAME}.jsonl")
    with io.open(path, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    for row in rows:
        row["label"] = int(row["label"])
    return rows


def select_rows(rows, per_genre):
    """A balanced pilot: the first `per_genre` rows of each label in each register."""
    if not per_genre:
        return list(rows)
    kept, seen = set(), {}
    for row in rows:
        key = (row["genre"], row["label"])
        bucket = seen.setdefault(key, 0)
        if bucket < per_genre:
            kept.add(row["id"])
            seen[key] = bucket + 1
    return [row for row in rows if row["id"] in kept]


def cache_path(provider):
    return Path(f"{H2H_NAME}_{provider}.jsonl")


def load_cache(provider):
    path = cache_path(provider)
    if not path.is_file():
        try:
            from huggingface_hub import hf_hub_download

            fetched = hf_hub_download(
                GATE_REPO, path.name, repo_type="model", token=os.environ.get("HF_TOKEN") or None
            )
            path.write_bytes(Path(fetched).read_bytes())
            log(f"resumed {provider} cache from the Hub ({path.name})")
        except Exception as exc:
            if type(exc).__name__ not in ("EntryNotFoundError", "RepositoryNotFoundError", "HfHubHTTPError"):
                log(f"no {provider} cache on the Hub ({type(exc).__name__})")
    if not path.is_file():
        return []
    with io.open(path, encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    deduped = {}
    for record in records:
        deduped[record["id"]] = record
    return list(deduped.values())


def save_cache(provider, records):
    path = cache_path(provider)
    with io.open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path


def push_file(path, remote=None):
    if MOCK or not PUSH:
        return False
    from huggingface_hub import HfApi

    HfApi(token=os.environ.get("HF_TOKEN") or None).upload_file(
        path_or_fileobj=str(path),
        path_in_repo=remote or Path(path).name,
        repo_id=GATE_REPO,
        repo_type="model",
    )
    log(f"pushed {remote or Path(path).name}")
    return True


def _ranks(values):
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    ranks[order] = np.arange(1, len(values) + 1, dtype=float)
    sorted_values = values[order]
    start = 0
    while start < len(values):
        end = start
        while end + 1 < len(values) and sorted_values[end + 1] == sorted_values[start]:
            end += 1
        if end > start:
            ranks[order[start:end + 1]] = (start + 1 + end + 1) / 2.0
        start = end + 1
    return ranks


def auroc(y, scores):
    y = np.asarray(y).astype(int)
    scores = np.asarray(scores, dtype=float)
    positives = int(y.sum())
    negatives = int(len(y) - positives)
    if positives == 0 or negatives == 0:
        return float("nan")
    ranks = _ranks(scores)
    return float((ranks[y == 1].sum() - positives * (positives + 1) / 2.0) / (positives * negatives))


def metrics_at_1pct(y, scores):
    """TPR at this provider's own 1% human FPR point, plus the cut that produced it."""
    y = np.asarray(y).astype(int)
    scores = np.asarray(scores, dtype=float)
    human, ai = scores[y == 0], scores[y == 1]
    out = {
        "n_human": int(human.size),
        "n_ai": int(ai.size),
        "auroc": round(auroc(y, scores), 4) if human.size and ai.size else None,
        "mean_human": round(float(human.mean()), 4) if human.size else None,
        "mean_ai": round(float(ai.mean()), 4) if ai.size else None,
    }
    if not human.size or not ai.size:
        return out
    cut = float(np.quantile(human, 1.0 - TARGET_FPR, method="higher"))
    out["cut"] = round(cut, 4)
    out["fpr_at_cut"] = round(float((human >= cut).mean()), 4)
    out["tpr_at_cut"] = round(float((ai >= cut).mean()), 4)
    return out


def _slice(mask, rows, by_id):
    selected = [row for row, keep in zip(rows, mask) if keep and row["id"] in by_id]
    if not selected:
        return {}
    y = np.asarray([row["label"] for row in selected])
    scores = np.asarray([by_id[row["id"]]["score"] for row in selected])
    return metrics_at_1pct(y, scores)


def default_metrics(rows, by_id):
    flags = [(row["label"], by_id[row["id"]].get("flag")) for row in rows if row["id"] in by_id]
    known = [(label, flag) for label, flag in flags if flag is not None]
    if not known:
        return None
    y = np.asarray([label for label, _ in known])
    flagged = np.asarray([bool(flag) for _, flag in known])
    out = {
        "n": int(len(known)),
        "ai_rate": round(float(flagged[y == 1].mean()), 4) if (y == 1).any() else None,
        "human_rate": round(float(flagged[y == 0].mean()), 4) if (y == 0).any() else None,
    }
    out["tpr_at_default"] = out["ai_rate"]
    out["fpr_at_default"] = out["human_rate"]
    return out


def summarise(rows, records):
    ids = {row["id"] for row in rows}
    by_id = {record["id"]: record for record in records if record["id"] in ids}
    genres = sorted({row["genre"] for row in rows})
    out = {"n_rows": len(rows), "n_scored": len(by_id), "n_failed": len(rows) - len(by_id), "metrics": {}}
    masks = {"pooled": np.ones(len(rows), dtype=bool)}
    for genre in genres:
        masks[genre] = np.asarray([row["genre"] == genre for row in rows])
    for name, mask in masks.items():
        values = _slice(mask, rows, by_id)
        if values:
            out["metrics"][name] = values
    out["default_decision"] = default_metrics(rows, by_id)
    versions = sorted({record.get("meta", {}).get("version") for record in by_id.values()} - {None})
    out["model_versions"] = versions
    return out


def load_ours(rows):
    """The gate's own report scored on exactly this population, if one is on the Hub."""
    try:
        from huggingface_hub import HfApi, hf_hub_download

        files = HfApi(token=os.environ.get("HF_TOKEN") or None).list_repo_files(GATE_REPO, repo_type="model")
    except Exception as exc:
        log(f"ours: cannot list the Hub ({type(exc).__name__}); skipping the reference column")
        return None
    wanted = {row["id"] for row in rows}
    candidates = []
    for name in files:
        if not (name.startswith(f"{GATE_NAME}_report_") and name.endswith(".json")):
            continue
        try:
            local = hf_hub_download(GATE_REPO, name, repo_type="model", token=os.environ.get("HF_TOKEN") or None)
            report = json.loads(Path(local).read_text(encoding="utf-8"))
        except Exception:
            continue
        if report.get("gate") != GATE_NAME:
            continue
        if set(report.get("gate_sample_ids") or []) != wanted:
            continue
        candidates.append((name, report))
    if not candidates:
        log("ours: no gate report matches this population; reference column omitted")
        return None
    candidates.sort(
        key=lambda item: (
            item[1].get("operating_threshold_source") == "fusion",
            "-stylo-ext" in item[0],  # the artifact web/ actually serves
            item[1].get("n_rows", 0),
        )
    )
    name, report = candidates[-1]
    log(f"ours: using {name} at threshold {report.get('operating_threshold')}")
    metrics = {}
    for slice_name, values in (report.get("metrics") or {}).items():
        point = values.get("at_1pct_fpr") or {}
        metrics[slice_name] = {
            "auroc": round(float(values.get("auroc")), 4) if values.get("auroc") is not None else None,
            "tpr_at_cut": round(float(point.get("tpr")), 4) if point.get("tpr") is not None else None,
            "fpr_at_cut": round(float(point.get("fpr")), 4) if point.get("fpr") is not None else None,
            "cut": point.get("threshold"),
        }
    return {
        "report": name,
        "model": report.get("model"),
        "operating_threshold": report.get("operating_threshold"),
        "threshold_source": report.get("operating_threshold_source"),
        "metrics": metrics,
    }


def main():
    token = os.environ.get("HF_TOKEN") or ""
    if not token:
        try:
            from kaggle_secrets import UserSecretsClient

            token = UserSecretsClient().get_secret("HF_TOKEN") or ""
        except Exception as exc:
            log(f"Kaggle secret unavailable: {exc}")
    if not token:
        try:
            from google.colab import userdata

            token = userdata.get("HF_TOKEN") or ""
        except Exception as exc:
            log(f"Colab secret unavailable: {exc}")
    os.environ["HF_TOKEN"] = token
    global PUSH
    if PUSH and not token:
        log("no HF_TOKEN: PUSH disabled; results stay in this VM")
        PUSH = False
    if token:
        log("HF_TOKEN present (value not printed)")

    keys = {}
    for provider in PROVIDERS:
        if MOCK:
            keys[provider] = "mock"
            continue
        value = os.environ.get(KEY_ENV[provider]) or ""
        if not value:
            try:
                from kaggle_secrets import UserSecretsClient

                value = UserSecretsClient().get_secret(KEY_ENV[provider]) or ""
            except Exception:
                value = ""
        if not value:
            log(f"{provider}: {KEY_ENV[provider]} missing; provider skipped")
        else:
            log(f"{provider}: key present (value not printed)")
            keys[provider] = value
    if not keys:
        raise SystemExit(
            "[h2h] no provider keys. Set GPTZERO_API_KEY and/or ZEROGPT_API_KEY as Kaggle secrets "
            "(Add-ons > Secrets), or run H2H_MOCK=1 to exercise the loop offline."
        )

    rows = select_rows(load_gate_rows(), LIMIT_PER_GENRE)
    genres = sorted({row["genre"] for row in rows})
    counts = {name: int(sum(1 for row in rows if row["genre"] == name)) for name in genres}
    log(f"scoring {len(rows)} frozen rows {counts} with {sorted(keys)}")

    results = {}
    for provider in sorted(keys):
        cached = load_cache(provider)
        scored = {record["id"]: record for record in cached}
        missing = [row for row in rows if row["id"] not in scored]
        log(f"{provider}: {len(scored)} cached, {len(missing)} to call")
        if missing and not MOCK:
            preflight(provider, keys[provider])
        failures = 0
        for index, row in enumerate(missing, start=1):
            try:
                score, meta, flag = score_text(provider, keys[provider], row["text"])
            except SystemExit:
                raise
            except ProviderError as exc:
                fatal = (
                    exc.code in FATAL_CODES
                    or "credit" in exc.message.lower()
                    or "balance" in exc.message.lower()
                )
                if fatal:
                    raise SystemExit(
                        f"[h2h] {provider} refused the call ({exc.code}: {exc.message}). "
                        "Fix the account or key, then re-run: scored rows are cached and never "
                        "billed twice. The 100-row pilot is about $0.30 at ZeroGPT's $0.042/1k list."
                    ) from exc
                failures += 1
                log(f"{provider}: row {row['id']} refused ({exc.code}: {exc.message})")
                continue
            except Exception as exc:
                failures += 1
                log(f"{provider}: row {row['id']} failed ({type(exc).__name__}: {str(exc)[:160]})")
                continue
            scored[row["id"]] = {
                "id": row["id"],
                "genre": row["genre"],
                "label": row["label"],
                "provider": provider,
                "score": round(float(score), 6),
                "flag": flag,
                "meta": meta,
            }
            if scored and (index % 25 == 0 or index == len(missing)):
                save_cache(provider, list(scored.values()))
                if not MOCK:
                    push_file(cache_path(provider))
            time.sleep(SLEEP_SECONDS if not MOCK else 0.0)
        if scored:
            save_cache(provider, list(scored.values()))
        results[provider] = list(scored.values())
        summary = summarise(rows, results[provider])
        log(f"{provider}: scored {summary['n_scored']}/{summary['n_rows']} ({summary['n_failed']} failed)")
        if failures and not summary["n_scored"]:
            raise SystemExit(f"[h2h] {provider} produced no scores; nothing to report")

    report = {
        "gate": GATE_NAME,
        "h2h": H2H_NAME,
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mock": MOCK,
        "target_fpr": TARGET_FPR,
        "selection": {"limit_per_genre": LIMIT_PER_GENRE, "rule": "first N rows of each label in each register"},
        "endpoints": {provider: ENDPOINTS[provider] for provider in results},
        "rows": {"n": len(rows), "per_genre": counts, "ids": [row["id"] for row in rows]},
        "providers": {provider: summarise(rows, records) for provider, records in results.items()},
        "ours": load_ours(rows),
        "cost": {
            "words": int(sum(len(row["text"].split()) for row in rows)),
            "zerogpt_usd_per_1k_words": 0.042,
            "zerogpt_estimate_usd": round(sum(len(row["text"].split()) for row in rows) / 1000.0 * 0.042, 4),
            "gptzero": "credit-metered; GET /v3/usage-stats reports the cycle spend",
        },
    }
    report_path = Path(f"{H2H_NAME}_report.json")
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"wrote {report_path}")
    if not MOCK:
        push_file(report_path)

    header = f"{'slice':10s} {'provider':10s} {'n':>5s} {'AUROC':>7s} {'TPR@1%':>7s} {'FPR@cut':>8s}"
    print("\n" + header, flush=True)
    for slice_name in ["pooled"] + genres:
        for provider in sorted(results):
            values = report["providers"][provider]["metrics"].get(slice_name) or {}
            if not values:
                continue
            print(f"{slice_name:10s} {provider:10s} {values['n_human'] + values['n_ai']:5d} "
                  f"{values.get('auroc', float('nan')):7.4f} {values.get('tpr_at_cut', float('nan')):7.4f} "
                  f"{values.get('fpr_at_cut', float('nan')):8.4f}", flush=True)
        ours = (report.get("ours") or {}).get("metrics", {}).get(slice_name)
        if ours:
            print(f"{slice_name:10s} {'ours':10s} {'':5s} {ours.get('auroc', float('nan')):7.4f} "
                  f"{ours.get('tpr_at_cut', float('nan')):7.4f} {ours.get('fpr_at_cut', float('nan')):8.4f}", flush=True)
    print("\nTPR@1% is each system at its own 1% human FPR point; the default-decision numbers are in the report.", flush=True)


if __name__ == "__main__":
    main()

