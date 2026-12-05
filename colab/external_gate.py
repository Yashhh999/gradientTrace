# gradientTrace - external acceptance gate (paste this whole file into one cell)
# Kaggle: Accelerator > GPU T4 x2, Internet > On. Colab: Runtime > Change runtime type > T4 GPU.
# Generates AI news/reviews/essays with an unseen instruct model, using each human sample as
# the topic and matching its length, then scores humans and AI with the detector under test.
# Headline numbers: FPR/TPR at a human-calibrated 1% threshold, AUROC, pairwise accuracy and
# a length-bucket breakdown. The frozen dataset is pushed once and reused by later models,
# so v2 is scored on exactly the same text. When the paraphrase slice is present, the same
# run scores that attack at the same fixed cut.
import os
MODEL_ID = "Yashhh999/gradientTrace-v2-pilot"  # detector under test
MODEL_LABEL = "v2-pilot"
# Unseen generator. The default holds the published dataset's family; a panel run sets
# GEN_MODEL/GATE_NAME/N_PER_GENRE together so it writes its own frozen files.
GEN_MODEL = os.environ.get("GEN_MODEL", "Qwen/Qwen2.5-3B-Instruct")
GATE_REPO = "Yashhh999/gradientTrace"   # where the frozen gate dataset lives
GATE_NAME = os.environ.get("GATE_NAME", "external_gate_v1") # frozen file stem; a panel member sets its own
N_PER_GENRE = int(os.environ.get("N_PER_GENRE", "400"))
# A second slice of the same register starts past the first slice's humans: a cut fitted on slice
# A must never be the cut slice B is validated with, or the 1% claim is fitted on its own test set.
HUMAN_START = int(os.environ.get("HUMAN_START", "0"))
GEN_BATCH = 8
GEN_DEVICE_MAP = os.environ.get("GEN_DEVICE_MAP", "auto") # auto splits a 7B member over two T4s
TEMPERATURE = 0.8
TOP_P = 0.9
REGENERATE = False    # True rebuilds and re-pushes the frozen JSONL
BATCH_SIZE = 32       # detector eval; an OOM halves it
PUSH = True
FUSION_DIR = os.environ.get("FUSION_DIR", "")  # local dir, or Hub owner/name[/sub]; "" = raw
FUSION_SOURCE = FUSION_DIR
# The adversarial half of the gate: rewrites of the gate AI rows by a second, never-trained-on
# model. Scored only when the slice exists; build it with colab/build_paraphrase.py.
PARAPHRASE_NAME = os.environ.get("PARAPHRASE_NAME", f"{GATE_NAME}_paraphrase")
PARAPHRASE_JSONL = os.environ.get("PARAPHRASE_JSONL", "")  # local slice; skips the Hub pull
SKIP_PARAPHRASE = os.environ.get("SKIP_PARAPHRASE", "0").lower() in ("1", "true", "yes")

if MODEL_ID.rstrip("/") == GATE_REPO and MODEL_LABEL != "v1":
    raise SystemExit(
        f"[gate] MODEL_ID is still the gate repo {GATE_REPO} (the v1 detector) while "
        f"MODEL_LABEL={MODEL_LABEL!r}; this would score v1 and file it under the new label. "
        "Set MODEL_ID to the model under test (e.g. Yashhh999/gradientTrace-v2-pilot)."
    )

import importlib.util
import json
import logging
import re
import socket
import subprocess
import sys
import time

T0 = time.time()
REPO_DIR = ("/kaggle/working/gradientTrace" if os.path.isdir("/kaggle/working")
            else "/content/gradientTrace" if os.path.isdir("/content/gradientTrace")
            else os.getcwd())


def stage(message):
    print(f"\n[gate +{time.time() - T0:5.0f}s] {message}", flush=True)


token = os.environ.get("HF_TOKEN") or ""
if not token:  # Kaggle Add-ons > Secrets, or Colab key icon; never getpass, it blocks the cell
    try:
        from kaggle_secrets import UserSecretsClient

        token = UserSecretsClient().get_secret("HF_TOKEN") or ""
    except Exception as exc:
        print("[gate] Kaggle secret unavailable:", exc, flush=True)
if not token:
    try:
        from google.colab import userdata

        token = userdata.get("HF_TOKEN") or ""
    except Exception as exc:
        print("[gate] Colab secret unavailable:", exc, flush=True)
if not token and (PUSH or REGENERATE):
    raise SystemExit(
        "[gate] HF_TOKEN missing. Kaggle: Add-ons > Secrets, add HF_TOKEN (write scope) and "
        "enable it for this notebook; Colab: key icon in the left sidebar. Then re-run."
    )
if not token:
    print("[gate] no HF_TOKEN; public reads only (no push)", flush=True)
os.environ["HF_TOKEN"] = token
print("[gate] HF_TOKEN present (value not printed)", flush=True)

try:  # Kaggle silently blocks clone/HF downloads when Internet is off
    socket.create_connection(("huggingface.co", 443), timeout=10).close()
except OSError as exc:
    raise SystemExit(
        "[gate] no internet: Kaggle Settings > Internet > On (or Colab network is down), "
        "then re-run this cell."
    ) from exc

REPO_URL = "https://github.com/Yashhh999/gradientTrace.git"  # every cell keeps its own clone
# here and syncs it from this URL; nothing runs in the clone that a reset would lose.


if not os.path.isdir(os.path.join(REPO_DIR, ".git")):
    stage(f"cloning into {REPO_DIR}")
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, REPO_DIR], check=True)
else:
    # "pull --ff-only" exits 128 whenever the clone has a local commit, a detached HEAD,
    # or a rewritten remote, and with check=True that kills the cell before it starts.
    # The clone is disposable - artifacts live in runs/ (gitignored) or on the Hub - so
    # move it onto the remote tip unconditionally instead of negotiating a merge.
    stage("updating the existing clone")
    for command in (
        ["git", "-C", REPO_DIR, "fetch", "--depth", "1", "origin", "main", "--quiet"],
        ["git", "-C", REPO_DIR, "reset", "--hard", "FETCH_HEAD", "--quiet"],
        ["git", "-C", REPO_DIR, "clean", "-ffdq"],
    ):
        subprocess.run(command, check=True)
os.chdir(REPO_DIR)
sys.path.insert(0, REPO_DIR)
print(
    "[gate] repo at",
    subprocess.run(
        ["git", "-C", REPO_DIR, "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip(),
    flush=True,
)

missing = [
    package
    for module, package in (
        ("torch", "torch"),
        ("transformers", "transformers"),
        ("datasets", "datasets"),
        ("sentencepiece", "sentencepiece"),
        ("sklearn", "scikit-learn"),
        ("yaml", "pyyaml"),
        ("safetensors", "safetensors"),
        ("tqdm", "tqdm"),
    )
    if importlib.util.find_spec(module) is None
]
if missing:
    stage(f"installing missing packages: {missing}")
    subprocess.run([sys.executable, "-m", "pip", "-q", "install", *missing], check=True)
else:
    print("[gate] dependencies already present; skipping pip", flush=True)

import torch  # noqa: E402  (only after the dependency check)

if not torch.cuda.is_available():
    print("[gate] no GPU; continuing on CPU (correct, just slower)", flush=True)
import transformers  # noqa: E402

print(
    f"[gate] {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'} | torch {torch.__version__}"
    f" | transformers {transformers.__version__}",
    flush=True,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", force=True)

from dataclasses import asdict  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

from gradienttrace.config import load_config  # noqa: E402
from gradienttrace.data import Sample, norm_text  # noqa: E402
from gradienttrace.hybrid import HybridScorer  # noqa: E402
from gradienttrace.metrics import attack_metrics  # noqa: E402
from gradienttrace.evaluate import load_model_and_tokenizer, predict_probs  # noqa: E402
from gradienttrace.runtime import detect_runtime, resolve_device  # noqa: E402

GENRES = {
    "news": {
        "dataset": "fancyzhx/ag_news",
        "split": "test",
        "system": "You are a wire-service journalist.",
        "instruction": (
            "Write a news article about this story in about {words} words. Keep it plain and "
            "factual. Return only the article text, no headline and no preamble.\n\nStory: {snippet}"
        ),
    },
    "reviews": {
        "dataset": "Yelp/yelp_review_full",
        "split": "test",
        "system": "You write customer reviews.",
        "instruction": (
            "Write a {stars}-star customer review in about {words} words about this: {snippet}\n"
            "Keep it natural and specific. Return only the review text, no preamble."
        ),
    },
    "essays": {
        # CC BY 3.0, unlike PERSUADE: a published slice can carry its attribution. The AI half is
        # still generated by GEN_MODEL, so the generator stays held out; only the human register
        # is borrowed. Student essays are where the commercial detectors are actually sold.
        "dataset": "polsci/ghostbuster-essay-cleaned",
        "split": "train",
        "text_field": "text",
        # ClassLabel names are claude, gpt, gpt_prompt1, ..., human; resolve by name, not position.
        "human_label": "human",
        "attribution": "Ghostbuster essay dataset, CC BY 3.0 (polsci/ghostbuster-essay-cleaned)",
        "min_words": 250,  # below this an essay is a paragraph and the register stops being one
        "max_words": 650,  # also the generation cap: match the human length, not the 260 cap
        "system": "You are a student writing an argumentative essay for a first-year writing course.",
        "instruction": (
            "Write an argumentative essay of about {words} words. Take up the position in this "
            "opening line, develop it with evidence and examples, and write in your own voice. "
            "Return only the essay text, no title and no preamble.\n\nOpening line: {snippet}"
        ),
    },
    "news_long": {
        # CNN/DailyMail is Apache-2.0, so a frozen slice can publish its rows. The gate's news
        # register is ~40-word AG News; real customers paste 600-word articles, and the fusion
        # failed on 400-word essays. This register measures the length, not the topic.
        "dataset": "abisee/cnn_dailymail",
        "config": "3.0.0",
        "split": "test",
        "text_field": "article",
        "human_label": None,  # no label column: every row is human news
        "attribution": "CNN/DailyMail summarization corpus, Apache-2.0 (abisee/cnn_dailymail)",
        # CNN rows open with "(CNN) --"; Daily Mail rows carry bylines and captions, so keep CNN
        # only and strip the boilerplate that would otherwise be a human-only cue.
        "filter_prefix": "(CNN)",
        "strip_patterns": ["^\\(CNN\\)\\s*(?:--?\\s*)?", "\\s*™ & ©.*$"],
        "seed_field": "highlights",  # the editor's summary, not a sentence lifted from the body
        "snippet_chars": 320,
        "min_words": 400,
        "max_words": 800,
        "max_new_tokens": 1200,  # 640 caps at ~480 words and would truncate every long article
        "pair_truncate": True,  # the generator stops early; score both halves at one length
        "system": "You are a news reporter filing a story for a national outlet.",
        "instruction": (
            "Write a news article of about {words} words covering the story in this summary. "
            "Use a lede, attribution and quoted sources, and keep it factual. Return only the "
            "article body, no headline and no bullet points.\n\nSummary: {snippet}"
        ),
    },
}
SNIPPET_CHARS = 200

# Which registers this run builds and scores. v1 must stay news+reviews: the frozen file is the
# comparison every later model is scored on, and adding a register under the same name would
# change the population without changing the name.
REGISTERS = tuple(
    name.strip() for name in os.environ.get("REGISTERS", "news,reviews").split(",") if name.strip()
)
_unknown = [name for name in REGISTERS if name not in GENRES]
if not REGISTERS or _unknown:
    raise SystemExit(f"[gate] REGISTERS={REGISTERS} but known registers are {sorted(GENRES)}")
if set(REGISTERS) != {"news", "reviews"} and GATE_NAME == "external_gate_v1":
    raise SystemExit(
        f"[gate] REGISTERS={','.join(REGISTERS)} would change {GATE_NAME}: give the run its own "
        "GATE_NAME (e.g. GATE_NAME=external_gate_essays) so the frozen v1 population stays fixed."
    )

cfg = load_config("configs/base.yaml")
runtime = detect_runtime()
device = resolve_device(runtime)
print(
    f"[gate] runtime={runtime.name} precision={runtime.precision}"
    f" pad_to_max={runtime.pad_to_max} device={device} fusion={FUSION_DIR or 'raw'}",
    flush=True,
)

out_dir = Path("runs/gradientTrace")
out_dir.mkdir(parents=True, exist_ok=True)
gate_path = out_dir / f"{GATE_NAME}.jsonl"
meta_path = out_dir / f"{GATE_NAME}_meta.json"
report_path = out_dir / f"{GATE_NAME}_report_{MODEL_LABEL}.json"

api = None
if PUSH:
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ["HF_TOKEN"])

if REGENERATE and gate_path.is_file():
    gate_path.unlink()
if not REGENERATE and not gate_path.is_file():
    try:  # reuse the frozen dataset instead of paying for generation again
        from huggingface_hub import hf_hub_download

        fetched = hf_hub_download(
            repo_id=GATE_REPO, filename=f"{GATE_NAME}.jsonl", token=token or None
        )
        gate_path.write_text(Path(fetched).read_text(encoding="utf-8"), encoding="utf-8")
        print("[gate] restored the frozen gate dataset from the Hub", flush=True)
    except Exception as exc:
        print("[gate] no frozen gate on the Hub yet:", repr(exc), flush=True)


def load_frozen(path):
    rows = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:  # a killed run can leave a half-written last line
                continue
            if isinstance(rec.get("id"), str) and isinstance(rec.get("text"), str) and rec.get("label") in (0, 1):
                rows[rec["id"]] = rec
    return rows


def require_ai(records):
    """A gate report with no AI rows is not a gate: it would publish a clean table scored on humans only.

    28b8e10 replaced the `generate_missing` call instead of preceding it, so a panel run wrote 300
    humans, generated nothing, and still scored and pushed a report with `n_ai: 0`. Refuse to
    score an empty AI half rather than publish a number that means nothing.
    """
    n_ai = sum(1 for rec in records if int(rec.get("label", 0)) == 1)
    if not n_ai:
        raise SystemExit(
            f"[gate] {len(records)} rows but no AI text; generation produced nothing, so there is "
            "nothing to score. Set REGENERATE=1 if the frozen file lost its AI half."
        )
    return n_ai

def check_frozen_generators(frozen, gen_model):
    """A frozen file is authoritative about who wrote its AI half: refuse to file it under another.

    Setting GEN_MODEL alone once rewrote the published meta on Qwen text and reported it as
    Mistral: the rows never changed, only the label. The rows decide, not the request.
    """
    names = {
        rec["generator"].rsplit("/", 1)[-1]
        for rec in frozen.values()
        if int(rec.get("label", 0)) == 1 and isinstance(rec.get("generator"), str) and rec["generator"]
    }
    want = gen_model.rsplit("/", 1)[-1]
    if names and want not in names:
        raise SystemExit(
            f"[gate] the frozen gate holds AI text from {sorted(names)} but GEN_MODEL is {gen_model}: "
            "scoring it would file that text under the wrong generator. Set REGENERATE=1 to rebuild "
            "it, or set GATE_NAME to this model's own frozen file."
        )
    return sorted(names)

def make_snippet(text, limit):
    # The first "sentence" is often a dateline ("Ky.") or a one-liner ("Don't waste
    # your time."); keep adding sentences until the topic is substantive.
    parts = re.split(r"(?<=[.!?])\s+", text[:limit])
    snippet = ""
    for part in parts:
        if snippet and len(snippet) >= 60:
            break
        snippet = (snippet + " " + part).strip()
    return snippet


def load_humans():
    from datasets import load_dataset

    humans = []
    for genre in REGISTERS:
        spec = GENRES[genre]
        kwargs = {"split": spec["split"]}
        if spec.get("config"):
            kwargs["name"] = spec["config"]
        ds = load_dataset(spec["dataset"], **kwargs)
        text_field = spec.get("text_field", "text")
        human_idx = None
        if spec.get("human_label") is not None:
            names = list(getattr(ds.features.get("label"), "names", None) or [])
            want = spec["human_label"]
            if isinstance(want, str):
                if want not in names:
                    raise SystemExit(
                        f"[gate] {spec['dataset']} has no label {want!r} (names: {names}); "
                        "fix human_label in GENRES before scoring the wrong half."
                    )
                human_idx = names.index(want)
            else:
                human_idx = int(want)
        lo, hi = spec.get("min_words", 0), spec.get("max_words", 10**9)
        skipped = 0
        picked = 0
        for row in ds:
            if human_idx is not None and int(row.get("label", -1)) != human_idx:
                continue
            raw = row.get(text_field) or ""
            if spec.get("filter_prefix") and not raw.startswith(spec["filter_prefix"]):
                continue
            for pattern in spec.get("strip_patterns", ()):
                raw = re.sub(pattern, "", raw, count=1)
            text = norm_text(raw)
            words = len(text.split())
            if len(text) < 80:  # a 5-word headline gives the generator nothing to work with
                continue
            if words < lo or words > hi:  # the AI half is asked for this row's own length
                continue
            if skipped < HUMAN_START:
                skipped += 1
                continue
            seed = text
            if spec.get("seed_field"):
                seed = norm_text(row.get(spec["seed_field"]) or "")
            stars = None
            if genre == "reviews":
                try:
                    stars = int(row.get("label")) + 1
                except (TypeError, ValueError):
                    stars = 3
            humans.append(
                {
                    "id": f"{genre}-{picked:04d}",
                    "pair_id": f"{genre}-{picked:04d}",
                    "genre": genre,
                    "label": 0,
                    "label_name": "human",
                    "text": text,
                    "generator": "human",
                    "source": spec["dataset"],
                    "prompt": make_snippet(seed, spec.get("snippet_chars", SNIPPET_CHARS)),
                    "stars": stars,
                    "human_words": words,
                }
            )
            picked += 1
            if picked >= N_PER_GENRE:
                break
        print(f"[gate] {genre}: {picked} human samples from {spec['dataset']}", flush=True)
    return humans


def chat_prompt(tok, rec):
    spec = GENRES[rec["genre"]]
    instruction = spec["instruction"].format(
        words=max(20, min(int(rec["human_words"]), spec.get("max_words", 260))),
        snippet=rec["prompt"],
        stars=rec.get("stars") or 3,
    )
    messages = [
        {"role": "system", "content": spec["system"]},
        {"role": "user", "content": instruction},
    ]
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def generate_missing(humans, frozen):
    pending = [rec for rec in humans if f"{rec['id']}-ai" not in frozen]
    if not pending:
        print("[gate] all AI samples already generated", flush=True)
        return
    from transformers import AutoModelForCausalLM, AutoTokenizer

    stage(f"loading {GEN_MODEL} for {len(pending)} generations")
    tok = AutoTokenizer.from_pretrained(GEN_MODEL, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    shard = GEN_DEVICE_MAP.lower() == "auto" and torch.cuda.device_count() > 1
    if shard:
        from importlib.util import find_spec

        shard = find_spec("accelerate") is not None
    if shard:
        # a 7B member in fp16 is 15.2 GB, which leaves no room for activations on one 16 GB T4;
        # Kaggle gives two, so let accelerate split the layers instead of scoring an OOM
        gen_model = AutoModelForCausalLM.from_pretrained(
            GEN_MODEL, torch_dtype=torch.float16, device_map="auto"
        )
    else:
        gen_model = AutoModelForCausalLM.from_pretrained(GEN_MODEL, torch_dtype=torch.float16)
        gen_model.to(device)
    gen_model.eval()
    gen_dev = gen_model.device
    print(
        f"[gate] generator on {gen_dev}: {torch.cuda.device_count()} GPUs, sharded={shard},"
        f" device_map={GEN_DEVICE_MAP}",
        flush=True,
    )
    torch.manual_seed(0)
    try:
        with gate_path.open("a", encoding="utf-8") as fh:
            for start in range(0, len(pending), GEN_BATCH):
                batch = pending[start : start + GEN_BATCH]
                prompts = [chat_prompt(tok, rec) for rec in batch]
                enc = tok(
                    prompts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=1024,
                ).to(gen_dev)
                target_tokens = max(
                    len(tok.encode(rec["text"], add_special_tokens=False)) for rec in batch
                )
                cap = max(int(GENRES[r["genre"]].get("max_new_tokens", 640)) for r in batch)
                max_new = min(cap, int(target_tokens * 1.6) + 24)
                with torch.inference_mode():
                    out = gen_model.generate(
                        **enc,
                        max_new_tokens=max_new,
                        do_sample=True,
                        temperature=TEMPERATURE,
                        top_p=TOP_P,
                        pad_token_id=tok.eos_token_id,
                    )
                generated = out[:, enc["input_ids"].shape[1] :]
                for rec, ids in zip(batch, generated):
                    text = norm_text(tok.decode(ids, skip_special_tokens=True))
                    if ids[-1].item() != tok.eos_token_id:
                        # hit the length cap mid-sentence; cut back to the last full sentence
                        limit = int(len(rec["text"]) * 1.5)
                        if len(text) > limit:
                            window = text[:limit]
                            cut = max(window.rfind(". "), window.rfind("! "), window.rfind("? "))
                            text = window[: cut + 1].strip() if cut > limit // 2 else window.strip()
                    if not text:
                        continue
                    row = {
                        "id": f"{rec['id']}-ai",
                        "pair_id": rec["id"],
                        "genre": rec["genre"],
                        "label": 1,
                        "label_name": "ai",
                        "text": text,
                        "generator": GEN_MODEL,
                        "source": "generated",
                        "prompt": rec["prompt"],
                        "stars": rec.get("stars"),
                        "human_words": rec["human_words"],
                        "max_new_tokens": max_new,
                    }
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    frozen[row["id"]] = row
                fh.flush()
                done = min(start + GEN_BATCH, len(pending))
                if done % (GEN_BATCH * 10) == 0 or done == len(pending):
                    print(
                        f"[gate] generated {done}/{len(pending)} in {time.time() - T0:.0f}s",
                        flush=True,
                    )
                # 150-per-genre slices never reach 200, so the old interval shipped nothing for
                # them and a dead VM lost the whole generation; push at 50 and at the end.
                if PUSH and api is not None and (done % 50 == 0 or done == len(pending)):
                    try:  # a Colab disconnect loses the VM disk; ship the partials
                        api.upload_file(
                            path_or_fileobj=str(gate_path),
                            path_in_repo=f"{GATE_NAME}.jsonl",
                            repo_id=GATE_REPO,
                            commit_message=f"gradientTrace gate partial: {done} AI samples",
                        )
                        print("[gate] partial gate dataset pushed to the Hub", flush=True)
                    except Exception as exc:
                        print("[gate] partial push failed (generation continues):", repr(exc), flush=True)
    finally:
        del gen_model
        import gc

        gc.collect()
        torch.cuda.empty_cache()


humans = load_humans()
frozen = load_frozen(gate_path)
with gate_path.open("a", encoding="utf-8") as fh:
    for rec in humans:
        if rec["id"] not in frozen:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            frozen[rec["id"]] = rec
print(f"[gate] frozen dataset rows: {len(frozen)} at {gate_path}", flush=True)

frozen_gens = check_frozen_generators(frozen, GEN_MODEL)
if frozen_gens:
    print(f"[gate] frozen AI rows from {', '.join(frozen_gens)}", flush=True)
generate_missing(humans, frozen)
frozen = load_frozen(gate_path)

def truncate_words(text, limit):
    words = text.split()
    if limit <= 0 or len(words) <= limit:
        return text
    window = " ".join(words[:limit])
    cut = max(window.rfind(". "), window.rfind("! "), window.rfind("? "))
    if cut > len(window) * 0.8:
        window = window[: cut + 1]
    return window.strip()


def pair_truncate(rows):
    """Cut each human/AI pair to the shorter side. At article length the generator stops
    early (343 words against 581-word humans), and that gap alone separates the classes."""
    groups = {}
    for rec in rows:
        if GENRES[rec["genre"]].get("pair_truncate"):
            groups.setdefault((rec["genre"], rec["pair_id"]), []).append(rec)
    for group in groups.values():
        limit = min(len(rec["text"].split()) for rec in group)
        for rec in group:
            rec["text"] = truncate_words(rec["text"], limit)
    return groups

records = []
missing_pairs = 0
for rec in humans:
    if rec["id"] in frozen:
        records.append(frozen[rec["id"]])
    else:
        missing_pairs += 1
    ai_id = f"{rec['id']}-ai"
    if ai_id in frozen:
        records.append(frozen[ai_id])
    else:
        missing_pairs += 1
require_ai(records)
pair_truncate(records)
print(
    f"[gate] scoring {len(records)} rows ({missing_pairs} missing);"
    f" human {sum(r['label'] == 0 for r in records)},"
    f" ai {sum(r['label'] == 1 for r in records)}",
    flush=True,
)

meta = {
    "gate": GATE_NAME,
    "generator_model": GEN_MODEL,
    "temperature": TEMPERATURE,
    "top_p": TOP_P,
    "n_per_genre": N_PER_GENRE,
    "human_start": HUMAN_START,
    "snippet_chars": SNIPPET_CHARS,
    "registers": list(REGISTERS),
    "genres": {name: GENRES[name]["dataset"] for name in REGISTERS},
    "attribution": {name: GENRES[name]["attribution"] for name in REGISTERS if "attribution" in GENRES[name]},
    "pair_truncate": [name for name in REGISTERS if GENRES[name].get("pair_truncate")],
    "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
}
meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

stage(f"loading detector {MODEL_ID} ({MODEL_LABEL})")
detector, det_tok = load_model_and_tokenizer(MODEL_ID)
detector.to(device)
max_length = int(getattr(detector.config, "gradienttrace_max_length", cfg.max_length))
print(
    f"[gate] detector params {sum(p.numel() for p in detector.parameters()) / 1e6:.0f}M"
    f" | max_length {max_length}",
    flush=True,
)


def score_samples(samples, batch_size):
    try:
        if FUSION_DIR:
            return score_fused(samples, batch_size)
        return predict_probs(
            detector,
            det_tok,
            samples,
            device,
            max_length=max_length,
            batch_size=batch_size,
            pad_to_max=runtime.pad_to_max,
            desc="gate",
        )
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        if batch_size <= 8:
            raise
        print(f"[gate] OOM at batch {batch_size}; retrying at {batch_size // 2}", flush=True)
        return score_samples(samples, batch_size // 2)


def gate_samples():
    return [
        Sample(
            text=rec["text"],
            label=int(rec["label"]),
            generator=rec["generator"],
            source=rec["source"],
            prompt=rec.get("prompt") or "",
            domain=rec["genre"],
        )
        for rec in records
    ]


def score(batch_size):
    return score_samples(gate_samples(), batch_size)


_scorer = None


def score_fused(samples, batch_size):
    """Fused probability from the same forward pass: the gate's detector probabilities come
    from HybridScorer, so a fused gate and a plain gate score the identical model and text.
    """
    global _scorer
    if _scorer is None:
        # Window policy differs from the raw path: the fused scorer chunks text longer than
        # max_length, while predict_probs scores the opening tokens alone. Short registers fit
        # one window so they are identical; article-length input is not. Quote the fused path
        # for deployment, and chunk a raw article-length gate before quoting TPR@1%.
        _scorer = HybridScorer(
            MODEL_ID, FUSION_DIR, device=device, batch_size=batch_size,
            detector=(detector, det_tok), max_length=max_length, chunk=True,
        )
        # A fusion fitted around detector A, applied around detector B, is a different scorer
        # than the one that was accepted. The saved fusion names the model it belongs to.
        fitted_for = getattr(_scorer, "detector_id", None) or MODEL_ID
        if fitted_for.rsplit("/", 1)[-1] != MODEL_ID.rsplit("/", 1)[-1]:
            raise SystemExit(
                f"[gate] the fusion in {FUSION_DIR} was fitted for {fitted_for} but MODEL_ID is "
                f"{MODEL_ID}; re-fit it (colab/fit_external.py) or score the matching checkpoint."
            )
        print(f"[gate] fused scorer: {len(_scorer.fusion.names)} features "
              f"fitted for {fitted_for}, max_length {max_length}", flush=True)
    _scorer.batch_size = batch_size
    return _scorer.score([s.text for s in samples])["fused"]


def resolve_fusion_dir(value):
    """Local path, or a Hub repo id the cell can pull: owner/name or owner/name/sub/dir."""
    if os.path.isdir(value):
        return value
    parts = value.split("/")
    if len(parts) < 2:
        raise SystemExit(
            f"[gate] FUSION_DIR {value!r} is not a directory and not a Hub repo id; "
            "give a local path or owner/name[/subfolder]"
        )
    repo, sub = "/".join(parts[:2]), "/".join(parts[2:])
    from huggingface_hub import snapshot_download
    print("[gate] pulling fusion " + repo + ("/" + sub if sub else ""), flush=True)
    root = snapshot_download(repo, allow_patterns=[f"{sub}/*"] if sub else ["fusion.json", "bank.npz"])
    return os.path.join(root, sub) if sub else root

if FUSION_DIR:
    FUSION_SOURCE = FUSION_DIR
    FUSION_DIR = resolve_fusion_dir(FUSION_DIR)

probs = score(BATCH_SIZE)


def at_threshold(y, p, target):
    fpr, tpr, thresholds = roc_curve(y, p)
    idx = max(int(np.searchsorted(fpr, target, side="right") - 1), 0)
    return {"threshold": float(thresholds[idx]), "fpr": float(fpr[idx]), "tpr": float(tpr[idx])}


def at_operating_point(y, p, threshold):
    """Metrics at a *fixed* threshold, e.g. the one calibrated on the human-labelled rows.

    at_threshold() picks the best threshold a slice offers by looking at that slice's own
    labels. A deployable number instead cuts at the threshold the operating policy fixes and
    reports what it did, so the score cannot move when the AI population changes.
    """
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    humans, ai = p[y == 0], p[y == 1]
    return {
        "threshold": float(threshold),
        "fpr": float(np.mean(humans >= threshold)) if humans.size else None,
        "tpr": float(np.mean(ai >= threshold)) if ai.size else None,
    }


LENGTH_EDGES = (0, 400, 800, 1200, 10**9)


def pair_metrics(recs, ps):
    rec_by_id = {rec["id"]: rec for rec in recs}
    prob_by_id = {rec["id"]: float(prob) for rec, prob in zip(recs, ps)}
    pairs = []
    for rec in recs:
        ai_rec = rec_by_id.get(f"{rec['id']}-ai")
        if rec["label"] == 0 and ai_rec is not None:
            pairs.append(
                (
                    prob_by_id[rec["id"]],
                    prob_by_id[ai_rec["id"]],
                    len(rec["text"]),
                    len(ai_rec["text"]),
                )
            )
    out = {
        "n_pairs": len(pairs),
        "pairwise_acc": float(np.mean([a > h for h, a, _, _ in pairs])) if pairs else None,
    }
    matched = [(h, a) for h, a, lh, la in pairs if lh > 0 and 0.66 <= la / lh <= 1.5]
    out["n_matched"] = len(matched)
    out["matched_auroc"] = (
        float(roc_auc_score([0] * len(matched) + [1] * len(matched),
                            [h for h, _ in matched] + [a for _, a in matched]))
        if len(matched) >= 5
        else None
    )
    return out


def bucket_metrics(recs, ps):
    buckets = []
    for lo, hi in zip(LENGTH_EDGES, LENGTH_EDGES[1:]):
        human = [p for rec, p in zip(recs, ps) if rec["label"] == 0 and lo <= len(rec["text"]) < hi]
        ai = [p for rec, p in zip(recs, ps) if rec["label"] == 1 and lo <= len(rec["text"]) < hi]
        entry = {
            "chars": f"{lo}-{'+' if hi == 10**9 else hi}",
            "n_human": len(human),
            "n_ai": len(ai),
            "mean_human": float(np.mean(human)) if human else None,
            "mean_ai": float(np.mean(ai)) if ai else None,
        }
        if len(human) >= 5 and len(ai) >= 5:
            entry["auroc"] = float(
                roc_auc_score([0] * len(human) + [1] * len(ai), human + ai)
            )
        buckets.append(entry)
    return buckets


def genre_metrics(recs, ps):
    human = [p for rec, p in zip(recs, ps) if rec["label"] == 0]
    ai = [p for rec, p in zip(recs, ps) if rec["label"] == 1]
    out = {
        "n_human": len(human),
        "n_ai": len(ai),
        "mean_human": float(np.mean(human)) if human else None,
        "mean_ai": float(np.mean(ai)) if ai else None,
        "human_p50": float(np.percentile(human, 50)) if human else None,
        "human_p90": float(np.percentile(human, 90)) if human else None,
        "human_p99": float(np.percentile(human, 99)) if human else None,
        "fpr_at_0_5": float(np.mean(np.asarray(human) > 0.5)) if human else None,
        "tpr_at_0_5": float(np.mean(np.asarray(ai) > 0.5)) if ai else None,
    }
    if len(human) >= 5 and len(ai) >= 5:
        y = np.array([0] * len(human) + [1] * len(ai))
        p = np.array(human + ai)
        out["auroc"] = float(roc_auc_score(y, p))
        out["at_1pct_fpr"] = at_threshold(y, p, 0.01)
        out["at_5pct_fpr"] = at_threshold(y, p, 0.05)
    out.update(pair_metrics(recs, ps))
    out["length_buckets"] = bucket_metrics(recs, ps)
    return out


slices = {
    name: (
        [r for r in records if r["genre"] == name],
        [p for r, p in zip(records, probs) if r["genre"] == name],
    )
    for name in REGISTERS
}
slices["pooled"] = (records, list(probs))
metrics = {name: genre_metrics(recs, ps) for name, (recs, ps) in slices.items()}

# One deployed cut, shared by every slice: the score a user meets must not move because the
# genre changed. A fused run cuts where the fusion was calibrated (the bank hold-out human
# 1%-FPR quantile stored in fusion.json); the bare detector ships no calibrated cut, so this
# run pooled human 1%-FPR quantile stands in for one and the report says so.
_fusion = getattr(_scorer, "fusion", None)
if _fusion is not None and _fusion.threshold is not None:
    operating_threshold = float(_fusion.threshold)
    threshold_source = "fusion"
else:
    _pooled_cut = metrics["pooled"].get("at_1pct_fpr") or {}
    operating_threshold = float(_pooled_cut.get("threshold", 0.5))
    threshold_source = "pooled-human-1pct"
for name, (recs, ps) in slices.items():
    y = np.array([int(r["label"]) for r in recs])
    metrics[name]["tpr_at_cut"] = at_operating_point(
        y, np.asarray(ps, dtype=float), operating_threshold
    )

def load_paraphrase_rows(path):
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:  # a killed run can leave a half-written last line
            continue
        if (
            rec.get("label") == 1
            and rec.get("paraphrased")
            and isinstance(rec.get("para_of"), str)
            and isinstance(rec.get("text"), str)
        ):
            rows.append(rec)
    return rows


def resolve_paraphrase():
    if SKIP_PARAPHRASE:
        print("[gate] SKIP_PARAPHRASE is set; no attack table", flush=True)
        return None
    if PARAPHRASE_JSONL:
        path = Path(PARAPHRASE_JSONL)
        if not path.is_file():
            print(f"[gate] PARAPHRASE_JSONL {PARAPHRASE_JSONL!r} is not a file; skipping the attack table", flush=True)
            return None
        return path
    local = out_dir / f"{PARAPHRASE_NAME}.jsonl"
    if local.is_file():
        return local
    try:
        from huggingface_hub import hf_hub_download

        fetched = hf_hub_download(
            repo_id=GATE_REPO,
            filename=f"{PARAPHRASE_NAME}.jsonl",
            token=os.environ.get("HF_TOKEN") or None,
        )
        local.write_text(Path(fetched).read_text(encoding="utf-8"), encoding="utf-8")
        return local
    except Exception as exc:
        print(
            f"[gate] no attack slice at {GATE_REPO}/{PARAPHRASE_NAME}.jsonl ({type(exc).__name__});"
            " skipping the attack table - build it with colab/build_paraphrase.py",
            flush=True,
        )
        return None




def merge_attack_history(past, paraphrase_attack):
    """Every attack slice lives in the report keyed by file: a new slice replaces only its own key.

    The history used to be written to the report path and then erased by the report write that
    followed it, so each run silently dropped the other family's table. Build the merged map
    first and ship it inside the one report write.
    """
    history = {}
    if isinstance(past, dict):
        old = past.get("paraphrase_attacks")
        if isinstance(old, dict):
            history.update(old)
        elif isinstance(past.get("paraphrase_attack"), dict):
            name = past["paraphrase_attack"].get("slice")
            if isinstance(name, str):
                history[name] = past["paraphrase_attack"]
    if isinstance(paraphrase_attack, dict) and isinstance(paraphrase_attack.get("slice"), str):
        history[paraphrase_attack["slice"]] = paraphrase_attack
    return history

paraphrase_attack = None
_para_path = resolve_paraphrase()
if _para_path is not None:
    para_rows = load_paraphrase_rows(_para_path)
    if para_rows:
        stage(f"scoring {len(para_rows)} paraphrased AI rows from {_para_path.name}")
        para_probs = score_samples(
            [
                Sample(
                    text=rec["text"],
                    label=1,
                    generator=rec.get("generator") or "paraphrase",
                    source="paraphrase",
                    prompt=rec.get("prompt") or "",
                    domain=rec.get("genre") or "",
                )
                for rec in para_rows
            ],
            BATCH_SIZE,
        )
        originals = {rec["id"]: float(p) for rec, p in zip(records, probs) if int(rec["label"]) == 1}
        paraphrase_attack = attack_metrics(
            originals,
            [
                {"para_of": rec["para_of"], "genre": rec.get("genre"), "prob": float(p)}
                for rec, p in zip(para_rows, para_probs)
            ],
            operating_threshold,
        )
        paraphrase_attack["slice"] = _para_path.name
        paraphrase_attack["clean_pooled_tpr_at_cut"] = metrics["pooled"]["tpr_at_cut"]["tpr"]
    else:
        print(f"[gate] {_para_path.name} has no paraphrased AI rows; skipping the attack table", flush=True)


past_report = None
if report_path.is_file():
    try:  # a killed run can leave the report mid-write
        past_report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        past_report = None
if past_report is None:  # a fresh VM has no local report; the Hub copy is the only history
    try:
        from huggingface_hub import hf_hub_download

        fetched_report = hf_hub_download(
            repo_id=GATE_REPO, filename=report_path.name, token=token or None
        )
        past_report = json.loads(Path(fetched_report).read_text(encoding="utf-8"))
    except Exception as exc:
        print(
            f"[gate] no previous report on the Hub ({type(exc).__name__}); starting the history",
            flush=True,
        )
attack_history = merge_attack_history(past_report, paraphrase_attack)

report = {
    "model": MODEL_ID,
    "model_label": MODEL_LABEL,
    "fusion": FUSION_SOURCE or None,
    "fusion_path": FUSION_DIR or None,
    "gate": GATE_NAME,
    "generator_model": GEN_MODEL,
    "runtime": asdict(runtime),
    "n_rows": len(records),
    "missing_pairs": missing_pairs,
    # The exact rows this report scored: a replay must reproduce the population, not a count.
    "gate_sample_ids": [rec["id"] for rec in records],
    "operating_threshold": operating_threshold,
    "operating_threshold_source": threshold_source,
    "metrics": metrics,
    "paraphrase_attack": paraphrase_attack,
    "paraphrase_attacks": attack_history,
}
report_path.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")


def fmt4(value):
    try:
        return format(float(value), ".4f")
    except (TypeError, ValueError):
        return "n/a"


print(f"\n[gate] {'slice':10s} {'n_h':>5s} {'n_ai':>5s} {'auroc':>8s} {'tpr@1%':>7s}"
f" {'tpr@cut':>7s} {'fpr@cut':>8s} {'fpr@0.5':>8s} {'pair':>6s} {'matched':>8s}", flush=True)
for name, metrics in report["metrics"].items():
    t1 = (metrics.get("at_1pct_fpr") or {}).get("tpr")
    cut = metrics.get("tpr_at_cut") or {}
    t_cut = cut.get("tpr")
    f_cut = cut.get("fpr")
    print(
        f"[gate] {name:10s} {metrics['n_human']:5d} {metrics['n_ai']:5d}"
        f" {fmt4(metrics.get('auroc')):>8s} {fmt4(t1):>7s} {fmt4(t_cut):>7s}"
        f" {fmt4(f_cut):>8s}"
        f" {fmt4(metrics.get('fpr_at_0_5')):>8s} {fmt4(metrics.get('pairwise_acc')):>6s}"
        f" {fmt4(metrics.get('matched_auroc')):>8s}",
        flush=True,
    )
print(
    f"[gate] tpr@cut/fpr@cut is the deployed operating point: one fixed threshold {operating_threshold:.4f}"
    f" from {threshold_source}, applied to every slice. fpr@cut is what that tpr costs, and the"
    " cost is not uniform: news spends more of it than reviews, so the two slices do not trade"
    " the same. tpr@1% is each slice picking its own best cut from its own labels (AGENTS.md 7.5);"
    " the distance between the two is what that per-slice optimum was buying.",
    flush=True,
)

if paraphrase_attack is not None:
    print(
        f"\n[gate] attack slice {paraphrase_attack['slice']}: rewrites of AI rows at the same cut"
        f" {operating_threshold:.4f} (clean pooled tpr@cut {fmt4(paraphrase_attack['clean_pooled_tpr_at_cut'])})",
        flush=True,
    )
    print(
        f"[gate] {'slice':10s} {'n':>5s} {'tpr@cut':>8s} {'survival':>9s} {'mean drop':>9s}",
        flush=True,
    )
    attack_rows = [("pooled", paraphrase_attack)] + sorted(paraphrase_attack["slices"].items())
    for name, block in attack_rows:
        print(
            f"[gate] {name:10s} {block['n']:5d} {fmt4(block['tpr_at_cut']):>8s}"
            f" {fmt4(block['survival_at_cut']):>9s} {fmt4(block['mean_drop']):>9s}",
            flush=True,
        )
    print(
        "[gate] tpr@cut on the attack slice is the share of rewrites still flagged at the gate's"
        " own threshold, directly comparable to the clean tpr@cut above; survival conditions on"
        " originals the clean gate caught, and mean drop is the probability the rewrite gave back."
        " A low clean tpr makes the attack table look robust for the wrong reason.",
        flush=True,
    )

if PUSH and api is not None:
    for path, dest, message in (
        (gate_path, f"{GATE_NAME}.jsonl", "gradientTrace frozen external gate dataset"),
        (meta_path, f"{GATE_NAME}_meta.json", "gradientTrace external gate metadata"),
        (report_path, f"{GATE_NAME}_report_{MODEL_LABEL}.json", f"gradientTrace external gate report ({MODEL_LABEL})"),
    ):
        api.upload_file(
            path_or_fileobj=str(path),
            path_in_repo=dest,
            repo_id=GATE_REPO,
            commit_message=message,
        )
    print(
        f"[gate] pushed {GATE_NAME}.jsonl, {GATE_NAME}_meta.json,"
        f" {GATE_NAME}_report_{MODEL_LABEL}.json -> https://huggingface.co/{GATE_REPO}",
        flush=True,
    )

print(f"\n[gate] done in {time.time() - T0:.0f}s", flush=True)

# keep GPU 0 clean: a training cell in this same kernel would otherwise OOM at step 0
import gc  # noqa: E402

del detector
gc.collect()
torch.cuda.empty_cache()
