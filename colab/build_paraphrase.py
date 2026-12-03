# gradientTrace - paraphrase attack slice for the frozen gate (paste this whole file into one cell)
# Kaggle: Accelerator > GPU T4 x2, Internet > On. Colab: Runtime > Change runtime type > T4 GPU.
# Takes the frozen gate's AI rows, has a second (never-trained-on) model paraphrase each one, and
# pushes the result as a new JSONL next to the frozen dataset. external_gate.py then scores it
# automatically (PARAPHRASE_NAME) at the same frozen cut and prints tpr@cut / survival, so a
# detector is measured for paraphrase robustness with the same headline metric, never by
# generation fluency.
#
# Paraphrase it as an *edit pass*, not a completion: the model only rewrites, it never composes,
# so the output keeps the human's facts and length while the attack tooling (RAID's synonym /
# paraphrase attacks) is what we are simulating. The second model must be one the detector has
# never seen, exactly like the gate's own generator rule.

import os

PARA_MODEL = os.environ.get("PARA_MODEL", "Qwen/Qwen2.5-3B-Instruct")  # second generator; never used in training
GATE_REPO = "Yashhh999/gradientTrace"    # where the frozen gate dataset lives
GATE_NAME = "external_gate_v1"
OUT_NAME = os.environ.get("OUT_NAME", "external_gate_v1_paraphrase.jsonl")
REGENERATE = False   # False restores the pushed slice and adds only the missing paraphrases
BATCH = 8
# A fixed 256-token cap truncated the long Yelp reviews in the gate half-way. Truncation is not a
# neutral accident in an attack slice: every cut row is shorter than its source, and length alone
# separates the classes, so a "paraphrase robustness" number would be partly a length effect. Give
# each row a budget from its own length (a rewrite may grow ~1.6x) and trim at a sentence end.
MAX_NEW = 640 # hard ceiling; the per-row budget below is normally smaller
MIN_NEW = 96
PUSH = True
TEMPERATURE = 0.8
TOP_P = 0.9

import json
import logging
import time

T0 = time.time()


def stage(message):
    print(f"\n[para +{time.time() - T0:5.0f}s] {message}", flush=True)


token = os.environ.get("HF_TOKEN") or ""
if not token:
    try:
        from kaggle_secrets import UserSecretsClient

        token = UserSecretsClient().get_secret("HF_TOKEN") or ""
    except Exception as exc:
        print("[para] Kaggle secret unavailable:", exc, flush=True)
if not token:
    try:
        from google.colab import userdata

        token = userdata.get("HF_TOKEN") or ""
    except Exception as exc:
        print("[para] Colab secret unavailable:", exc, flush=True)
if not token and PUSH:
    raise SystemExit(
        "[para] HF_TOKEN missing. Kaggle: Add-ons > Secrets, add HF_TOKEN (write scope) and enable it "
        "for this notebook; Colab: key icon in the left sidebar. Then re-run."
    )
os.environ["HF_TOKEN"] = token
print("[para] HF_TOKEN present (value not printed)" if token else "[para] no HF_TOKEN; public reads only")

import torch  # noqa: E402  (only after the dependency check)

if not torch.cuda.is_available():
    raise SystemExit("[para] no GPU: Runtime > Change runtime type > T4 GPU, then re-run")
import transformers  # noqa: E402

print(
    f"[para] GPU {torch.cuda.get_device_name(0)} | torch {torch.__version__}"
    f" | transformers {transformers.__version__}",
    flush=True,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", force=True)

from pathlib import Path  # noqa: E402

from huggingface_hub import HfApi, hf_hub_download  # noqa: E402

out_dir = Path("runs/gradientTrace")
out_dir.mkdir(parents=True, exist_ok=True)
out_path = out_dir / OUT_NAME

api = None
if PUSH:
    api = HfApi(token=os.environ["HF_TOKEN"])

def new_token_budget(text):
    """Tokens a faithful rewrite of *this* row needs, given the prompt asks for the same length."""
    target = int(len(text.split()) * 1.6) + 24
    return max(MIN_NEW, min(MAX_NEW, target))


def finish_sentence(text):
    """Cut a generation that hit its cap back to the last full sentence.

    Half a sentence is both a give-away for the detector and a length artefact; ending cleanly
    keeps the confound out of the measurement.
    """
    if text and text[-1] in ".!?\"'":
        return text
    cut = max(text.rfind(mark) for mark in (". ", "! ", "? ", '."', '." '))
    if cut <= 0:
        return ""
    return text[: cut + 1].strip()


def read_rows(path):
    """Parse a JSONL, tolerating the half-written last line a killed run leaves behind."""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


if REGENERATE and out_path.is_file():
    out_path.unlink()

# The docstring promises "restores the pushed slice", but a fresh Colab/Kaggle VM has an empty
# runs/, so a local-only check regenerated every row and pushed duplicates on top. Pull the
# published slice down first, then let the local file (a run killed mid-flight) win.
if not REGENERATE:
    try:
        published = hf_hub_download(GATE_REPO, OUT_NAME, repo_type="model")
        stage(f"restoring the published slice from {GATE_REPO}")
        out_path.write_text(Path(published).read_text(encoding="utf-8"), encoding="utf-8")
    except Exception as exc:
        print(f"[para] no published slice yet ({type(exc).__name__}); starting fresh", flush=True)

existing = {}
if not REGENERATE and out_path.is_file():
    for line in out_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:  # a killed run can leave a half-written last line
            continue
        if isinstance(rec.get("id"), str):
            existing[rec["id"]] = rec
    print(f"[para] restored {len(existing)} paraphrases already pushed", flush=True)

gate_rows = read_rows(Path(hf_hub_download(GATE_REPO, f"{GATE_NAME}.jsonl", repo_type="model")))

# Only AI rows get rewritten; the human half of the gate stays identical, so the FPR side of any
# comparison is the same population. Existing rows are keyed by their published id ("<id>-para"),
# so testing the gate id against that dict never matched and every run re-paraphrased the lot.
todo = [rec for rec in gate_rows if rec["label"] == 1 and f"{rec['id']}-para" not in existing]
ai_total = sum(1 for r in gate_rows if r["label"] == 1)
print(f"[para] gate AI rows {ai_total}; already paraphrased {len(existing)}; to paraphrase {len(todo)}", flush=True)

from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

stage(f"loading paraphraser {PARA_MODEL}")
tok = AutoTokenizer.from_pretrained(PARA_MODEL)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(PARA_MODEL, torch_dtype=torch.float16, device_map="auto")
model.eval()

SYSTEM = (
    "You rewrite text. Rewrite the following text in different words, keeping the same facts, "
    "the same length in words, and the same tone. Do not add facts, do not drop facts, do not "
    "write a title, and do not comment on the text. Return only the rewritten text."
)
done = len(existing)

skipped = []

for start in range(0, len(todo), BATCH):
    chunk = todo[start : start + BATCH]
    prompts = [tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": rec["text"]}],
        tokenize=False,
        add_generation_prompt=True,
    ) for rec in chunk]
    enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
    # One budget for the batch: a left-padded batch generates in lockstep, so it must fit the
    # longest row in the chunk.
    budget = max(new_token_budget(rec["text"]) for rec in chunk)
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
        gen = model.generate(
            **enc,
            max_new_tokens=budget,
            do_sample=True,
            temperature=TEMPERATURE,
            top_p=TOP_P,
        )
    written = []
    for rec, out_ids in zip(chunk, gen):
        rewritten = tok.decode(out_ids[enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        # A row that failed to rewrite is NOT a paraphrase. Publishing the original AI text under a
        # "-para" id would score an un-attacked row as an attack success and inflate robustness, so
        # record the failure and leave the row out of the slice instead.
        if len(rewritten) < 20:
            skipped.append(rec["id"])
            continue
        if len(out_ids) - enc["input_ids"].shape[1] >= budget:
            trimmed = finish_sentence(rewritten)
            if len(trimmed) < 20:
                skipped.append(rec["id"])
                continue
            rewritten = trimmed
        row = dict(rec)
        row.update({
            "id": rec["id"] + "-para",
            "text": rewritten,
            "para_of": rec["id"],
            "paraphrased": True,
            "source_words": len(rec["text"].split()),
            "generator": PARA_MODEL,
            "prompt": "paraphrase",
        })
        existing[row["id"]] = row
        written.append(row)
        done += 1

    with out_path.open("a", encoding="utf-8") as fh:
        for row in written:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    if PUSH and api is not None:
        api.upload_file(
            path_or_fileobj=str(out_path),
            path_in_repo=OUT_NAME,
            repo_id=GATE_REPO,
            commit_message="gradientTrace paraphrase attack slice for the frozen gate",
        )

    # len(todo) + len(existing) - len(todo) is just len(existing), which never equals a running
    # count of *finished* rows, so the in-flight progress line never printed.
    if (start // BATCH + 1) % 5 == 0:
        stage(f"{done}/{ai_total} AI rows paraphrased ({len(skipped)} skipped so far)")

if skipped:
    print(f"[para] {len(skipped)} row(s) were not rewritten and are NOT in the slice: "
          f"{', '.join(skipped[:10])}{' ...' if len(skipped) > 10 else ''}", flush=True)
remaining = ai_total - len(existing)
print(
    f"\n[para] done: {len(existing)}/{ai_total} AI rows paraphrased"
    f"{f' ({remaining} still missing - re-run to fill them)' if remaining > 0 else ''}"
    f" at {out_path} in {time.time() - T0:.0f}s",
    flush=True,
)

# keep GPU 0 clean: a training cell in this same kernel would otherwise OOM at step 0
import gc  # noqa: E402

del model
gc.collect()
torch.cuda.empty_cache()
