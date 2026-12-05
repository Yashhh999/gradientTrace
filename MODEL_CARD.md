---
library_name: transformers
pipeline_tag: text-classification
base_model: microsoft/deberta-v3-large
tags: [ai-text-detection, gradienttrace]
---

# gradientTrace — AI-text detector (v2-pilot)

Binary AI-text detector: `microsoft/deberta-v3-large` plus a linear head, trained on
prompt-paired human/model text with generator-disjoint splits. **This repository is the canonical
release.** The weights are at the repository root, the deployed stylometric fusion at
`fusions/stylo-ext/` (cut `0.8809608438437703`, i.e. **88.10%**), a length-aware refit
at `fusions/stylo-len-v3/` (published for the record, not for deployment), every frozen
benchmark row and report behind the tables below, and the v1 checkpoint on the `v1` branch.

## Quickstart

```python
from gradienttrace.hybrid import HybridScorer

scorer = HybridScorer(
    "Yashhh999/gradientTrace",
    "Yashhh999/gradientTrace/fusions/stylo-ext",
)
out = scorer.score(["Paste one passage here."])
print(f"{out['fused'][0] * 100:.2f}%")   # fused percentage, e.g. 98.59
print(bool(out["flagged"][0]))           # True when fused >= 0.88096
```

The detector alone is the auditable baseline, with no stylometry:

```python
from transformers import AutoModelForSequenceClassification, AutoTokenizer

repo = "Yashhh999/gradientTrace"
tokenizer = AutoTokenizer.from_pretrained(repo)
model = AutoModelForSequenceClassification.from_pretrained(repo)
```

**Scores are percentages.** `sigmoid` over the single output logit gives [0, 1]; multiply by 100
for what the web UI prints. `fused` is the deployed decision score (1 detector logit + 30
stylometric columns), `detector` is the transformer alone, the cut is `0.88096`, and
`flagged` is `fused >= 0.88096`. Text longer than 512 tokens is chunked and mean-pooled.

## Benchmarks

All rows are frozen gate files in this repository, scored by the same cell
(`colab/external_gate.py`). At-cut numbers use the deployed threshold and no ROC interpolation;
`tpr@1%` is the self-calibrated operating point and is quoted only where the cut is not the point.

### 1. Short-form external gate — 800 human/AI pairs, Qwen2.5-3B held out

| slice | n_h / n_ai | AUROC | TPR@cut | FPR@cut |
|---|---|---|---|---|
| news | 400 / 400 | 0.9491 | 84.00% | 1.50% |
| reviews | 400 / 400 | 0.9498 | 32.00% | 0.50% |
| pooled | 800 / 800 | 0.9421 | 58.00% | 1.00% |

Pairwise AUROC on the 400 same-prompt pairs is 0.9600 for every slice. News spends 1.5% of a 1%
budget and reviews 0.5%: one global cut cannot hold 1% on every slice. The reviews humans are Yelp
and the source is source-seen (RAID's human reviews are also Yelp), so news is the cleaner
human-source slice.

### 2. Held-out families at short length — the raw detector

| generator | pooled AUROC | TPR@1% |
|---|---|---|
| Qwen2.5-3B-Instruct (gate generator) | 0.9421 | 58.63% |
| Mistral-7B-Instruct-v0.3 (unseen) | 0.9812 | 82.67% |
| Qwen2.5-7B-Instruct (unseen) | 0.9519 | 70.00% |

The 24-point gap between 3B and 7B is family **and** scale: 11 of the 24 points are size, 13 are
family. Quote TPR per family and per size; one headline number is a property of the holdout.

### 3. Human essays — the failure register

At the deployed 88.10% cut the fusion flags **88 of 150** genuine human student essays (58.67%) with
TPR 1.000; at its own 1% cut (0.99095) it reaches only 0.4067 TPR, worse than the bare detector's
0.5533 and 0.44 on two independent 150-essay banks (AUROC 0.9824 and 0.9820). This is register
mismatch, not a threshold that can be tuned: at 0.5 the fusion flags 88.0% of human essays.

### 4. Article-length news

Qwen2.5-3B against CNN/DailyMail, pairs truncated to a common 343 words:

| path | AUROC | TPR@cut | FPR@cut | own 1% cut |
|---|---|---|---|---|
| raw detector, one window | 1.0000 | 100.00% | 3.33% | 100.00% / 0.67% |
| deployed fusion, chunked | 0.9998 | 100.00% | 13.33% | 99.33% / 0.67% |

Mistral-7B-Instruct-v0.3 (unseen) against the same 150 full-length CNN articles (581 words mean):

| path | AUROC | TPR@cut | FPR@cut |
|---|---|---|---|
| raw detector, one 512-token window | 1.0000 | 100.00% (at 0.5: 86% FPR) | — |
| deployed fusion, chunked | 0.9994 | 99.33% | 3.33% |

The fusion is not length-stable: 3.3% of complete human articles and 13.3% of 343-word prefixes are
flagged at the same cut. Detection generalises — capture does not. The web UI returns
`flag_reliable: false` and no verdict above 200 words (`CALIBRATED_MAX_WORDS`).

### 5. Paraphrase

Both measured paraphrase slices stay above clean pooled TPR at the shipped cut: 0.6162 (same-family
Qwen) and 0.6175 (different-family Mistral) against 0.5800 clean. That pooled move comes from
rewrites of reviews the clean gate already missed. What the attack actually takes is survival: 10.6%
and 12.1% of caught originals escaped. Humanized/paraphrased machine text remains the hard failure
mode.

### 6. Length-aware refit — published, not default

`fusions/stylo-len-v3` appends `log_words` (32 static columns, grouped 5-fold by prompt
pair) and pools the 300-row essay bank into the fit. At its own 1% cut (0.9647) it flags 0.0% of
human essays and 0.0% of the 150 held-out human articles, but catches only 74.5% of news AI and 4.7%
of article-length AI: a length main effect lowers every long score, not just the human ones. At the
deployed 0.8810 cut it is 0.85 news TPR / 3.0% FPR, 0.62 / 4.0% reviews, 0.59 / 0.0% essays,
0.53 / 0.0% long news. It buys register safety with short-news precision and no matched-FPR win, so
`stylo-ext` stays the default.

## Limitations

Scores are evidence, not proof.

- **Short or unusually plain text reads as human even when a model wrote it.** A 27-word plain
  paragraph scored 8.33% fused (not flagged) and a 171-word plain one 0.09%, while a formulaic
  "In today's fast-paced world…" paragraph scored 99.19% (flagged). The detector keys on register,
  not authorship.
- **Essays and article-length text are out of calibration** — sections 3 and 4. No verdict is
  issued above 200 words.
- Humanized/paraphrased machine text is the known hard failure mode.
- The reviews slice is source-seen, so it is not a cross-domain estimate.
- A detector trained today degrades against next quarter's generators; keep the `ai_frontier` slice
  fresh and retrain on a schedule.
- Do not use as the sole basis for academic-integrity or moderation decisions.

## Training and files

Tesla T4, fp16, effective batch 32, 50k prompt-paired examples, 607 steps (the `ailow` mix). The
v1 checkpoint is preserved on the `v1` branch.

- `model.safetensors`, `config.json`, tokenizer, `trainer_state.json` — the detector
- `data_manifest.json`, `eval_report.json` — training data and held-out slices
- `fusions/stylo-ext/` — deployed fusion (cut 0.8810)
- `fusions/stylo-len-v3/` — length-aware refit (cut 0.9647)
- `external_gate_*.jsonl` / `external_gate_*_meta.json` / `external_gate_*_report_*.json` — every frozen
  benchmark row and the report behind each table

## Reproduce

```python
import os, urllib.request
os.environ.update(
    REGISTERS="news,reviews",
    GATE_NAME="external_gate_v1",
    GEN_MODEL="Qwen/Qwen2.5-3B-Instruct",
    N_PER_GENRE="400",
    FUSION_DIR="Yashhh999/gradientTrace/fusions/stylo-ext",
)
URL = "https://raw.githubusercontent.com/Yashhh999/gradientTrace/main/colab/external_gate.py"
exec(compile(urllib.request.urlopen(URL).read(), "external_gate.py", "exec"))
```

The results land in `external_gate_v1_report_v2-pilot-stylo-ext.json` and should reproduce the first
table. The web UI is `python web/server.py` in the
[gradientTrace repository](https://github.com/Yashhh999/gradientTrace).
