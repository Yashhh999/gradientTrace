# CHANGELOG — gradientTrace run log

Append-only dated record of what was tried and what the gate said. This is the archive;
`AGENTS.md` is the operating manual and stays current. Newest entries first.

Measurement rules live in AGENTS.md §8, the acceptance gate and its baselines in §7.5, and the
hybrid's architecture and ablations in §7.8. Nothing here is a to-do: if an entry contradicts
AGENTS.md, AGENTS.md is right and this one is stale.

---

## 2026-12-05

- **Release shipped (2026-12-05).** `Yashhh999/gradientTrace` is now the canonical public
  release: the v2-pilot weights, config, tokenizer, manifest and eval report were copied
  server-side to the repository root (`model.safetensors` LFS sha `dd6c0c21…`, byte-identical to
  `-v2-pilot`), both fusions to `fusions/stylo-ext` and `fusions/stylo-len-v3`, the duplicate
  `v2-pilot/` subtree and the stale `eval_partial.json` deleted, and the card rewritten with the
  full benchmark tables (short gate, held-out families, essays, article length, paraphrase, the v3
  refit). The v1 checkpoint, its `last-checkpoint/` and the tensorboard `runs/` moved off `main`
  and live on the `v1` branch, so the release root holds one model and one meaning. `HybridScorer` now resolves a Hub path for
  `fusion_dir` (`0b5f381`), so the card's quickstart runs as pasted: verified by loading the
  release and scoring a passage (fused 0.8028 at detector 0.9598) plus resolving both fusion
  directories from the Hub. Training now pushes to `Yashhh999/gradientTrace-train`, so a retrain
  cannot overwrite the release; `MODEL_CARD.md` in git is the source of the Hub README.
- Length-aware fusion refit (`fusions/stylo-len-v3`): 32 static columns (`log_words` appended),
  the 300 essay rows pooled with the 1,600 v1 rows, StratifiedGroupKFold on the prompt pairs. At its
  own 1% cut (0.9647) human essays and the 150 held-out human articles both score 0.000 FPR, but news TPR
  is 0.745 and article-length TPR 0.047: the length main effect moves every long score toward
  human. At the deployed 0.8810 cut it is 0.84 / 0.030 news, 0.62 / 0.030 reviews, 0.59 / 0.000
  essays, 0.53 / 0.000 long news against stylo-ext's 0.84 / 0.015, 0.32 / 0.005, 1.00 / 0.593,
  1.00 / 0.033. A `det x log_words` interaction restores long-news TPR at 0.8810 (0.80 / 0.00) but
  not at its own cut (0.19 / 0.00). Verdict: no matched-FPR win; `stylo-ext` stays the default and
  the 200-word web cap stays. The detector pass is cached in `hybrid_fusion_v3/scores.json`, so a
  variant refit costs seconds; `colab/fusion_variants.py` reproduces the table.
- Held-out family at article length (`external_gate_news_long_mistral_7b`, Mistral-7B-Instruct-v0.3,
  150 CNN/DailyMail pairs): single-window raw AUROC 1.0000, pairwise 150/150, TPR@1% 1.0000, 86.0%
  human FPR at 0.5. Fused stylo-ext over the same frozen rows (chunked, re-scored locally): AUROC
  0.9994, TPR@1% 0.9867, 99.3% TPR / 3.3% FPR at 0.8810, 98.7% / 1.3% at its own cut 0.9233. Long-
  form family generalisation is real; the 3.3% spends three times the FPR budget, so the 200-word
  cap stays. The gate's raw path truncates at one window while the fused path chunks; the comment in
  `score_fused` claiming a shared window policy is corrected (short registers are unaffected).

## 2026-12-04

- The first `news_long` run is a length confound, not a result: Qwen2.5-3B stopped at a mean 343
  words against 581-word humans, and raw and fused both scored AUROC 1.0000. The fused human side
  still measures FPR: 5/150 (0.0333) at the 0.8810 cut, so the essay failure is register-specific
  rather than length. `pair_truncate` cuts each human/AI pair to the shorter side at a sentence
  boundary before scoring; requote from the truncated rerun only.

- Truncated `news_long` run: matched at 343 words, the detector still separates Qwen2.5-3B news
  from CNN/DailyMail news (raw AUROC 1.0000, TPR@1% 1.0000; fused 0.9998 / 0.9933), so length was
  not carrying it. The fused FPR at 0.8810 is 5/150 on complete 581-word articles but 20/150 on
  their 343-word prefixes: the deployed fusion is not length-stable, and article-length input
  stays verdict-free behind the 200-word web cap.

- Added the `news_long` register: CNN/DailyMail 3.0.0 test rows, CNN-only, `(CNN)` and copyright
  boilerplate stripped, prompts seeded from `highlights`, and a per-register `max_new_tokens=1200`
  because 640 would truncate every long article. The gate now supports label-less datasets, prefix
  filters, strip patterns and seed fields, pinned by four tests. README limitations now state the
  long-form failure and the web guard. This register tests whether the 0.8050 news claim survives
  article length; it is unmeasured until the raw and fused runs exist.

- The web page no longer issues a verdict on long passages. Above `CALIBRATED_MAX_WORDS`
  (default 200) `/api/score` now returns `long_form: true`, `flag_reliable: false` and the
  essay-bank note, and the page shows "OUT OF CALIBRATION - not a verdict" instead of a flag.
  The guard exists because the fusion flagged 59-62% of human essays at the shipped cut; it is
  removable with the env var once a calibrated long-form head exists.

- Raw bank run on the disjoint essay slice: AUROC 0.9820, TPR@1% 0.4400 at `fpr@cut` 0.0067,
  `fpr@0.5` 0.9933. Against the eval slice's 0.5533, the bare detector's essay recall is ~0.44-0.55
  across two populations; AUROC is stable and the 1% tail is what varies. Essay mode is the bare
  detector at its own cut, never the fusion.

- Bank replication of the essay failure: a disjoint 150-human slice, still fused because
  `FUSION_DIR` leaked from the previous cell, gives `fpr@cut` 0.6200 at TPR 1.0000 and TPR@1%
  0.4467. Two populations now agree that the shipped cut flags ~60% of human essays, so it is a
  register shift, not one unlucky slice. The gate header now prints `fusion=` to make the state
  visible before scoring.

- `HUMAN_START` (env, default 0, recorded in meta) lets a second slice of a register take
  different humans, so a calibration bank cannot share rows with the eval slice. The essay test
  now asserts the offset picks the next eligible human.

- Fused essay run on the same 300 rows: AUROC 0.9583, TPR@1% 0.4067, and at the deployed
  0.8810 cut TPR 1.0000 with `fpr@cut` 0.5867 - the shipped product flags 88 of 150 human
  essays on this register. The fusion is also worse than the bare detector at its own 1% cut
  (0.4067 against 0.5533), so this is a register shift in the stylometric head, not just a stale
  threshold. Register-aware routing/calibration is now the first product task; no fused essay
  number may be quoted as a capability.

- First essay-register score (150+150, raw, own pooled 1%-FPR): AUROC 0.9824, TPR@1% 0.5533
  at FPR 0.0067, pairwise 0.9933, matched AUROC 0.9819; human and AI lengths are matched (416.5 /
  413.8 words). Essays land between news (0.8050) and reviews (0.3700). The scale is the warning:
  99.3% of human essays score above 0.5, so the raw 0.5 verdict is unusable on this register and
  the fused 0.8810 cut is still unmeasured here. AGENTS 7.5 carries the paragraph.

- Partial generation pushes now fire every 50 rows and once at the end of generation, not only
every 200: the essay slice is 150 per genre, so the old interval never fired and a dead VM would
have lost the whole generation. Pinned by `test_a_small_slice_still_pushes_its_partials`.

- Added the essay register. `REGISTERS` (default `news,reviews`) selects which `GENRES` entries the
  gate builds and scores, and it refuses to run under `external_gate_v1`, so the frozen v1
  population is unchanged. The new register borrows its human half from
  `polsci/ghostbuster-essay-cleaned` (CC BY 3.0, student essays, `human` label, 250-650 words,
  mean 417 on the first 150) and generates the AI half with the same held-out `GEN_MODEL` on each
  essay's opening line at that row's own length. Essays are the register the commercial detectors
  sell into; news and reviews are not. No number moved: this records the instrument, not a result.
  AGENTS 7.5 has the run recipe and the licence trade against PERSUADE.

- First paraphrase-attack measurement, from the 2026-12-03 Kaggle run that built
  `external_gate_v1_paraphrase.jsonl` (800 rows, Qwen2.5-3B edit pass on the gate's own AI rows)
  and scored it in the same gate run. At the shipped 0.8810 cut: pooled `tpr@cut` 0.6162 against
  clean 0.5800, survival 0.8944, mean drop -0.0572; news 0.8375 / 0.9256 / -0.0333, reviews
  0.3950 / 0.8125 / -0.0810. The same-family rewrite does not evade on net - it is flagged more
  often than the text it rewrote, so the negative drop is the attack adding register, not
  removing it. Survival (10.6% of caught originals escaped) is the number to pair with the clean
  TPR; this is the weak attack and a different-family humanizer is still unmeasured. No clean
  number moved. AGENTS 7.5/7.11 carry the table and the caveat.

- Added `colab/gate_head2head.py`: the frozen 1,600 rows go to ZeroGPT's and GPTZero's own APIs
  and are scored at each provider's 1% human-FPR point, pooled and per register, beside its default
  decision and, when the sample ids match, our gate report. Rows cache to the Hub every 25 calls so
  a killed run resumes; `H2H_MOCK=1` exercises the whole loop without keys or money. No detector
  was loaded and no number moved; the first live run is what will fill the market table. That
  first attempt found the refusal path: an unfunded ZeroGPT account answers HTTP 200 with
  `{"success": false, "code": 403, "message": "Not enough credits"}`, so the cell now probes one
  sentence, treats 401/402/403 as fatal, and never pushes an empty cache.

- The paid comparison is blocked, not broken: ZeroGPT still answers `403 Not enough credits` at
  the preflight, and a funded key could not be obtained, so no vendor row exists yet. Added the
  free alternative instead: `desklib/ai-text-detector-v1.01` (MIT, RAID leaderboard leader,
  mixed-domain RAID training) joins `gate_baselines.py`, whose head is vendored from the official
  repo because `AutoModelForSequenceClassification` cannot load it. `BASE_DEVICE` now picks CUDA
  when present. The checkpoint's 392 tensors are `model.*` plus a 1x1024 `classifier`, matching
  the vendored class; its gate score was not run at the time, so that entry quotes no number.

- The desklib score the entry above was missing, same 1,600 rows: pooled AUROC 0.8453, TPR@1%
  0.2737, news 0.0900, reviews 0.5050, mean human 0.4373 / AI 0.8563. It lands between fakespot
  and tabularisai on AUROC but collapses in the tail; the reviews number carries the same Yelp
  overlap as tabularisai, and its 0.5 cut flags 44% of humans, so only the 1% cut is quotable.
  Our news lead is ~9x.

## 2026-12-03

- Third panel member: `external_gate_qwen_7b` (`Qwen/Qwen2.5-7B-Instruct`, 150/genre, raw),
  pooled TPR@1% 0.7000 against Mistral-7B's 0.8267 and the Qwen-3B gate's 0.5887. The 24-point
  shipped-vs-Mistral gap splits into ~11 points of generator scale and ~13 points of generator
  family; `AGENTS.md` 7.5 retracts the "the generator, not the model" read, which compared
  families at different sizes.

- A 7B generator panel member (`Qwen2.5-7B-Instruct`) OOM'd on a 16 GB Kaggle T4 during
  prefill: 15.2 GB of fp16 weights leave no room for activations at any batch size. The new
  `GEN_DEVICE_MAP` knob (default `auto`) lets accelerate shard the layers across Kaggle's two
  T4s, inputs move to `gen_model.device`, and the gate prints `[gate] generator on ...` with the
  GPU count. A partial dataset is untouched by the failure: it died before the first 200-row
  push, so the Hub held no `external_gate_qwen_7b*` files.

- A first generator-panel member landed: `external_gate_mistral_7b` (Mistral-7B-Instruct-v0.3,
  150/genre over news and reviews, raw) at pooled AUROC 0.9812 / TPR@1% 0.8267 against 0.5887
  for the Qwen2.5-3B holdout under the same detector. Both families are held out; the 24-point
  gap is the generator. README and AGENTS 7.5 now say to quote TPR@1% per family.

- `colab/external_gate.py`: `28b8e10` had replaced the `generate_missing(humans, frozen)` call
  rather than preceding it, so the panel run generated nothing and still scored and pushed a
  report with `n_ai: 0` (300 humans, 300 missing pairs). The call is restored, and `require_ai`
  now refuses to score or publish a report whose AI half is empty. Pinned by
  `test_the_gate_still_generates_the_ai_half` and `test_require_ai_refuses_a_report_without_ai_rows`.

- `colab/external_gate.py`: the report history is seeded from the Hub copy when the VM has no
  local report, so each slice can run in its own fresh Kaggle session. Without it the merge only
  worked within one VM and the second slice still overwrote the report with itself.

- `colab/external_gate.py`: the attack-history merge never reached the report. It wrote
  `{"paraphrase_attacks": ...}` to the report path and the full report write immediately after
  replaced the file without that key, so every run dropped the history it had just built.
  `merge_attack_history` now builds the map before the single report write and the key ships
  inside the report; a skipped run keeps the prior history and names no slice of its own.
  Pinned by `test_merge_attack_history_keeps_every_slice`.

- `colab/external_gate.py`: `GATE_NAME` and `N_PER_GENRE` are now environment knobs too. Only
  `GEN_MODEL` had been wired, so a panel cell that set all three silently reused
  `external_gate_v1` and rewrote its meta with the new generator string over unchanged Qwen
  text. New `check_frozen_generators` compares the frozen AI rows against `GEN_MODEL` and aborts
  on a mismatch instead of relabelling; the rows decide. The published meta and report carry the
  bad label until the next default gate run heals them. Pinned by
  `test_a_frozen_gate_cannot_be_relabelled_by_gen_model`.

- `colab/external_gate.py`: `GEN_MODEL` is now an environment knob (`os.environ.get`, default
  still `Qwen/Qwen2.5-3B-Instruct`), so a generator-panel run can pick its family from the paste
  cell. Set it together with `GATE_NAME` and `N_PER_GENRE` so each panel member writes its own
  frozen dataset instead of overwriting the published one. Pinned by
  `test_the_generator_is_a_knob`.

- `colab/external_gate.py`: every paraphrase slice is now merged into a `paraphrase_attacks` map
  keyed by file name before the report is rewritten. The single `paraphrase_attack` key meant the
  Mistral run deleted the Qwen attack table from the published report; the Qwen numbers survive
  in AGENTS 7.5 and the next gate run restores both. `paraphrase_attack` still holds this run's
  slice. Pinned by `test_a_second_attack_slice_does_not_overwrite_the_first`.

- Second paraphrase slice, from `mistralai/Mistral-7B-Instruct-v0.3` (a family the detector
  never trained on) over the same 800 gate AI rows: pooled `tpr@cut` 0.6175 against the
  same-family slice's 0.6162, clean 0.5800; survival 0.8793 pooled, 0.7500 on reviews. The two
  attacks are indistinguishable at the fusion bank's cut, so the pooled clean-vs-attack move is
  the reviews weakness, not robustness. The different family does lower survival on reviews and
  lowers the pooled mean drop from -0.0572 to -0.0484. Recorded in AGENTS 7.5/7.11. No clean
  number moved.

- `colab/build_paraphrase.py`: `PARA_MODEL` and `OUT_NAME` now read from the environment
  (`os.environ.get`, defaults unchanged), so a second-family slice can be built from the paste
  cell without a checkout: `PARA_MODEL=mistralai/Mistral-7B-Instruct-v0.3` with
  `OUT_NAME=external_gate_v1_paraphrase_mistral.jsonl`, then gate it with
  `PARAPHRASE_NAME=external_gate_v1_paraphrase_mistral`. The published slice still rebuilds
  byte-for-byte. `tests/test_paraphrase_slice.py` pins both knobs.

- Fixed a splice in `colab/external_gate.py` that deleted `_scorer` and `score_fused` while the
  score entry point was refactored. The cell compiled and the raw path still worked, but any run
  with `FUSION_DIR` set died with `NameError: score_fused is not defined` after the fusion had
  already been downloaded. Both are restored from the parent commit, and
  `tests/test_gate_report.py::test_the_fused_path_survives_the_cut_table` now asserts the fused
  branch exists and is defined before the gate scores anything. No reported number moved; the
  fused path was never scored after the break.

- The gate now scores the paraphrase attack slice in the same run. `colab/external_gate.py`
  resolves `external_gate_v1_paraphrase.jsonl` (Hub, or `PARAPHRASE_JSONL` for a local file),
  scores the rewrites at the same frozen cut, and reports per-genre `tpr@cut` plus
  `survival_at_cut` - the share of caught originals that stay caught - with
  `n_missing_original` instead of guessing unpaired rows. `SKIP_PARAPHRASE=1` turns it off; a
  missing slice prints a skip and the clean table is unchanged. The aggregation lives in
  `gradienttrace/metrics.py::attack_metrics` and is pure, so
  `tests/test_metrics.py` pins pairing, per-genre slices, the cut boundary, and empty input
  without torch, and `tests/test_gate_report.py` asserts the gate passes the shared
  `operating_threshold` to it. No accepted number moved: the slice itself is still built by
  `colab/build_paraphrase.py` on a GPU, and until it is on the Hub the gate prints the skip.
  The cell itself is standalone (no repo imports), so 7.11 now shows a one-line
  loader for a fresh VM that has no checkout.

- `web/server.py` is the percentage view: one stdlib page, `POST /api/score` returning
  `fused_pct` / `detector_pct` / `threshold_pct` / `flagged`, and the cut (88.10%) drawn on
  both bars before the first score. The decision stays on the raw float, so a passage at
  exactly 88.10% is flagged and one tick lower is not; text over 60k characters is a 400
  naming the limit instead of a silent cut. Checked against the released model in the
  browser: formulaic preset 98.59% fused / 99.89% detector, plain preset 8.33% / 58.00%.
  `tests/test_web_app.py` covers formatting, the cut boundary, and an in-process HTTP round
  trip without torch or network.

- The local disk now holds only the release model and its fusion: deleted 22.2 GB (11.6 GB
  of smoke checkpoints, a duplicate 1.66 GB snapshot of the release model, the 5.9 GB Qwen
  generator, 3.37 GB of baseline detector caches, and the 160 MB v1 cache). The release model
  still loads offline from cache and scored 90.15% on the formulaic sample afterwards.

- Both model cards were rewritten around the percentage contract: the cut as 88.10%, the
  `tpr@cut`/`fpr@cut` table, the plain-text failure mode measured here, and a pointer to
  `web/server.py`. The main repo card now lists the frozen gate artifacts and marks its own
  table as the v1 evaluation.

- The fused gate now runs through the Hub instead of a local directory. Setting `FUSION_DIR` to
  `Yashhh999/gradientTrace-v2-pilot/fusions/stylo-ext` pulled both files, and the report records
  `operating_threshold_source: fusion` with threshold 0.88096: news 0.9491 / 0.8175 / 0.8400 /
  0.0150, reviews 0.9498 / 0.3800 / 0.3200 / 0.0050, pooled 0.9421 / 0.5863 / 0.5800 / 0.0100,
  pairwise 0.9600 / 0.9012. News collects 84% TPR at the shipped cut and pays 1.5% FPR for it,
  reviews pay 0.5%. The pooled `tpr@1%` (0.5863) and the deployed `tpr@cut` (0.5800) differ by
  0.0063, so on this data the per-slice optimum was buying almost nothing. The 0.5850 recorded
  earlier was the same curve interpolated slightly differently on the local box.

- The gate table prints `fpr@cut` beside `tpr@cut`. Until now the deployed row showed what the
  fixed threshold catches and not what it costs, which is the whole argument of 7.5. The FPR was
  already in the report JSON (`metrics[*].tpr_at_cut.fpr`) under a name nothing printed, and the
  paste cell now renders it, including an `n/a` row when a slice carries no at-cut block.
- Published the accepted fusion to the Hub at `Yashhh999/gradientTrace-v2-pilot/fusions/stylo-ext`
  (2026-12-03). `colab/ship_fusion.py` validated it, uploaded `fusion.json` and the 17.4 MB
  `bank.npz`, re-downloaded them and confirmed the round trip is byte-identical
  (`c3862c4197ee22bf` / `d469e93095d346e8`). The gate resolved that id through
  `resolve_fusion_dir` and read back 36 raw columns, the 31 named ones, `k=8`, threshold
  0.88096, so the -ext numbers in AGENTS.md 7.5 are now reproducible without the local fit.

- First real acceptance run on Kaggle, and it was the wrong code. The raw pilot reproduced
  the 2026-11-04 figures to four decimals (news 0.9487 / 0.7925, reviews 0.9360 / 0.3650,
  pooled 0.9323 / 0.5887; FPR@0.5 0.2475 / 0.1375 / 0.1925), but the table had no tpr@cut
  column and still ended "read TPR@1% first", so the clone was pre-fix: the harness repairs
  exist only in local commits. AGENTS.md 7.5 now names that signature, and the paste cell
  refuses to score when the fixed source is absent.

- Ship the fused -ext rows, not just the detector: `python colab/ship_fusion.py` validates,
  uploads and verifies the round trip, then set FUSION_DIR to the string it prints.

- Push the six local commits before any of the above means anything.

## 2026-12-02

- **Harness audit: seven defects, no accepted number moved (2026-12-02).** Reviewed the shipped
  code against what AGENTS.md claims about it, then re-ran the full suite and one real gate slice
  to prove the fixes are behaviour-preserving where they should be.
- `gradienttrace/evaluate.py` carried a third NaN-retry that called `model.encode(**enc)`. That
  helper pools through the model config, not the `pooling` argument the caller passed, so a
  `--pooling mean` run returned CLS vectors for precisely the rows that had overflowed in fp16 -
  a silent pooling mix inside one matrix. The retry could not help anyway (the fp32 re-run above
  it is the same computation), so it is deleted and non-finite logits now raise with the row
  index. The hybrid is unaffected: its detector probabilities never took that branch.
- `HybridScorer` accepted no `max_length` and called `predict_probs_and_embeddings` with the
  default `chunk=True, max_length=512`, which happened to match the gate, so the fused gate was
  chunking long text while `colab/external_gate.py` set `_scorer.max_length = max_length` on an
  attribute nothing read. The class now takes `max_length`/`chunk` and the gate passes them; the
  dead assignment is gone. Verified by re-scoring all 400 news rows: identical to four decimals
  (AUROC 0.9491, FPR@0.5 0.08, every row bit-identical).
- The fused branch of the gate had no OOM halving retry; only the raw branch did. Both now sit
  inside one `try`, so a T4 that runs out of memory resizes instead of dying.
- `colab/build_paraphrase.py` had four defects that each inflate or confound the robustness
  number (published in 7.11): a failed rewrite fell back to the *unmodified* AI row and was
  published as a paraphrase, so an attack that was never attempted counted as caught; every
  rewrite was capped at 256 tokens, which is shorter than most Yelp reviews and therefore a
  length signal on its own; `REGENERATE = False` never restored the published slice from the Hub
  before resuming; and the resume filter compared gate ids against `<id>-para` keys, so it
  matched nothing and regenerated the whole slice every run. Fixed, with the budget scaling from
  the source length, sentence-end trimming, `skipped` reporting, and `paraphrased`/`para_of` on
  every published row.
- `gradienttrace/runtime.py` tested the native TPU kernel before setting `PJRT_DEVICE`, so on a
  VM whose `torch_tpu` will not load the function fell through to `cpu` while a TPU was present.
  `PJRT_DEVICE` is now set first and an unusable TPU environment raises with the reason.
- The four Colab/Kaggle cells used `git pull --ff-only`. On a `--depth 1` clone whose branch moved
  - the normal state when a cell is re-run after a push - git exits 128 ("Not possible to
  fast-forward"), which is what a re-run cell was dying on. They now `fetch --depth 1` and
  `reset --hard FETCH_HEAD`, with `clean -ffdq`. Reproduced both outcomes against a local bare
  remote before changing it.
- `.gitignore` now covers `hybrid_fusion_*/`: the fitted artifact is a 17 MB binary plus a JSON,
  and a stray `git add -A` would have committed it.
- The gate report cut column duplicated the headline it was meant to qualify. It was
  built from `at_operating_point` called at the threshold `at_threshold(y, p, 0.01)`
  had just derived from the same slice, so it restated TPR@1% under a name that promised a
  deployed cut, and on a fused run it ignored the calibrated threshold the artifact ships.
  It now takes one threshold for every slice - the fusion threshold on a fused run, else this
  run's pooled human 1%-FPR quantile - reports it as
  `operating_threshold`/`operating_threshold_source`, and every slice is cut with that same
  number. On a planted 60-row stub the reviews slice reads 0.200 in-slice against 0.267 at
  the shared cut, which is the distance the column exists to show. A new test walks the
  cell AST to keep the threshold shared, and a mutation back to the slice threshold fails it.
- `FUSION_DIR` only accepted a local path, so the accepted artifact had to be copied to
  whatever machine ran the gate - and it is gitignored, which is the whole reason the -ext
  numbers were reproducible only from this checkout. The gate now takes
  `owner/name[/sub/dir]` and pulls it with `snapshot_download`, keeps a local directory
  when one exists so an offline checkout still works, and records the request in
  `fusion` and the resolved cache path in `fusion_path`. New `colab/ship_fusion.py` publishes
  an artifact: it checks feature names against coefficient widths, bank row counts, 0/1
  labels, a threshold that is a probability, and a named detector, then uploads, re-downloads
  and fails unless the bytes match. Dry run on the shipped artifact: 31 features, threshold
  0.88096, 4,575 bank rows; four corrupted copies were each rejected with a specific message.
- The deployed cut now has numbers. Re-running the new assembly over the cached per-row fused
  scores for all 1,600 gate rows reproduces the five recorded headline figures exactly
  (news 0.9491/0.8175, reviews 0.9498/0.3800, pooled 0.9421/0.5850) and gives, at the shipped
  0.88096, news 0.8400 TPR at 0.0150 FPR, reviews 0.3200 at 0.0050, pooled 0.5800 at 0.0100.
  So the calibrated 1% budget holds pooled and is underspent on reviews, while news spends 1.5%:
  the gate news humans are harder than the bank humans the threshold was fit on. Any TPR quoted
  for this artifact should carry that FPR beside it.
- Tests: `tests/test_gate_report.py` (every cell parses, report shape, `0 < fpr <= 0.01`, row
  count against the frozen dataset, and the five headline numbers AGENTS.md 7.5 quotes, to 5e-5;
  `--record` rewrites the fixture, `--replay` re-scores for real) and
  `tests/test_paraphrase_slice.py` (budget growth and caps, sentence trimming, half-written lines,
  `-para` dedupe, and that no un-attacked row can be published). Both are wired into CI. AGENTS.md
  gained 7.11 and a Hub note (9) that the accepted fusion is still unreproducible outside this
  checkout.

## 2026-11-04

- **Fused gate submission (2026-11-04).** `colab/external_gate.py` gained a `FUSION_DIR` knob so a
  saved fusion can go through the exact acceptance harness, plus a restore path that recovers the
  frozen dataset from the Hub whenever it is missing (previously restoring only on push, which sent
  a local PUSH=False run into regeneration on CPU). Two runs: the gate-fitted artifact
  (`v2-pilot-stylo`) scored pooled AUROC 0.9759 / TPR@1% 0.6000 / FPR@0.5 0.0862 and pairwise 0.9900,
  which reproduces the in-bank numbers, so it is an in-bank measurement and not a deployment claim.
  The artifact this project will ship (`v2-pilot-stylo-ext`, fit on held-out slices only) scored
  news 0.9491 / 0.8175 / 0.0800 and reviews 0.9498 / 0.3800 / 0.0425, pooled 0.9421 / 0.5850 /
  0.0612, pairwise 0.9600, against the pilot's 0.9487 / 0.7925, 0.9360 / 0.3650, 0.9323 /
  0.5887. Fitted on the bank and validated by the gate cell, both sets now clear all four bars.

- **Stylometry pruning, mean pooling and the k sweep (2026-11-04).** Dropping `log_words`,
  `sent_mean_words` and `llm_marker_rate` each improved the out-of-bank gate result slightly (AUROC
  0.9414 -> 0.9421, bank-threshold catches 458 -> 464 of 800), so all three are removed from
  `STYLO_NAMES` and the shipped artifact regenerated; `llm_marker_rate` fired on only 2 of the 20
  frontier texts it was designed to catch. Mean pooling lifts the k-NN block from 0.9102 to 0.9277
  pooled AUROC at k=8 (k=16: 0.9302, k=32: 0.9317) and reviews TPR@1% from 0.2375 to as much as
  0.3425, but it still never beats the detector (0.9324 pooled, 0.3850 reviews), so geometry stays
  diagnostic and out of the shipped set. Temperature scaling fitted on the bank's out-of-fold logit
  gave T=1.7352 and changed FPR@0.5 from 0.1925 to 0.1925 — a monotone transform cannot change
  AUROC or a same-data threshold — so it is documented as a measured no-op and kept out of the path.
- **Chunked scoring (2026-11-04).**
- **Routing, abstention, pruning, temperature: measured out-of-bank (2026-11-04).**
  `colab/hybrid_routing.py` runs entirely from the bank/gate caches and reports three things. A
  cost-weighted policy (false accusation = 10, miss = 1) learned on the bank rows where the systems'
  costs differ improves news to TPR@1% 0.8225 (fusion 0.8025, detector 0.7925) and the human FPR to
  0.0013 (fusion 0.0100, detector 0.0063) — but it is trained on only 99 informative bank rows, so
  the effect is small and the abstention counts are the substantive finding: abstaining on the
  46/1,600 gate rows where detector and fusion disagree (39 AI, 7 human) leaves both systems at
  425/761 AI caught with 3/793 false accusations on the scored rows. The off-register probe shows
  the fusion *suppressing* explainer scores (ai-explainer 0.0411 -> 0.0034, product copy 0.5255 ->
  0.0649) while Wikipedia's GBR lead stays at 0.9357, above the 0.8730 operating cut and still
  flagged; coverage is not improved by any of this. Pruning is a small consistent win:
  `log_words`, `sent_mean_words` and `llm_marker_rate` each reduce the result when removed
  (full AUROC 0.9414 / 458 caught; without all three 0.9421 / 464), so they are queued for removal
  from STYLO_NAMES but the effect is below the bank's noise floor. Temperature scaling fitted on
  the bank's out-of-fold logit gave T=1.7352 and changed FPR@0.5 from 0.1925 to 0.1925 — a measured
  no-op, because a monotone transform cannot change AUROC or a threshold that is calibrated on the
  same data. Chunked re-embeddings moved §7.9 by at most 0.002.

- **Public detector baselines on our frozen gate (2026-11-04).** `colab/gate_baselines.py` scores
  publicly available checkpoints on `external_gate_v1` with our metric. Each checkpoint's label
  convention is read from its own `config.id2label` (OpenAI's is `0=fake, 1=real` — the opposite of
  this repo's `1 = AI`), and checkpoints shipping generic labels are scored in both directions with
  the AI class identified by which orientation gives AUROC > 0.5. Results (pooled / news / reviews,
  TPR at a human-calibrated 1% FPR): OpenAI roberta-large 0.0488 / 0.1400 / 0.0250 (AUROC 0.8220);
  OpenAI roberta-base 0.0288 / 0.0500 / 0.0300 (0.7891); fakespot roberta-base 0.3200 / 0.3175 /
  0.3950 (0.8451); `tabularisai/ai-text-detection` (ModernBERT-base, RAID+6 corpora) 0.3825 /
  0.1800 / 0.6775 (AUROC 0.9386); gradientTrace pilot 0.5887 / 0.7925 / 0.3650 (0.9323); shipped
  fusion 0.5787 / 0.8050 / 0.3700 (0.9422). `shunya510hi/gpt4-text-detector` is unusable (0.5161).
  Reading: news — where neither side shares the gate's human source — is ours by 4.5x on TPR@1%.
  Reviews is lost to tabularisai (0.6775) and also to fakespot (0.3950); tabularisai trained on
  RAID, whose review corpus is Yelp, i.e. the gate's own human reviews, so its number is inflated —
  but our reviews weakness is independently real. tabularisai claims RAID TPR@1% 0.9306 and manages
  0.3825 here, so our gate is harder than RAID for it (RAID's AI side includes easier/older
  generators). Conclusion recorded: further scorer/fusion work has a low measured ceiling; the
  remaining levers are review-domain and register diversity in training data, a second backbone
  A/B, and a gate built on a second generator.



- **Truncation audit and chunked scoring (2026-11-04).** Tokenising the frozen gate with the
  release tokenizer shows only 23 of 1,600 rows exceed 512 tokens (all human Yelp reviews; max
  1,162, p99 555) and no news row does, so the gate cannot detect head-only scoring even though
  it is a real deployment hazard. `predict_probs_and_embeddings` now folds texts into contiguous
  windows and aggregates by token count (`chunk=False` keeps the old behaviour), with a unit test
  that proves the tail is forwarded by counting tokens rather than by comparing probabilities.
  Consequence: every embedding cache created before this is pre-chunk and must be invalidated
  before reuse; the §7.9 tables predate it and move only slightly.
- **Routing and abstention experiment, pruning and temperature tests (in progress).** Same caches,
  `colab/hybrid_routing.py`: a small policy learns from bank rows which system (detector vs shipped
  fusion) costs less at the operating threshold, then routes the gate by that policy; disagreement
  rows become an explicit abstention set instead of a forced call. The same script ablates
  `log_words` / `sent_mean_words` / `llm_marker_rate` and fits a temperature on the bank's
  out-of-fold logit. Mean-pooling vs CLS and a paraphrase-hardened gate slice remain open and are
  recorded as the known gaps rather than silently omitted.

## 2026-11-03

- **External-bank re-test refutes the gate-fitted hybrid (2026-11-03).** `colab/hybrid_bank_eval.py`
  refit the fusion on a 4,575-row bank drawn from the pilot's held-out slices (in-domain,
  unseen-generator, humanized, held-out poetry; balanced by slice/label/domain), set the threshold
  from that bank's out-of-fold scores, and scored the frozen gate as an unseen population. The
  gate-fitted result (pooled AUROC 0.9876, TPR@1% 0.7688, FPR@0.5 0.0550, 9/20 frontier explainers
  caught) came apart: every k-NN feature set fell below the bare detector on pooled AUROC
  (`det + vectors` 0.9105, `hybrid all` 0.9136 vs detector 0.9323), reviews TPR@1% dropped
  0.3650 -> 0.2125/0.2400, and explainer coverage returned to 1/20. Stylometry survived and
  improved: `det + stylometry` reached pooled AUROC 0.9422, news AUROC 0.9480 / TPR@1% 0.8050 /
  FPR@0.5 0.0825 (from 0.2475), reviews AUROC 0.9494 / TPR@1% 0.3700 / FPR@0.5 0.0450 (from
  0.1375); at the bank-calibrated 0.8741 cut it caught 459/800 gate AI texts with 8 human false
  alarms versus the detector's 471/800 at its own 1% point. Reading: embedding geometry is
  bank-local, surface statistics are corpus-portable — the opposite of the prediction made before
  running it. Shipped `SHIP_SET="det + stylometry"`, which needs no bank at inference.
- **Hybrid feature work (2026-11-03).** Dropped the GPT-2 reference LM (pooled 0.9481 in-bank, 2/20
  explainers, `bpb` ranking archaic prose as machine text) and replaced it with two signals derived
  from the detector itself: 33 stylometric features and k-NN/centroid geometry over the pooled
  `encode()` vector. Added `gradienttrace/hybrid.py`, `predict_probs_and_embeddings` (bit-identical
  logit to `predict_probs`, asserted), fold-rebuilt vector features with pair-partner blocking
  (asserted in `tests/test_hybrid.py`, now wired into CI), per-fold coefficient sign agreement, and
  a bank-less `HybridScorer` path.

- **Hybrid system (2026-11-03, `colab/hybrid_eval.py`):** fusing the detector logit with GPT-2
  surprisal features by out-of-fold logistic regression halves the human false-positive rate at
  equal detection (news FPR@0.5 0.2475 -> 0.1000, TPR@1% 0.7925 -> 0.7825; reviews TPR@1%
  0.3650 -> 0.4025; pooled AUROC 0.9323 -> 0.9481) and the reference LM alone reaches news AUROC
  0.9226, so the second signal is real. `log_chars` must stay out of the feature set. It does not
  buy coverage: on 20 frontier explainers the detector flags 1/20 and the hybrid 2/20 at each
  system's own 1% FPR point, because surprisal measures stylistic familiarity (Declaration of
  Independence bpb 0.163, Wikipedia 0.70-0.75, AI explainers 0.89-1.27). Coverage now needs
  training data in the encyclopedic/explainer register, not a second scorer. Details in 7.8.

- **Ailow10 experiment (2026-11-03):** `configs/v2_ailow10.yaml` cut `local_jsonl.ai_foundational`
  to 0.10 at 607 steps on the 150k pool (local pool 20,000 human / 9,064 AI). Gate: news 0.9176 /
  0.2825 / 0.2825 (human mean 0.3622, AI mean 0.9082), reviews 0.9560 / 0.5450 / 0.3300, pooled
  0.9371 / 0.4612 / 0.3063. The local-AI share does drive the clean-human spill and FPR@0.5 now
  clears 0.36, but news TPR@1% falls to 0.2825 against a 0.60 bar, so it fails the bar too.
  **The 150k data-mix search is closed; `Yashhh999/gradientTrace-v2-pilot` (ailow) is the release
  model.** Internal slices are unchanged in kind (val 0.9948, OOD 0.9993, poetry 0.9507).

- **150k run and gates (2026-11-02/03, done):** the corpus top-up, the 5,265-step v2 run, a
  1,755-step run and a 607-step run all shipped and all failed the same way — news AUROC
  0.935-0.953 with human mean P(AI) 0.62-0.68 and FPR@0.5 0.60-0.71, versus the pilot's 0.2623
  / 0.2475 at the identical 607-step budget. Steps are not the variable.

- **Ailow pilot gate (2026-11-02):** cutting local AI 0.4 -> 0.25 cleared the pilot bar. Gate
  (`external_gate_v1_report_v2-pilot-ailow.json`, model `-v2-pilot`): news 0.9487 / 0.7925 /
  0.2475 (human mean 0.2623, p50 0.0558, p90 0.9193, p99 0.9922; AI mean 0.9196; threshold
  0.9928), reviews 0.9360 / 0.3650 / 0.1375 (human mean 0.1639, AI 0.8004), pooled 0.9323 /
  0.5887 / 0.1925 (pair 0.9575, matched 0.9053). Human data was identical to longhuman, so the
  whole move is the weaker journalist-prompt/short-AI contrast: clean-human mean 0.4273 ->
  0.2623 in both length buckets (0–400 0.432 -> 0.263, 400–800 0.310 -> 0.268), TPR@1% +0.175,
  AUROC +0.016. Reviews TPR@1% 0.365 is below the ~0.40 watch line but Yelp is source-seen.
  Internal val 0.9961 / 0.948, in-domain 0.9959 / 0.909, OOD 0.9990 / 0.982, humanized 0.9998 /
  0.991, poetry 0.9624 / 0.538.

- **Longhuman2 gate (2026-11-02):** raising the local human weight to 1.0 was a regression.
  Gate (`external_gate_v1_report_v2-pilot-longhuman2.json`, model `-v2-pilot`): news 0.9299 /
  0.4825 / 0.5325 (human mean 0.5431, p50 0.6039, p90 0.9957; AI mean 0.9699; threshold 0.9987),
  reviews 0.9697 / 0.5450 / 0.1700 (human mean 0.1949, AI 0.9377), pooled 0.9278 / 0.4412 /
  0.3513. AUROC stayed flat while both means rose: the larger local news-AI contrast sharpened
  AI scores and spilled onto clean humans, and the news human distribution shifted up in both
  length buckets (0–400 0.432 -> 0.546, 400–800 0.310 -> 0.495). The 0.5 human mix remains the
  best news model.

- **Longhuman pilot gate (2026-11-02):** the builder prune worked and this is the best news
  model so far. Corpus 10,000 long humans / 15,002 AI (7,002 short); local quota 6,667 rows,
  all long (train ~5,333). Internal val 0.9942 / 0.867 (threshold 0.867), in-domain 0.9944 /
  0.895, OOD 0.9984 / 0.961, humanized 0.9995 / 0.981, poetry 0.9578 / 0.516. Gate: news
  0.9323 / 0.6175 / 0.4225 (human mean 0.4273, AI 0.9406; 1% threshold 0.9978 = human p99),
  reviews 0.9151 / 0.3125 / 0.2275 (human mean 0.2425), pooled 0.9088 / 0.4412 / 0.3250 (pair
  0.9525, matched 0.8786). TPR@1% clears 0.5 for the first time, but FPR@0.5 is still 0.06
  above the bar and the human residual is in 0–400 chars (0.4323 vs 0.3103 at 400–800).

- **Diagnosis (2026-11-02):** the local human quota is fixed by `source_shares` (6,667 rows at
  the pilot) and the pool is shuffled, so every short human row displaces a long one. Long local
  train fell ~3,800 (short pilot) -> ~2,900 (balanced), and the gate's humans are 247-char
  headline+wire. The long-only cc_news model (5,333 long local humans) had the best calibration
  (human mean 0.3746) and even scored the same 0–400 gate humans well, so long wires generalise
  to the gate's short/medium texts better than short human rows do. The short pilot remains the
  best news model (0.9108 AUROC, 0.5400 TPR@1%, human mean 0.5095).

- **Valid short2 gate (2026-11-01):** the balanced build made human calibration worse. Gate
  (`external_gate_v1_report_v2-pilot-short2.json`, model `Yashhh999/gradientTrace-v2-pilot`):
  news 0.8994 / 0.4000 / 0.5925 (human mean 0.5095 -> 0.5926, p50 0.4824 -> 0.6754, p90 0.9920,
  p99 0.9983; AI mean 0.9359 -> 0.9422), reviews 0.9585 / 0.5200 / 0.1150 (mean human 0.1560),
  pooled 0.8937 / 0.3862 / 0.3538 (pair 0.9437, matched 0.8624). Both the 0–400 human bucket
  (0.514 -> 0.594) and 400–800 (0.418 -> 0.592) moved up, so the cue is not short-text-specific.

- **Balanced-shorts pilot (2026-11-01):** corpus 18,589 human / 14,999 AI (8,589 short humans =
  6,000 cc_news + 2,589 paired CNN; 7,002 short AI), local 10,481 train rows, train 38,571.
  Internal val 0.9960 / 0.933, in-domain 0.9960 / 0.928, OOD 0.9992 / 0.984, humanized 0.9999 /
  0.997, poetry 0.9651 / 0.476. The first gate attempt left `MODEL_ID` at the v1 repo; that
  report was overwritten by the valid rerun below, and the cell now aborts on the mistake.

- **Cause (2026-11-01):** short AI rows were 47% of the AI corpus but short humans only 29%,
  and every short human was an unpaired cc_news brief while every short AI text had a long
  parent. The model learned "short news = AI" on top of the form fix. Length is still not the
  only cue (news AUROC 0.91, matched AUROC 0.88), but the human score distribution shifted up
  as a whole (p50 0.25 -> 0.48), which fits a length threshold near the gate's 247-char median.

- **Short-variant pilot (2026-11-01):** the AI side moved and the bottleneck is human
  calibration. Corpus 14,000 human / 14,984 AI (7,001 short AI), local 10,512 train rows, train
  news 14,017 of 38,636 (36%). Internal val 0.9960 / 0.933, in-domain 0.9956 / 0.931, OOD
  0.9992 / 0.983, humanized 0.9998 / 0.994, poetry 0.9593 / 0.470 (down from 0.9713 / 0.623).
  Gate (`external_gate_v1_report_v2-pilot-short.json`): news 0.9108 / 0.5400 / 0.4975 (human
  mean 0.3746 -> 0.5095, p50 0.2457 -> 0.4824; AI mean 0.7876 -> 0.9359; 1% threshold 0.9968 =
  human p99), reviews 0.9526 / 0.4950 / 0.1175 (better), pooled 0.9032 / 0.4263 / 0.3075 (pair
  0.9463, matched 0.8761). News AUROC +0.10 and TPR@1% FPR +0.31, but FPR@0.5 +0.14. **Not
  shippable**; the model now ranks news well but calls half the clean humans AI at 0.5.

- **Length/form diagnosis (2026-11-01):** the cc_news pilot's AI failure is a distribution gap,
  not a generator failure. Gate Qwen news is 1.3 sentences (chars p5/p50/p95 = 78/134/223;
  first sentence p50 122). Training AI news is 3.8 sentences (chars 220/331/457) because
  `min_new_tokens` forced gate-length output and none of the 7,448 rows is shorter than ~220.
  The classes had zero length overlap, so short clean text read as human; a model that never
  saw a short AI news brief cannot score one. Content was ruled out: content-word recall of the
  gate's topic is 0.41 (Qwen) vs 0.44 (Phi) / 0.54 (SmolLM), and first-sentence lengths already
  match the gate (p50 124), so truncation reproduces the gate shape (sampled short AI p50 135).

- **cc_news pilot (2026-11-01):** the human-form fix works and the bottleneck moved to the AI
  side. `v2/news_pairs.jsonl` grew to 10,000 human rows (4,000 CNN leads + 6,000 cc_news) plus
  7,448 AI texts, and `local_jsonl.human` rose to 0.5, so local_jsonl supplied 9,038 train rows
  (human bucket 16,064, local ~5k = 31%; the extra
  weight displaced hc3/mage/raid, not the bucket size). Internal val 0.9962 / 0.933, in-domain
  0.9957 / 0.911, OOD 0.9992 / 0.985, humanized 0.9991 / 0.988, poetry 0.9713 / 0.623. Gate
  (`external_gate_v1_report_v2-pilot-ccnews.json`): news 0.8131 / 0.2325 / 0.3575 (human mean
  P(AI) 0.9180 -> 0.3746, human p50 0.9942 -> 0.2457; AI mean 0.9653 -> 0.7876), reviews 0.9293
  / 0.3725 / 0.1500, pooled 0.8725 / 0.2637 / 0.2537. News AUROC +0.22 and FPR@0.5 -0.57; the
  headline+wire form from many outlets was the human-side gap. The AI mean fell 0.18 and only
  23% of Qwen news is caught at 1% FPR — the 1% threshold sits at human p99 = 0.9958.

- **Diagnosis (2026-11-01):** in-domain news is solved (0.998), so this is a source/form shift,
  not a news failure. The gate's ag_news humans are a headline followed by a wire description
  (p50 247 chars); training human news is CNN article leads with no headline (p50 248, so not
  length) plus perturbed RAID BBC news. Only 20% of the human bucket is clean news, and more
  CNN repeats the same source. The model has never seen the gate's form from many outlets.

- **Clean-news pilot (2026-11-01):** the first run whose mix contains the corpus: local_jsonl
  6,903 train rows (3,224 human + 3,679 AI), human bucket 16,056, so 20% clean news. Internal
  val 0.9971 / 0.953, in-domain 0.9970 / 0.940, OOD 0.9994 / 0.988, humanized 0.9997 / 0.994,
  poetry 0.9652 / 0.583; `domain:news` is 0.998 on val and in-domain. Gate
  (`external_gate_v1_report_v2-pilot-news.json`): news 0.5906 / 0.0350 / 0.9300 (human mean
  P(AI) 0.9180, AI mean 0.9653), reviews 0.9429 / 0.4000 / 0.1925, pooled 0.7319 / 0.0963 /
  0.5613. The gain is AI-side (0.9318 -> 0.9653; part of it is recognition of the gate's own
  journalist prompt, which the training AI news reused). The human side did not move:
  0.9208 -> 0.9180 and 93% still above 0.5. **Does not clear the gate; do not start the 150k.**

- **Clean-news builder (2026-11-01):** complete. `v2/news_pairs.jsonl` holds 4,000 human
  leads + 7,448 AI texts (Phi-3 3,621, SmolLM2 3,827), 3,979 stories covered and 3,469 with
  both generators; no duplicates or sub-200-char rows. Rejections: 486 short, 4 preamble,
  62 no_sentence. AI p50 is 337 chars vs human 248 (capped at 1.6×). The first pass kept only
  402 Phi texts before Granite-2B crashed with NaN logits; `min_new_tokens` and the SmolLM2
  swap fixed it. `one_shot_kaggle.py` downloads the pairs into `data/local.jsonl` and refuses
  to train without them; `configs/{v2,pilot}.yaml` give it 0.25 of the human and AI-foundational
  buckets.

- **Clean-human probe (2026-11-01):** the full RAID blocks confirm there are none to recover:
  news 655,048 rows (8 attacks × 1,780 humans, 0 clean, 39,160 clean AI), reddit 625,221
  (0 clean), books 591,329 (0 clean). Poetry hit Python's csv field limit (131,072) and the
  probe stopped. The extractor's caps were not why the slice looked clean-less; RAID train
  simply has no clean human news to give.

- **Pilot data build (fixed, 2026-11-01):** train 38,717 / val 5,208; buckets 16,052 human /
  15,963 foundational / 6,702 frontier; slices in-domain 4,520, OOD 11,948 (+48 from the qwen
  holdout), humanized 756, held-out poetry 5,060. hc3 pools 7,564/3,064, raid 12,064/13,564/
  2,381, arena 6,064 frontier; mage fills its share across the 9 non-yelp domains. Frontier
  supply is short (~8.4k of the 10k pilot target; ~20.4k of 30k at 150k); fix after the gate.

- **Diagnosis (2026-11-01):** the RAID human side is perturbed in news, reddit, books and
  poetry and clean only in reviews/wiki/recipes, while AI rows are clean everywhere. The model
  learned domain-specific "perturbed = human, clean = AI". The gate's clean ag_news humans
  score mean P(AI) 0.92, while clean Yelp humans score 0.16 — reviews works because clean Yelp
  humans are in training, i.e. it is recognising Yelp, not machine text. MAGE's clean humans
  cover Q&A/summary/forum styles, not news articles.

- **Invalid news pilot (2026-11-01):** a pilot was trained and pushed to `-v2-pilot` before
  `build_news.py` ran (`v2/news_pairs.jsonl` is 404 on the Hub). The new config was in effect
  (`source_shares.local_jsonl` 0.25) but the pasted cell was stale and skipped the download,
  so `manifest["sources"]["local_jsonl"]` is 0 and the mix is identical to the fixed pilot
  (train 38,717 / val 5,208; internal val 0.9958). **Do not gate it**; it cannot test the news
  fix. `build_datasets` now aborts on this state.

- **Pilot history:** pre-fix pilot (2026-10-31) ran 607 steps in 4,637 s with val 0.9972.
  Fixed pilot (2026-11-01) ran the same 607 steps in ~80 min: val 0.9966/0.937, in-domain
  0.9966/0.933, OOD 0.9993/0.987, humanized 0.9993/0.984, held-out poetry 0.9732/0.577.

- **External gate v1:** v1 pooled 0.5270 / 0.0000 / 0.9750; first (label-inverted) pilot
  0.5745 / 0.0263 / 0.9675; fixed pilot 0.7258 / 0.1288 / 0.5463, but news alone 0.4775 /
  0.0125 / 0.9700 (§7.5). All unusable. The dataset is frozen and stays the comparison.
