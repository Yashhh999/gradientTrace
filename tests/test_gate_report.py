"""Contract tests for the acceptance-gate report, plus an opt-in numbers replay.

The gate report is the only number this project quotes, but until now nothing checked that a
report describes the run it claims to describe. These tests need no torch and no network, so CI
can run them:

* syntax   - every ``colab/*.py`` cell parses. A notebook cell is never imported by the package,
             so a syntax error there is invisible to ``compileall`` and to the test suite.
* shape    - a report carries the keys the docs quote, with finite numbers.
* gate     - the report scored every row of the frozen gate, none missing, none extra.
* registers- the essay half keeps the dataset's AI labels out and enforces the word bounds.
* fixture  - the committed copy in ``tests/data`` still matches the saved report.
* quoted   - the numbers AGENTS.md quotes are the numbers in the report.
* cut    - the fixed-threshold helper behind ``tpr_at_cut``, checked against a
  planted case whose answer is arithmetic rather than a recorded run.
* replay   - (slow; needs torch, the release weights and the saved fusion) re-score the frozen
             gate and require the recorded AUROC back.

Usage::

    python tests/test_gate_report.py                 # fast, no model
    python tests/test_gate_report.py --replay        # + re-score the gate (~7 min on CPU)
    python tests/test_gate_report.py --record        # rewrite the fixture from the saved report
"""

import argparse
import ast
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

GATE_NAME = "external_gate_v1"
REPORT = ROOT / "runs" / "gradientTrace" / f"{GATE_NAME}_report_v2-pilot-stylo-ext.json"
GATE_JSONL = ROOT / "runs" / "gradientTrace" / f"{GATE_NAME}.jsonl"
FIXTURE = Path(__file__).resolve().parent / "data" / f"{GATE_NAME}_shipped_fusion.json"
FUSION_DIR = ROOT / "hybrid_fusion_external"
REPLAY_TOLERANCE = 1e-4  # same weights, same text, same arithmetic: the numbers must agree


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def compact(report, gate_ids=None):
    """The subset of a report the fixture stores: what the docs quote, nothing else."""
    out = {
        "note": (
            "Compact copy of the shipped-fusion gate report. Regenerate with "
            "tests/test_gate_report.py --record after an intentional re-run."
        ),
        "model": report["model"],
        "model_label": report["model_label"],
        "n_rows": report["n_rows"],
        "metrics": {},
    }
    for name, metrics in report["metrics"].items():
        out["metrics"][name] = {
            "n_human": metrics["n_human"],
            "n_ai": metrics["n_ai"],
            "auroc": metrics["auroc"],
            "tpr_at_1pct_fpr": metrics["at_1pct_fpr"]["tpr"],
            "fpr_at_0_5": metrics["fpr_at_0_5"],
            "pairwise_acc": metrics.get("pairwise_acc"),
            "matched_auroc": metrics.get("matched_auroc"),
            "length_buckets": [b.get("auroc") for b in metrics.get("length_buckets") or []],
        }
    if gate_ids is not None:
        out["gate_row_ids"] = list(gate_ids)
    return out


def _gate_rows():
    assert GATE_JSONL.is_file(), f"missing {GATE_JSONL.relative_to(ROOT)}"
    return [json.loads(line) for line in GATE_JSONL.read_text(encoding="utf-8").splitlines() if line.strip()]


def _load_report():
    assert REPORT.is_file(), f"missing {REPORT.relative_to(ROOT)}"
    return json.loads(REPORT.read_text(encoding="utf-8"))


def needs_artifacts(test):
    def run():
        missing = [path.name for path in (REPORT, GATE_JSONL) if not path.is_file()]
        if missing:
            print("  skip: no gate artifacts (gitignored; score the gate on a GPU box)")
            return
        test()
    run.__name__ = test.__name__
    return run


def test_cells_are_valid_python():
    """A broken cell only fails when the notebook runs it; parse them here instead."""
    cells = sorted((ROOT / "colab").glob("*.py")) + sorted((ROOT / "gradienttrace").glob("*.py"))
    assert cells, "no cells found; run from the repository root"
    broken = []
    for path in cells:
        try:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except SyntaxError as exc:
            broken.append(f"{path.relative_to(ROOT)}:{exc.lineno}: {exc.msg}")
    assert not broken, "cells that will not run in the notebook:\n  " + "\n  ".join(broken)


@needs_artifacts
def test_report_shape():
    report = _load_report()
    for key in ("model", "model_label", "gate", "n_rows", "metrics"):
        assert key in report, f"report lost the {key!r} field"
    assert set(report["metrics"]) == {"news", "reviews", "pooled"}, sorted(report["metrics"])
    for name, metrics in report["metrics"].items():
        assert _finite(metrics["auroc"]), f"{name}.auroc is not a number"
        at1 = metrics.get("at_1pct_fpr") or {}
        assert _finite(at1.get("tpr")), f"{name}.at_1pct_fpr has no tpr"
        assert _finite(at1.get("threshold")), f"{name}.at_1pct_fpr has no threshold"
        fpr = at1["fpr"]
        assert 0.0 < fpr <= 0.01 + 1e-9, f"{name}.at_1pct_fpr.fpr={fpr} is not a 1% FPR"


@needs_artifacts
def test_report_counts_match_the_frozen_gate():
    report = _load_report()
    rows = _gate_rows()
    scored = report["n_rows"]
    assert scored == len(rows), (
        f"report scored {scored} rows but {GATE_JSONL.name} holds {len(rows)}; "
        "the report is not about this gate"
    )
    per_genre = {}
    for row in rows:
        per_genre.setdefault(row["genre"], [0, 0])[int(row["label"])] += 1
    for name, (n_human, n_ai) in per_genre.items():
        assert report["metrics"][name]["n_human"] == n_human, f"{name}: human count drifted"
        assert report["metrics"][name]["n_ai"] == n_ai, f"{name}: ai count drifted"


@needs_artifacts
def test_fixture_matches_report():
    assert FIXTURE.is_file(), f"missing {FIXTURE.relative_to(ROOT)}; run --record"
    recorded = json.loads(FIXTURE.read_text(encoding="utf-8"))
    current = compact(_load_report())
    assert recorded["model"] == current["model"], "the report is about a different model than the fixture"
    for name, values in recorded["metrics"].items():
        for field, expected in values.items():
            got = current["metrics"][name][field]
            if isinstance(expected, float):
                assert abs(got - expected) <= 1e-9, f"{name}.{field}: recorded {expected}, report {got}"
            else:
                assert got == expected, f"{name}.{field}: recorded {expected!r}, report {got!r}"


@needs_artifacts
def test_recorded_numbers_are_the_documented_ones():
    """AGENTS.md 7.5 quotes these bars; fail if the report and the manual drift apart."""
    report = _load_report()
    news, reviews, pooled = (report["metrics"][k] for k in ("news", "reviews", "pooled"))
    quoted = {
        "news.auroc": (news["auroc"], 0.9491),
        "news.tpr": (news["at_1pct_fpr"]["tpr"], 0.8175),
        "news.fpr_at_0_5": (news["fpr_at_0_5"], 0.0800),
        "reviews.auroc": (reviews["auroc"], 0.9498),
        "reviews.tpr": (reviews["at_1pct_fpr"]["tpr"], 0.3800),
        "reviews.fpr_at_0_5": (reviews["fpr_at_0_5"], 0.0425),
        "pooled.auroc": (pooled["auroc"], 0.9421),
        "pooled.tpr": (pooled["at_1pct_fpr"]["tpr"], 0.5850),
        "pooled.fpr_at_0_5": (pooled["fpr_at_0_5"], 0.06125),
    }
    for label, (got, want) in quoted.items():
        assert abs(got - want) <= 5e-5, f"{label}: report has {got:.4f}, AGENTS.md quotes {want}"


def test_at_operating_point_cuts_where_the_policy_says():
    '''The report prints two different 1%-FPR numbers; this planted case tells them apart.

    Lifted from the cell because importing it would need a model and a token. The values are
    hand-checkable: at 0.5 one of two humans fires and both AI rows do, at 0.85 half the AI
    rows do, and at 0.05 everything fires.
    '''
    import numpy as np

    cell = ROOT / "colab" / "external_gate.py"
    tree = ast.parse(cell.read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "at_operating_point")
    namespace = {"np": np}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(cell), "exec"), namespace)
    cut = namespace["at_operating_point"]

    y = [0, 0, 1, 1]
    p = [0.10, 0.60, 0.80, 0.90]  # 0.60 is above 0.5 on purpose: it is the borderline human
    got = cut(y, p, 0.5)
    assert got["threshold"] == 0.5
    assert abs(got["fpr"] - 0.5) < 1e-12, got  # one of two humans is over the line
    assert abs(got["tpr"] - 1.0) < 1e-12, got

    high = cut(y, p, 0.85)
    assert abs(high["fpr"] - 0.0) < 1e-12, high
    assert abs(high["tpr"] - 0.5) < 1e-12, high

    low = cut(y, p, 0.05)
    assert abs(low["fpr"] - 1.0) < 1e-12, low
    assert abs(low["tpr"] - 1.0) < 1e-12, low

    # A cut above every score is the only way to empty the AI side here, and the helper must
    # report 0.0 rather than NaN behind an if: a NaN would silently poison a report.
    none = cut(y, p, 1.1)
    assert none["fpr"] == 0.0 and none["tpr"] == 0.0, none
def test_the_table_shows_what_the_cut_costs():
    """The deployed TPR must never print without the FPR it spends."""
    source = (ROOT / "colab" / "external_gate.py").read_text(encoding="utf-8")
    lines = source.splitlines()
    start = next(k for k, l in enumerate(lines) if "slice" in l and "n_h" in l)
    header = chr(10).join(lines[start:start + 3])
    assert "tpr@cut" in header and "fpr@cut" in header, header
    assert "f_cut = cut.get(" + chr(34) + "fpr" + chr(34) + ")" in source, "fpr@cut is not read from tpr_at_cut"


def test_the_cut_is_one_shared_threshold():
    '''The cut must be one number for every slice, not each slice rescoring itself.

    A previous version stored a second column that recomputed at_operating_point at the
    slice own 1%-FPR threshold, which is the same number at_1pct_fpr already held: a
    column promising a deployable cut and delivering the in-slice optimum. This walks the
    cell to make sure the threshold is computed once and applied everywhere.
    '''
    cell = ROOT / 'colab' / 'external_gate.py'
    tree = ast.parse(cell.read_text(encoding='utf-8'))

    calls = [
        n for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
        and n.func.id == 'at_operating_point'
    ]
    assert len(calls) == 1, f'at_operating_point is called {len(calls)} times'
    args = calls[0].args
    assert len(args) == 3, 'at_operating_point needs (y, p, threshold)'
    assert isinstance(args[2], ast.Name) and args[2].id == 'operating_threshold', (
        'the cut is not the shared operating_threshold: ' + ast.unparse(args[2])
    )

    source = cell.read_text(encoding='utf-8')
    assert 'tpr_at_fixed_1pct_fpr' not in source, (
        'the duplicate cut column is back; it only ever repeated at_1pct_fpr.tpr'
    )
    for key in ('operating_threshold', 'operating_threshold_source', 'tpr_at_cut'):
        assert key in source, f'the report lost {key}'

def test_the_gate_scores_the_attack_slice_at_the_same_cut():
    """Paraphrase rows are only an attack if they meet the same fixed threshold as the clean gate."""
    cell = ROOT / "colab" / "external_gate.py"
    tree = ast.parse(cell.read_text(encoding="utf-8"))
    calls = [
        n for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
        and n.func.id == "attack_metrics"
    ]
    assert len(calls) == 1, f"attack_metrics is called {len(calls)} times"
    args = calls[0].args
    assert len(args) == 3, "attack_metrics needs (originals, paraphrases, threshold)"
    assert isinstance(args[2], ast.Name) and args[2].id == "operating_threshold", (
        "the attack is not cut at the shared operating_threshold: " + ast.unparse(args[2])
    )
    source = cell.read_text(encoding="utf-8")
    for key in ("PARAPHRASE_NAME", "PARAPHRASE_JSONL", "SKIP_PARAPHRASE",
                '"paraphrase_attack": paraphrase_attack'):
        assert key in source, f"the attack table lost {key}"

def test_the_fused_path_survives_the_cut_table():
    """A splice once deleted score_fused; the cell still compiled and only failed at run time."""
    cell = ROOT / "colab" / "external_gate.py"
    source = cell.read_text(encoding="utf-8")
    assert "def score_fused(" in source, "the fused scorer is gone"
    assert source.index("def score_fused(") < source.index("probs = score(BATCH_SIZE)"), (
        "score_fused must be defined before the gate scores anything"
    )
    assert "score_fused(samples, batch_size)" in source, (
        "score_samples no longer calls the fused path"
    )

def test_the_fused_branch_runs_without_the_model():
    """Execute the shipped score functions against a stub HybridScorer: the wiring, not the weights."""
    cell = ROOT / "colab" / "external_gate.py"
    tree = ast.parse(cell.read_text(encoding="utf-8"))
    wanted = {"score_samples", "gate_samples", "score_fused", "score"}
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    assert {n.name for n in body} == wanted, sorted(n.name for n in body)

    class FakeFusion:
        names = ["f1", "f2"]

    class FakeScorer:
        def __init__(self, *args, **kwargs):
            self.fusion = FakeFusion()
            self.detector_id = None
            self.batch_size = None

        def score(self, texts):
            return {"fused": [0.9 if "-ai" in t else 0.1 for t in texts]}

    class FakeTorch:
        class cuda:
            OutOfMemoryError = MemoryError

            @staticmethod
            def empty_cache():
                return None

    class FakeSample:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    namespace = {
        "FUSION_DIR": "fake/fusion",
        "MODEL_ID": "org/model",
        "device": "cpu",
        "max_length": 512,
        "detector": None,
        "det_tok": None,
        "torch": FakeTorch,
        "HybridScorer": FakeScorer,
        "Sample": FakeSample,
        "_scorer": None,
    }
    exec(compile(ast.Module(body=body, type_ignores=[]), str(cell), "exec"), namespace)
    rows = [FakeSample(text="human-ai pair", label=1)]
    got = namespace["score_samples"](rows, 4)
    assert got == [0.9], got


def test_a_second_attack_slice_does_not_overwrite_the_first():
    """Both paraphrase tables live in one report key, so the second run deleted the first."""
    src = (ROOT / "colab" / "external_gate.py").read_text(encoding="utf-8")
    assert 'json.dumps({"paraphrase_attacks": attack_history}' not in src, (
        "writing the history to the report path alone is undone by the report write below it"
    )
    start = src.index("report = {")
    block = src[start:src.index("report_path.write_text(json.dumps(report", start)]
    assert '"paraphrase_attacks": attack_history' in block, "the report dropped the attack history"
    assert '"paraphrase_attack": paraphrase_attack' in block, "this run's own slice must stay named"
    assert "filename=report_path.name" in src, "a fresh VM must seed the history from the Hub report"


def test_merge_attack_history_keeps_every_slice():
    """A legacy report has one slot; the merged report must keep both by file name."""
    cell = ROOT / "colab" / "external_gate.py"
    tree = ast.parse(cell.read_text(encoding="utf-8"))
    fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "merge_attack_history"]
    assert len(fn) == 1, "the attack history merge is gone"
    namespace = {}
    exec(compile(ast.Module(body=fn, type_ignores=[]), str(cell), "exec"), namespace)
    merge = namespace["merge_attack_history"]
    qwen = {"slice": "external_gate_v1_paraphrase.jsonl", "n": 800}
    mistral = {"slice": "external_gate_v1_paraphrase_mistral.jsonl", "n": 800}
    assert set(merge({"paraphrase_attack": qwen}, mistral)) == {qwen["slice"], mistral["slice"]}
    assert set(merge({"paraphrase_attacks": {qwen["slice"]: qwen}}, mistral)) == {
        qwen["slice"],
        mistral["slice"],
    }
    assert merge({"paraphrase_attacks": {qwen["slice"]: qwen}}, None) == {qwen["slice"]: qwen}
    assert merge(None, qwen) == {qwen["slice"]: qwen}, "a first run starts the history"

def test_the_generator_is_a_knob():
    """A panel run must pick its generator from the cell; a constant meant editing the repo."""
    src = (ROOT / "colab" / "external_gate.py").read_text(encoding="utf-8")
    assert 'os.environ.get("GEN_MODEL"' in src, "GEN_MODEL is pinned to one family"
    assert "Qwen/Qwen2.5-3B-Instruct" in src, "the published default must stay the default"

def test_the_essay_register_filters_the_human_half():
    """The essay half is a different population: label, length and field must be explicit.

    Extraction plays the part of an import: the cell builds a GPU on import, so the function is
    pulled out and handed fakes. A missing `human_label` would file the dataset's GPT rows as
    human, and every later TPR on that slice would mean nothing.
    """
    import types

    cell = ROOT / "colab" / "external_gate.py"
    tree = ast.parse(cell.read_text(encoding="utf-8"))
    fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "load_humans"]
    assert len(fn) == 1, "load_humans is gone or was renamed"

    names = ["claude", "gpt", "human"]
    rows = [
        {"label": 1, "text": "AI " * 300},              # the wrong half, excluded by label
        {"label": 2, "text": "Human short " * 30},      # under min_words
        {"label": 2, "text": "Human " * 260 + "end"},   # 261 words, kept
        {"label": 2, "text": "Human long " * 400},      # over max_words
        {"label": 2, "text": "Alt " * 260},             # 260 words, kept
    ]

    class FakeDataset:
        def __init__(self):
            self.features = {"label": types.SimpleNamespace(names=names)}

        def __iter__(self):
            return iter(rows)

    fake = types.ModuleType("datasets")
    fake.load_dataset = lambda *args, **kwargs: FakeDataset()
    saved = sys.modules.get("datasets")
    sys.modules["datasets"] = fake
    try:
        specs = {
            "essays": {
                "dataset": "fake/essays",
                "split": "train",
                "text_field": "text",
                "human_label": "human",
                "min_words": 200,
                "max_words": 300,
                "system": "s",
                "instruction": "{words} {snippet}",
            }
        }
        namespace = {
            "GENRES": specs,
            "REGISTERS": ("essays",),
            "N_PER_GENRE": 150,
            "HUMAN_START": 0,
            "SNIPPET_CHARS": 200,
            "norm_text": lambda text: " ".join(text.split()),
            "make_snippet": lambda text, limit: text[:limit],
        }
        exec(compile(ast.Module(body=fn, type_ignores=[]), str(cell), "exec"), namespace)
        humans = namespace["load_humans"]()
        namespace["HUMAN_START"] = 1  # a calibration bank must not reuse the eval slice's humans
        offset = namespace["load_humans"]()
    finally:
        if saved is None:
            sys.modules.pop("datasets", None)
        else:
            sys.modules["datasets"] = saved

    assert [h["id"] for h in humans] == ["essays-0000", "essays-0001"], humans
    assert [h["human_words"] for h in humans] == [261, 260], humans
    assert all(h["label"] == 0 and h["generator"] == "human" for h in humans)
    assert all(h["source"] == "fake/essays" for h in humans)
    assert [h["human_words"] for h in offset] == [260], offset

def test_the_long_news_register_strips_the_cnn_boilerplate():
    """CNN rows carry "(CNN) --" and a copyright line; either would be a human-only cue."""
    import re
    import types

    cell = ROOT / "colab" / "external_gate.py"
    tree = ast.parse(cell.read_text(encoding="utf-8"))
    fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "load_humans"]
    assert len(fn) == 1, "load_humans is gone"

    class FakeDataset:
        features = {}  # no label column: every row is human news

        def __init__(self):
            self._rows = [
                {
                    "article": "(CNN) -- " + ("Alpha body sentence. " * 70)
                    + "™ & © 2015 Cable News Network.",
                    "highlights": "• A city council voted on the budget.",
                },
                {"article": "Daily Mail body sentence. " * 80, "highlights": "• Another story."},
                {"article": "(CNN) " + ("Beta body sentence. " * 70), "highlights": "• A second."},
            ]

        def __iter__(self):
            return iter(self._rows)

    fake = types.ModuleType("datasets")
    fake.load_dataset = lambda *args, **kwargs: FakeDataset()
    saved = sys.modules.get("datasets")
    sys.modules["datasets"] = fake
    try:
        specs = {
            "news_long": {
                "dataset": "fake/cnn",
                "config": "3.0.0",
                "split": "test",
                "text_field": "article",
                "human_label": None,
                "filter_prefix": "(CNN)",
                "strip_patterns": [r"^\(CNN\)\s*(?:--?\s*)?", r"\s*™ & ©.*$"],
                "seed_field": "highlights",
                "snippet_chars": 320,
                "min_words": 200,
                "max_words": 300,
                "system": "s",
                "instruction": "{words} {snippet}",
            }
        }
        namespace = {
            "GENRES": specs,
            "REGISTERS": ("news_long",),
            "N_PER_GENRE": 150,
            "HUMAN_START": 0,
            "SNIPPET_CHARS": 200,
            "norm_text": lambda text: " ".join(text.split()),
            "make_snippet": lambda text, limit: text[:limit],
            "re": re,
        }
        exec(compile(ast.Module(body=fn, type_ignores=[]), str(cell), "exec"), namespace)
        humans = namespace["load_humans"]()
    finally:
        if saved is None:
            sys.modules.pop("datasets", None)
        else:
            sys.modules["datasets"] = saved

    assert [h["id"] for h in humans] == ["news_long-0000", "news_long-0001"], humans
    assert [h["human_words"] for h in humans] == [210, 210], humans
    assert humans[0]["text"].startswith("Alpha body sentence."), humans[0]["text"][:80]
    assert "(CNN)" not in humans[0]["text"] and "©" not in humans[0]["text"], humans[0]["text"][-80:]
    assert humans[0]["prompt"] == "• A city council voted on the budget.", humans[0]["prompt"]


def test_pair_truncation_matches_the_halves():
    """Length alone separated the first long-news run; the gate must cut both halves."""
    cell = ROOT / "colab" / "external_gate.py"
    tree = ast.parse(cell.read_text(encoding="utf-8"))
    fns = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name in {"truncate_words", "pair_truncate"}
    ]
    assert len(fns) == 2, "the truncation helpers are gone"
    namespace = {"GENRES": {"news_long": {"pair_truncate": True}, "news": {}}}
    exec(compile(ast.Module(body=fns, type_ignores=[]), str(cell), "exec"), namespace)
    rows = [
        {
            "genre": "news_long",
            "pair_id": "p1",
            "text": "One. Two. Three. Four. Five. Six. Seven. Eight.",
        },
        {"genre": "news_long", "pair_id": "p1", "text": "Alpha. Beta. Gamma. Delta. Epsilon."},
        {"genre": "news", "pair_id": "p2", "text": "Kept as is."},
    ]
    namespace["pair_truncate"](rows)
    assert rows[0]["text"] == "One. Two. Three. Four. Five.", rows[0]["text"]
    assert rows[1]["text"] == "Alpha. Beta. Gamma. Delta. Epsilon.", rows[1]["text"]
    assert rows[2]["text"] == "Kept as is.", "a register without the flag must not be touched"

def test_the_long_news_spec_is_the_apache_corpus():
    cell = ROOT / "colab" / "external_gate.py"
    tree = ast.parse(cell.read_text(encoding="utf-8"))
    node = next(
        n
        for n in tree.body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "GENRES" for t in n.targets)
    )
    namespace = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(cell), "exec"), namespace)
    spec = namespace["GENRES"]["news_long"]
    assert spec["dataset"] == "abisee/cnn_dailymail", spec
    assert spec["config"] == "3.0.0", spec
    assert spec["human_label"] is None, spec
    assert spec["max_new_tokens"] == 1200, spec
    assert "Apache" in spec["attribution"], spec


def test_a_long_register_raises_the_generation_cap():
    src = (ROOT / "colab" / "external_gate.py").read_text(encoding="utf-8")
    assert 'GENRES[r["genre"]].get("max_new_tokens", 640)' in src, "the per-register cap is gone"

def test_a_frozen_gate_cannot_be_relabelled_by_gen_model():
    """GEN_MODEL alone once rewrote the meta on Qwen text and reported it as Mistral."""
    cell = ROOT / "colab" / "external_gate.py"
    tree = ast.parse(cell.read_text(encoding="utf-8"))
    fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "check_frozen_generators"]
    assert len(fn) == 1, "the provenance guard is gone"
    namespace = {}
    exec(compile(ast.Module(body=fn, type_ignores=[]), str(cell), "exec"), namespace)
    check = namespace["check_frozen_generators"]
    qwen = {
        "news-0000": {"label": 1, "generator": "Qwen/Qwen2.5-3B-Instruct"},
        "news-0000-human": {"label": 0, "generator": "human"},
    }
    assert check(qwen, "Qwen/Qwen2.5-3B-Instruct") == ["Qwen2.5-3B-Instruct"]
    try:
        check(qwen, "mistralai/Mistral-7B-Instruct-v0.3")
    except SystemExit as exc:
        assert "wrong generator" in str(exc), exc
    else:
        raise AssertionError("relabelling a frozen gate must abort")
    assert check({}, "anything") == [], "an empty or human-only file must pass"

def test_the_gate_still_generates_the_ai_half():
    """28b8e10 replaced this call instead of preceding it; the panel then generated nothing."""
    src = (ROOT / "colab" / "external_gate.py").read_text(encoding="utf-8")
    lines = src.splitlines()
    calls = [line for line in lines if line == "generate_missing(humans, frozen)"]
    assert len(calls) == 1, f"the call must appear once at top level, found {len(calls)}"
    assert src.count("def generate_missing(humans, frozen):") == 1
    assert src.index("def generate_missing(humans, frozen):") < src.index(calls[0])
    assert (
        src.index("frozen_gens = check_frozen_generators")
        < src.index(calls[0] + chr(10))
        < src.index("records = []")
    ), "generation must run after the provenance check and before scoring"


def test_a_small_slice_still_pushes_its_partials():
    """A 150-per-genre slice never reaches 200, so the old partial-push interval shipped nothing."""
    src = (ROOT / "colab" / "external_gate.py").read_text(encoding="utf-8")
    assert "done % 50 == 0 or done == len(pending)" in src, "partial pushes skip small slices"
    assert "done % 200 == 0" not in src, "the 200 row interval is back"

def test_require_ai_refuses_a_report_without_ai_rows():
    """A panel run with no AI rows must not publish a clean table scored on humans only."""
    cell = ROOT / "colab" / "external_gate.py"
    tree = ast.parse(cell.read_text(encoding="utf-8"))
    fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "require_ai"]
    assert len(fn) == 1, "the empty-AI guard is gone"
    namespace = {}
    exec(compile(ast.Module(body=fn, type_ignores=[]), str(cell), "exec"), namespace)
    require_ai = namespace["require_ai"]
    humans = [{"label": 0}, {"label": 0}]
    assert require_ai(humans + [{"label": 1}]) == 1
    try:
        require_ai(humans)
    except SystemExit as exc:
        assert "no AI text" in str(exc), exc
    else:
        raise AssertionError("a report with no AI rows must abort")

def test_a_7b_panel_member_shards_across_the_two_gpus():
    """A 7B member in fp16 is 15.2 GB; unsharded it OOM'd a 16 GB T4 during prefill."""
    src = (ROOT / "colab" / "external_gate.py").read_text(encoding="utf-8")
    assert 'GEN_DEVICE_MAP = os.environ.get("GEN_DEVICE_MAP", "auto")' in src
    assert src.count('device_map="auto"') == 1
    assert 'GEN_DEVICE_MAP.lower() == "auto" and torch.cuda.device_count() > 1' in src
    assert 'gen_dev = gen_model.device' in src
    assert src.index('gen_dev = gen_model.device') < src.index('.to(gen_dev)')
    assert 'find_spec("accelerate")' in src, "a missing accelerate must fall back to one card"

@needs_artifacts
def replay():
    """Re-score the frozen gate with the shipped fusion and compare it to the report."""
    import numpy as np
    from sklearn.metrics import roc_auc_score

    from gradienttrace.hybrid import HybridScorer

    report = _load_report()
    rows = _gate_rows()
    scorer = HybridScorer(report["model"], str(FUSION_DIR), device="cpu", batch_size=16)
    scores = scorer.score([row["text"] for row in rows])["fused"]
    labels = np.array([int(row["label"]) for row in rows])
    failures = []
    for name in ("news", "reviews", "pooled"):
        mask = np.ones(len(rows), dtype=bool) if name == "pooled" else np.array([
            row["genre"] == name for row in rows
        ])
        y, p = labels[mask], scores[mask]
        got = {
            "auroc": float(roc_auc_score(y, p)),
            "fpr_at_0_5": float((p[y == 0] > 0.5).mean()),
        }
        for field, value in got.items():
            want = float(report["metrics"][name][field])
            if abs(value - want) > REPLAY_TOLERANCE:
                failures.append(f"{name}.{field}: replay {value:.5f} vs report {want:.5f}")
    assert not failures, "replay disagrees with the recorded gate:\n  " + "\n  ".join(failures)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Contract tests for the gate report")
    parser.add_argument("--replay", action="store_true", help="re-score the gate (slow, needs torch)")
    parser.add_argument("--record", action="store_true", help="rewrite the fixture from the saved report")
    args = parser.parse_args(argv)

    if args.record:
        FIXTURE.parent.mkdir(parents=True, exist_ok=True)
        ids = [row["id"] for row in _gate_rows()] if GATE_JSONL.is_file() else None
        FIXTURE.write_text(json.dumps(compact(_load_report(), ids), indent=1) + "\n", encoding="utf-8")
        print(f"recorded {FIXTURE.relative_to(ROOT)}")
        return 0

    tests = [
        test_cells_are_valid_python,
        test_report_shape,
        test_report_counts_match_the_frozen_gate,
        test_fixture_matches_report,
        test_recorded_numbers_are_the_documented_ones,
    test_at_operating_point_cuts_where_the_policy_says,
    test_the_table_shows_what_the_cut_costs,
    test_the_cut_is_one_shared_threshold,
    test_the_gate_scores_the_attack_slice_at_the_same_cut,
    test_the_fused_path_survives_the_cut_table,
    test_the_fused_branch_runs_without_the_model,
    test_a_second_attack_slice_does_not_overwrite_the_first,
    test_the_generator_is_a_knob,
    test_the_essay_register_filters_the_human_half,
    test_the_long_news_register_strips_the_cnn_boilerplate,
    test_the_long_news_spec_is_the_apache_corpus,
    test_pair_truncation_matches_the_halves,
    test_a_long_register_raises_the_generation_cap,
    test_merge_attack_history_keeps_every_slice,
    test_the_gate_still_generates_the_ai_half,
    test_a_small_slice_still_pushes_its_partials,
    test_require_ai_refuses_a_report_without_ai_rows,
    test_a_7b_panel_member_shards_across_the_two_gpus,
    test_a_frozen_gate_cannot_be_relabelled_by_gen_model,
    ]
    if args.replay:
        tests.append(replay)
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print("gate report tests OK" + (" (with replay)" if args.replay else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
