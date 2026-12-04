"""Contract tests for the hosted-detector head-to-head cell (``colab/gate_head2head.py``).

The cell is a notebook paste, so nothing imports it in normal use and a broken parse or a
changed API contract would only surface after a paid run. These tests pin the parts that must
not drift: each provider's endpoint/auth/body, its response parser, the 1%-FPR arithmetic, the
resume cache, and the rule that no key is ever printed. They need no network and no torch.

Usage::

    python tests/test_gate_head2head.py
"""

import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CELL = ROOT / "colab" / "gate_head2head.py"


def load_cell():
    spec = importlib.util.spec_from_file_location("gate_head2head", CELL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # __name__ is not __main__, so main() does not run
    return module


gh = load_cell()


def test_provider_contracts():
    assert gh.ENDPOINTS["gptzero"] == "https://api.gptzero.me/v2/predict/text"
    assert gh.ENDPOINTS["zerogpt"] == "https://api.zerogpt.com/api/detect/detectText"
    assert gh._headers("gptzero", "k")["x-api-key"] == "k"
    assert gh._headers("zerogpt", "k")["ApiKey"] == "k"
    assert gh._body("gptzero", "t") == {"document": "t"}
    assert gh._body("zerogpt", "t") == {"input_text": "t"}


def test_parse_gptzero():
    payload = {
        "version": "2026-10-07-base",
        "neatVersion": "4.1o",
        "documents": [
            {
                "class_probabilities": {"human": 0.1, "ai": 0.87, "mixed": 0.03},
                "document_classification": "AI_ONLY",
            }
        ],
    }
    score, meta = gh.parse_gptzero(payload)
    assert abs(score - 0.87) < 1e-12
    assert meta["classification"] == "AI_ONLY"
    assert meta["version"] == "2026-10-07-base"


def test_parse_gptzero_rejects_a_silent_zero():
    try:
        gh.parse_gptzero({"documents": [{"class_probabilities": {"human": 0.4}}]})
    except ValueError as exc:
        assert "class_probabilities" in str(exc)
    else:
        raise AssertionError("a payload without P(ai) must not be read as human")


def test_parse_zerogpt():
    score, meta = gh.parse_zerogpt({"data": {"fakePercentage": 87.3, "isHuman": False, "aiWords": 40}})
    assert abs(score - 0.873) < 1e-12
    assert meta["is_human"] is False
    assert meta["ai_words"] == 40


def test_parse_zerogpt_rejects_out_of_range():
    for payload in ({"data": {}}, {"data": {"fakePercentage": 140}}):
        try:
            gh.parse_zerogpt(payload)
        except ValueError:
            continue
        raise AssertionError(f"accepted a bad ZeroGPT payload: {payload}")


def test_zerogpt_credit_refusal_is_not_a_score():
    payload = {"success": False, "code": 403, "message": "Not enough credits", "data": None}
    try:
        gh.parse_zerogpt(payload)
    except gh.ProviderError as exc:
        assert exc.code == 403
        assert "credits" in exc.message
    else:
        raise AssertionError("an empty balance was read as a prediction")


def test_a_successful_envelope_still_parses():
    score, _ = gh.parse_zerogpt({"success": True, "code": 200, "data": {"fakePercentage": 12.5}})
    assert abs(score - 0.125) < 1e-12


def test_default_flags():
    assert gh.default_flag("gptzero", {"classification": "HUMAN_ONLY"}) is False
    assert gh.default_flag("gptzero", {"classification": "MIXED"}) is True
    assert gh.default_flag("gptzero", {"classification": "AI_ONLY"}) is True
    assert gh.default_flag("gptzero", {}) is None
    assert gh.default_flag("zerogpt", {"is_human": True}) is False
    assert gh.default_flag("zerogpt", {"is_human": False}) is True
    assert gh.default_flag("zerogpt", {}) is None


def test_auroc():
    y = np.array([0, 0, 1, 1])
    assert gh.auroc(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert gh.auroc(y, np.array([0.9, 0.8, 0.2, 0.1])) == 0.0
    assert gh.auroc(y, np.array([0.5, 0.5, 0.5, 0.5])) == 0.5


def test_one_percent_cut():
    human = np.arange(100, dtype=float)
    ai = np.arange(100, 200, dtype=float)
    values = gh.metrics_at_1pct(np.r_[np.zeros(100), np.ones(100)], np.r_[human, ai])
    assert values["auroc"] == 1.0
    assert values["cut"] == 99.0  # 99th percentile of 0..99, 'higher' convention
    assert values["fpr_at_cut"] == 0.01
    assert values["tpr_at_cut"] == 1.0


def test_one_percent_cut_on_overlap():
    human = np.arange(100, dtype=float)
    ai = np.arange(50, 150, dtype=float)
    values = gh.metrics_at_1pct(np.r_[np.zeros(100), np.ones(100)], np.r_[human, ai])
    assert values["cut"] == 99.0
    assert values["tpr_at_cut"] == 0.51  # AI scores 99..149 clear the cut


def test_limit_balances_labels_and_registers():
    rows = []
    for genre in ("news", "reviews"):
        for label in (0, 1):
            for index in range(3):
                rows.append({"id": f"{genre}-{label}-{index}", "genre": genre, "label": label, "text": "x"})
    kept = gh.select_rows(rows, 2)
    counts = {}
    for row in kept:
        counts[(row["genre"], row["label"])] = counts.get((row["genre"], row["label"]), 0) + 1
    assert set(counts.values()) == {2}
    assert len(kept) == 8


def test_summarise_survives_partial_coverage():
    rows = [
        {"id": "a", "genre": "news", "label": 0, "text": "h"},
        {"id": "b", "genre": "news", "label": 1, "text": "a"},
        {"id": "c", "genre": "news", "label": 0, "text": "h"},
        {"id": "d", "genre": "news", "label": 1, "text": "a"},
    ]
    records = [
        {"id": "a", "score": 0.1, "flag": False},
        {"id": "b", "score": 0.9, "flag": True},
        {"id": "c", "score": 0.2, "flag": False},
    ]
    summary = gh.summarise(rows, records)
    assert summary["n_rows"] == 4 and summary["n_scored"] == 3 and summary["n_failed"] == 1
    assert summary["metrics"]["pooled"]["n_ai"] == 1
    assert summary["default_decision"]["tpr_at_default"] == 1.0


def test_summarise_reports_the_pooled_and_each_register():
    rows, records = [], []
    for genre in ("news", "reviews"):
        for label in (0, 1):
            for index in range(20):
                row_id = f"{genre}-{label}-{index}"
                rows.append({"id": row_id, "genre": genre, "label": label, "text": "x"})
                score = 0.1 + 0.01 * index if label == 0 else 0.8 + 0.01 * index
                records.append({"id": row_id, "score": score, "flag": label == 1})
    summary = gh.summarise(rows, records)
    assert summary["n_scored"] == 80
    assert set(summary["metrics"]) == {"pooled", "news", "reviews"}
    pooled = summary["metrics"]["pooled"]
    assert pooled["n_human"] == pooled["n_ai"] == 40
    assert pooled["auroc"] == 1.0
    assert pooled["tpr_at_cut"] == 1.0
    assert pooled["fpr_at_cut"] <= 0.05  # 40 humans make the 1% point coarse
    assert summary["default_decision"]["fpr_at_default"] == 0.0


def test_cache_roundtrip_dedupes():
    with tempfile.TemporaryDirectory() as tmp:
        previous = os.getcwd()
        os.chdir(tmp)
        try:
            gh.save_cache("zerogpt", [{"id": "a", "score": 0.2}, {"id": "a", "score": 0.4}])
            loaded = gh.load_cache("zerogpt")
            assert [record["score"] for record in loaded] == [0.4]
        finally:
            os.chdir(previous)


def test_mock_mode_never_pushes():
    was = gh.MOCK
    gh.MOCK = True
    try:
        assert gh.push_file(Path("does-not-exist.jsonl")) is False
    finally:
        gh.MOCK = was


def test_no_key_is_printed_or_written():
    source = CELL.read_text(encoding="utf-8")
    assert "print(token" not in source and "print(key" not in source
    assert 'log(f"{provider}: key present (value not printed)")' in source
    assert "HF_TOKEN present (value not printed)" in source


def test_cell_is_a_paste_cell_not_an_import_side_effect():
    source = CELL.read_text(encoding="utf-8")
    assert source.rstrip().endswith('if __name__ == "__main__":\n    main()')
    assert 'os.environ.get("H2H_MOCK", "0") == "1"' in source
    assert 'os.environ.get("H2H_LIMIT_PER_GENRE", "0")' in source
    assert "MOCK or not PUSH" in source
    assert "preflight(provider, keys[provider])" in source
    assert "FATAL_CODES" in source


def main():
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_") and callable(value)]
    for test in tests:
        test()
        print(f"  {test.__name__} OK")
    print(f"head2head tests OK ({len(tests)} tests)")


if __name__ == "__main__":
    main()
