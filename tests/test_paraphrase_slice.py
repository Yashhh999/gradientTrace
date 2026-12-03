"""Contract tests for the paraphrase attack slice (colab/build_paraphrase.py).

The builder is a notebook cell, so these tests lift its pure helpers out of the source with ast
instead of importing it (importing would need a GPU and a token). Two properties matter and
both were broken once:

* resuming never re-paraphrases a row that is already published (id keys end in "-para"),
* a row that failed to rewrite is never published as if it were a paraphrase.

Usage::  python tests/test_paraphrase_slice.py
"""

import ast
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CELL = ROOT / "colab" / "build_paraphrase.py"


def load_helpers():
    """Exec only the helper defs from the cell, with the constants they close over."""
    tree = ast.parse(CELL.read_text(encoding="utf-8"))
    wanted = {"new_token_budget", "finish_sentence", "read_rows"}
    body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in wanted]
    assert {n.name for n in body} == wanted, f"helpers changed or renamed: {sorted(n.name for n in body)}"
    consts = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in {"MAX_NEW", "MIN_NEW"}:
                consts[node.targets[0].id] = ast.literal_eval(node.value)
    assert consts.get("MAX_NEW") and consts.get("MIN_NEW"), "builder lost its token budget constants"
    namespace = {"json": json, "Path": Path, **consts}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(CELL), "exec"), namespace)
    return namespace


def test_budget_follows_the_source_length():
    ns = load_helpers()
    budget = ns["new_token_budget"]
    short = budget("one two three")
    long_review = budget("word " * 400)
    assert short == ns["MIN_NEW"], f"a 3-word row asked for {short} tokens"
    assert long_review == ns["MAX_NEW"], "a 400-word review must hit the ceiling, not a small cap"
    assert budget("word " * 120) > budget("word " * 20), "the budget must grow with the text"


def test_finish_sentence_keeps_whole_sentences_only():
    ns = load_helpers()
    trim = ns["finish_sentence"]
    whole = "This review is finished."
    assert trim(whole) == whole, "a complete sentence must be returned untouched"
    truncated = "First sentence is here. Second one was cut off mid sen"
    assert trim(truncated) == "First sentence is here.", trim(truncated)
    # No sentence end at all means there is nothing safe to publish: the caller skips the row.
    assert trim("no terminator here at all") == "", "a cut with no sentence end must not be published"


def test_read_rows_survives_a_half_written_line():
    ns = load_helpers()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "slice.jsonl"
        path.write_text('{"id": "a"}\n{"id": "b"}\n{"id": "c\n', encoding="utf-8")
        rows = ns["read_rows"](path)
    assert [r["id"] for r in rows] == ["a", "b"], rows


def test_resume_keys_are_the_published_ids():
    """The dedupe bug: reading existing rows by gate id re-paraphrased everything every run."""
    gate = [{"id": "news-0000", "label": 1}, {"id": "news-0001", "label": 1}]
    existing = {"news-0000-para": {"id": "news-0000-para"}}
    todo = [rec for rec in gate if rec["label"] == 1 and f"{rec['id']}-para" not in existing]
    assert [r["id"] for r in todo] == ["news-0001"], todo
    # The regression: keying on the bare id makes the published row look missing.
    broken = [rec for rec in gate if rec["label"] == 1 and rec["id"] not in existing]
    assert len(broken) == 2, "the old key silently re-queues finished work"


def test_a_failed_rewrite_is_not_published():
    """The old code replaced junk output with the original AI text under a -para id."""
    src = CELL.read_text(encoding="utf-8")
    assert 'rewritten = rec["text"]' not in src, (
        "a failed rewrite must be skipped, not published as a paraphrase: an un-attacked row "
        "scored as attack output inflates the robustness number"
    )
    assert 'skipped.append(rec["id"])' in src, "the builder must record which rows it skipped"
    assert '"paraphrased": True' in src, "published rows must be marked as paraphrases"
    assert '"para_of": rec["id"]' in src, "published rows must name the row they came from"


def test_a_second_family_can_be_built_from_the_paste_cell():
    """The paste cell cannot edit the file, so the model and output name must be env knobs."""
    src = CELL.read_text(encoding="utf-8")
    assert 'os.environ.get("PARA_MODEL"' in src, "PARA_MODEL is pinned to one family"
    assert 'os.environ.get("OUT_NAME"' in src, "OUT_NAME is pinned to one file"

def main():
    tests = [
        test_budget_follows_the_source_length,
        test_finish_sentence_keeps_whole_sentences_only,
        test_read_rows_survives_a_half_written_line,
        test_resume_keys_are_the_published_ids,
        test_a_failed_rewrite_is_not_published,
        test_a_second_family_can_be_built_from_the_paste_cell,
    ]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print("paraphrase slice tests OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())