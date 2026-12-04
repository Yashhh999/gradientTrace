"""Contract tests for the percentage web UI: formatting, routing, and the cut boundary."""

import importlib.util
import json
import pathlib
import threading
import urllib.request
from http.server import ThreadingHTTPServer

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("gt_web", ROOT / "web" / "server.py")
web = importlib.util.module_from_spec(spec)
spec.loader.exec_module(web)

CUT = 0.8809608438437703


class FakeScorer:
    """Stands in for HybridScorer so these tests need no model and no network."""

    max_length = 512

    def __init__(self, fused=CUT, detector=0.5, threshold=CUT, tokens=40):
        self.fused = fused
        self.detector = detector
        self.threshold = threshold
        self.tokens = tokens

    def score(self, texts):
        n = len(texts)
        return {
            "fused": [self.fused] * n,
            "detector": [self.detector] * n,
            "threshold": self.threshold,
            "flagged": [self.fused >= self.threshold] * n,
        }

    def tokenizer(self, text, truncation=False):
        return {"input_ids": [0] * self.tokens}


def test_pct_is_the_fraction_times_hundred():
    assert web.pct(CUT) == 88.1, web.pct(CUT)
    assert web.pct(0.5) == 50.0
    assert web.pct(0.8348) == 83.48
    assert web.pct(0.99999) == 100.0


def test_payload_reports_both_scores_as_percentages():
    out = web.payload(FakeScorer(fused=0.2289, detector=0.8348), "some words here")
    assert out["fused_pct"] == 22.89, out
    assert out["detector_pct"] == 83.48, out
    assert out["threshold_pct"] == 88.1, out
    assert out["words"] == 3, out
    assert out["flagged"] is False, out


def test_the_cut_is_the_same_comparison_as_the_gate():
    # Exactly at the threshold is flagged, one tick below is not: the server must not
    # round the comparison through the displayed percentage.
    at = web.payload(FakeScorer(fused=CUT), "text")
    below = web.payload(FakeScorer(fused=CUT - 1e-6), "text")
    assert at["flagged"] is True, at
    assert below["flagged"] is False, below
    assert at["fused_pct"] == below["fused_pct"] == 88.1, (at, below)


def test_long_text_is_marked_as_chunked():
    short = web.payload(FakeScorer(tokens=40), "text")
    exact = web.payload(FakeScorer(tokens=512), "text")
    long = web.payload(FakeScorer(tokens=513), "text")
    assert short["chunked"] is False, short
    assert exact["chunked"] is False, exact
    assert long["chunked"] is True, long


def test_long_form_is_shown_without_a_verdict():
    short = web.payload(FakeScorer(), "word " * web.CALIBRATED_MAX_WORDS)
    long = web.payload(FakeScorer(), "word " * (web.CALIBRATED_MAX_WORDS + 1))
    assert short["long_form"] is False and short["flag_reliable"] is True, short
    assert long["long_form"] is True and long["flag_reliable"] is False, long
    assert "59" in long["note"], long


def test_empty_text_is_refused():
    try:
        web.payload(FakeScorer(), "   \n  ")
    except ValueError as exc:
        assert "text" in str(exc).lower(), exc
    else:
        raise AssertionError("empty text should raise ValueError")


def test_overlong_text_is_refused_not_silently_cut():
    long_text = "x" * (web.MAX_CHARS + 1)
    app = web.App(FakeScorer())
    server = ThreadingHTTPServer(("127.0.0.1", 0), web.make_handler(app))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = "http://127.0.0.1:%d" % server.server_address[1]
    try:
        req = urllib.request.Request(base + "/api/score", data=json.dumps({"text": long_text}).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        try:
            urllib.request.urlopen(req, timeout=10)
        except urllib.error.HTTPError as exc:
            assert exc.code == 400, exc.code
            assert "limit" in json.loads(exc.read())["error"], "error should name the limit"
        else:
            raise AssertionError("overlong text should be a 400")
    finally:
        server.shutdown()
        server.server_close()


def test_a_local_fusion_dir_resolves_to_itself():
    assert web.resolve_fusion_dir(str(ROOT / "web")) == str(ROOT / "web")


def test_the_page_loads_and_scores_over_http():
    app = web.App(FakeScorer(fused=0.95, detector=0.9))
    server = ThreadingHTTPServer(("127.0.0.1", 0), web.make_handler(app))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = "http://127.0.0.1:%d" % server.server_address[1]
    try:
        page = urllib.request.urlopen(base + "/", timeout=10).read().decode()
        assert "gradientTrace" in page and "/api/score" in page, page[:200]
        health = json.loads(urllib.request.urlopen(base + "/api/health", timeout=10).read())
        assert health["ok"] is True, health
        assert health["threshold_pct"] == 88.1, health
        req = urllib.request.Request(base + "/api/score", data=json.dumps({"text": "hello there"}).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        body = json.loads(urllib.request.urlopen(req, timeout=60).read())
        assert body["fused_pct"] == 95.0 and body["flagged"] is True, body
        empty = urllib.request.Request(base + "/api/score", data=b"{\"text\": \"\"}",
                                       headers={"Content-Type": "application/json"}, method="POST")
        try:
            urllib.request.urlopen(empty, timeout=10)
        except urllib.error.HTTPError as exc:
            assert exc.code == 400, exc.code
        else:
            raise AssertionError("empty text should be a 400")
    finally:
        server.shutdown()
        server.server_close()


def main():
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("web app tests OK")


if __name__ == "__main__":
    main()