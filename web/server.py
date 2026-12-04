"""Percentage-based web UI for the gradientTrace detector and the shipped fusion.

Serves one page: paste a passage, score it with the released detector plus the
published stylometric fusion, and read both scores as percentages against the
deployed decision cut. Stdlib only, so it runs wherever the model runs.

    python web/server.py --port 8000

Environment: DETECTOR_ID (Hub repo or local dir), FUSION_DIR (local dir or
owner/name[/subfolder]), CALIBRATED_MAX_WORDS (default 200; longer passages get no
verdict), PORT.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
INDEX = HERE / "index.html"
ROOT = HERE.parent

# Running `python web/server.py` puts web/ on sys.path, not the repo root; the
# package next to this directory must win over anything else with that name.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DETECTOR_ID = os.environ.get("DETECTOR_ID", "Yashhh999/gradientTrace-v2-pilot")
FUSION_DIR = os.environ.get("FUSION_DIR") or DETECTOR_ID + "/fusions/stylo-ext"
MAX_CHARS = 60_000
# The fusion was fitted on ~40-word news and ~130-word reviews. Two independent banks of human
# essays showed the shipped cut flagging 59-62% of them, so long passages get no verdict.
CALIBRATED_MAX_WORDS = int(os.environ.get("CALIBRATED_MAX_WORDS", "200"))
LONG_FORM_NOTE = (
    f"Longer than {CALIBRATED_MAX_WORDS} words: beyond the register the fusion was fitted on. "
    "On two independent banks of human essays the shipped cut flagged 59-62% of real human "
    "writing (AGENTS.md 7.5), so these percentages are for inspection and the flag is not a "
    "verdict."
)


def resolve_fusion_dir(value: str) -> str:
    """Return a local fusion directory, resolving owner/name[/subfolder] via the Hub."""
    if os.path.isdir(value):
        return value
    from huggingface_hub import snapshot_download

    parts = value.strip("/").split("/")
    if len(parts) < 2:
        raise SystemExit(f"fusion dir {value!r} is neither a directory nor owner/name[/subfolder]")
    repo, sub = "/".join(parts[:2]), "/".join(parts[2:])
    local = snapshot_download(repo, allow_patterns=[sub + "/*"] if sub else None)
    return os.path.join(local, sub) if sub else local


def pct(value) -> float:
    """Fraction -> percentage, two decimals. The cut is the same number times 100."""
    return round(float(value) * 100.0, 2)


def payload(scorer, text: str) -> dict:
    """Score one passage and return the page's numbers."""
    if not text.strip():
        raise ValueError("paste some text first")
    out = scorer.score([text])
    fused = float(out["fused"][0])
    detector = float(out["detector"][0])
    threshold = float(out["threshold"])
    tokens = len(scorer.tokenizer(text, truncation=False)["input_ids"])
    max_length = int(getattr(scorer, "max_length", 512))
    words = len(text.split())
    long_form = words > CALIBRATED_MAX_WORDS
    return {
        "words": words,
        "tokens": tokens,
        "chunked": tokens > max_length,
        "detector_pct": pct(detector),
        "fused_pct": pct(fused),
        "threshold_pct": pct(threshold),
        "flagged": bool(fused >= threshold),
        "long_form": long_form,
        "flag_reliable": not long_form,
        "note": LONG_FORM_NOTE if long_form else None,
    }


class App:
    """One scorer, one lock: torch CPU inference is cheap, just not reentrant here."""

    def __init__(self, scorer):
        self.scorer = scorer
        self.lock = threading.Lock()

    def score(self, text: str) -> dict:
        with self.lock:
            return payload(self.scorer, text)

    def threshold_pct(self):
        """The decision cut, so the page can draw it before anything is scored."""
        fusion = getattr(self.scorer, "fusion", None)
        value = getattr(fusion, "threshold", None)
        if value is None:
            value = getattr(self.scorer, "threshold", None)
        return pct(value) if value is not None else None


def build_scorer():
    from gradienttrace.hybrid import HybridScorer

    return HybridScorer(DETECTOR_ID, resolve_fusion_dir(FUSION_DIR))


def make_handler(app):
    class Handler(BaseHTTPRequestHandler):
        server_version = "gradientTrace/1.0"

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                self._send(200, INDEX.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/health":
                body = json.dumps(
                    {
                        "ok": True,
                        "detector": DETECTOR_ID,
                        "threshold_pct": app.threshold_pct(),
                        "calibrated_max_words": CALIBRATED_MAX_WORDS,
                    }
                )
                self._send(200, body.encode(), "application/json")
            else:
                self._send(404, b"not found", "text/plain; charset=utf-8")

        def do_POST(self) -> None:
            if self.path != "/api/score":
                self._send(404, b"not found", "text/plain; charset=utf-8")
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
                if length > MAX_CHARS * 8:
                    self._send(413, b"payload too large", "text/plain; charset=utf-8")
                    return
                body = json.loads(self.rfile.read(length) or b"{}")
                text = str(body.get("text") or "")
                if len(text) > MAX_CHARS:
                    raise ValueError(f"text is {len(text):,} characters; the limit is {MAX_CHARS:,}")
                result = app.score(text)
            except ValueError as exc:
                self._send(400, json.dumps({"error": str(exc)}).encode(), "application/json")
                return
            except Exception as exc:  # noqa: BLE001 - surface the failure to the page
                message = type(exc).__name__ + ": " + str(exc)
                self._send(500, json.dumps({"error": message}).encode(), "application/json")
                return
            self._send(200, json.dumps(result).encode(), "application/json")

        def log_message(self, fmt: str, *args) -> None:
            sys.stderr.write("[web] " + (fmt % args) + "\n")

    return Handler


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Percentage web UI for gradientTrace")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    args = parser.parse_args(argv)
    print(f"loading detector {DETECTOR_ID} ...", flush=True)
    app = App(build_scorer())
    server = ThreadingHTTPServer((args.host, args.port), make_handler(app))
    print(f"serving http://{args.host}:{args.port}/  (ctrl-c to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
