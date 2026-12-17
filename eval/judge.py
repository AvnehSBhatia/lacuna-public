"""Human check: judge whether the paper the prior-work check named already does the idea.

Serves eval/judge_page.html on localhost and opens it in the browser. One item per screen,
one key per answer, and every answer is appended to a JSONL file the moment it is given,
so closing the tab loses nothing and a rerun resumes at the first unanswered item.

  .venv/bin/python eval/build_judge_items.py      # once, and again when more results land
  .venv/bin/python eval/judge.py                  # the author -> eval/results/human_judgments.jsonl
  .venv/bin/python eval/judge.py --judge sahil    # a second judge -> human_judgments.sahil.jsonl

Keys: 1 yes (same problem and core approach), 2 partly, 3 no, S skip/unsure,
Backspace previous item, Right arrow next item without answering.
The judge's name can also be typed on the start screen. Only the idea, the paper's title,
venue, year and abstract reach the page; the system's label and the item's category do not.
"""

import argparse
import json
import os
import re
import threading
import webbrowser
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

EVAL = Path(__file__).resolve().parent
ITEMS = EVAL / "data" / "judge_items.jsonl"
RESULTS = EVAL / "results"
PAGE = EVAL / "judge_page.html"
ANSWERS = {"1": "yes", "2": "partly", "3": "no", "s": "skip"}

_lock = threading.Lock()


def judge_slug(name):
    return re.sub(r"[^a-z0-9_-]+", "-", (name or "").strip().lower()).strip("-")[:40]


def judgments_path(name):
    slug = judge_slug(name)
    return RESULTS / (f"human_judgments.{slug}.jsonl" if slug else "human_judgments.jsonl")


def load_items(path=ITEMS):
    items = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    # Only what the judge should see: no label, stratum, set, source flag or paper id.
    return [{"id": it["id"], "idea": it["idea"],
             "paper": {k: it["paper"].get(k) for k in ("title", "abstract", "venue", "year")}} for it in items]


def load_answers(name):
    """Latest answer per item for this judge (later lines override earlier ones)."""
    f = judgments_path(name)
    out = {}
    if f.exists():
        for line in f.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                out[r["item_id"]] = r["answer"]
            except (ValueError, KeyError):
                continue
    return out


def append_answer(name, rec):
    f = judgments_path(name)
    f.parent.mkdir(parents=True, exist_ok=True)
    with _lock, open(f, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    return f


def make_handler(items, default_judge):
    ids = {it["id"] for it in items}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):  # keep the terminal quiet
            pass

        def _send(self, code, body, ctype="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype + "; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if u.path in ("/", "/index.html"):
                return self._send(200, PAGE.read_bytes(), "text/html")
            if u.path == "/api/state":
                name = q.get("judge", [default_judge])[0]
                return self._send(200, {"judge": judge_slug(name), "file": judgments_path(name).name,
                                        "default_judge": judge_slug(default_judge),
                                        "items": items, "answers": load_answers(name)})
            self._send(404, {"error": "not found"})

        def do_POST(self):
            if urlparse(self.path).path != "/api/answer":
                return self._send(404, {"error": "not found"})
            # Same-origin only: a page on another site must not write judgments.
            origin = self.headers.get("Origin")
            if origin and urlparse(origin).netloc != self.headers.get("Host"):
                return self._send(403, {"error": "cross-origin"})
            try:
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(min(n, 65536)) or b"{}")
            except ValueError:
                return self._send(400, {"error": "bad json"})
            item_id, key = body.get("item_id"), str(body.get("key", "")).lower()
            if item_id not in ids or key not in ANSWERS:
                return self._send(400, {"error": "unknown item or key"})
            name = body.get("judge") or ""
            rec = {"item_id": item_id, "answer": ANSWERS[key], "key": key, "judge": judge_slug(name) or "author",
                   "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   "seconds": round(float(body.get("seconds") or 0), 1)}
            f = append_answer(name, rec)
            self._send(200, {"ok": True, "file": f.name})

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--judge", default="", help="judge name (blank = the author, human_judgments.jsonl)")
    ap.add_argument("--items", default=str(ITEMS))
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    if not Path(args.items).exists():
        raise SystemExit(f"{args.items} not found; run eval/build_judge_items.py first")
    items = load_items(args.items)
    handler = make_handler(items, args.judge)
    try:
        srv = ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    except OSError:
        srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)  # port busy: take any free one
    url = f"http://127.0.0.1:{srv.server_address[1]}/"
    if judge_slug(args.judge):
        url += "?judge=" + judge_slug(args.judge)
    done = len(load_answers(args.judge))
    print(f"{len(items)} items, {done} already answered -> {judgments_path(args.judge)}")
    print(f"open {url}  (Ctrl-C to stop; answers are saved as you go)", flush=True)
    if not args.no_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
