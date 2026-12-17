"""Check whether the links in rsi3b drafts exist.

Reads the final draft for each (idea, arm) in eval/results/rsi3b.jsonl (pilot
records excluded), pulls every http(s) URL out of the proposal text, requests
each unique URL once, and writes eval/results/rsi3b_links.json.

A URL is dead when the server answers 404 or 410 (after following redirects).
2xx and 3xx count as alive. Everything else (401, 403, 429, 5xx, timeouts, DNS
or TLS errors) counts as unknown and is reported apart, never as dead. So the
dead counts are a lower bound.

Usage: .venv/bin/python eval/check_links.py [--workers 8] [--timeout 15]
"""
import argparse
import ast
import concurrent.futures as cf
import datetime as dt
import json
import re
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "results" / "rsi3b.jsonl"
OUT = ROOT / "results" / "rsi3b_links.json"
URL_RE = re.compile(r"https?://[^\s<>\"'`\)\]\}|,;]+")
TRAIL = ".:!?*_"
DEAD = {404, 410}
UA = "Mozilla/5.0 (link-check for a research evaluation)"


def proposal_text(rec):
    p = rec.get("proposal")
    if isinstance(p, str):
        try:
            p = ast.literal_eval(p)
        except Exception:
            return p
    if isinstance(p, dict):
        return "\n".join(str(v) for v in p.values())
    return str(p or "")


def final_drafts():
    drafts = {}
    for line in SRC.open():
        r = json.loads(line)
        if r.get("kind") != "draft" or str(r.get("key", "")).startswith("pilot"):
            continue
        drafts[(r["idea"], r["arm"])] = r  # later records (redrafts) win
    return drafts


def urls_in(text):
    out = []
    for u in URL_RE.findall(text):
        u = u.rstrip(TRAIL)
        if u not in out:
            out.append(u)
    return out


def check(url, timeout):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "*/*"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, "ok"
    except urllib.error.HTTPError as e:
        return e.code, "http_error"
    except Exception as e:  # DNS, TLS, timeout, refused
        return 0, type(e).__name__


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=15)
    a = ap.parse_args()

    drafts = final_drafts()
    per_draft = {k: urls_in(proposal_text(r)) for k, r in drafts.items()}
    uniq = sorted({u for us in per_draft.values() for u in us})
    status = {}
    with cf.ThreadPoolExecutor(a.workers) as ex:
        for u, res in zip(uniq, ex.map(lambda u: check(u, a.timeout), uniq)):
            status[u] = res

    def cls(code):
        if code in DEAD:
            return "dead"
        if 200 <= code < 400:
            return "alive"
        return "unknown"

    arms = {}
    for arm in ("none", "rules"):
        keys = [k for k in per_draft if k[1] == arm]
        urls = [(k, u) for k in keys for u in per_draft[k]]
        dead_drafts = sorted({k[0] for k, u in urls if cls(status[u][0]) == "dead"})
        gh = [(k, u) for k, u in urls if "github.com" in u]
        arms[arm] = {
            "drafts": len(keys),
            "drafts_with_any_url": len({k for k, _ in urls}),
            "url_mentions": len(urls),
            "url_mentions_by_class": {c: sum(cls(status[u][0]) == c for _, u in urls) for c in ("alive", "dead", "unknown")},
            "drafts_with_a_dead_url": len(dead_drafts),
            "github_mentions": len(gh),
            "github_mentions_dead": sum(cls(status[u][0]) == "dead" for _, u in gh),
            "drafts_with_a_dead_github_url": len({k[0] for k, u in gh if cls(status[u][0]) == "dead"}),
            "ideas_with_a_dead_url": dead_drafts,
        }

    out = {
        "source": "eval/results/rsi3b.jsonl (final draft per idea and arm; pilot records excluded)",
        "script": "eval/check_links.py",
        "checked_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "dead_definition": "HTTP 404 or 410 after following redirects. 2xx/3xx = alive. "
                           "401/403/429/5xx, timeouts, DNS and TLS errors = unknown, never dead. Dead counts are a lower bound.",
        "request": {"method": "GET", "timeout_s": a.timeout, "user_agent": UA, "one_request_per_unique_url": True},
        "unique_urls_checked": len(uniq),
        "unique_urls_by_class": {c: sum(cls(s[0]) == c for s in status.values()) for c in ("alive", "dead", "unknown")},
        "arms": arms,
        "urls": [{"url": u, "status": status[u][0], "class": cls(status[u][0]), "note": status[u][1]} for u in uniq],
    }
    OUT.write_text(json.dumps(out, indent=1))
    for arm, v in arms.items():
        print(arm, {k: v[k] for k in v if k != "ideas_with_a_dead_url"})
    print("unique", out["unique_urls_checked"], out["unique_urls_by_class"])


if __name__ == "__main__":
    main()
