"""Shared durable storage for serverless deploys — Upstash Redis over REST.

Locally everything persists to disk exactly as it always has and this module
is inert (REMOTE is False). On Vercel the filesystem is read-only, /tmp is
per-instance scratch, and requests land on different instances — so run
state, guardrails, the paper corpus, and the arXiv query cache go through
Redis when UPSTASH_REDIS_REST_URL/TOKEN are configured (the Vercel Marketplace
integration sets them automatically).

Raw REST via requests, matching llm.py's no-SDK style. Values are strings;
binary payloads are base64'd by callers. Free-tier request cap is ~1MB, so
callers chunk anything that could grow (see corpus.py).
"""

import json

import requests

from .config import REDIS_TOKEN, REDIS_URL, STORAGE_BACKEND

REMOTE = STORAGE_BACKEND == "redis" and bool(REDIS_URL and REDIS_TOKEN)

_session = requests.Session()
if REMOTE:
    _session.headers["Authorization"] = f"Bearer {REDIS_TOKEN}"


class StorageError(RuntimeError):
    pass


def _cmd(*args) -> object:
    """Run one Redis command; returns its result field."""
    try:
        r = _session.post(REDIS_URL, json=[str(a) for a in args], timeout=15)
        if r.status_code != 200:
            raise StorageError(f"storage {args[0]} failed: HTTP {r.status_code} {r.text[:160]}")
        body = r.json()
    except (requests.RequestException, ValueError) as exc:  # network blip, timeout, non-JSON reply
        raise StorageError(f"storage {args[0]} failed: {type(exc).__name__}: {str(exc)[:160]}") from exc
    if "error" in body:
        raise StorageError(f"storage {args[0]} failed: {body['error'][:160]}")
    return body.get("result")


def pipeline(commands: list[list]) -> list:
    """Run many commands in one round-trip; returns their results in order."""
    if not commands:
        return []
    try:
        r = _session.post(
            f"{REDIS_URL}/pipeline",
            json=[[str(a) for a in cmd] for cmd in commands],
            timeout=30,
        )
        if r.status_code != 200:
            raise StorageError(f"storage pipeline failed: HTTP {r.status_code} {r.text[:160]}")
        items = r.json()
    except (requests.RequestException, ValueError) as exc:
        raise StorageError(f"storage pipeline failed: {type(exc).__name__}: {str(exc)[:160]}") from exc
    out = []
    for item in items:
        out.append(None if "error" in item else item.get("result"))
    return out


def get(key: str) -> str | None:
    return _cmd("GET", key)


def set(key: str, value: str, ttl_seconds: int | None = None) -> None:
    if ttl_seconds:
        _cmd("SET", key, value, "EX", int(ttl_seconds))
    else:
        _cmd("SET", key, value)


def setnx_px(key: str, value: str, px: int) -> bool:
    """SET key NX PX — the pacing/locking primitive. True if we won the slot."""
    return _cmd("SET", key, value, "NX", "PX", int(px)) == "OK"


def delete(key: str) -> None:
    _cmd("DEL", key)


_DEL_IF = "if redis.call('GET', KEYS[1]) == ARGV[1] then return redis.call('DEL', KEYS[1]) else return 0 end"


def delete_if(key: str, value: str) -> bool:
    """Delete key only if it still holds value (atomic compare-and-delete, for locks)."""
    return bool(_cmd("EVAL", _DEL_IF, 1, key, value))


def incr_with_day_ttl(key: str) -> int:
    """Increment a counter that self-expires (rate limiting, per-UTC-day keys)."""
    n, _ = pipeline([["INCR", key], ["EXPIRE", key, 172800, "NX"]])
    return int(n or 0)


def get_json(key: str) -> dict | list | None:
    raw = get(key)
    if raw is None:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None


def set_json(key: str, obj) -> None:
    set(key, json.dumps(obj))


def hset_json(name: str, field: str, obj) -> None:
    _cmd("HSET", name, field, json.dumps(obj))


def hgetall_json(name: str) -> dict[str, dict]:
    flat = _cmd("HGETALL", name) or []
    out = {}
    for i in range(0, len(flat) - 1, 2):
        try:
            out[flat[i]] = json.loads(flat[i + 1])
        except json.JSONDecodeError:
            continue
    return out
