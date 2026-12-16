"""Beta telemetry: the event stream the beta exists to collect.

Every stage timing, every human correction (edited angles, struck papers,
rewritten directions, the one direction picked out of ~100), and every pasted
review is appended as one JSON event. Run states in storage already hold the
full artifacts; this stream holds the *behavior* around them — together they
are the training set.

Events land in a day-keyed Redis list (30-day TTL) when storage is remote,
or in telemetry/events-YYYYMMDD.jsonl locally. Writes are best-effort and
must never fail or slow a user request beyond one RPUSH.

Export: GET /api/t/export?day=YYYYMMDD&token=<LACUNA_ADMIN_TOKEN>.
"""

import hashlib
import json
import threading
import time
from datetime import datetime, timezone

from . import storage
from .config import ADMIN_TOKEN, TELEMETRY, WRITE_BASE

_local_lock = threading.Lock()


def _day() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d")


def ip_hash(ip: str) -> str:
    """Stable pseudonym for an IP: good enough to count distinct users and
    sessions without storing addresses themselves."""
    return hashlib.sha1(f"{ip}|{ADMIN_TOKEN or 'lacuna'}".encode()).hexdigest()[:12]


# Redis command budget: EXPIRE only accompanies the first write of each UTC
# day per process, and multi-event writes collapse into ONE RPUSH (it's
# variadic) — a 25-event beacon flush costs 1 command, not 50.
_expired_day: str | None = None


def _write(rows: list[dict]) -> None:
    lines = [json.dumps(r, default=str)[:8000] for r in rows]
    if storage.REMOTE:
        global _expired_day
        day = _day()
        cmds = [["RPUSH", f"t:{day}", *lines]]
        if _expired_day != day:
            cmds.append(["EXPIRE", f"t:{day}", 30 * 86400, "NX"])
        storage.pipeline(cmds)
        _expired_day = day
    else:
        path = WRITE_BASE / "telemetry"
        path.mkdir(parents=True, exist_ok=True)
        with _local_lock, open(path / f"events-{_day()}.jsonl", "a") as fh:
            fh.write("".join(line + "\n" for line in lines))


def _row(event: str, run_id: str | None, props: dict) -> dict:
    return {"e": event, "at": round(time.time(), 3),
            **({"run": run_id} if run_id else {}), **props}


def track(event: str, run_id: str | None = None, **props) -> None:
    if not TELEMETRY:
        return
    try:
        _write([_row(event, run_id, props)])
    except Exception:
        pass  # telemetry must never break the product


def track_many(rows: list[tuple[str, dict]]) -> None:
    """Batch ingest (the client beacon): one storage write for all events."""
    if not TELEMETRY or not rows:
        return
    try:
        _write([_row(e, None, props) for e, props in rows])
    except Exception:
        pass


def export(day: str, start: int = 0, count: int = 5000) -> list[dict]:
    out: list[dict] = []
    try:
        if storage.REMOTE:
            rows = storage._cmd("LRANGE", f"t:{day}", start, start + count - 1) or []
        else:
            f = WRITE_BASE / "telemetry" / f"events-{day}.jsonl"
            rows = f.read_text().splitlines()[start : start + count] if f.exists() else []
        for r in rows:
            try:
                out.append(json.loads(r))
            except json.JSONDecodeError:
                continue
    except Exception:
        pass
    return out
