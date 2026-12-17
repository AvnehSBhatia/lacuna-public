"""Learned proposal guardrails: the feedback loop made persistent.

When a user pastes an external review of a generated proposal, the pipeline
distills its *generalizable* failure modes (no domain nouns — a battery review
should improve an aerodynamics proposal) into one-sentence rules stored here.
Every future draft_proposal and skeptical-review pass injects these rules, so
each review permanently raises the floor for all runs.

The store is a JSON list of {"name", "rule", "learned_from"} at
config.GUARDRAILS_PATH, written atomically. It is global, not per-run: rules
are cross-domain by construction, so scoping them to a run would waste them.
"""

import json
import math
import threading
import uuid
from datetime import datetime, timezone
from typing import Callable

from . import storage
from .config import (
    GUARDRAILS_CONSOLIDATE,
    GUARDRAILS_MAX,
    GUARDRAILS_MERGE_TO,
    GUARDRAILS_PATH,
    GUARDRAILS_SEED,
)

RULE_MAX_CHARS = 400  # per-rule length limit (truncation in _add_locked, rejection in merges)
MERGE_MAX_COVERS = 4  # one merged rule may replace at most this many old rules (no collapse)
_REMOTE_LOCK = "guardrails:merge-lock"
# A little past Vercel's 300 s function limit (DEPLOY.md): a killed instance never runs its
# unlock, so a longer lock would block other merges for nothing. An expired lock costs a
# duplicate merge call, not data (the store is re-read before saving).
_REMOTE_LOCK_MS = 330_000
_BACKUP_TTL_S = 90 * 86400

# add/remove are read-modify-write on one store; concurrent review ingestions
# (parallel picks, two browser tabs) must not drop each other's rules.
_lock = threading.Lock()


def _valid(data) -> list[dict]:
    if not isinstance(data, list):
        return []
    return [
        g for g in data
        if isinstance(g, dict) and str(g.get("name", "")).strip() and str(g.get("rule", "")).strip()
    ]


def load() -> list[dict]:
    """The stored rules, for readers. If the store cannot be read: [] for the shared
    store, the committed seed for an unreadable local file (as before)."""
    try:
        return _load_strict()
    except storage.StorageError:
        return [] if storage.REMOTE else _seed()


def _load_strict() -> list[dict]:
    """Like load(), but a failed read of the shared store raises StorageError.
    Writers use this: saving after a failed read would wipe the store."""
    if storage.REMOTE:
        data = storage.get_json("guardrails")
        rules_ = _valid(data)
        if rules_:
            return rules_
        if data is None and storage.get("guardrails") is not None:
            raise storage.StorageError("the stored rule list is not valid JSON; not seeding over it")
        # Fresh deployment: seed the shared store with the rules already
        # learned locally (committed as guardrails.seed.json) so the public
        # beta starts with the full library instead of an empty one.
        seeded = _seed()
        if seeded:
            try:
                storage.set_json("guardrails", seeded)
            except storage.StorageError:
                pass
        return seeded
    try:
        data = json.loads(GUARDRAILS_PATH.read_text())
    except FileNotFoundError:
        return _seed()
    except (json.JSONDecodeError, OSError) as exc:
        raise storage.StorageError(f"cannot read {GUARDRAILS_PATH.name}: {exc}") from exc
    return _valid(data)


def _seed() -> list[dict]:
    try:
        return _valid(json.loads(GUARDRAILS_SEED.read_text()))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return []


def rules() -> list[str]:
    return [g["rule"] for g in load()]


def add(
    new: list[dict],
    learned_from: str = "",
    *,
    consolidate: Callable[[list[dict], int], list[dict]] | None = None,
    on_event: Callable[[str, str], None] | None = None,
) -> tuple[list[dict], list[dict]]:
    """Merge new guardrails into the store by name. Returns (all, actually_added).

    Without `consolidate` (or with LACUNA_GUARDRAILS_CONSOLIDATE off) this is the
    hard cap: rules past GUARDRAILS_MAX are dropped. With it, a batch that would
    push the store past the cap is folded in by consolidation instead: the
    callable gets (old + new rules, target size) and returns merged rules with
    "covers" (0-based indices into that list), already validated as lossless
    (stages.merge_guardrails). The previous list is backed up before the store
    is replaced. Any failure falls back to the hard cap and reports
    "guardrails_merge_failed" through on_event. The merge call runs under the
    store lock so concurrent ingestions cannot race a replacement.
    """
    with _lock:
        current = None
        if consolidate is not None and GUARDRAILS_CONSOLIDATE:
            current = _load_strict()
            result, waited = _consolidate_locked(current, new, learned_from, consolidate, on_event)
            if result is not None:
                return result
            if waited:
                current = None  # a merge call ran; another instance may have written since
        return _add_locked(new, learned_from, current)


def _emit(on_event, kind: str, detail: str) -> None:
    if on_event is None:
        return
    try:
        on_event(kind, detail)
    except Exception:
        pass


def _candidates(current: list[dict], new: list[dict], learned_from: str) -> list[dict]:
    """_add_locked's normalization and name dedupe, without the cap."""
    names = {g["name"] for g in current}
    out: list[dict] = []
    for g in new:
        if not isinstance(g, dict):
            continue
        name = str(g.get("name", "")).strip().lower().replace(" ", "-")[:60]
        rule = str(g.get("rule", "")).strip()
        if not name or not rule or name in names:
            continue
        names.add(name)
        out.append({"name": name, "rule": rule[:RULE_MAX_CHARS], "learned_from": learned_from[:100]})
    return out


def _remote_lock() -> str | None:
    """Cross-instance merge lock on the shared store. Returns a token, "" when the
    lock could not be checked (fail open: the re-read before saving still guards),
    or None when another instance holds it."""
    if not storage.REMOTE:
        return ""
    token = uuid.uuid4().hex
    try:
        return token if storage.setnx_px(_REMOTE_LOCK, token, _REMOTE_LOCK_MS) else None
    except Exception:
        return ""


def _remote_unlock(token: str | None) -> None:
    if not token:
        return
    try:
        storage.delete_if(_REMOTE_LOCK, token)
    except Exception:
        pass  # the lock expires on its own


def _consolidate_locked(current, new, learned_from, consolidate, on_event):
    """Returns ((all, added), waited) after a successful merge, or (None, waited) to take
    the hard-cap path. `waited` says a merge call ran, so the caller must reload."""
    cands = _candidates(current, new, learned_from)
    if not cands or len(current) + len(cands) <= GUARDRAILS_MAX:
        return None, False
    target = min(GUARDRAILS_MERGE_TO, GUARDRAILS_MAX)
    if target < math.ceil((len(current) + len(cands)) / MERGE_MAX_COVERS):
        _emit(on_event, "guardrails_merge_failed",
              f"merge target {target} is below what {MERGE_MAX_COVERS}-to-1 merging can reach; "
              "new rules go through the hard cap")
        return None, False
    token = _remote_lock()
    if token is None:
        _emit(on_event, "guardrails_merge_failed",
              "another instance is merging the rule store; new rules go through the hard cap")
        return None, False
    try:
        return _merge_and_save(current, cands, learned_from, consolidate, on_event), True
    finally:
        _remote_unlock(token)


def _merge_and_save(current, cands, learned_from, consolidate, on_event):
    pool = current + cands
    target = min(GUARDRAILS_MERGE_TO, GUARDRAILS_MAX)

    def fail(why: str):
        _emit(on_event, "guardrails_merge_failed",
              f"{len(current)} old + {len(cands)} new > {GUARDRAILS_MAX}; merge skipped, "
              f"new rules go through the hard cap: {why}")
        return None

    try:
        merged = consolidate(pool, target)
        entries = _merged_entries(pool, merged, target, learned_from)
    except Exception as exc:  # LLM error, invalid JSON, lossy, collapsed or oversized merge
        return fail(f"{type(exc).__name__}: {exc}")
    try:
        if _load_strict() != current:  # written by another instance or tab during the merge call
            return fail("the store changed during the merge")
    except Exception as exc:
        return fail(f"could not re-read the store: {type(exc).__name__}: {exc}")
    try:
        backup = _backup(current)
    except Exception as exc:
        return fail(f"backup failed: {type(exc).__name__}: {exc}")
    try:
        _save(entries)
    except Exception as exc:
        return fail(f"save failed, store unchanged: {type(exc).__name__}: {exc}")
    first_new = len(current)
    added = [e for e, m in zip(entries, merged)
             if any(int(i) >= first_new for i in m["covers"])]
    _emit(on_event, "guardrails_merged",
          f"{len(current)} old + {len(cands)} new -> {len(entries)} rules; backup {backup}")
    return entries, added


def _merged_entries(pool: list[dict], merged: list[dict], target: int, learned_from: str) -> list[dict]:
    """Re-check the merge's invariants (whatever produced it) and build store entries."""
    if not merged or len(merged) > target:
        raise ValueError(f"merge returned {len(merged or [])} rules, target {target}")
    if len(merged) < math.ceil(len(pool) / MERGE_MAX_COVERS):
        raise ValueError(f"merge collapsed {len(pool)} rules into {len(merged)}")
    covered: set[int] = set()
    entries: list[dict] = []
    for m in merged:
        cov = [int(i) for i in m.get("covers", [])]
        rule = str(m.get("rule", "")).strip()
        name = str(m.get("name", "")).strip().lower().replace(" ", "-")[:60]
        if not cov or any(not 0 <= i < len(pool) for i in cov):
            raise ValueError("merged rule with an empty or out-of-range mapping")
        if len(set(cov)) > MERGE_MAX_COVERS:
            raise ValueError(f"one merged rule replaces {len(set(cov))} rules (limit {MERGE_MAX_COVERS})")
        if not rule or len(rule) > RULE_MAX_CHARS or not name:
            raise ValueError("merged rule with empty or oversized text, or no name")
        covered.update(cov)
        if len(cov) == 1 and pool[cov[0]]["rule"] == rule:
            entries.append(dict(pool[cov[0]]))  # kept verbatim: keep its name and provenance
            continue
        entries.append({
            "name": name, "rule": rule,
            "learned_from": f"merged ({learned_from})"[:100],
            "merged_from": [pool[i]["name"] for i in sorted(set(cov))],
        })
    missing = sorted(set(range(len(pool))) - covered)
    if missing:
        raise ValueError(f"rules not covered by the merge: {[pool[i]['name'] for i in missing]}")
    # A merged rule may reuse the name of a rule kept verbatim: rename the merged one.
    taken = {e["name"] for e in entries if "merged_from" not in e}
    if len(taken) != sum("merged_from" not in e for e in entries):
        raise ValueError("duplicate names after merge")
    for e in entries:
        if "merged_from" in e:
            base, k = e["name"][:56], 2
            while e["name"] in taken:
                e["name"] = f"{base}-{k}"
                k += 1
            taken.add(e["name"])
    return entries


def _backup(entries: list[dict]) -> str:
    """Save the pre-merge list where a restore can copy it back. Returns its location."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    if storage.REMOTE:
        key = f"guardrails:backup:{stamp}"
        storage.set(key, json.dumps(entries), ttl_seconds=_BACKUP_TTL_S)
        return key
    path = GUARDRAILS_PATH.with_name(f"{GUARDRAILS_PATH.stem}.backup-{stamp}.json")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(entries, indent=2))
    tmp.replace(path)
    return str(path)


def _add_locked(new: list[dict], learned_from: str, current: list[dict] | None = None) -> tuple[list[dict], list[dict]]:
    if current is None:
        current = _load_strict()
    by_name = {g["name"]: g for g in current}
    added: list[dict] = []
    for g in new:
        if not isinstance(g, dict):
            continue
        name = str(g.get("name", "")).strip().lower().replace(" ", "-")[:60]
        rule = str(g.get("rule", "")).strip()
        if not name or not rule or name in by_name:
            continue
        if len(by_name) >= GUARDRAILS_MAX:
            break
        entry = {"name": name, "rule": rule[:RULE_MAX_CHARS], "learned_from": learned_from[:100]}
        by_name[name] = entry
        added.append(entry)
    merged = list(by_name.values())
    if added:
        _save(merged)
    return merged, added


def remove(name: str) -> bool:
    """Raises StorageError if the store cannot be read (never saves over an unread store)."""
    with _lock:
        current = _load_strict()
        kept = [g for g in current if g["name"] != name]
        if len(kept) == len(current):
            return False
        _save(kept)
        return True


def _save(entries: list[dict]) -> None:
    if storage.REMOTE:
        storage.set_json("guardrails", entries)
        return
    tmp = GUARDRAILS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(entries, indent=2))
    tmp.replace(GUARDRAILS_PATH)
