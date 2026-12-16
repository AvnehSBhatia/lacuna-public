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
import threading

from . import storage
from .config import GUARDRAILS_MAX, GUARDRAILS_PATH, GUARDRAILS_SEED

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
    if storage.REMOTE:
        try:
            rules_ = _valid(storage.get_json("guardrails"))
            if rules_:
                return rules_
        except storage.StorageError:
            return []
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
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return _seed()
    return _valid(data)


def _seed() -> list[dict]:
    try:
        return _valid(json.loads(GUARDRAILS_SEED.read_text()))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return []


def rules() -> list[str]:
    return [g["rule"] for g in load()]


def add(new: list[dict], learned_from: str = "") -> tuple[list[dict], list[dict]]:
    """Merge new guardrails into the store by name. Returns (all, actually_added)."""
    with _lock:
        return _add_locked(new, learned_from)


def _add_locked(new: list[dict], learned_from: str) -> tuple[list[dict], list[dict]]:
    current = load()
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
        entry = {"name": name, "rule": rule[:400], "learned_from": learned_from[:100]}
        by_name[name] = entry
        added.append(entry)
    merged = list(by_name.values())
    if added:
        _save(merged)
    return merged, added


def remove(name: str) -> bool:
    with _lock:
        current = load()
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
