"""Consolidating the learned rule store at its cap (guardrails.add + stages.merge_guardrails).

Offline: a fake LLM client answers the merge call; storage stays local except
one test that swaps storage's JSON helpers for an in-memory dict.
"""
import json
import re

import pytest

from lacuna import guardrails, pipeline, stages, storage
from lacuna.llm import LLMError

assert storage.REMOTE is False, "tests must never touch production storage"

CAP = 40
TARGET = 30


def _rule(i: int) -> dict:
    return {"name": f"rule-{i}", "rule": f"Check condition {i} before step {i + 100}.", "learned_from": f"run r{i}"}


def _store(n: int) -> list[dict]:
    return [_rule(i) for i in range(n)]


class FakeClient:
    """Stands in for LLMClient; `answer(user_prompt)` builds the merge reply."""

    model = "fake-model"

    def __init__(self, answer):
        self.answer = answer
        self.calls: list[tuple[str, str]] = []

    def chat_json(self, system, user, temperature=0.2, required_keys=None, **kw):
        self.calls.append((system, user))
        return self.answer(user)


def _numbered(user: str) -> list[str]:
    return re.findall(r"^\d+\. (.*)$", user, flags=re.M)


def good_merge(user: str) -> dict:
    """Keep the first n - 2*(n - TARGET) rules verbatim, merge the rest in pairs."""
    old = _numbered(user)
    n = len(old)
    pairs = n - TARGET
    keep = n - 2 * pairs
    rules = [{"name": f"k-{i}", "rule": old[i], "covers": [i + 1]} for i in range(keep)]
    for j in range(pairs):
        a, b = keep + 2 * j, keep + 2 * j + 1
        rules.append({"name": f"merged {j}", "rule": f"{old[a]} {old[b]}", "covers": [a + 1, b + 1]})
    return {"rules": rules}


@pytest.fixture(autouse=True)
def no_real_llm(monkeypatch):
    # .env may name a reviewer deployment; never build a real client here.
    monkeypatch.setattr(stages, "REVIEW_MODEL", None)

    def refuse(*a, **k):
        raise AssertionError("a real LLM client was constructed")

    monkeypatch.setattr(stages, "LLMClient", refuse)


@pytest.fixture
def env(monkeypatch, tmp_path):
    path = tmp_path / "guardrails.json"
    monkeypatch.setattr(guardrails, "GUARDRAILS_PATH", path)
    monkeypatch.setattr(guardrails, "GUARDRAILS_MAX", CAP)
    monkeypatch.setattr(guardrails, "GUARDRAILS_MERGE_TO", TARGET)
    monkeypatch.setattr(guardrails, "GUARDRAILS_CONSOLIDATE", True)
    monkeypatch.setattr(pipeline, "RUNS_DIR", tmp_path / "runs")
    assert storage.REMOTE is False
    return path


def _write(path, entries):
    path.write_text(json.dumps(entries, indent=2))


def _backups(path):
    return sorted(path.parent.glob(f"{path.stem}.backup-*.json"))


def _merge_fn(client):
    return lambda pool, cap: stages.merge_guardrails(client, pool, cap, max_chars=guardrails.RULE_MAX_CHARS)


def _review(monkeypatch, client, new_rules):
    """Drive the real review path with a fake client and no revision."""
    monkeypatch.setattr(stages, "distill_guardrails", lambda c, review, existing: new_rules)
    monkeypatch.setattr(stages, "revise_with_review", lambda *a, **k: None)
    p = pipeline.Pipeline("consolidate-test")
    p._llm = client
    p.state["artifacts"]["proposals"] = {"an idea": {"claim": "x"}}
    result = p.review_proposal("an idea", "a review", learn=True)
    return p, result


# ---------------------------------------------------------------------------------


def test_merge_happens_at_cap_through_review_path(env, monkeypatch):
    old = _store(CAP)
    _write(env, old)
    before = env.read_bytes()
    client = FakeClient(good_merge)
    new = [{"name": "new one", "rule": "State the 7 inputs."}, {"name": "new-two", "rule": "Name the 3 outputs."}]

    p, result = _review(monkeypatch, client, new)

    assert len(client.calls) == 1
    assert len(_numbered(client.calls[0][1])) == CAP + 2  # old + new, numbered
    stored = json.loads(env.read_text())
    assert len(stored) == TARGET
    assert stored == guardrails.load()
    # Every old and new requirement is in the merged text.
    text = " ".join(g["rule"] for g in stored)
    for g in old + new:
        assert g["rule"] in text
    # Rules kept verbatim keep their name and provenance; merged ones record sources.
    assert stored[0] == old[0]
    merged = [g for g in stored if "merged_from" in g]
    assert merged and all(len(g["merged_from"]) == 2 for g in merged)
    assert {"new-one", "new-two"} <= {n for g in merged for n in g["merged_from"]}
    # The response reports the rules that carry the new requirements.
    assert result["guardrails_added"] and all("merged_from" in g for g in result["guardrails_added"])
    # Backup holds the previous list byte for byte.
    (backup,) = _backups(env)
    assert backup.read_bytes() == before
    kinds = [e["kind"] for e in p.state["events"]]
    assert "guardrails_merged" in kinds and "guardrails_merge_failed" not in kinds


def test_lossy_merge_is_rejected(env, monkeypatch):
    _write(env, _store(CAP))
    before = env.read_bytes()

    def drops_rule_7(user):
        out = good_merge(user)
        for r in out["rules"]:
            r["covers"] = [c for c in r["covers"] if c != 7] or r["covers"]
        out["rules"] = [r for r in out["rules"] if r["covers"] != [7]]
        return out

    p, result = _review(monkeypatch, FakeClient(drops_rule_7), [{"name": "n", "rule": "New rule."}])
    assert env.read_bytes() == before
    assert result["guardrails_added"] == []
    assert not _backups(env)
    failed = [e for e in p.state["events"] if e["kind"] == "guardrails_merge_failed"]
    assert failed and "not covered" in failed[0]["detail"]


@pytest.mark.parametrize("break_it, msg", [
    (lambda out: out["rules"].pop(), "not covered"),                                   # mapping incomplete
    (lambda out: out["rules"].append({"name": "x", "rule": "Extra.", "covers": [1]}), "more than"),
    (lambda out: out["rules"][-1].update(rule="Check things before steps."), "lost number"),
    (lambda out: out["rules"][0].update(rule="y" * 401), "longer than"),
    (lambda out: out["rules"][0].update(covers=[999]), "invalid old-rule number"),
    (lambda out: out["rules"][0].update(covers=[]), "covers no old rule"),
])
def test_merge_validation_rejects_bad_mappings(break_it, msg):
    pool = _store(CAP + 2)

    def answer(user):
        out = good_merge(user)
        break_it(out)
        return out

    with pytest.raises(stages.GuardrailMergeError, match=msg):
        stages.merge_guardrails(FakeClient(answer), pool, TARGET)


def test_valid_merge_returns_zero_based_mapping():
    pool = _store(CAP + 2)
    merged = stages.merge_guardrails(FakeClient(good_merge), pool, TARGET)
    assert len(merged) == TARGET
    assert sorted(i for m in merged for i in m["covers"]) == list(range(CAP + 2))
    assert len({m["name"] for m in merged}) == TARGET


@pytest.mark.parametrize("answer", [
    lambda user: (_ for _ in ()).throw(LLMError("invalid JSON after repair")),  # LLM / JSON failure
    lambda user: {"rules": "not a list"},
    lambda user: {"rules": []},
])
def test_failure_falls_back_to_hard_cap(env, monkeypatch, answer):
    _write(env, _store(CAP))
    before = env.read_bytes()
    p, result = _review(monkeypatch, FakeClient(answer), [{"name": "n", "rule": "New rule."}])
    assert env.read_bytes() == before
    assert result["guardrails_added"] == []
    assert not _backups(env)
    assert any(e["kind"] == "guardrails_merge_failed" for e in p.state["events"])


def test_failure_near_cap_keeps_old_partial_add(env):
    """The fallback is exactly the old behaviour: fill up to the cap, drop the rest."""
    _write(env, _store(CAP - 2))
    events = []
    new = [{"name": f"n{i}", "rule": f"New rule {i}."} for i in range(5)]
    broken = FakeClient(lambda user: {"rules": [{"name": "a", "rule": "x", "covers": [1]}]})
    all_, added = guardrails.add(new, "run z", consolidate=_merge_fn(broken), on_event=lambda k, d: events.append(k))
    assert [g["name"] for g in added] == ["n0", "n1"]
    assert len(all_) == CAP and json.loads(env.read_text()) == all_
    assert events == ["guardrails_merge_failed"]


def test_below_cap_path_unchanged(env, tmp_path, monkeypatch):
    _write(env, _store(5))
    new = [{"name": "Fresh Rule", "rule": "  Do the thing.  "}, {"name": "rule-1", "rule": "dupe"}]

    def must_not_merge(pool, cap):
        raise AssertionError("merge called below the cap")

    with_merge = guardrails.add(new, "run a", consolidate=must_not_merge, on_event=lambda k, d: None)
    bytes_with = env.read_bytes()

    other = tmp_path / "plain" / "guardrails.json"
    other.parent.mkdir()
    _write(other, _store(5))
    monkeypatch.setattr(guardrails, "GUARDRAILS_PATH", other)
    without = guardrails.add(new, "run a")

    assert with_merge == without
    assert bytes_with == other.read_bytes()
    assert not _backups(env) and not _backups(other)


def test_knob_off_keeps_hard_cap(env, monkeypatch):
    monkeypatch.setattr(guardrails, "GUARDRAILS_CONSOLIDATE", False)
    _write(env, _store(CAP))
    before = env.read_bytes()
    client = FakeClient(good_merge)
    all_, added = guardrails.add([{"name": "n", "rule": "New."}], "run b", consolidate=_merge_fn(client))
    assert added == [] and client.calls == [] and env.read_bytes() == before


def test_remote_store_backed_up_before_replace(env, monkeypatch):
    """storage.REMOTE branch, against an in-memory stand-in (no network)."""
    kv: dict = {"guardrails": _store(CAP)}
    order: list[str] = []

    def set_json(key, obj):
        order.append(key)
        kv[key] = json.loads(json.dumps(obj))

    def no_network(*a, **k):
        raise AssertionError("network call")

    monkeypatch.setattr(storage, "_cmd", no_network)
    monkeypatch.setattr(storage, "get_json", lambda key: kv.get(key))
    monkeypatch.setattr(storage, "set_json", set_json)
    monkeypatch.setattr(storage, "REMOTE", True)
    locks: dict = {}

    def setnx_px(key, value, px):
        order.append("lock")
        return locks.setdefault(key, value) == value

    def set_raw(key, value, ttl_seconds=None):
        assert key.startswith("guardrails:backup:") and ttl_seconds  # backups expire
        set_json(key, json.loads(value))

    def delete_if(key, value):
        return locks.get(key) == value and locks.pop(key) is not None

    monkeypatch.setattr(storage, "setnx_px", setnx_px)
    monkeypatch.setattr(storage, "set", set_raw)
    monkeypatch.setattr(storage, "delete_if", delete_if)

    events = []
    all_, added = guardrails.add([{"name": "n", "rule": "Keep 9 seeds."}], "run c",
                                 consolidate=_merge_fn(FakeClient(good_merge)),
                                 on_event=lambda k, d: events.append(k))
    backups = [k for k in kv if k.startswith("guardrails:backup:")]
    assert len(backups) == 1 and kv[backups[0]] == _store(CAP)
    assert order == ["lock", backups[0], "guardrails"]  # backup lands before the replacement
    assert locks == {}  # lock released
    assert len(kv["guardrails"]) == TARGET and kv["guardrails"] == all_
    assert events == ["guardrails_merged"]
    assert not env.exists()  # local file untouched on the remote path


def test_backup_failure_leaves_store(env, monkeypatch):
    _write(env, _store(CAP))
    before = env.read_bytes()

    def boom(entries):
        raise OSError("disk full")

    monkeypatch.setattr(guardrails, "_backup", boom)
    events = []
    _, added = guardrails.add([{"name": "n", "rule": "New."}], "run d",
                              consolidate=_merge_fn(FakeClient(good_merge)),
                              on_event=lambda k, d: events.append(k))
    assert added == [] and env.read_bytes() == before and events == ["guardrails_merge_failed"]


# --- fixes after the adversarial review -------------------------------------------


def test_merge_and_distill_ignore_run_language(monkeypatch):
    """The store is shared: a Japanese run must not get the rules rewritten in Japanese."""
    from lacuna import llm

    seen = []

    class LangClient(FakeClient):
        def chat_json(self, system, user, temperature=0.2, required_keys=None, **kw):
            seen.append(getattr(llm._tl, "depth", 0) > 0)
            return super().chat_json(system, user, temperature, required_keys)

    stages.merge_guardrails(LangClient(good_merge), _store(CAP + 2), TARGET)
    stages.distill_guardrails(LangClient(lambda u: {"guardrails": []}), "a review", [])
    assert seen == [True, True]


def test_collapsing_merge_is_rejected(env):
    """One vague rule that 'covers' everything and repeats the numbers must not pass."""
    _write(env, _store(CAP))
    before = env.read_bytes()

    def collapse(user):
        old = _numbered(user)
        nums = " ".join(sorted({x for r in old for x in re.findall(r"\d+", r)}))
        return {"rules": [{"name": "be-careful", "rule": f"Be careful {nums}"[:400],
                           "covers": list(range(1, len(old) + 1))}]}

    events = []
    _, added = guardrails.add([{"name": "n", "rule": "New."}], "run e",
                              consolidate=_merge_fn(FakeClient(collapse)),
                              on_event=lambda k, d: events.append((k, d)))
    assert added == [] and env.read_bytes() == before
    assert events[0][0] == "guardrails_merge_failed" and "limit" in events[0][1]
    # Same check in guardrails itself, for any other consolidate callable.
    with pytest.raises(ValueError, match="collapsed"):
        guardrails._merged_entries(_store(CAP + 1), [{"name": "a", "rule": "x", "covers": [0]}], TARGET, "r")


def test_store_changed_during_merge_falls_back(env):
    """Another instance (or tab) writes while the merge call runs: do not overwrite it."""
    _write(env, _store(CAP))
    other = _store(CAP - 1) + [{"name": "other-instance-rule", "rule": "Other.", "learned_from": "x"}]

    def merge_while_other_writes(pool, cap):
        _write(env, other)
        return _merge_fn(FakeClient(good_merge))(pool, cap)

    events = []
    all_, added = guardrails.add([{"name": "n", "rule": "New."}], "run f",
                                 consolidate=merge_while_other_writes,
                                 on_event=lambda k, d: events.append((k, d)))
    assert json.loads(env.read_text()) == other and all_ == other and added == []
    assert not _backups(env)
    assert events[0][0] == "guardrails_merge_failed" and "changed" in events[0][1]


def test_save_failure_does_not_raise(env, monkeypatch):
    _write(env, _store(CAP))
    before = env.read_bytes()
    real_save = guardrails._save
    calls = []

    def flaky_save(entries):
        calls.append(len(entries))
        if len(calls) == 1:
            raise OSError("disk full")
        real_save(entries)

    monkeypatch.setattr(guardrails, "_save", flaky_save)
    events = []
    _, added = guardrails.add([{"name": "n", "rule": "New."}], "run g",
                              consolidate=_merge_fn(FakeClient(good_merge)),
                              on_event=lambda k, d: events.append(k))
    assert added == [] and env.read_bytes() == before and events == ["guardrails_merge_failed"]


def test_merged_name_clash_with_kept_rule_is_renamed():
    pool = _store(CAP + 2)
    merged = stages.merge_guardrails(FakeClient(good_merge), pool, TARGET)
    clash = next(m for m in merged if len(m["covers"]) == 2)
    clash["name"] = "rule-0"  # same name as rule 0, which is kept verbatim
    entries = guardrails._merged_entries(pool, merged, TARGET, "r")
    names = [e["name"] for e in entries]
    assert len(set(names)) == len(names) and "rule-0-2" in names
    assert entries[0] == pool[0]


def test_remote_lock_held_elsewhere_skips_merge(env, monkeypatch):
    kv: dict = {"guardrails": _store(CAP)}
    monkeypatch.setattr(storage, "_cmd", lambda *a, **k: (_ for _ in ()).throw(AssertionError("network")))
    monkeypatch.setattr(storage, "get_json", lambda key: kv.get(key))
    monkeypatch.setattr(storage, "set_json", lambda key, obj: kv.__setitem__(key, obj))
    monkeypatch.setattr(storage, "setnx_px", lambda key, value, px: False)
    monkeypatch.setattr(storage, "REMOTE", True)
    client = FakeClient(good_merge)
    events = []
    _, added = guardrails.add([{"name": "n", "rule": "New."}], "run h",
                              consolidate=_merge_fn(client), on_event=lambda k, d: events.append(k))
    assert added == [] and client.calls == [] and kv["guardrails"] == _store(CAP)
    assert events == ["guardrails_merge_failed"]



# --- second review round ------------------------------------------------------------


def _remote(monkeypatch, kv, fail_reads):
    """storage.REMOTE against a dict; the first `fail_reads[0]` reads of the store fail."""
    def get_json(key):
        if key == "guardrails" and fail_reads[0] > 0:
            fail_reads[0] -= 1
            raise storage.StorageError("storage GET failed: HTTP 503")
        return kv.get(key)

    monkeypatch.setattr(storage, "_cmd", lambda *a, **k: (_ for _ in ()).throw(AssertionError("network")))
    monkeypatch.setattr(storage, "get_json", get_json)
    monkeypatch.setattr(storage, "set_json", lambda key, obj: kv.__setitem__(key, json.loads(json.dumps(obj))))
    monkeypatch.setattr(storage, "set", lambda key, value, ttl_seconds=None: kv.__setitem__(key, json.loads(value)))
    monkeypatch.setattr(storage, "setnx_px", lambda key, value, px: True)
    monkeypatch.setattr(storage, "delete_if", lambda key, value: True)
    monkeypatch.setattr(storage, "REMOTE", True)


@pytest.mark.parametrize("fails", [1, 3])
def test_redis_read_error_never_wipes_store(env, monkeypatch, fails):
    """A failed read used to look like an empty store, and the add then saved only the new rules."""
    kv = {"guardrails": _store(CAP)}
    _remote(monkeypatch, kv, [fails])
    with pytest.raises(storage.StorageError):
        guardrails.add([{"name": "n", "rule": "New."}], "run i", consolidate=_merge_fn(FakeClient(good_merge)))
    assert kv["guardrails"] == _store(CAP)


def test_read_error_during_merge_recheck_keeps_store(env, monkeypatch):
    kv = {"guardrails": _store(CAP)}
    reads = [0]
    _remote(monkeypatch, kv, reads)

    def merge_then_outage(pool, cap):
        reads[0] = 5  # the re-read before saving and the fallback's reload both fail
        return _merge_fn(FakeClient(good_merge))(pool, cap)

    with pytest.raises(storage.StorageError):
        guardrails.add([{"name": "n", "rule": "New."}], "run j", consolidate=merge_then_outage)
    assert kv["guardrails"] == _store(CAP)


def test_storage_failure_while_learning_keeps_revision(env, monkeypatch):
    """37 + 5: the merge save fails, then the hard-cap save fails too. The review still returns."""
    _write(env, _store(CAP - 3))
    before = env.read_bytes()
    monkeypatch.setattr(guardrails, "_save", lambda entries: (_ for _ in ()).throw(OSError("read-only filesystem")))
    monkeypatch.setattr(stages, "distill_guardrails",
                        lambda c, review, existing: [{"name": f"n{i}", "rule": f"New {i}."} for i in range(5)])
    monkeypatch.setattr(stages, "revise_with_review", lambda *a, **k: {"claim": "revised"})
    p = pipeline.Pipeline("consolidate-test-2")
    p._llm = FakeClient(good_merge)
    p.state["artifacts"]["proposals"] = {"an idea": {"claim": "x"}}
    result = p.review_proposal("an idea", "a review", learn=True)
    assert result["guardrails_added"] == [] and env.read_bytes() == before
    assert p.state["artifacts"]["proposals"]["an idea"] == {"claim": "revised"}
    kinds = [e["kind"] for e in p.state["events"]]
    assert "guardrails_merge_failed" in kinds and "guardrails_failed" in kinds


def test_unreachable_merge_target_skips_call(env, monkeypatch):
    monkeypatch.setattr(guardrails, "GUARDRAILS_MERGE_TO", 5)  # 41 rules cannot fit in 5 at 4-to-1
    _write(env, _store(CAP))
    client = FakeClient(good_merge)
    events = []
    _, added = guardrails.add([{"name": "n", "rule": "New."}], "run k",
                              consolidate=_merge_fn(client), on_event=lambda k, d: events.append(k))
    assert added == [] and client.calls == [] and events == ["guardrails_merge_failed"]


def test_prompts_ask_for_english():
    seen = []
    stages.merge_guardrails(FakeClient(lambda u: (seen.append(u), good_merge(u))[1]), _store(CAP + 2), TARGET)
    c = FakeClient(lambda u: {"guardrails": []})
    stages.distill_guardrails(c, "una revisión", [])
    assert "in English" in c.calls[0][0]


# --- third review round -------------------------------------------------------------


def test_network_error_becomes_storage_error(monkeypatch):
    import requests

    def down(*a, **k):
        raise requests.ConnectionError("connection reset")

    monkeypatch.setattr(storage._session, "post", down)
    with pytest.raises(storage.StorageError):
        storage._cmd("GET", "guardrails")
    with pytest.raises(storage.StorageError):
        storage.pipeline([["GET", "x"]])


def test_corrupt_remote_value_is_not_seeded_over(env, monkeypatch):
    raw = {"guardrails": '[{"name": "a", "rule": "trunc'}
    monkeypatch.setattr(storage, "_cmd", lambda *a, **k: (_ for _ in ()).throw(AssertionError("network")))
    monkeypatch.setattr(storage, "get", lambda key: raw.get(key))
    monkeypatch.setattr(storage, "get_json", lambda key: None)  # unparseable reads as None
    monkeypatch.setattr(storage, "set_json", lambda key, obj: raw.__setitem__(key, json.dumps(obj)))
    monkeypatch.setattr(storage, "REMOTE", True)
    assert guardrails.load() == []
    with pytest.raises(storage.StorageError):
        guardrails.add([{"name": "n", "rule": "New."}], "run l")
    with pytest.raises(storage.StorageError):
        guardrails.remove("a")
    assert raw["guardrails"] == '[{"name": "a", "rule": "trunc'


def test_corrupt_local_file_is_not_overwritten(env, monkeypatch, tmp_path):
    seed = tmp_path / "seed.json"
    _write(seed, _store(3))
    monkeypatch.setattr(guardrails, "GUARDRAILS_SEED", seed)
    env.write_text('[{"name": "a", "rule": "trunc')
    before = env.read_bytes()
    assert guardrails.load() == _store(3)  # readers still fall back to the seed, as before
    with pytest.raises(storage.StorageError):
        guardrails.add([{"name": "n", "rule": "New."}], "run m")
    with pytest.raises(storage.StorageError):
        guardrails.remove("rule-0")
    assert env.read_bytes() == before


def test_missing_local_file_still_seeds(env, monkeypatch, tmp_path):
    seed = tmp_path / "seed.json"
    _write(seed, _store(3))
    monkeypatch.setattr(guardrails, "GUARDRAILS_SEED", seed)
    all_, added = guardrails.add([{"name": "n", "rule": "New."}], "run n")
    assert [g["name"] for g in all_] == ["rule-0", "rule-1", "rule-2", "n"] and len(added) == 1


def test_distill_failure_keeps_revision_and_reports(env, monkeypatch):
    _write(env, _store(5))

    def distill_down(c, review, existing):
        raise LLMError("reviewer deployment unavailable")

    monkeypatch.setattr(stages, "distill_guardrails", distill_down)
    monkeypatch.setattr(stages, "revise_with_review", lambda *a, **k: {"claim": "revised"})
    p = pipeline.Pipeline("consolidate-test-3")
    p._llm = FakeClient(good_merge)
    p.state["artifacts"]["proposals"] = {"an idea": {"claim": "x"}}
    result = p.review_proposal("an idea", "a review", learn=True)
    assert result["revised"] and "LLMError" in result["learn_error"]
    ok = pipeline.Pipeline("consolidate-test-4")
    ok._llm = FakeClient(good_merge)
    ok.state["artifacts"]["proposals"] = {"an idea": {"claim": "x"}}
    monkeypatch.setattr(stages, "distill_guardrails", lambda c, review, existing: [])
    assert ok.review_proposal("an idea", "a review", learn=True)["learn_error"] is None


def test_programming_errors_still_surface(env, monkeypatch):
    _write(env, _store(5))
    monkeypatch.setattr(stages, "distill_guardrails", lambda c, review, existing: [{"name": "n", "rule": "New."}])
    monkeypatch.setattr(guardrails, "_add_locked", lambda *a, **k: (_ for _ in ()).throw(TypeError("bug")))
    p = pipeline.Pipeline("consolidate-test-5")
    p._llm = FakeClient(good_merge)
    p.state["artifacts"]["proposals"] = {"an idea": {"claim": "x"}}
    with pytest.raises(TypeError):
        p.review_proposal("an idea", "a review", learn=True)
