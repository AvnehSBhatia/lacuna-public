"""Organizations end to end: accounts, classrooms, join codes, the token
ledger, allowances and the staff dashboard API — against both storage
backends (the local JSON file and a fake Upstash that speaks the same Redis
commands storage.py sends)."""

import json

import pytest
from fastapi.testclient import TestClient

from lacuna import config, llm, orgs, pipeline, server, storage

ORG = "stemfellowship"
ERIC = "admin@example.org"
TOKEN = {"x-admin-token": "test-admin-token"}


class FakeRedis:
    """The subset of Redis the app uses, with Upstash's reply shapes."""

    def __init__(self):
        self.kv, self.h, self.l = {}, {}, {}

    def cmd(self, *args):
        a = [str(x) for x in args]
        op, rest = a[0].upper(), a[1:]
        return getattr(self, "c_" + op.lower())(*rest)

    def pipeline(self, commands):
        return [self.cmd(*c) for c in commands]

    def c_get(self, k):
        return self.kv.get(k)

    def c_set(self, k, v, *opts):
        if "NX" in opts and k in self.kv:
            return None
        self.kv[k] = v
        return "OK"

    def c_del(self, k):
        return int(self.kv.pop(k, None) is not None)

    def c_incr(self, k):
        self.kv[k] = str(int(self.kv.get(k, 0)) + 1)
        return int(self.kv[k])

    def c_expire(self, *_):
        return 1

    def c_hget(self, n, f):
        return self.h.get(n, {}).get(f)

    def c_hmget(self, n, *fs):
        return [self.h.get(n, {}).get(f) for f in fs]

    def c_hset(self, n, f, v):
        self.h.setdefault(n, {})[f] = v
        return 1

    def c_hsetnx(self, n, f, v):
        if f in self.h.get(n, {}):
            return 0
        self.h.setdefault(n, {})[f] = v
        return 1

    def c_hdel(self, n, *fs):
        return sum(self.h.get(n, {}).pop(f, None) is not None for f in fs)

    def c_hgetall(self, n):
        return [x for kv in self.h.get(n, {}).items() for x in kv]

    def c_hkeys(self, n):
        return list(self.h.get(n, {}))

    def c_hincrby(self, n, f, by):
        h = self.h.setdefault(n, {})
        h[f] = str(int(h.get(f, 0)) + int(by))
        return int(h[f])

    def c_lpush(self, n, v):
        self.l.setdefault(n, []).insert(0, v)
        return len(self.l[n])

    def c_rpush(self, n, *vs):
        self.l.setdefault(n, []).extend(vs)
        return len(self.l[n])

    def c_ltrim(self, n, a, b):
        self.l[n] = self.l.get(n, [])[int(a): int(b) + 1]
        return "OK"

    def c_lrange(self, n, a, b):
        return self.l.get(n, [])[int(a): int(b) + 1]


@pytest.fixture(params=["local", "redis"])
def backend(request, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "ORG_DIR", tmp_path / "orgdata")
    monkeypatch.setattr(orgs, "ORG_DIR", tmp_path / "orgdata")
    monkeypatch.setattr(pipeline, "RUNS_DIR", tmp_path / "runs")
    server._runs.clear()
    if request.param == "redis":
        fake = FakeRedis()
        monkeypatch.setattr(storage, "REMOTE", True)
        monkeypatch.setattr(storage, "_cmd", fake.cmd)
        monkeypatch.setattr(storage, "pipeline", fake.pipeline)
    else:
        monkeypatch.setattr(storage, "REMOTE", False)
    orgs._reset_caches()
    yield request.param
    orgs._reset_caches()


def client() -> TestClient:
    return TestClient(server.app, base_url="https://lacuna.test")


def eric_signs_in() -> TestClient:
    """The real bootstrap path: platform owner mints Eric's link, Eric sets a
    password from it."""
    c = client()
    r = c.post(f"/api/platform/orgs/{ORG}/invite", headers=TOKEN, json={"email": ERIC})
    assert r.status_code == 200, r.text
    link = r.json()["invite_url"]
    assert link.startswith(f"https://lacuna.test/{ORG}/invite/")
    token = link.rsplit("/", 1)[1]
    assert c.get(f"/api/org/{ORG}/invite/{token}").json()["email"] == ERIC
    r = c.post(f"/api/org/{ORG}/invite/{token}", json={"password": "correct horse"})
    assert r.status_code == 200 and r.json()["next"] == f"/{ORG}/admin"
    # One-time: the same link is dead afterwards.
    assert client().post(f"/api/org/{ORG}/invite/{token}", json={"password": "another pass"}).status_code == 410
    return c


def new_class(c: TestClient, name="Cohort A", **extra) -> dict:
    r = c.post(f"/api/org/{ORG}/admin/classes", json={"name": name, **extra})
    assert r.status_code == 200, r.text
    return r.json()["class"]


def student_joins(code: str, email="ada@example.org", name="Ada Lovelace") -> TestClient:
    c = client()
    r = c.post(f"/api/org/{ORG}/join", json={
        "code": code, "name": name, "email": email, "password": "student pass"})
    assert r.status_code == 200, r.text
    return c


def test_pages_and_unknown_slugs(backend):
    c = client()
    r = c.get(f"/{ORG}", follow_redirects=False)
    assert r.status_code == 200 and "LACUNA_ORG" in r.text and "STEM Fellowship" in r.text
    assert c.get("/wp-login", follow_redirects=False).status_code == 404
    assert c.get("/nosuchorg/admin", follow_redirects=False).status_code == 404
    # Signed-out visitors are sent to the portal, never shown the app or dashboard.
    for page in ("app", "admin"):
        r = c.get(f"/{ORG}/{page}", follow_redirects=False)
        assert r.status_code == 302 and r.headers["location"] == f"/{ORG}"
    assert c.get("/app").status_code == 200  # the public app is untouched
    assert c.get(f"/api/org/{ORG}/me").status_code == 401
    assert c.get(f"/api/org/{ORG}/admin/data").status_code == 401


def test_platform_endpoints_need_the_token(backend):
    c = client()
    assert c.post(f"/api/platform/orgs/{ORG}/invite", json={"email": ERIC}).status_code == 403
    assert c.post(f"/api/platform/orgs/{ORG}/invite", headers={"x-admin-token": "nope"},
                  json={"email": ERIC}).status_code == 403
    r = c.post("/api/platform/orgs", headers=TOKEN, json={
        "slug": "riverside", "name": "Riverside High", "admin_email": "head@riverside.example",
        "admin_name": "Head Teacher"})
    assert r.status_code == 200, r.text
    assert r.json()["admin"]["invite_url"].startswith("https://lacuna.test/riverside/invite/")
    assert c.get("/riverside", follow_redirects=False).status_code == 200
    assert c.post("/api/platform/orgs", headers=TOKEN, json={"slug": "api", "name": "x"}).status_code == 400


def test_admin_bootstrap_classroom_and_join(backend):
    admin = eric_signs_in()
    assert admin.get(f"/{ORG}", follow_redirects=False).headers["location"] == f"/{ORG}/admin"
    assert "Lacuna" in admin.get(f"/{ORG}/admin").text
    cls = new_class(admin, budget=500_000)
    assert len(cls["code"]) == 6

    c = client()
    assert c.get(f"/api/org/{ORG}/join/{cls['code'].lower()}").json()["name"] == "Cohort A"
    assert c.get(f"/api/org/{ORG}/join/ZZZZZZ").status_code == 404
    assert c.post(f"/api/org/{ORG}/join", json={"code": cls["code"], "name": "A", "email": "a@b.co",
                                                "password": "short"}).status_code == 400

    ada = student_joins(cls["code"])
    me = ada.get(f"/api/org/{ORG}/me").json()
    assert me["user"]["role"] == "student" and "pw" not in me["user"]
    assert me["classes"] == [{"cid": cls["cid"], "name": "Cohort A"}]
    assert me["usage"]["budget"] == 500_000
    assert ada.get(f"/{ORG}/admin", follow_redirects=False).headers["location"] == f"/{ORG}/app"
    page = ada.get(f"/{ORG}/app").text
    assert "org-chrome.js" in page and '"name": "Ada Lovelace"' in page
    # Students never reach staff data.
    assert ada.get(f"/api/org/{ORG}/admin/data").status_code == 403
    assert ada.post(f"/api/org/{ORG}/admin/classes", json={"name": "x"}).status_code == 403
    # Same email twice is refused; signing in works.
    assert client().post(f"/api/org/{ORG}/join", json={
        "code": cls["code"], "name": "Ada", "email": "ADA@example.org",
        "password": "student pass"}).status_code == 409
    again = client()
    assert again.post(f"/api/org/{ORG}/login", json={"email": "ada@example.org", "password": "wrong"}).status_code == 401
    assert again.post(f"/api/org/{ORG}/login", json={"email": "Ada@Example.org", "password": "student pass"}).status_code == 200

    # Closing the classroom and rotating the code both stop new joins.
    admin.patch(f"/api/org/{ORG}/admin/classes/{cls['cid']}", json={"open": False})
    assert client().get(f"/api/org/{ORG}/join/{cls['code']}").status_code == 403
    admin.patch(f"/api/org/{ORG}/admin/classes/{cls['cid']}", json={"open": True})
    fresh = admin.post(f"/api/org/{ORG}/admin/classes/{cls['cid']}/code").json()["class"]["code"]
    assert fresh != cls["code"]
    assert client().get(f"/api/org/{ORG}/join/{cls['code']}").status_code == 404
    assert client().get(f"/api/org/{ORG}/join/{fresh}").status_code == 200

    data = admin.get(f"/api/org/{ORG}/admin/data").json()
    assert [p["email"] for p in data["people"]] == ["ada@example.org", ERIC]
    assert data["classes"][0]["students"] == 1
    assert any(a["action"] == "class.create" for a in data["audit"])


def test_runs_usage_allowance_and_supervision(backend):
    admin = eric_signs_in()
    cls = new_class(admin)
    ada = student_joins(cls["code"])
    ada.cookies.set("lac_class", cls["cid"])

    r = ada.post("/api/runs", json={"idea": "Do transformers learn syntax before semantics?"})
    assert r.status_code == 200, r.text
    run_id = r.json()["run_id"]
    p = server._runs[run_id]
    uid = ada.get(f"/api/org/{ORG}/me").json()["user"]["uid"]
    assert (p.state["org"], p.state["uid"], p.state["cid"]) == (ORG, uid, cls["cid"])
    assert [m["run_id"] for m in ada.get("/api/runs").json()["runs"]] == [run_id]

    # A stage's LLM calls report tokens; the next save flushes them to the ledger.
    p._on_usage(70_000, 28_000)
    p._on_usage(1_000, 500)
    p.state["artifacts"]["proposals"] = {"Probe syntax in early layers": {"claim": "Syntax first.", "meta": {}}}
    p.save()
    assert orgs.user_usage(ORG, uid) == {"in": 71_000, "out": 28_500}
    p.save()  # nothing new: must not double count
    assert orgs.user_usage(ORG, uid) == {"in": 71_000, "out": 28_500}

    data = admin.get(f"/api/org/{ORG}/admin/data").json()
    row = next(x for x in data["people"] if x["email"] == "ada@example.org")
    assert (row["tokens_in"], row["tokens_out"], row["runs"], row["proposals"]) == (71_000, 28_500, 1, 1)
    assert data["days"][-1]["in"] == 71_000 and data["days"][-1]["active"] == 1
    assert data["runs"][0]["tokens"] == 99_500 and data["runs"][0]["cid"] == cls["cid"]
    assert data["classes"][0]["tokens"] == 99_500

    detail = admin.get(f"/api/org/{ORG}/admin/runs/{run_id}").json()
    assert detail["owner"]["email"] == "ada@example.org" and not detail["expired"]
    assert detail["proposals"][0]["idea"] == "Probe syntax in early layers"
    assert "Syntax first." in detail["proposals"][0]["markdown"]

    r = admin.post(f"/api/org/{ORG}/admin/runs/{run_id}/feedback", json={"text": "Name the probe you will use."})
    assert r.status_code == 200
    work = ada.get(f"/api/org/{ORG}/me/work").json()["runs"]
    assert work[0]["feedback"][0]["text"] == "Name the probe you will use."

    csv_text = admin.get(f"/api/org/{ORG}/admin/export.csv").text
    assert "ada@example.org" in csv_text and "99500" in csv_text

    # Allowance: once spent, LLM stages and new runs are refused with a clear reason.
    admin.patch(f"/api/org/{ORG}/admin/users/{uid}", json={"budget": 50_000})
    r = ada.post(f"/api/runs/{run_id}/subtopics")
    assert r.status_code == 429 and "allowance" in r.json()["detail"]
    assert ada.post("/api/runs", json={"idea": "Another question entirely"}).status_code == 429
    # Raising it lets them continue (the stage then fails only for want of a real LLM).
    admin.patch(f"/api/org/{ORG}/admin/users/{uid}", json={"budget": None})
    assert ada.post("/api/runs", json={"idea": "Another question entirely"}).status_code == 200

    # A run belongs to its owner: a classmate or a stranger holding the run id
    # can neither read it nor spend on it. Staff of the org can read it.
    bob = student_joins(cls["code"], email="bob@example.org", name="Bob")
    for path in ("", "/ideas", "/progress"):
        assert ada.get(f"/api/runs/{run_id}{path}").status_code == 200, path
        assert bob.get(f"/api/runs/{run_id}{path}").status_code == 404, path
        assert client().get(f"/api/runs/{run_id}{path}").status_code == 401, path
    assert admin.get(f"/api/runs/{run_id}").status_code == 200
    assert bob.post(f"/api/runs/{run_id}/subtopics").status_code == 404
    assert client().post(f"/api/runs/{run_id}/subtopics").status_code == 401
    assert bob.post(f"/api/runs/{run_id}/steer", json={"message": "hijack this"}).status_code == 404
    assert client().put(f"/api/runs/{run_id}/subtopics", json={"subtopics": ["x"]}).status_code == 401
    assert bob.get("/api/runs").json()["runs"] == []
    # The platform owner's token-gated export still works without a session.
    assert client().get(f"/api/t/run_export?run_id={run_id}&token=test-admin-token").status_code == 200

    # Pausing an account signs it out everywhere at once, and it can't sign back in.
    admin.patch(f"/api/org/{ORG}/admin/users/{uid}", json={"status": "suspended"})
    assert ada.get(f"/api/org/{ORG}/me").status_code == 401
    r = client().post(f"/api/org/{ORG}/login", json={"email": "ada@example.org", "password": "student pass"})
    assert r.status_code == 403 and "paused" in r.json()["detail"]
    # Signed out, they are just an anonymous visitor: nothing is charged to the org.
    r = ada.post("/api/runs", json={"idea": "Paused accounts cannot run"})
    assert "org" not in server._runs[r.json()["run_id"]].state
    assert ada.get(f"/{ORG}/app", follow_redirects=False).status_code == 302


def test_daily_run_limit_is_per_account(backend):
    admin = eric_signs_in()
    admin.patch(f"/api/org/{ORG}/admin/settings", json={"runs_per_day": 2})
    cls = new_class(admin)
    ada = student_joins(cls["code"])
    for _ in range(2):
        assert ada.post("/api/runs", json={"idea": "A perfectly fine question"}).status_code == 200
    r = ada.post("/api/runs", json={"idea": "A perfectly fine question"})
    assert r.status_code == 429 and "2 runs" in r.json()["detail"]
    # Staff trying the tool are not capped; a second student has their own count.
    assert admin.post("/api/runs", json={"idea": "Staff exploring the tool"}).status_code == 200
    bob = student_joins(cls["code"], email="bob@example.org", name="Bob")
    assert bob.post("/api/runs", json={"idea": "Bob has his own allowance"}).status_code == 200


def test_people_management_and_instructor_scope(backend):
    admin = eric_signs_in()
    a, b = new_class(admin, "Cohort A"), new_class(admin, "Cohort B")
    r = admin.post(f"/api/org/{ORG}/admin/users", json={
        "name": "Tia Teacher", "email": "tia@example.org", "role": "instructor", "classes": [a["cid"]]})
    assert r.status_code == 200, r.text
    tia = client()
    token = r.json()["invite_url"].rsplit("/", 1)[1]
    assert tia.post(f"/api/org/{ORG}/invite/{token}", json={"password": "teacher pass"}).json()["next"] == f"/{ORG}/admin"

    r = admin.post(f"/api/org/{ORG}/admin/users/bulk", json={"classes": [a["cid"]], "people": [
        {"name": "Ann", "email": "ann@example.org"}, {"name": "Ben", "email": "not-an-email"},
        {"name": "Tia again", "email": "tia@example.org"}]})
    out = r.json()
    assert [c["user"]["email"] for c in out["created"]] == ["ann@example.org"]
    assert len(out["errors"]) == 2
    cy = student_joins(b["code"], email="cy@example.org", name="Cy")

    seen = tia.get(f"/api/org/{ORG}/admin/data").json()
    assert [c["name"] for c in seen["classes"]] == ["Cohort A"]
    assert sorted(p["email"] for p in seen["people"]) == ["ann@example.org", "tia@example.org"]
    assert seen["audit"] == []
    cy_uid = cy.get(f"/api/org/{ORG}/me").json()["user"]["uid"]
    ann_uid = out["created"][0]["user"]["uid"]
    assert tia.patch(f"/api/org/{ORG}/admin/users/{cy_uid}", json={"budget": 1}).status_code == 403
    assert tia.patch(f"/api/org/{ORG}/admin/users/{ann_uid}", json={"budget": 123}).status_code == 200
    assert tia.patch(f"/api/org/{ORG}/admin/users/{ann_uid}", json={"role": "admin"}).status_code == 403
    assert tia.delete(f"/api/org/{ORG}/admin/users/{ann_uid}").status_code == 403
    assert tia.patch(f"/api/org/{ORG}/admin/settings", json={"runs_per_day": 99}).status_code == 403
    assert tia.patch(f"/api/org/{ORG}/admin/classes/{b['cid']}", json={"name": "Mine now"}).status_code == 403

    # The only admin can't lock the org out of its own dashboard.
    eric_uid = admin.get(f"/api/org/{ORG}/me").json()["user"]["uid"]
    assert admin.patch(f"/api/org/{ORG}/admin/users/{eric_uid}", json={"role": "student"}).status_code == 400
    assert admin.delete(f"/api/org/{ORG}/admin/users/{eric_uid}").status_code == 400

    # Password reset link, then delete; the email is free to be used again.
    link = admin.post(f"/api/org/{ORG}/admin/users/{ann_uid}/invite").json()["invite_url"]
    ann = client()
    assert ann.post(f"/api/org/{ORG}/invite/{link.rsplit('/', 1)[1]}", json={"password": "ann password"}).status_code == 200
    assert admin.delete(f"/api/org/{ORG}/admin/users/{ann_uid}").status_code == 200
    assert ann.get(f"/api/org/{ORG}/me").status_code == 401
    assert admin.delete(f"/api/org/{ORG}/admin/classes/{b['cid']}").status_code == 200
    assert cy.get(f"/api/org/{ORG}/me").json()["classes"] == []


def test_cross_site_posts_are_refused(backend):
    c = client()
    r = c.post(f"/api/org/{ORG}/login", headers={"origin": "https://evil.example"},
               json={"email": ERIC, "password": "x"})
    assert r.status_code == 403


def test_public_runs_stay_anonymous(backend):
    c = client()
    r = c.post("/api/runs", json={"idea": "An anonymous beta question"})
    assert r.status_code == 200
    run_id = r.json()["run_id"]
    state = server._runs[run_id].state
    assert "org" not in state and "lac_uid" in r.headers.get("set-cookie", "")
    # Beta runs keep working exactly as before: the id alone opens them.
    assert client().get(f"/api/runs/{run_id}").status_code == 200


def _uid(c: TestClient) -> str:
    return c.get(f"/api/org/{ORG}/me").json()["user"]["uid"]


def _org_run(student: TestClient, idea: str, proposal: str | None = None) -> str:
    r = student.post("/api/runs", json={"idea": idea})
    assert r.status_code == 200, r.text
    run_id = r.json()["run_id"]
    p = server._runs[run_id]
    p._on_usage(1_000, 500)
    if proposal:
        p.state["artifacts"]["proposals"] = {proposal: {"claim": proposal + " holds.", "meta": {}}}
    p.save()
    return run_id


def test_turn_in_review_and_announcements(backend):
    admin = eric_signs_in()
    a, b = new_class(admin, "Cohort A"), new_class(admin, "Cohort B")
    ada = student_joins(a["code"])
    ada.cookies.set("lac_class", a["cid"])
    bob = student_joins(b["code"], email="bob@example.org", name="Bob")
    run_id = _org_run(ada, "Can probes find syntax?", "Probe layer 4")

    # The student turns it in; it shows as waiting for review.
    assert bob.post(f"/api/org/{ORG}/me/runs/{run_id}/submit", json={}).status_code == 404
    r = ada.post(f"/api/org/{ORG}/me/runs/{run_id}/submit", json={"note": "Is the kill condition too loose?"})
    assert r.status_code == 200 and r.json()["review"]["state"] == "submitted"
    row = admin.get(f"/api/org/{ORG}/admin/data").json()["runs"][0]
    assert row["review"]["state"] == "submitted" and "kill condition" in row["review"]["note"]
    # Feedback returns it as reviewed; the student sees both.
    admin.post(f"/api/org/{ORG}/admin/runs/{run_id}/feedback", json={"text": "Tighten it to 5%."})
    work = ada.get(f"/api/org/{ORG}/me/work").json()["runs"][0]
    assert work["review"]["state"] == "reviewed" and work["feedback"][0]["text"] == "Tighten it to 5%."
    assert ada.delete(f"/api/org/{ORG}/me/runs/{run_id}/submit").status_code == 409
    # Staff can reopen it (back to waiting) or mark it reviewed without a note.
    r = admin.post(f"/api/org/{ORG}/admin/runs/{run_id}/review", json={"reviewed": False})
    assert r.json()["review"]["state"] == "submitted"
    assert ada.delete(f"/api/org/{ORG}/me/runs/{run_id}/submit").status_code == 200
    assert admin.get(f"/api/org/{ORG}/admin/data").json()["runs"][0]["review"] is None

    # Announcements: org-wide reaches everyone, a classroom's only its members.
    assert admin.post(f"/api/org/{ORG}/admin/announcements", json={"text": "Welcome, everyone!"}).status_code == 200
    r = admin.post(f"/api/org/{ORG}/admin/announcements", json={"text": "Cohort B meets Thursday.", "cid": b["cid"]})
    ann_id = r.json()["announcement"]["id"]
    assert [x["text"] for x in ada.get(f"/api/org/{ORG}/me").json()["announcements"]] == ["Welcome, everyone!"]
    assert {x["text"] for x in bob.get(f"/api/org/{ORG}/me").json()["announcements"]} == {
        "Cohort B meets Thursday.", "Welcome, everyone!"}
    assert admin.post(f"/api/org/{ORG}/admin/announcements", json={"text": "  "}).status_code == 400
    assert admin.delete(f"/api/org/{ORG}/admin/announcements/{ann_id}").status_code == 200
    assert len(bob.get(f"/api/org/{ORG}/me").json()["announcements"]) == 1

    # Exports: runs CSV and a zip of every drafted proposal.
    csv_text = admin.get(f"/api/org/{ORG}/admin/export/runs.csv").text
    assert "Can probes find syntax?" in csv_text and "ada@example.org" in csv_text
    r = admin.get(f"/api/org/{ORG}/admin/export/proposals.zip?cid={a['cid']}")
    assert r.status_code == 200 and r.headers["x-proposal-count"] == "1"
    import io
    import zipfile
    names = zipfile.ZipFile(io.BytesIO(r.content)).namelist()
    assert len(names) == 1 and names[0].startswith("Ada-Lovelace/Probe-layer-4")
    assert "activity" not in admin.get(f"/api/org/{ORG}/admin/export/activity.csv").text[:0]
    assert admin.get(f"/api/org/{ORG}/admin/export/activity.csv").status_code == 200


def test_accounts_resets_bulk_and_privacy(backend):
    admin = eric_signs_in()
    a, b = new_class(admin, "Cohort A"), new_class(admin, "Cohort B")
    ada = student_joins(a["code"])
    ada.cookies.set("lac_class", a["cid"])
    ada_uid = _uid(ada)

    # Forgot password: the answer never reveals whether an account exists,
    # and the request waits for staff in the dashboard.
    for email in ("ada@example.org", "nobody@example.org"):
        assert client().post(f"/api/org/{ORG}/forgot", json={"email": email}).json() == {"ok": True}
    row = next(p for p in admin.get(f"/api/org/{ORG}/admin/data").json()["people"] if p["uid"] == ada_uid)
    assert row["reset_requested"]
    admin.post(f"/api/org/{ORG}/admin/users/{ada_uid}/invite")
    row = next(p for p in admin.get(f"/api/org/{ORG}/admin/data").json()["people"] if p["uid"] == ada_uid)
    assert not row["reset_requested"]

    # Changing a password keeps this device signed in and signs out the others.
    laptop = client()
    laptop.post(f"/api/org/{ORG}/login", json={"email": "ada@example.org", "password": "student pass"})
    assert laptop.get(f"/api/org/{ORG}/me").status_code == 200
    r = ada.post(f"/api/org/{ORG}/me/password", json={"current": "student pass", "new": "a new password"})
    assert r.status_code == 200
    assert ada.get(f"/api/org/{ORG}/me").status_code == 200
    assert laptop.get(f"/api/org/{ORG}/me").status_code == 401
    # Staff can sign someone out everywhere.
    admin.post(f"/api/org/{ORG}/admin/users/{ada_uid}/signout")
    assert ada.get(f"/api/org/{ORG}/me").status_code == 401
    ada.post(f"/api/org/{ORG}/login", json={"email": "ada@example.org", "password": "a new password"})
    assert ada.patch(f"/api/org/{ORG}/me", json={"name": "Ada King"}).json()["user"]["name"] == "Ada King"

    # Staff notes are never shown to the student.
    admin.patch(f"/api/org/{ORG}/admin/users/{ada_uid}", json={"notes": "Strong on methods."})
    assert "notes" not in ada.get(f"/api/org/{ORG}/me").json()["user"]
    row = next(p for p in admin.get(f"/api/org/{ORG}/admin/data").json()["people"] if p["uid"] == ada_uid)
    assert row["notes"] == "Strong on methods."

    # Bulk actions, each checked per person.
    r = admin.post(f"/api/org/{ORG}/admin/users/bulk", json={"classes": [a["cid"]], "people": [
        {"name": "Cy", "email": "cy@example.org"}, {"name": "Di", "email": "di@example.org"}]})
    uids = [c["user"]["uid"] for c in r.json()["created"]]
    eric_uid = _uid(admin)
    r = admin.post(f"/api/org/{ORG}/admin/users/batch", json={"action": "add_class", "cid": b["cid"], "uids": uids})
    assert r.json()["done"] == 2
    r = admin.post(f"/api/org/{ORG}/admin/users/batch", json={"action": "suspend", "uids": uids + [eric_uid]})
    assert r.json()["done"] == 2 and r.json()["errors"][0]["uid"] == eric_uid
    r = admin.post(f"/api/org/{ORG}/admin/users/batch", json={"action": "invite", "uids": uids})
    assert len(r.json()["links"]) == 2
    r = admin.post(f"/api/org/{ORG}/admin/users/batch", json={"action": "budget", "budget": 5000, "uids": uids})
    people = {p["uid"]: p for p in admin.get(f"/api/org/{ORG}/admin/data").json()["people"]}
    assert all(people[u]["status"] == "suspended" and people[u]["budget"] == 5000
               and set(people[u]["classes"]) == {a["cid"], b["cid"]} for u in uids)
    assert admin.post(f"/api/org/{ORG}/admin/users/batch", json={"action": "nope", "uids": uids}).status_code == 400

    # An instructor's bulk actions stop at their own classrooms' students.
    r = admin.post(f"/api/org/{ORG}/admin/users", json={
        "name": "Tia", "email": "tia@example.org", "role": "instructor", "classes": [b["cid"]]})
    tia = client()
    tia.post(f"/api/org/{ORG}/invite/{r.json()['invite_url'].rsplit('/', 1)[1]}", json={"password": "teacher pass"})
    r = tia.post(f"/api/org/{ORG}/admin/users/batch", json={"action": "resume", "uids": uids + [ada_uid]})
    assert r.json()["done"] == 2 and [e["uid"] for e in r.json()["errors"]] == [ada_uid]
    assert tia.post(f"/api/org/{ORG}/admin/users/batch", json={"action": "delete", "uids": uids}).status_code == 403
    assert tia.post(f"/api/org/{ORG}/admin/announcements", json={"text": "To all"}).status_code == 403
    assert tia.post(f"/api/org/{ORG}/admin/announcements", json={"text": "Hi B", "cid": b["cid"]}).status_code == 200
    assert tia.post(f"/api/org/{ORG}/admin/announcements", json={"text": "Hi A", "cid": a["cid"]}).status_code == 403

    # Removing someone with their work deletes the runs themselves.
    run_id = _org_run(ada, "A question to delete", "A proposal to delete")
    r = admin.delete(f"/api/org/{ORG}/admin/users/{ada_uid}?purge=1")
    assert r.json()["purged"] == 1
    assert run_id not in [m["run_id"] for m in admin.get(f"/api/org/{ORG}/admin/data").json()["runs"]]
    server._runs.clear()
    assert pipeline.Pipeline(run_id).state.get("idea") in (None, "")


def test_allowance_is_the_most_generous_classroom(backend):
    admin = eric_signs_in()
    admin.patch(f"/api/org/{ORG}/admin/settings", json={"token_budget": 2_000_000})
    a = new_class(admin, "Cohort A")                     # inherits 2M
    pilot = new_class(admin, "Pilot", budget=300_000)    # stricter
    big = new_class(admin, "Big", budget=5_000_000)      # looser
    ada = student_joins(a["code"])
    uid = _uid(ada)
    allowance = lambda: next(p for p in admin.get(f"/api/org/{ORG}/admin/data").json()["people"]
                             if p["uid"] == uid)["allowance"]
    assert allowance() == 2_000_000
    admin.post(f"/api/org/{ORG}/admin/users/batch", json={"action": "add_class", "cid": pilot["cid"], "uids": [uid]})
    assert allowance() == 2_000_000  # joining a stricter class never lowers it
    admin.post(f"/api/org/{ORG}/admin/users/batch", json={"action": "add_class", "cid": big["cid"], "uids": [uid]})
    assert allowance() == 5_000_000
    admin.patch(f"/api/org/{ORG}/admin/classes/{big['cid']}", json={"archived": True})
    assert allowance() == 2_000_000  # archived classrooms stop counting
    admin.patch(f"/api/org/{ORG}/admin/users/{uid}", json={"budget": 10})
    assert allowance() == 10  # a personal allowance always wins


def test_org_monthly_cap(backend):
    admin = eric_signs_in()
    cls = new_class(admin)
    ada = student_joins(cls["code"])
    run_id = _org_run(ada, "First question of the month")
    data = admin.get(f"/api/org/{ORG}/admin/data").json()
    assert data["month"]["tokens"] == 1_500 and data["month"]["cap"] == 0
    admin.patch(f"/api/org/{ORG}/admin/settings", json={"monthly_cap": 1_000})
    orgs._month_cache.clear()
    orgs._gate_cache.clear()
    r = ada.post(f"/api/runs/{run_id}/subtopics")
    assert r.status_code == 429 and "this month" in r.json()["detail"]
    assert ada.post("/api/runs", json={"idea": "Over the org's monthly budget"}).status_code == 429
    # Staff are not held by it.
    assert admin.post("/api/runs", json={"idea": "Admin checking things"}).status_code == 200


def test_teams_share_runs(backend):
    admin = eric_signs_in()
    cls = new_class(admin)
    ada = student_joins(cls["code"])
    bob = student_joins(cls["code"], email="bob@example.org", name="Bob")
    cy = student_joins(cls["code"], email="cy@example.org", name="Cy")
    ada.cookies.set("lac_class", cls["cid"])

    # Ada starts a team; Bob joins with its code; Cy, outside, sees nothing.
    assert ada.get(f"/api/org/{ORG}/me").json()["team"] is None
    r = ada.post(f"/api/org/{ORG}/me/team", json={"name": "  Syntax  Probers "})
    assert r.status_code == 200, r.text
    team = r.json()["team"]
    assert team["name"] == "Syntax Probers" and [m["name"] for m in team["members"]] == ["Ada Lovelace"]
    assert ada.post(f"/api/org/{ORG}/me/team", json={"name": "Again"}).status_code == 409
    assert bob.post(f"/api/org/{ORG}/me/team/join", json={"code": "ZZZZZZ"}).status_code == 404
    r = bob.post(f"/api/org/{ORG}/me/team/join", json={"code": team["code"].lower()})
    assert r.status_code == 200 and len(r.json()["team"]["members"]) == 2
    assert all("email" not in m for m in r.json()["team"]["members"])

    run_id = ada.post("/api/runs", json={"idea": "Do transformers learn syntax first?"}).json()["run_id"]
    p = server._runs[run_id]
    p.state["artifacts"]["proposals"] = {"Probe it": {"claim": "x", "meta": {}}}
    p.save()

    # A teammate can read, drive and see the run, and turn it in; an outsider cannot.
    for path in ("", "/ideas", "/progress"):
        assert bob.get(f"/api/runs/{run_id}{path}").status_code == 200, path
        assert cy.get(f"/api/runs/{run_id}{path}").status_code == 404, path
    assert bob.post(f"/api/runs/{run_id}/steer", json={"message": "look at layer 3"}).status_code != 404
    assert cy.post(f"/api/runs/{run_id}/steer", json={"message": "hijack"}).status_code == 404
    assert [m["run_id"] for m in bob.get("/api/runs").json()["runs"]] == [run_id]
    assert cy.get("/api/runs").json()["runs"] == []
    work = bob.get(f"/api/org/{ORG}/me/work").json()["runs"]
    assert work[0]["run_id"] == run_id and work[0]["by"] == "Ada Lovelace"
    assert ada.get(f"/api/org/{ORG}/me/work").json()["runs"][0]["by"] == ""
    assert cy.get(f"/api/org/{ORG}/me/work").json()["runs"] == []
    assert bob.post(f"/api/org/{ORG}/me/runs/{run_id}/submit", json={}).status_code == 200
    assert cy.post(f"/api/org/{ORG}/me/runs/{run_id}/submit", json={}).status_code == 404

    # Feedback on the run reaches the whole team.
    admin.post(f"/api/org/{ORG}/admin/runs/{run_id}/feedback", json={"text": "Name your probe."})
    assert bob.get(f"/api/org/{ORG}/me/work").json()["runs"][0]["feedback"][0]["text"] == "Name your probe."

    # The dashboard lists the team with its pooled numbers.
    data = admin.get(f"/api/org/{ORG}/admin/data").json()
    row = data["teams"][0]
    assert row["name"] == "Syntax Probers" and len(row["members"]) == 2 and row["runs"] == 1

    # Five at most; a full team refuses a sixth.
    others = [student_joins(cls["code"], email=f"s{i}@example.org", name=f"S{i}") for i in range(4)]
    for o in others[:3]:
        assert o.post(f"/api/org/{ORG}/me/team/join", json={"code": team["code"]}).status_code == 200
    assert others[3].post(f"/api/org/{ORG}/me/team/join", json={"code": team["code"]}).status_code == 409

    # Leaving ends access to teammates' runs but not to your own.
    assert bob.delete(f"/api/org/{ORG}/me/team").status_code == 200
    assert bob.get(f"/api/runs/{run_id}").status_code == 404
    assert bob.delete(f"/api/org/{ORG}/me/team").status_code == 404

    # Staff can rename, add and remove people, and delete a team.
    cy_uid = cy.get(f"/api/org/{ORG}/me").json()["user"]["uid"]
    r = admin.patch(f"/api/org/{ORG}/admin/teams/{team['tid']}", json={"name": "Probers", "add": [cy_uid]})
    assert r.status_code == 200 and r.json()["team"]["name"] == "Probers"
    assert cy.get(f"/api/runs/{run_id}").status_code == 200
    r = admin.patch(f"/api/org/{ORG}/admin/teams/{team['tid']}", json={"remove": [cy_uid]})
    assert cy.get(f"/api/runs/{run_id}").status_code == 404
    assert admin.delete(f"/api/org/{ORG}/admin/teams/{team['tid']}").status_code == 200
    assert ada.get(f"/api/org/{ORG}/me").json()["team"] is None
    assert ada.get(f"/api/runs/{run_id}").status_code == 200  # your own run stays yours
    # Staff can make a team from scratch; it must be students of that classroom.
    bob_uid = bob.get(f"/api/org/{ORG}/me").json()["user"]["uid"]
    r = admin.post(f"/api/org/{ORG}/admin/teams", json={"name": "Duo", "cid": cls["cid"], "members": [bob_uid, cy_uid]})
    assert r.status_code == 200 and len(r.json()["team"]["members"]) == 2


class _FakeResp:
    status_code = 200

    def __init__(self, lines):
        self._lines = lines

    def iter_lines(self, decode_unicode=True):
        return iter(self._lines)

    def close(self):
        pass


def test_llm_reports_token_usage(monkeypatch):
    seen = []
    c = llm.LLMClient(model="m", sink=lambda _chunk: None, on_usage=lambda i, o: seen.append((i, o)))
    lines = [
        'data: ' + json.dumps({"choices": [{"delta": {"content": "hel"}}]}),
        'data: ' + json.dumps({"choices": [{"delta": {"content": "lo"}}]}),
        'data: ' + json.dumps({"choices": [], "usage": {"prompt_tokens": 120, "completion_tokens": 9, "total_tokens": 150}}),
        "data: [DONE]",
    ]
    sent = {}

    def post(url, **kw):
        sent.update(kw["json"])
        return _FakeResp(lines)

    monkeypatch.setattr(c._session, "post", post)
    assert c.chat("sys", "user") == "hello"
    assert sent["stream_options"] == {"include_usage": True}
    assert seen == [(120, 30)]  # reasoning tokens billed outside completion_tokens are counted

    # No usage block at all: estimate rather than record zero.
    seen.clear()
    monkeypatch.setattr(c._session, "post", lambda url, **kw: _FakeResp(lines[:2] + ["data: [DONE]"]))
    c.chat("s" * 400, "u" * 400)
    assert seen == [(200, 1)]


def test_announcement_feed_retains_and_filters_before_pagination(backend, monkeypatch):
    admin = eric_signs_in()
    a, b = new_class(admin, "Feed A"), new_class(admin, "Feed B")
    ada = student_joins(a["code"])
    monkeypatch.setattr(orgs, "now_iso", lambda: "2026-01-01T00:00:00+00:00")
    author = {"uid": "staff", "name": "Staff"}
    for i in range(55):
        orgs.post_announcement(ORG, author, f"Visible {i}", a["cid"])
    for i in range(8):
        orgs.post_announcement(ORG, author, f"Private {i}", b["cid"])
    assert len(orgs.announcements(ORG)) == 63
    url = f"/api/org/{ORG}/announcements"
    assert client().get(url).status_code == 401
    seen, cursor = [], None
    while True:
        response = ada.get(url, params={"limit": 20, **({"cursor": cursor} if cursor else {})})
        assert response.status_code == 200, response.text
        page = response.json()
        seen.extend(page["announcements"])
        cursor = page["next_cursor"]
        if not cursor:
            break
    assert len(seen) == 55
    assert len({item["id"] for item in seen}) == 55
    assert all(item["cid"] == a["cid"] for item in seen)
    assert [item["id"] for item in seen] == sorted((item["id"] for item in seen), reverse=True)
    assert ada.get(url, params={"cursor": "invalid"}).status_code == 400


def test_announcement_edit_permissions_and_legacy(backend):
    admin = eric_signs_in()
    a, b = new_class(admin, "A"), new_class(admin, "B")
    r = admin.post(f"/api/org/{ORG}/admin/users", json={"name": "Teacher", "email": "teacher@example.org", "role": "instructor", "classes": [a["cid"]]})
    teacher = client()
    teacher.post(f"/api/org/{ORG}/invite/{r.json()['invite_url'].rsplit('/', 1)[1]}", json={"password": "teacher pass"})
    url = f"/api/org/{ORG}/admin/announcements"
    ann = teacher.post(url, json={"title": "First", "text": "Hello", "cid": a["cid"]}).json()["announcement"]
    assert ann["title"] == "First"
    target = f"{url}/{ann['id']}"
    assert teacher.patch(target, json={"title": "Revised", "text": "Updated", "cid": b["cid"]}).status_code == 403
    edited = teacher.patch(target, json={"title": "Revised", "text": "Updated", "cid": a["cid"]})
    assert edited.status_code == 200
    result = edited.json()["announcement"]
    assert result["title"] == "Revised" and result["updated_by"] == _uid(teacher)
    assert result["at"] == ann["at"] and result["by"] == ann["by"]
    other = admin.post(url, json={"text": "Legacy", "cid": a["cid"]}).json()["announcement"]
    assert teacher.patch(f"{url}/{other['id']}", json={"title": "No", "text": "No", "cid": a["cid"]}).status_code == 403
    assert admin.patch(f"{url}/{other['id']}", json={"title": "Legacy updated", "text": "Yes", "cid": ""}).status_code == 200
    assert admin.patch(target, json={"title": " ", "text": "Updated", "cid": ""}).status_code == 400
    assert client().patch(target, json={"title": "Bad", "text": "Bad"}).status_code == 401


def test_announcement_home_requires_sign_in_and_links_to_research(backend):
    admin = eric_signs_in()
    cls = new_class(admin, "A")
    student = student_joins(cls["code"])
    url = f"/{ORG}/announcements"
    assert client().get(url, follow_redirects=False).status_code == 302
    page = student.get(url)
    assert page.status_code == 200
    assert "announcement-home.js" in page.text
    assert f"/{ORG}/app" in page.text or "LACUNA_ORG" in page.text
