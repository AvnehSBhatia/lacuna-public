"""HTTP layer for organizations: the /{org} pages, account endpoints, the
staff dashboard API, and the token-gated platform endpoints that create orgs.

Thin on purpose — rules live in orgs.py. Every mutating route checks Origin
(the session cookie is SameSite=Lax; this is the second lock), and every staff
action lands in the org's audit log.
"""

import base64
import binascii
import csv
import hmac
import io
import json
import re
import shutil
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlparse

from fastapi import APIRouter, Body, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response, StreamingResponse

from . import orgs, storage
from .config import ADMIN_TOKEN, IS_VERCEL, PRICE_IN_PER_M, PRICE_OUT_PER_M, SESSION_TTL_DAYS

router = APIRouter()
COOKIE = "lac_sess"
STATIC = Path(__file__).parent / "static"


# ------------------------------------------------------------- helpers ----


def session_user(request: Request) -> tuple[str, dict] | None:
    """(org slug, user) for the request's session cookie, or None. A storage
    failure reads as signed-out rather than an error page."""
    token = request.cookies.get(COOKIE)
    if not token:
        return None
    try:
        return orgs.resolve_session(token)
    except storage.StorageError:
        return None


def _org(slug: str) -> dict:
    org = orgs.get_org(slug)
    if not org:
        raise HTTPException(404, "Unknown organization")
    return org


def _user(request: Request, slug: str) -> dict:
    sess = session_user(request)
    if not sess or sess[0] != slug:
        raise HTTPException(401, "Sign in to continue.")
    if sess[1].get("status") == "suspended":
        raise HTTPException(403, "This account is paused. Contact your instructor.")
    return sess[1]


def _staff(request: Request, slug: str) -> dict:
    user = _user(request, slug)
    if user.get("role") not in orgs.STAFF:
        raise HTTPException(403, "Staff only.")
    return user


def _admin(request: Request, slug: str) -> dict:
    user = _user(request, slug)
    if user.get("role") != "admin":
        raise HTTPException(403, "Only an organization admin can do that.")
    return user


def _same_origin(request: Request) -> None:
    origin = request.headers.get("origin")
    if not origin:
        return
    hosts = {request.headers.get("host"), request.headers.get("x-forwarded-host")}
    if urlparse(origin).netloc not in hosts:
        raise HTTPException(403, "Cross-site request refused.")


def _base(request: Request) -> str:
    proto = (request.headers.get("x-forwarded-proto") or request.url.scheme).split(",")[0]
    host = request.headers.get("x-forwarded-host") or request.headers.get("host") or request.url.netloc
    return f"{proto}://{host}"


def _ip(request: Request) -> str:
    return (request.headers.get("x-forwarded-for") or "").split(",")[0].strip() \
        or (request.client.host if request.client else "unknown")


def _signed_in(payload: dict, token: str) -> JSONResponse:
    resp = JSONResponse(payload)
    resp.set_cookie(COOKIE, token, max_age=SESSION_TTL_DAYS * 86400, httponly=True,
                    samesite="lax", secure=IS_VERCEL, path="/")
    return resp


def _home(slug: str, user: dict) -> str:
    return f"/{slug}/admin" if user.get("role") in orgs.STAFF else f"/{slug}/app"


def _invite_url(request: Request, slug: str, uid: str) -> str:
    return f"{_base(request)}/{slug}/invite/{orgs.make_invite(slug, uid)}"


def _str(body: dict, key: str, default: str = "") -> str:
    val = body.get(key, default) if isinstance(body, dict) else default
    return val if isinstance(val, str) else default


# --------------------------------------------------------------- pages ----

_pages: dict[str, tuple[float, str]] = {}


def _read(name: str) -> str:
    path = STATIC / name
    mtime = path.stat().st_mtime
    hit = _pages.get(name)
    if not hit or hit[0] != mtime:
        hit = (mtime, path.read_text(encoding="utf-8"))
        _pages[name] = hit
    return hit[1]


def _page(name: str, org: dict, extra: dict | None = None, head: str = "") -> HTMLResponse:
    cfg = json.dumps({**orgs.public_org(org), **(extra or {})}).replace("<", "\\u003c")
    html = _read(name).replace(
        "</head>", f"<script>window.LACUNA_ORG = {cfg};</script>{head}</head>", 1)
    return HTMLResponse(html, headers={"Cache-Control": "no-store"})


def _canonical(slug: str, org: dict, tail: str = "") -> RedirectResponse | None:
    if slug != org["slug"]:
        return RedirectResponse(f"/{org['slug']}{tail}", 308)
    return None


@router.get("/{slug}")
def org_home(slug: str, request: Request):
    org = _org(slug)
    sess = session_user(request)
    if sess and sess[0] == org["slug"] and sess[1].get("status") != "suspended":
        return RedirectResponse(_home(org["slug"], sess[1]), 302)
    return _canonical(slug, org) or _page("org.html", org)


@router.get("/{slug}/join")
@router.get("/{slug}/join/{code}")
@router.get("/{slug}/invite/{code}")
def org_portal(slug: str, request: Request, code: str = ""):
    org = _org(slug)
    return _page("org.html", org)


@router.get("/{slug}/app")
def org_app(slug: str, request: Request):
    org = _org(slug)
    sess = session_user(request)
    if not sess or sess[0] != org["slug"] or sess[1].get("status") == "suspended":
        return RedirectResponse(f"/{org['slug']}", 302)
    user = sess[1]
    return _page("index.html", org, {
        "user": {"name": user["name"], "role": user["role"], "uid": user["uid"]},
    }, head='<script src="/static/org-chrome.js" defer></script>')


@router.get("/{slug}/announcements")
def org_announcement_home(slug: str, request: Request):
    org = _org(slug)
    sess = session_user(request)
    if not sess or sess[0] != org["slug"] or sess[1].get("status") == "suspended":
        return RedirectResponse(f"/{org['slug']}", 302)
    return _page("announcement-home.html", org)


@router.get("/{slug}/admin")
def org_admin(slug: str, request: Request):
    org = _org(slug)
    sess = session_user(request)
    if not sess or sess[0] != org["slug"] or sess[1].get("status") == "suspended":
        return RedirectResponse(f"/{org['slug']}", 302)
    if sess[1].get("role") not in orgs.STAFF:
        return RedirectResponse(f"/{org['slug']}/app", 302)
    return _page("admin.html", org)


# ------------------------------------------------------------- account ----


@router.post("/api/org/{slug}/login")
def api_login(slug: str, request: Request, body: dict = Body(...)):
    _same_origin(request)
    org = _org(slug)
    email = _str(body, "email").strip().lower()
    orgs.throttle("login", f"{email}|{_ip(request)}", 10)
    user = orgs.login(org["slug"], email, _str(body, "password"))
    return _signed_in({"ok": True, "next": _home(org["slug"], user)},
                      orgs.new_session(org["slug"], user["uid"]))


@router.post("/api/org/{slug}/logout")
def api_logout(slug: str, request: Request):
    _same_origin(request)
    token = request.cookies.get(COOKIE)
    if token:
        try:
            orgs.end_session(token)
        except storage.StorageError:
            pass
    resp = JSONResponse({"ok": True})
    resp.delete_cookie(COOKIE, path="/")
    return resp


@router.get("/api/org/{slug}/join/{code}")
def api_join_peek(slug: str, code: str, request: Request):
    """Lets the join form confirm which classroom a code opens before the
    student types anything else."""
    org = _org(slug)
    orgs.throttle("peek", _ip(request), 40)
    cls = orgs.class_by_code(org["slug"], code)
    return {"name": cls["name"], "description": cls.get("description", ""),
            "email_domain": org["settings"].get("email_domain", "")}


@router.post("/api/org/{slug}/join")
def api_join(slug: str, request: Request, body: dict = Body(...)):
    _same_origin(request)
    org = _org(slug)
    orgs.throttle("join", _ip(request), 20)
    user = orgs.join_new(org["slug"], _str(body, "code"), _str(body, "name"),
                         _str(body, "email"), _str(body, "password"))
    orgs.audit(org["slug"], user, "joined", f"{user['email']} joined with a class code")
    return _signed_in({"ok": True, "next": f"/{org['slug']}/app"},
                      orgs.new_session(org["slug"], user["uid"]))


@router.get("/api/org/{slug}/invite/{token}")
def api_invite_peek(slug: str, token: str, request: Request):
    org = _org(slug)
    orgs.throttle("peek", _ip(request), 40)
    found = orgs.peek_invite(token)
    if not found or found[0] != org["slug"]:
        raise HTTPException(410, "This invite link has expired or was already used. Ask for a new one.")
    return {"name": found[1]["name"], "email": found[1]["email"], "role": found[1]["role"]}


@router.post("/api/org/{slug}/invite/{token}")
def api_invite_redeem(slug: str, token: str, request: Request, body: dict = Body(...)):
    _same_origin(request)
    org = _org(slug)
    found = orgs.peek_invite(token)
    if not found or found[0] != org["slug"]:
        raise HTTPException(410, "This invite link has expired or was already used. Ask for a new one.")
    _, user = orgs.redeem_invite(token, _str(body, "password"))
    if user.get("status") == "suspended":
        raise HTTPException(403, "This account is paused. Contact your instructor.")
    orgs.audit(org["slug"], user, "activated", f"{user['email']} set a password")
    return _signed_in({"ok": True, "next": _home(org["slug"], user)},
                      orgs.new_session(org["slug"], user["uid"]))


def _team_view(slug: str, team: dict | None, cls_map: dict) -> dict | None:
    """A team as its own members see it: names, never emails."""
    if not team:
        return None
    people = orgs.users(slug)
    return {"tid": team["tid"], "name": team["name"], "cid": team["cid"],
            "class": cls_map.get(team["cid"], {}).get("name", ""), "code": team["code"],
            "max": orgs.TEAM_MAX,
            "members": [{"uid": u, "name": people.get(u, {}).get("name", "Removed account")}
                        for u in team["members"]]}


@router.post("/api/org/{slug}/me/team")
def api_team_create(slug: str, request: Request, body: dict = Body(...)):
    """A student starts a team in one of their classrooms and shares its code."""
    _same_origin(request)
    org = _org(slug)
    user = _user(request, org["slug"])
    if user["role"] != "student":
        raise HTTPException(400, "Teams are for students.")
    mine = user.get("classes", [])
    cid = _str(body, "cid") or (mine[0] if mine else "")
    if cid not in mine:
        raise HTTPException(400, "Join a classroom first, then make your team.")
    team = orgs.create_team(org["slug"], _str(body, "name"), cid, [user["uid"]], by=user["uid"])
    orgs.audit(org["slug"], user, "team.create", team["name"])
    return {"team": _team_view(org["slug"], team, orgs.classes(org["slug"]))}


@router.post("/api/org/{slug}/me/team/join")
def api_team_join(slug: str, request: Request, body: dict = Body(...)):
    _same_origin(request)
    org = _org(slug)
    user = _user(request, org["slug"])
    orgs.throttle("tjoin", _ip(request), 20)
    team = orgs.join_team(org["slug"], user["uid"], _str(body, "code"))
    orgs.audit(org["slug"], user, "team.join", team["name"])
    return {"team": _team_view(org["slug"], team, orgs.classes(org["slug"]))}


@router.delete("/api/org/{slug}/me/team")
def api_team_leave(slug: str, request: Request):
    _same_origin(request)
    org = _org(slug)
    user = _user(request, org["slug"])
    team = orgs.team_of(org["slug"], user["uid"])
    orgs.leave_team(org["slug"], user["uid"])
    orgs.audit(org["slug"], user, "team.leave", (team or {}).get("name", ""))
    return {"ok": True}


@router.get("/api/org/{slug}/me")
def api_me(slug: str, request: Request):
    org = _org(slug)
    user = _user(request, org["slug"])
    cls_map = orgs.classes(org["slug"], cached=True)
    usage = orgs.user_usage(org["slug"], user["uid"])
    mine = set(user.get("classes", []))
    cutoff = (datetime.now(timezone.utc) - timedelta(days=60)).isoformat(timespec="seconds")
    news = [a for a in orgs.announcements(org["slug"])
            if (not a.get("cid") or a["cid"] in mine or user["role"] == "admin") and a.get("at", "") >= cutoff]
    return {
        "user": orgs.safe_user(user),
        "team": _team_view(org["slug"], orgs.team_of(org["slug"], user["uid"]), cls_map),
        "classes": [{"cid": c, "name": cls_map[c]["name"]} for c in user.get("classes", []) if c in cls_map],
        "usage": {**usage, "budget": orgs.effective_budget(org, user, cls_map)},
        "runs_per_day": org["settings"].get("runs_per_day", 0),
        "announcements": [{**a, "class": cls_map.get(a.get("cid"), {}).get("name", "")} for a in news[:10]],
    }


@router.get("/api/org/{slug}/announcements")
def api_announcement_feed(slug: str, request: Request, limit: int = 20, cursor: str = ""):
    org = _org(slug)
    user = _user(request, org["slug"])
    limit = max(1, min(limit, 50))
    before = None
    if cursor:
        try:
            before = json.loads(base64.urlsafe_b64decode(cursor.encode("ascii")))
            if not isinstance(before, list) or len(before) != 2 or not all(isinstance(x, str) for x in before):
                raise ValueError()
            before = tuple(before)
        except (ValueError, UnicodeError, binascii.Error):
            raise HTTPException(400, "Invalid announcement cursor.")
    mine = set(user.get("classes", []))
    visible = [a for a in orgs.announcements(org["slug"])
               if (not a.get("cid") or a["cid"] in mine or user["role"] == "admin")
               and (before is None or (a.get("at") or "", a.get("id") or "") < before)]
    visible.sort(key=lambda a: (a.get("at") or "", a.get("id") or ""), reverse=True)
    page = visible[:limit]
    cls_map = orgs.classes(org["slug"], cached=True)
    next_cursor = None
    if len(visible) > limit:
        last = page[-1]
        next_cursor = base64.urlsafe_b64encode(json.dumps([last.get("at") or "", last.get("id") or ""]).encode()).decode()
    return {"announcements": [{**a, "class": cls_map.get(a.get("cid"), {}).get("name", "")} for a in page],
            "next_cursor": next_cursor}


@router.patch("/api/org/{slug}/me")
def api_me_update(slug: str, request: Request, body: dict = Body(...)):
    """People fix their own display name."""
    _same_origin(request)
    org = _org(slug)
    user = _user(request, org["slug"])
    updated = orgs.update_user(org["slug"], user["uid"], {"name": _str(body, "name")})
    return {"user": orgs.safe_user(updated)}


@router.post("/api/org/{slug}/forgot")
def api_forgot(slug: str, request: Request, body: dict = Body(...)):
    """'Forgot password': queue a request for staff. The answer is the same
    whether or not the email has an account, so it can't be used to probe."""
    _same_origin(request)
    org = _org(slug)
    orgs.throttle("forgot", _ip(request), 10)
    orgs.request_reset(org["slug"], _str(body, "email"))
    return {"ok": True}


@router.post("/api/org/{slug}/me/signout-others")
def api_me_signout_others(slug: str, request: Request):
    _same_origin(request)
    org = _org(slug)
    user = _user(request, org["slug"])
    orgs.end_all_sessions(org["slug"], user["uid"])
    orgs.audit(org["slug"], user, "user.signout", f"{user['email']} signed out other devices")
    return _signed_in({"ok": True}, orgs.new_session(org["slug"], user["uid"]))


@router.post("/api/org/{slug}/me/runs/{run_id}/submit")
def api_me_submit(slug: str, run_id: str, request: Request, body: dict = Body(default={})):
    """Turn a run in for instructor feedback."""
    _same_origin(request)
    org = _org(slug)
    user = _user(request, org["slug"])
    rev = orgs.submit_run(org["slug"], run_id, user["uid"], _str(body, "note"))
    orgs.audit(org["slug"], user, "run.submit", f"turned in run {run_id}")
    return {"review": rev}


@router.delete("/api/org/{slug}/me/runs/{run_id}/submit")
def api_me_unsubmit(slug: str, run_id: str, request: Request):
    _same_origin(request)
    org = _org(slug)
    user = _user(request, org["slug"])
    orgs.unsubmit_run(org["slug"], run_id, user["uid"])
    return {"review": None}


@router.get("/api/org/{slug}/me/work")
def api_my_work(slug: str, request: Request):
    """The signed-in person's own runs, with any instructor feedback."""
    org = _org(slug)
    user = _user(request, org["slug"])
    return {"runs": orgs.work_of(org["slug"], user["uid"])}


@router.post("/api/org/{slug}/me/join")
def api_me_join(slug: str, request: Request, body: dict = Body(...)):
    _same_origin(request)
    org = _org(slug)
    user = _user(request, org["slug"])
    orgs.throttle("join", _ip(request), 20)
    cls = orgs.join_existing(org["slug"], user["uid"], _str(body, "code"))
    return {"ok": True, "class": {"cid": cls["cid"], "name": cls["name"]}}


@router.post("/api/org/{slug}/me/password")
def api_me_password(slug: str, request: Request, body: dict = Body(...)):
    _same_origin(request)
    org = _org(slug)
    user = _user(request, org["slug"])
    orgs.set_password(org["slug"], user["uid"], _str(body, "current"), _str(body, "new"))
    orgs.audit(org["slug"], user, "user.password", f"{user['email']} changed their password")
    # Other devices are signed out; this one gets a fresh session.
    return _signed_in({"ok": True}, orgs.new_session(org["slug"], user["uid"]))


# ----------------------------------------------------------- dashboard ----


def _visible(me: dict, snap: dict) -> tuple[set[str], set[str]]:
    """(classroom ids, user ids) this staff member may see. Admins see the
    whole org; instructors see the classrooms they teach and those students."""
    cls, users = snap["classes"], snap["users"]
    if me.get("role") == "admin":
        return set(cls), set(users)
    cids = {cid for cid, c in cls.items() if me["uid"] in c.get("instructors", [])}
    uids = {uid for uid, u in users.items()
            if u.get("role") == "student" and cids & set(u.get("classes", []))}
    return cids, uids | {me["uid"]}


def _can_touch(me: dict, target: dict, snap: dict) -> None:
    if me.get("role") == "admin":
        return
    _, uids = _visible(me, snap)
    if target["uid"] not in uids or target.get("role") != "student":
        raise HTTPException(403, "You can only manage students in your own classrooms.")


def _recent_days(n: int) -> list[str]:
    today = datetime.now(timezone.utc)
    return [(today - timedelta(days=i)).strftime("%Y%m%d") for i in range(n - 1, -1, -1)]


@router.get("/api/org/{slug}/admin/data")
def api_admin_data(slug: str, request: Request):
    org = _org(slug)
    me = _staff(request, org["slug"])
    snap = orgs.snapshot(org["slug"])
    cids, uids = _visible(me, snap)
    cls_map, usage = snap["classes"], snap["usage"]

    per_user: dict[str, dict] = {}
    for m in snap["runs"].values():
        ent = per_user.setdefault(m.get("uid"), {"runs": 0, "proposals": 0, "last_run": ""})
        ent["runs"] += 1
        ent["proposals"] += len(m.get("proposals") or [])
        ent["last_run"] = max(ent["last_run"], m.get("created_at") or "")

    days = _recent_days(30)
    week = set(days[-7:])
    series, week_tokens = [], {}
    for d in days:
        row = snap["days"].get(d, {})
        tin = sum(v["in"] for u, v in row.items() if u in uids)
        tout = sum(v["out"] for u, v in row.items() if u in uids)
        series.append({"day": d, "in": tin, "out": tout,
                       "active": sum(1 for u in row if u in uids)})
        if d in week:
            for u, v in row.items():
                week_tokens[u] = week_tokens.get(u, 0) + v["in"] + v["out"]

    people = []
    for uid in uids:
        u = snap["users"][uid]
        use = usage.get(uid, {"in": 0, "out": 0})
        stats = per_user.get(uid, {})
        people.append({
            **orgs.safe_user(u), "notes": u.get("notes", ""),
            "reset_requested": snap["resets"].get(uid, ""),
            "tokens_in": use["in"], "tokens_out": use["out"],
            "allowance": orgs.effective_budget(org, u, cls_map),
            "runs": stats.get("runs", 0), "proposals": stats.get("proposals", 0),
            "last_run": stats.get("last_run", ""),
            "last_seen": snap["seen"].get(uid, ""),
            "week_tokens": week_tokens.get(uid, 0),
        })
    people.sort(key=lambda p: p["name"].lower())

    rooms = []
    for cid in cids:
        c = cls_map[cid]
        members = [p for p in people if cid in p.get("classes", []) and p["role"] == "student"]
        rooms.append({**c, "students": len(members),
                      "tokens": sum(p["tokens_in"] + p["tokens_out"] for p in members),
                      "runs": sum(p["runs"] for p in members),
                      "proposals": sum(p["proposals"] for p in members)})
    rooms.sort(key=lambda c: (c.get("archived", False), c["name"].lower()))

    run_rows = []
    for m in snap["runs"].values():
        if m.get("uid") not in uids:
            continue
        use = snap["run_usage"].get(m["run_id"], {"in": 0, "out": 0})
        run_rows.append({**m, "tokens": use["in"] + use["out"],
                         "feedback": len(snap["feedback"].get(m["run_id"], [])),
                         "review": snap["reviews"].get(m["run_id"])})
    run_rows.sort(key=lambda m: m.get("created_at") or "", reverse=True)

    team_rows = []
    for t in snap["teams"].values():
        if t.get("cid") not in cids:
            continue
        mem = set(t.get("members", []))
        mine = [m for m in snap["runs"].values() if m.get("uid") in mem]
        team_rows.append({**t, "runs": len(mine),
                          "proposals": sum(len(m.get("proposals") or []) for m in mine),
                          "tokens": sum(usage.get(u, {"in": 0, "out": 0})["in"]
                                        + usage.get(u, {"in": 0, "out": 0})["out"] for u in mem)})
    team_rows.sort(key=lambda t: t["name"].lower())

    return {
        "org": {**orgs.public_org(org), "settings": org["settings"]},
        "me": orgs.safe_user(me),
        "base": _base(request),
        "classes": rooms,
        "teams": team_rows,
        "people": people,
        "runs": run_rows[:500],
        "run_total": len(run_rows),
        "days": series,
        "prices": {"in": PRICE_IN_PER_M, "out": PRICE_OUT_PER_M},
        "audit": orgs.audit_log(org["slug"]) if me["role"] == "admin" else [],
        "announcements": [a for a in snap["announcements"]
                          if not a.get("cid") or a["cid"] in cids][:50],
        "month": {"tokens": snap["month_tokens"],
                  "cap": int(org["settings"].get("monthly_cap") or 0),
                  "label": datetime.now(timezone.utc).strftime("%B %Y")},
    }


@router.get("/api/org/{slug}/admin/runs/{run_id}")
def api_admin_run(slug: str, run_id: str, request: Request):
    """One student's run in full: what they asked, what they read, the
    verdicts, and every drafted proposal as markdown."""
    org = _org(slug)
    me = _staff(request, org["slug"])
    snap = orgs.snapshot(org["slug"])
    meta = snap["runs"].get(run_id)
    if not meta or meta.get("uid") not in _visible(me, snap)[1]:
        raise HTTPException(404, "Unknown run")
    from . import stages
    from .pipeline import Pipeline

    state = Pipeline(run_id).state
    owner = snap["users"].get(meta.get("uid"), {})
    out = {
        "run": meta,
        "owner": {"uid": owner.get("uid"), "name": owner.get("name", "Removed account"),
                  "email": owner.get("email", "")},
        "feedback": snap["feedback"].get(run_id, []),
        "review": snap["reviews"].get(run_id),
        "usage": snap["run_usage"].get(run_id, {"in": 0, "out": 0}),
        "expired": state.get("status") == "new" or state.get("org") != org["slug"],
        "subtopics": [], "papers": [], "verdicts": [], "proposals": [],
    }
    if out["expired"]:
        return out
    arts = state.get("artifacts", {})
    out["subtopics"] = arts.get("subtopics", [])
    out["steering"] = state.get("active_steering") or ""
    out["papers"] = [{"title": p.get("title", ""), "url": p.get("url", ""),
                      "authors": (p.get("authors") or [])[:3], "year": p.get("year"),
                      "venue": p.get("venue", "")} for p in arts.get("papers", [])]
    dives = arts.get("deep_dives", {})
    for idea_text, dive in dives.items():
        out["verdicts"].append({
            "idea": idea_text, "verdict": dive.get("verdict", ""),
            "confidence": dive.get("confidence", ""),
            "contribution_type": dive.get("contribution_type", ""),
            "main_risk": dive.get("main_risk", ""),
            "closest": [{"title": w.get("title", ""), "url": w.get("url", "")}
                        for w in (dive.get("closest_works") or [])[:5] if isinstance(w, dict)],
        })
    sources = arts.get("dataset_sources", {})
    for idea_text, proposal in arts.get("proposals", {}).items():
        meta_p = proposal.get("meta") or {}
        gates = (meta_p.get("gates") or {}).get("gates") or []
        try:
            md = stages.render_proposal_markdown(idea_text, proposal, dives.get(idea_text),
                                                 sources.get(idea_text, []))
        except Exception:
            md = "\n\n".join(f"## {k}\n\n{v}" for k, v in proposal.items() if isinstance(v, str))
        out["proposals"].append({
            "idea": idea_text, "markdown": md,
            "audit_total": (meta_p.get("audit") or {}).get("total"),
            "gates_failed": sum(1 for g in gates if g.get("verdict") == "FAIL"),
            "gates": len(gates),
        })
    return out


@router.post("/api/org/{slug}/admin/runs/{run_id}/feedback")
def api_feedback(slug: str, run_id: str, request: Request, body: dict = Body(...)):
    _same_origin(request)
    org = _org(slug)
    me = _staff(request, org["slug"])
    snap = orgs.snapshot(org["slug"])
    meta = snap["runs"].get(run_id)
    if not meta or meta.get("uid") not in _visible(me, snap)[1]:
        raise HTTPException(404, "Unknown run")
    notes = orgs.add_feedback(org["slug"], run_id, me, _str(body, "text"))
    orgs.audit(org["slug"], me, "feedback", f"left feedback on run {run_id}")
    return {"feedback": notes}


def _visible_run(me: dict, org: dict, run_id: str) -> tuple[dict, dict]:
    snap = orgs.snapshot(org["slug"])
    meta = snap["runs"].get(run_id)
    if not meta or meta.get("uid") not in _visible(me, snap)[1]:
        raise HTTPException(404, "Unknown run")
    return meta, snap


@router.post("/api/org/{slug}/admin/runs/{run_id}/review")
def api_review(slug: str, run_id: str, request: Request, body: dict = Body(...)):
    """Mark a run reviewed (or back to waiting)."""
    _same_origin(request)
    org = _org(slug)
    me = _staff(request, org["slug"])
    _visible_run(me, org, run_id)
    rev = orgs.set_review(org["slug"], run_id, me, bool(body.get("reviewed")))
    orgs.audit(org["slug"], me, "run.review",
               f"{'reviewed' if body.get('reviewed') else 'reopened'} run {run_id}")
    return {"review": rev}


# -------------------------------------------------------- announcements ----


@router.post("/api/org/{slug}/admin/announcements")
def api_announce(slug: str, request: Request, body: dict = Body(...)):
    _same_origin(request)
    org = _org(slug)
    me = _staff(request, org["slug"])
    cid = _str(body, "cid")
    if me["role"] != "admin":
        if not cid:
            raise HTTPException(403, "Only an admin can post to everyone. Pick one of your classrooms.")
        _own_class(me, org, cid)
    title = _str(body, "title")
    if "title" in body and not title.strip():
        raise HTTPException(400, "Add a title.")
    ann = orgs.post_announcement(org["slug"], me, _str(body, "text"), cid, title)
    orgs.audit(org["slug"], me, "announce", ann["text"][:120])
    return {"announcement": ann}


@router.patch("/api/org/{slug}/admin/announcements/{ann_id}")
def api_announce_edit(slug: str, ann_id: str, request: Request, body: dict = Body(...)):
    _same_origin(request)
    org = _org(slug)
    me = _staff(request, org["slug"])
    ann = next((a for a in orgs.announcements(org["slug"]) if a["id"] == ann_id), None)
    if not ann:
        raise HTTPException(404, "Unknown announcement")
    cid = _str(body, "cid")
    if me["role"] != "admin":
        if ann.get("by") != me["uid"] or not ann.get("cid") or not cid:
            raise HTTPException(403, "You can only edit your own classroom announcements.")
        _own_class(me, org, ann["cid"])
        _own_class(me, org, cid)
    updated = orgs.edit_announcement(org["slug"], ann, me, _str(body, "title"), _str(body, "text"), cid)
    orgs.audit(org["slug"], me, "announce.edit", updated["text"][:120])
    return {"announcement": updated}


@router.delete("/api/org/{slug}/admin/announcements/{ann_id}")
def api_announce_delete(slug: str, ann_id: str, request: Request):
    _same_origin(request)
    org = _org(slug)
    me = _staff(request, org["slug"])
    ann = next((a for a in orgs.announcements(org["slug"]) if a["id"] == ann_id), None)
    if not ann:
        raise HTTPException(404, "Unknown announcement")
    if me["role"] != "admin" and ann.get("by") != me["uid"]:
        raise HTTPException(403, "You can only remove your own announcements.")
    orgs.delete_announcement(org["slug"], ann_id)
    orgs.audit(org["slug"], me, "announce.delete", ann["text"][:120])
    return {"ok": True}


def _own_team(me: dict, org: dict, tid: str) -> dict:
    team = orgs.teams(org["slug"]).get(tid)
    if not team:
        raise HTTPException(404, "Unknown team")
    _own_class(me, org, team["cid"])
    return team


@router.post("/api/org/{slug}/admin/teams")
def api_staff_team_create(slug: str, request: Request, body: dict = Body(...)):
    _same_origin(request)
    org = _org(slug)
    me = _staff(request, org["slug"])
    cid = _str(body, "cid")
    _own_class(me, org, cid)
    team = orgs.create_team(org["slug"], _str(body, "name"), cid,
                            [str(u) for u in body.get("members") or []], by=me["uid"])
    orgs.audit(org["slug"], me, "team.create", team["name"])
    return {"team": team}


@router.patch("/api/org/{slug}/admin/teams/{tid}")
def api_staff_team_update(slug: str, tid: str, request: Request, body: dict = Body(...)):
    _same_origin(request)
    org = _org(slug)
    me = _staff(request, org["slug"])
    _own_team(me, org, tid)
    team = orgs.update_team(org["slug"], tid, name=_str(body, "name") if "name" in body else None,
                            add=[str(u) for u in body.get("add") or []],
                            remove=[str(u) for u in body.get("remove") or []])
    orgs.audit(org["slug"], me, "team.update", team["name"])
    return {"team": team}


@router.delete("/api/org/{slug}/admin/teams/{tid}")
def api_staff_team_delete(slug: str, tid: str, request: Request):
    _same_origin(request)
    org = _org(slug)
    me = _staff(request, org["slug"])
    team = _own_team(me, org, tid)
    orgs.delete_team(org["slug"], tid)
    orgs.audit(org["slug"], me, "team.delete", team["name"])
    return {"ok": True}


@router.post("/api/org/{slug}/admin/classes")
def api_class_create(slug: str, request: Request, body: dict = Body(...)):
    _same_origin(request)
    org = _org(slug)
    me = _staff(request, org["slug"])
    cls = orgs.create_class(
        org["slug"], _str(body, "name"), by=me["uid"], description=_str(body, "description"),
        budget=body.get("budget"),
        instructors=[me["uid"]] if me["role"] == "instructor" else [])
    orgs.audit(org["slug"], me, "class.create", cls["name"])
    return {"class": cls}


def _own_class(me: dict, org: dict, cid: str) -> dict:
    cls = orgs.classes(org["slug"]).get(cid)
    if not cls:
        raise HTTPException(404, "Unknown classroom")
    if me["role"] != "admin" and me["uid"] not in cls.get("instructors", []):
        raise HTTPException(403, "You can only manage your own classrooms.")
    return cls


@router.patch("/api/org/{slug}/admin/classes/{cid}")
def api_class_update(slug: str, cid: str, request: Request, body: dict = Body(...)):
    _same_origin(request)
    org = _org(slug)
    me = _staff(request, org["slug"])
    _own_class(me, org, cid)
    patch = {k: body[k] for k in ("name", "description", "budget", "open", "archived") if k in body}
    if "instructors" in body and me["role"] == "admin":
        staff = {u["uid"] for u in orgs.users(org["slug"]).values() if u["role"] in orgs.STAFF}
        patch["instructors"] = [u for u in body["instructors"] or [] if u in staff]
    cls = orgs.update_class(org["slug"], cid, patch)
    orgs.audit(org["slug"], me, "class.update", f"{cls['name']}: {', '.join(sorted(patch))}")
    return {"class": cls}


@router.post("/api/org/{slug}/admin/classes/{cid}/code")
def api_class_code(slug: str, cid: str, request: Request):
    _same_origin(request)
    org = _org(slug)
    me = _staff(request, org["slug"])
    _own_class(me, org, cid)
    cls = orgs.regen_code(org["slug"], cid)
    orgs.audit(org["slug"], me, "class.code", f"new join code for {cls['name']}")
    return {"class": cls}


@router.delete("/api/org/{slug}/admin/classes/{cid}")
def api_class_delete(slug: str, cid: str, request: Request):
    _same_origin(request)
    org = _org(slug)
    me = _admin(request, org["slug"])
    cls = _own_class(me, org, cid)
    orgs.delete_class(org["slug"], cid)
    orgs.audit(org["slug"], me, "class.delete", cls["name"])
    return {"ok": True}


def _new_person(org: dict, me: dict, request: Request, row: dict, role: str,
                classes: list[str], budget) -> dict:
    user = orgs.create_user(org["slug"], _str(row, "email"), _str(row, "name"), role=role,
                            classes=classes, budget=budget, by=me["uid"])
    orgs.audit(org["slug"], me, "user.create", f"{user['email']} as {role}")
    return {"user": orgs.safe_user(user),
            "invite_url": _invite_url(request, org["slug"], user["uid"])}


def _class_scope(me: dict, org: dict, wanted) -> list[str]:
    cls_map = orgs.classes(org["slug"])
    cids = [c for c in (wanted or []) if c in cls_map]
    if me["role"] != "admin":
        cids = [c for c in cids if me["uid"] in cls_map[c].get("instructors", [])]
        if not cids:
            raise HTTPException(403, "Pick one of your own classrooms for this person.")
    return cids


@router.post("/api/org/{slug}/admin/users")
def api_user_create(slug: str, request: Request, body: dict = Body(...)):
    _same_origin(request)
    org = _org(slug)
    me = _staff(request, org["slug"])
    role = _str(body, "role", "student") or "student"
    if role != "student" and me["role"] != "admin":
        raise HTTPException(403, "Only an admin can add staff.")
    if role == "student":
        return _new_person(org, me, request, body, role,
                           _class_scope(me, org, body.get("classes")), body.get("budget"))
    out = _new_person(org, me, request, body, role, [], body.get("budget"))
    if role == "instructor":  # the classrooms picked are the ones they teach
        cls_map = orgs.classes(org["slug"])
        for cid in body.get("classes") or []:
            if cid in cls_map:
                orgs.update_class(org["slug"], cid, {
                    "instructors": cls_map[cid].get("instructors", []) + [out["user"]["uid"]]})
    return out


@router.post("/api/org/{slug}/admin/users/bulk")
def api_user_bulk(slug: str, request: Request, body: dict = Body(...)):
    """Add a pasted roster. Each row succeeds or fails on its own, so one
    duplicate email doesn't sink the other thirty."""
    _same_origin(request)
    org = _org(slug)
    me = _staff(request, org["slug"])
    rows = body.get("people") if isinstance(body.get("people"), list) else []
    if not rows:
        raise HTTPException(400, "No people to add.")
    if len(rows) > 200:
        raise HTTPException(400, "Add at most 200 people at a time.")
    classes = _class_scope(me, org, body.get("classes"))
    created, errors = [], []
    for row in rows:
        if not isinstance(row, dict):
            continue
        try:
            created.append(_new_person(org, me, request, row, "student", classes, body.get("budget")))
        except orgs.OrgError as exc:
            errors.append({"email": _str(row, "email"), "error": exc.message})
    return {"created": created, "errors": errors}


@router.patch("/api/org/{slug}/admin/users/{uid}")
def api_user_update(slug: str, uid: str, request: Request, body: dict = Body(...)):
    _same_origin(request)
    org = _org(slug)
    me = _staff(request, org["slug"])
    snap = orgs.snapshot(org["slug"])
    target = snap["users"].get(uid)
    if not target:
        raise HTTPException(404, "Unknown user")
    _can_touch(me, target, snap)
    patch = {k: body[k] for k in ("name", "status", "budget", "notes") if k in body}
    if "classes" in body:
        wanted = [c for c in body["classes"] or [] if c in snap["classes"]]
        if me["role"] != "admin":
            # Instructors add/remove only their own classrooms; memberships in
            # other people's classrooms are left exactly as they were.
            mine, _ = _visible(me, snap)
            wanted = [c for c in target.get("classes", []) if c not in mine] + [c for c in wanted if c in mine]
        patch["classes"] = wanted
    if "role" in body and body["role"] != target["role"]:
        if me["role"] != "admin":
            raise HTTPException(403, "Only an admin can change roles.")
        patch["role"] = body["role"]
    if uid == me["uid"] and (patch.get("status") == "suspended" or patch.get("role") not in (None, "admin")):
        raise HTTPException(400, "You can't pause or demote your own account.")
    leaving_admin = target["role"] == "admin" and (
        patch.get("role") not in (None, "admin") or patch.get("status") == "suspended")
    if leaving_admin and _active_admins(snap) <= 1:
        raise HTTPException(400, "This is the only active admin. Promote someone else first.")
    user = orgs.update_user(org["slug"], uid, patch)
    orgs.audit(org["slug"], me, "user.update", f"{user['email']}: {', '.join(sorted(patch))}")
    return {"user": orgs.safe_user(user)}


def _active_admins(snap: dict) -> int:
    return sum(1 for u in snap["users"].values()
               if u.get("role") == "admin" and u.get("status") != "suspended")


@router.post("/api/org/{slug}/admin/users/{uid}/invite")
def api_user_invite(slug: str, uid: str, request: Request):
    """A fresh set-password link: the first invite, or a password reset."""
    _same_origin(request)
    org = _org(slug)
    me = _staff(request, org["slug"])
    snap = orgs.snapshot(org["slug"])
    target = snap["users"].get(uid)
    if not target:
        raise HTTPException(404, "Unknown user")
    _can_touch(me, target, snap)
    orgs.clear_reset(org["slug"], uid)
    orgs.audit(org["slug"], me, "user.invite", f"new sign-in link for {target['email']}")
    return {"invite_url": _invite_url(request, org["slug"], uid)}


@router.post("/api/org/{slug}/admin/users/{uid}/signout")
def api_user_signout(slug: str, uid: str, request: Request):
    """Sign someone out on every device (a lost laptop, a shared computer)."""
    _same_origin(request)
    org = _org(slug)
    me = _staff(request, org["slug"])
    snap = orgs.snapshot(org["slug"])
    target = snap["users"].get(uid)
    if not target:
        raise HTTPException(404, "Unknown user")
    _can_touch(me, target, snap)
    orgs.end_all_sessions(org["slug"], uid)
    orgs.audit(org["slug"], me, "user.signout", f"signed {target['email']} out everywhere")
    return {"ok": True}


def _purge_runs(slug: str, uid: str, snap: dict) -> int:
    """Delete a person's runs outright: the org's records and the stored run."""
    from . import pipeline, server

    n = 0
    for run_id, m in snap["runs"].items():
        if m.get("uid") != uid:
            continue
        orgs.purge_run_index(slug, run_id)
        server._runs.pop(run_id, None)
        if storage.REMOTE:
            try:
                storage.pipeline([["DEL", f"run:{run_id}"], ["HDEL", "runs:meta", run_id]])
            except storage.StorageError:
                pass
        else:
            shutil.rmtree(Path(pipeline.RUNS_DIR) / run_id, ignore_errors=True)
        n += 1
    return n


@router.delete("/api/org/{slug}/admin/users/{uid}")
def api_user_delete(slug: str, uid: str, request: Request):
    _same_origin(request)
    org = _org(slug)
    me = _admin(request, org["slug"])
    if uid == me["uid"]:
        raise HTTPException(400, "You can't delete your own account.")
    snap = orgs.snapshot(org["slug"])
    target = snap["users"].get(uid)
    if not target:
        raise HTTPException(404, "Unknown user")
    if target["role"] == "admin" and target.get("status") != "suspended" and _active_admins(snap) <= 1:
        raise HTTPException(400, "This is the only active admin.")
    purged = _purge_runs(org["slug"], uid, snap) if request.query_params.get("purge") == "1" else 0
    orgs.delete_user(org["slug"], uid)
    orgs.audit(org["slug"], me, "user.delete",
               target["email"] + (f" and {purged} run{'s' if purged != 1 else ''}" if purged else ""))
    return {"ok": True, "purged": purged}


BATCH_ACTIONS = ("suspend", "resume", "add_class", "remove_class", "budget", "invite", "signout", "delete")


@router.post("/api/org/{slug}/admin/users/batch")
def api_user_batch(slug: str, request: Request, body: dict = Body(...)):
    """One action over many people. Each person succeeds or fails on their
    own, with the same permission checks as the single-person routes."""
    _same_origin(request)
    org = _org(slug)
    me = _staff(request, org["slug"])
    action = _str(body, "action")
    if action not in BATCH_ACTIONS:
        raise HTTPException(400, "Unknown action.")
    if action == "delete" and me["role"] != "admin":
        raise HTTPException(403, "Only an organization admin can remove accounts.")
    uids = [u for u in dict.fromkeys(body.get("uids") or []) if isinstance(u, str)][:500]
    if not uids:
        raise HTTPException(400, "Pick at least one person.")
    snap = orgs.snapshot(org["slug"])
    cid = _str(body, "cid")
    if action in ("add_class", "remove_class"):
        if cid not in snap["classes"]:
            raise HTTPException(400, "Pick a classroom.")
        _own_class(me, org, cid)
    if action == "budget":
        budget = body.get("budget")
        if budget is not None:
            budget = orgs._nonneg(budget, "allowance")
    done, errors, links = 0, [], []
    admins_left = _active_admins(snap)
    for uid in uids:
        target = snap["users"].get(uid)
        try:
            if not target:
                raise orgs.OrgError("Unknown person.", 404)
            _can_touch(me, target, snap)
            if uid == me["uid"] and action in ("suspend", "delete", "signout"):
                raise orgs.OrgError("Skipped your own account.")
            leaving = target["role"] == "admin" and target.get("status") != "suspended"
            if action in ("suspend", "delete") and leaving:
                if admins_left <= 1:
                    raise orgs.OrgError("The only active admin can't be paused or removed.")
                admins_left -= 1
            if action == "suspend":
                orgs.update_user(org["slug"], uid, {"status": "suspended"})
            elif action == "resume":
                orgs.update_user(org["slug"], uid, {"status": "active"})
            elif action == "add_class":
                if target["role"] != "student":
                    raise orgs.OrgError("Staff are assigned to classrooms from the classroom's settings.")
                orgs.update_user(org["slug"], uid, {"classes": target.get("classes", []) + [cid]})
            elif action == "remove_class":
                orgs.update_user(org["slug"], uid, {"classes": [c for c in target.get("classes", []) if c != cid]})
            elif action == "budget":
                orgs.update_user(org["slug"], uid, {"budget": budget})
            elif action == "invite":
                orgs.clear_reset(org["slug"], uid)
                links.append({"user": orgs.safe_user(target),
                              "invite_url": _invite_url(request, org["slug"], uid)})
            elif action == "signout":
                orgs.end_all_sessions(org["slug"], uid)
            elif action == "delete":
                if body.get("purge"):
                    _purge_runs(org["slug"], uid, snap)
                orgs.delete_user(org["slug"], uid)
            done += 1
        except (orgs.OrgError, HTTPException) as exc:
            msg = exc.message if isinstance(exc, orgs.OrgError) else exc.detail
            errors.append({"uid": uid, "name": (target or {}).get("name", uid), "error": msg})
    cls_name = snap["classes"].get(cid, {}).get("name", "")
    orgs.audit(org["slug"], me, f"bulk.{action}",
               f"{done} {'person' if done == 1 else 'people'}" + (f" · {cls_name}" if cls_name else ""))
    return {"done": done, "errors": errors, "links": links}


@router.patch("/api/org/{slug}/admin/settings")
def api_settings(slug: str, request: Request, body: dict = Body(...)):
    _same_origin(request)
    org = _org(slug)
    me = _admin(request, org["slug"])
    allowed = ("name", "tagline", "support_email", "logo_url", "token_budget",
               "runs_per_day", "self_join", "email_domain", "monthly_cap")
    patch = {k: body[k] for k in allowed if k in body}
    updated = orgs.update_org(org["slug"], patch)
    orgs.audit(org["slug"], me, "settings", ", ".join(sorted(patch)))
    return {"org": {**orgs.public_org(updated), "settings": updated["settings"]}}


@router.get("/api/org/{slug}/admin/export.csv")
def api_export(slug: str, request: Request):
    """Per-person usage as CSV: the same numbers the dashboard shows."""
    data = api_admin_data(slug, request)
    names = {c["cid"]: c["name"] for c in data["classes"]}
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["name", "email", "role", "status", "classrooms", "runs", "proposals",
                "tokens_in", "tokens_out", "tokens_total", "allowance", "est_cost_usd",
                "last_active", "joined"])
    for p in data["people"]:
        cost = p["tokens_in"] / 1e6 * PRICE_IN_PER_M + p["tokens_out"] / 1e6 * PRICE_OUT_PER_M
        w.writerow([
            _csv_safe(p["name"]), _csv_safe(p["email"]), p["role"], p["status"],
            _csv_safe("; ".join(names.get(c, c) for c in p.get("classes", []))),
            p["runs"], p["proposals"], p["tokens_in"], p["tokens_out"],
            p["tokens_in"] + p["tokens_out"], p["allowance"] or "unlimited", f"{cost:.4f}",
            p["last_seen"] or p["last_run"], p.get("created_at", "")])
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    return Response(buf.getvalue(), media_type="text/csv", headers={
        "Content-Disposition": f'attachment; filename="{data["org"]["slug"]}-usage-{day}.csv"',
        "Cache-Control": "no-store"})


def _csv_safe(text: str) -> str:
    """Names are user-typed; a leading =,+,-,@ would run as a formula when
    the export is opened in a spreadsheet."""
    text = str(text or "")
    return "'" + text if text[:1] in ("=", "+", "-", "@", "\t", "\r") else text


def _csv(name: str, header: list[str], rows: list[list]) -> Response:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(header)
    w.writerows(rows)
    return Response(buf.getvalue(), media_type="text/csv", headers={
        "Content-Disposition": f'attachment; filename="{name}"', "Cache-Control": "no-store"})


def _review_label(m: dict) -> str:
    rev = m.get("review") or {}
    return {"submitted": "turned in", "reviewed": "reviewed"}.get(rev.get("state"), "")


def _filtered_runs(data: dict, request: Request) -> list[dict]:
    cid, uid = request.query_params.get("cid", ""), request.query_params.get("uid", "")
    return [m for m in data["runs"] if (not cid or m.get("cid") == cid) and (not uid or m.get("uid") == uid)]


@router.get("/api/org/{slug}/admin/export/runs.csv")
def api_export_runs(slug: str, request: Request):
    """Every visible run: who, what, how far it got, what it cost."""
    data = api_admin_data(slug, request)
    names = {c["cid"]: c["name"] for c in data["classes"]}
    people = {p["uid"]: p for p in data["people"]}
    rows = []
    for m in _filtered_runs(data, request):
        who = people.get(m.get("uid"), {})
        u = data["prices"]
        cost = m["tokens"] / 1e6 * (u["in"] * 0.7 + u["out"] * 0.3)
        rows.append([_csv_safe(who.get("name", "Removed account")), _csv_safe(who.get("email", "")),
                     _csv_safe(names.get(m.get("cid"), "")), _csv_safe(m.get("idea", "")),
                     m.get("papers", 0), m.get("ideas", 0), m.get("verdicts", 0), len(m.get("proposals") or []),
                     _review_label(m), m.get("feedback", 0), m["tokens"], f"{cost:.4f}",
                     m.get("created_at", ""), m.get("updated_at", ""), m["run_id"]])
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    return _csv(f"{data['org']['slug']}-runs-{day}.csv",
                ["student", "email", "classroom", "question", "papers", "directions", "novelty_checks",
                 "proposals", "review", "feedback_notes", "tokens", "est_cost_usd", "started", "updated", "run_id"],
                rows)


@router.get("/api/org/{slug}/admin/export/activity.csv")
def api_export_activity(slug: str, request: Request):
    org = _org(slug)
    _admin(request, org["slug"])
    rows = [[a.get("at", ""), _csv_safe(a.get("by", "")), a.get("action", ""), _csv_safe(a.get("detail", ""))]
            for a in orgs.audit_log(org["slug"], 300)]
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    return _csv(f"{org['slug']}-activity-{day}.csv", ["at", "by", "action", "detail"], rows)


def _slugify(text: str, n: int = 60) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", text or "").strip("-")[:n] or "untitled"


@router.get("/api/org/{slug}/admin/export/proposals.zip")
def api_export_proposals(slug: str, request: Request):
    """Every drafted proposal (for everyone the caller can see, or one
    classroom / one person) as markdown files in a zip, one folder per student."""
    data = api_admin_data(slug, request)
    from . import stages
    from .pipeline import Pipeline

    people = {p["uid"]: p for p in data["people"]}
    picked = [m for m in _filtered_runs(data, request) if m.get("proposals")][:300]
    buf = io.BytesIO()
    count = 0
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for m in picked:
            try:
                state = Pipeline(m["run_id"]).state
            except Exception:
                continue
            if state.get("org") != data["org"]["slug"]:
                continue
            arts = state.get("artifacts", {})
            dives, sources = arts.get("deep_dives", {}), arts.get("dataset_sources", {})
            folder = _slugify(people.get(m.get("uid"), {}).get("name", "removed-account"), 40)
            for i, (idea, proposal) in enumerate(arts.get("proposals", {}).items()):
                try:
                    md = stages.render_proposal_markdown(idea, proposal, dives.get(idea), sources.get(idea, []))
                except Exception:
                    md = "\n\n".join(f"## {k}\n\n{v}" for k, v in proposal.items() if isinstance(v, str))
                zf.writestr(f"{folder}/{_slugify(idea)}-{m['run_id']}{f'-{i + 1}' if i else ''}.md", md)
                count += 1
        if not count:
            zf.writestr("README.txt", "No drafted proposals matched this export.\n")
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    buf.seek(0)
    return StreamingResponse(buf, media_type="application/zip", headers={
        "Content-Disposition": f'attachment; filename="{data["org"]["slug"]}-proposals-{day}.zip"',
        "Cache-Control": "no-store", "X-Proposal-Count": str(count)})


# ------------------------------------------------------------ platform ----


def _platform(request: Request) -> None:
    token = request.headers.get("x-admin-token") or ""
    if not ADMIN_TOKEN or not hmac.compare_digest(token.encode(), ADMIN_TOKEN.encode()):
        raise HTTPException(403, "Bad token")


def _admin_invite(request: Request, slug: str, email: str, name: str) -> dict:
    """Find or create the org's admin with this email and mint a sign-in link."""
    email = orgs.norm_email(email)
    ref = orgs.find_email(email)
    if ref and ref[0] != slug:
        raise HTTPException(409, f"{email} already belongs to another organization.")
    if ref:
        user = orgs.get_user(slug, ref[1])
        if user["role"] != "admin":
            user = orgs.update_user(slug, user["uid"], {"role": "admin"})
    else:
        user = orgs.create_user(slug, email, name or email.split("@")[0], role="admin")
    orgs.audit(slug, None, "platform.invite", f"admin sign-in link for {email}")
    return {"user": orgs.safe_user(user), "invite_url": _invite_url(request, slug, user["uid"])}


@router.get("/api/platform/orgs")
def api_platform_orgs(request: Request):
    _platform(request)
    return {"orgs": [orgs.public_org(o) for o in orgs.list_orgs()]}


@router.post("/api/platform/orgs")
def api_platform_create(request: Request, body: dict = Body(...)):
    """Create an organization and its first admin. Platform owner only."""
    _platform(request)
    brand = {k: body[k] for k in ("tagline", "logo_url", "support_email") if k in body}
    org = orgs.create_org(_str(body, "slug"), _str(body, "name"), **brand)
    out = {"org": orgs.public_org(org), "url": f"{_base(request)}/{org['slug']}"}
    if _str(body, "admin_email"):
        out["admin"] = _admin_invite(request, org["slug"], _str(body, "admin_email"),
                                     _str(body, "admin_name"))
    return out


@router.post("/api/platform/orgs/{slug}/invite")
def api_platform_invite(slug: str, request: Request, body: dict = Body(...)):
    """Mint a sign-in link for an org admin (first access, or a lockout)."""
    _platform(request)
    org = _org(slug)
    return _admin_invite(request, org["slug"], _str(body, "email"), _str(body, "name"))
