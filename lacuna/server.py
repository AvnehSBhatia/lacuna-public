import contextvars
import json
from pathlib import Path

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi import Response as FastAPIResponse
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from . import guardrails
from . import org_routes
from . import orgs
from . import storage
from . import telemetry
from .config import (
    ACTIONS_PER_RUN,
    ADMIN_TOKEN,
    RATE_RUNS_GLOBAL_DAY,
    RATE_RUNS_PER_IP_DAY,
    RATE_RUNS_PER_UID_DAY,
    RUNS_DIR,
)
from .llm import LLMClient, LLMError
from .pipeline import Pipeline
from .schemas import (
    BatchRerollInput,
    DeepDiveInput,
    IdeaCorrectInput,
    ProposalInput,
    ProposalReviewInput,
    RunCreate,
    RerollPapersInput,
    SteerInput,
    SubtopicsUpdate,
)

app = FastAPI(title="Lacuna — research ideation engine (test build)")
# No CORS middleware on purpose: the UI is served same-origin from this app,
# and every endpoint mutates run state or spends LLM credit — a wildcard CORS
# policy would let any web page the user visits drive the pipeline.


def _detail_text(detail) -> str:
    """FastAPI 422s put a list of {loc, msg} objects in `detail`; stringifying
    that is `[object Object]` in the toast. Always return a human sentence."""
    if isinstance(detail, str) and detail.strip():
        return detail.strip()
    if isinstance(detail, list):
        parts = []
        for item in detail:
            if isinstance(item, dict):
                loc = ".".join(str(x) for x in item.get("loc", ()) if x != "body")
                msg = str(item.get("msg") or "Invalid").strip()
                parts.append(f"{loc}: {msg}" if loc else msg)
            elif item:
                parts.append(str(item))
        return "; ".join(parts) or "Invalid request"
    if isinstance(detail, dict):
        return str(detail.get("msg") or detail.get("message") or "Invalid request")
    return "Invalid request"


@app.exception_handler(RequestValidationError)
async def _validation_error(_request: Request, exc: RequestValidationError):
    return JSONResponse({"detail": _detail_text(exc.errors())}, status_code=422)


@app.exception_handler(orgs.OrgError)
async def _org_error(_request: Request, exc: orgs.OrgError):
    return JSONResponse({"detail": exc.message}, status_code=exc.status)


@app.exception_handler(storage.StorageError)
async def _storage_error(_request: Request, _exc: storage.StorageError):
    return JSONResponse({"detail": "Storage is briefly unavailable. Try again in a moment."},
                        status_code=503)


app.add_middleware(GZipMiddleware, minimum_size=1024)

_runs: dict[str, Pipeline] = {}

# The current request, so _pipeline() can check who is asking without every
# route threading `request` through (see _guard_org_run).
_request_ctx: contextvars.ContextVar[Request | None] = contextvars.ContextVar(
    "lacuna_request", default=None)


@app.middleware("http")
async def _bind_request(request: Request, call_next):
    token = _request_ctx.set(request)
    try:
        return await call_next(request)
    finally:
        _request_ctx.reset(token)


def _req_ip(request: Request) -> str:
    return (request.headers.get("x-forwarded-for") or "").split(",")[0].strip() \
        or (request.client.host if request.client else "unknown")


def _req_uid(request: Request) -> str:
    uid = request.cookies.get("lac_uid")
    if uid and uid.isalnum() and len(uid) <= 32:
        return uid
    return "ip-" + telemetry.ip_hash(_req_ip(request))  # cookieless: meter by IP identity


def _meter(request: Request, run_id: str) -> None:
    """Per-run spend cap on the expensive stages, so a valid run_id can't be a
    blank check for unlimited LLM calls (the create-once-loop-forever hole).
    Daily volume per person/NAT is already bounded by the run-creation caps
    (N runs/day × this cap), so one counter suffices — and stays cheap on the
    command budget: 2 Redis commands per stage, the EXPIRE only biting once.
    Fails open — a storage hiccup must never wall off a paying stage."""
    p = _runs.get(run_id)
    org = p.state.get("org") if p else None
    if org:
        # A run that belongs to an organization is driven only by its owner,
        # and only while their account is active and inside its allowance.
        sess = org_routes.session_user(request)
        owner = p.state.get("uid")
        if not sess or sess[0] != org or owner not in orgs.teammates(org, sess[1]["uid"]):
            raise HTTPException(401, "Sign in to continue this run.")
        try:
            orgs.spend_gate(org, owner)  # spend is billed to the run's owner
        except storage.StorageError:
            pass
    if not storage.REMOTE or not ACTIONS_PER_RUN:
        return
    try:
        n = storage.pipeline([
            ["INCR", f"rl:act:{run_id}"],
            ["EXPIRE", f"rl:act:{run_id}", 172800, "NX"],
        ])[0]
    except storage.StorageError:
        return
    if int(n or 0) > ACTIONS_PER_RUN:
        raise HTTPException(429, "This run has hit its step limit — start a new run to keep going.")


@app.middleware("http")
async def _security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("Permissions-Policy", "geolocation=(), microphone=(), camera=()")
    return response


@app.middleware("http")
async def _time_api(request: Request, call_next):
    """Stage-timing telemetry: one event per API request with the resolved
    route, latency, and status. /progress polls and the beacon endpoint are
    excluded — they'd flood the stream without saying anything new."""
    import time as _t

    path = request.url.path
    if (not path.startswith("/api/") or path.endswith("/progress")
            or path in ("/api/t", "/api/stats")):
        return await call_next(request)
    t0 = _t.time()
    response = await call_next(request)
    try:
        route = request.scope.get("route")
        telemetry.track(
            "api",
            run_id=request.path_params.get("run_id"),
            path=route.path if route else path,
            method=request.method,
            status=response.status_code,
            ms=int((_t.time() - t0) * 1000),
            ip=telemetry.ip_hash(_req_ip(request)),
        )
    except Exception:
        pass
    return response


@app.post("/api/t")
async def post_beacon(request: Request):
    """Client behavior beacon: dwell per step, swipes, modal opens, device.
    Batched by the UI; capped and schema-light by design."""
    try:
        body = await request.json()
    except Exception:
        return {"ok": False}
    events = body.get("events") if isinstance(body, dict) else None
    if not isinstance(events, list):
        return {"ok": False}
    ip = telemetry.ip_hash(_req_ip(request))
    rows = []
    for ev in events[:25]:
        if not isinstance(ev, dict) or not isinstance(ev.get("e"), str):
            continue
        props = {k: ev[k] for k in list(ev)[:13] if k != "e" and isinstance(k, str)}
        rows.append(("ui:" + ev["e"][:40], {"ip": ip, **props}))
    telemetry.track_many(rows)
    return {"ok": True}


@app.get("/api/t/export")
def export_telemetry(day: str, token: str, start: int = 0, count: int = 5000):
    """Pull a day's event stream for analysis/training. Token-gated."""
    if not ADMIN_TOKEN or token != ADMIN_TOKEN:
        raise HTTPException(403, "Bad token")
    rows = telemetry.export(day, start=start, count=min(count, 10000))
    return {"day": day, "start": start, "count": len(rows), "events": rows}


@app.get("/api/t/run_export")
def export_run(run_id: str, token: str):
    """Full run state (idea, artifacts, events) for the training set."""
    if not ADMIN_TOKEN or token != ADMIN_TOKEN:
        raise HTTPException(403, "Bad token")
    p = _pipeline(run_id, trusted=True)  # gated by the admin token above
    return {"state": p.state}


@app.on_event("startup")
def _warm_embedder() -> None:
    """Load the sentence-transformer off the request path; the first paper
    fetch otherwise pays the multi-second model load."""
    import threading

    def warm() -> None:
        try:
            from . import embedder

            embedder.encode(["warmup"])
        except Exception:
            pass  # first request falls back to lazy loading

    threading.Thread(target=warm, daemon=True).start()


def _guard_org_run(p: Pipeline) -> None:
    """Public beta runs are open to whoever holds the run id (the id is the
    capability). A run made inside an organization is coursework: only its
    owner, or staff of the same organization, may read or drive it."""
    request = _request_ctx.get()
    sess = org_routes.session_user(request) if request is not None else None
    if not sess:
        raise HTTPException(401, "Sign in to open this run.")
    slug, user = sess
    mine = (p.state.get("uid") in orgs.teammates(slug, user["uid"])
            or user.get("role") in orgs.STAFF)
    if slug != p.state.get("org") or not mine or user.get("status") == "suspended":
        raise HTTPException(404, f"Unknown run: {p.run_id}")


def _pipeline(run_id: str, refresh: bool = False, trusted: bool = False) -> Pipeline:
    p = _load_pipeline(run_id, refresh)
    if p.state.get("org") and not trusted:
        _guard_org_run(p)
    return p


def _load_pipeline(run_id: str, refresh: bool = False) -> Pipeline:
    if run_id not in _runs:
        p = Pipeline(run_id)
        if p.state.get("status") == "new":
            raise HTTPException(404, f"Unknown run: {run_id}")
        _runs[run_id] = p
    elif refresh and storage.REMOTE:
        # Serverless: an earlier step may have run on a different instance, so
        # a cached Pipeline's snapshot can be stale. Stage-starting POSTs
        # reload (the UI serializes them); GET polls must NOT, or they'd
        # clobber the in-memory progress a running stage is mutating.
        _runs[run_id].load()
    return _runs[run_id]


NOT_FOUND_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>404 — Lacuna</title>
<link rel="icon" type="image/svg+xml" href="/static/favicon.svg">
<style>
  body { margin: 0; min-height: 100vh; display: flex; flex-direction: column; align-items: center;
    justify-content: center; gap: 10px; background: #131110; color: #E8E0D5;
    font: 16px/1.5 "Inter Tight", -apple-system, "Segoe UI", sans-serif; }
  .hole { position: relative; width: 150px; height: 150px; margin-bottom: 18px; }
  .disc { position: absolute; inset: 12px; border-radius: 50%; background: #0A0908;
    box-shadow: 0 0 0 2px #FFF3DCD9, 0 0 24px 4px #FFEBC780, 0 0 70px 18px #C2622F40; }
  .slash { position: absolute; left: -12px; right: -12px; top: 50%; height: 5px;
    transform: translateY(-50%) rotate(-14deg); border-radius: 3px;
    background: linear-gradient(90deg, transparent, #FFF6E3 20%, #FFF6E3 80%, transparent);
    box-shadow: 0 0 14px 2px #FFEBC766; }
  h1 { font-size: 52px; margin: 0; font-weight: 650; letter-spacing: -0.02em; }
  p { color: #A89C8D; margin: 0; max-width: 420px; text-align: center; }
  a { margin-top: 20px; background: rgba(233, 180, 91, 0.9); color: #221807; font-weight: 600;
    padding: 12px 26px; border-radius: 5px; text-decoration: none;
    border: 1px solid rgba(255, 235, 199, 0.55); }
</style></head><body>
  <div class="hole"><span class="disc"></span><span class="slash"></span></div>
  <h1>404</h1>
  <p>A genuine lacuna: this page is a gap in the site. The gaps we usually deal in are more interesting.</p>
  <a href="/app">Back to the question</a>
</body></html>"""


@app.exception_handler(404)
async def not_found(request, exc):
    if request.url.path.startswith("/api/"):
        return JSONResponse({"detail": getattr(exc, "detail", "Not found")}, status_code=404)
    return HTMLResponse(NOT_FOUND_HTML, status_code=404)


@app.get("/api/runs")
def list_runs(request: Request):
    """The caller's OWN recent runs for the command palette. Scoped to the
    lac_uid cookie so the palette never exposes other users' research ideas;
    a cookieless caller sees nothing. Run reads by id still work (the id is
    the capability), but the ids are no longer enumerable here."""
    sess = org_routes.session_user(request)
    if sess:
        # Signed-in org members: their runs follow the account across devices.
        crew = orgs.teammates(sess[0], sess[1]["uid"])
        mine = [m for m in orgs.runs(sess[0]).values() if m.get("uid") in crew]
        mine.sort(key=lambda m: m.get("created_at") or "", reverse=True)
        return {"runs": [{
            "run_id": m["run_id"], "idea": m.get("idea"), "status": m.get("status"),
            "created_at": m.get("created_at"),
            "proposal_idea": (m.get("proposals") or [None])[0],
        } for m in mine[:60]]}
    uid = request.cookies.get("lac_uid")
    if storage.REMOTE:
        if not uid:
            return {"runs": []}
        rows = [m for m in storage.hgetall_json("runs:meta").values()
                if m.get("idea") and m.get("uid") == uid]
        rows.sort(key=lambda m: m.get("created_at") or "", reverse=True)
        return {"runs": [{k: v for k, v in m.items() if k != "uid"} for m in rows[:60]]}
    out = []
    dirs = [d for d in RUNS_DIR.iterdir() if d.is_dir() and (d / "state.json").exists()]
    dirs.sort(key=lambda d: (d / "state.json").stat().st_mtime, reverse=True)
    for d in dirs[:60]:
        try:
            st = json.loads((d / "state.json").read_text())
        except (json.JSONDecodeError, OSError):
            continue
        if not st.get("idea"):
            continue
        proposals = list(st.get("artifacts", {}).get("proposals", {}).keys())
        out.append({
            "run_id": st.get("run_id", d.name),
            "idea": st["idea"],
            "status": st.get("status"),
            "created_at": st.get("created_at"),
            "proposal_idea": proposals[0] if proposals else None,
        })
    return {"runs": out}


@app.post("/api/runs")
def create_run(body: RunCreate, request: Request, response: FastAPIResponse):
    uid = request.cookies.get("lac_uid")
    new_uid = None
    sess = org_routes.session_user(request)
    if sess:
        # Org member: the run is owned by the account, and the org's own
        # limits apply instead of the public beta faucet (a classroom shares
        # one school IP, so the per-IP cap would lock out the whole room).
        org_slug, member = sess
        if member.get("status") == "suspended":
            raise HTTPException(403, "This account is paused. Contact your instructor.")
        org = orgs.get_org(org_slug)
        try:
            orgs.spend_gate(org_slug, member["uid"])
        except storage.StorageError:
            pass
        if org:
            orgs.check_run_quota(org, member)
        uid = member["uid"]
    else:
        if not uid or not uid.isalnum() or len(uid) > 32:
            import secrets

            uid = new_uid = secrets.token_hex(8)
        _rate_limit_runs(request, uid)
    run_id = uuid4_str()
    pipeline = Pipeline(run_id)
    pipeline.state["uid"] = uid  # owner, for palette scoping (set before start persists)
    if sess:
        picked = request.cookies.get("lac_class")
        rooms = member.get("classes") or []
        pipeline.state["org"] = org_slug
        pipeline.state["cid"] = picked if picked in rooms else (rooms[0] if rooms else None)
    pipeline.start(body.idea.strip(), goal=body.goal, level=body.level)
    _runs[run_id] = pipeline
    telemetry.track("run_created", run_id, idea=body.idea.strip()[:400],
                    level=body.level, goal=body.goal, uid=uid,
                    org=sess[0] if sess else None,
                    ip=telemetry.ip_hash(_req_ip(request)))
    if new_uid:
        response.set_cookie("lac_uid", uid, max_age=180 * 86400,
                            samesite="lax", httponly=True)
    return {"run_id": run_id, "idea": body.idea.strip(), "status": "ready"}


def _rate_limit_runs(request: Request, uid: str) -> None:
    """Public-beta faucet on run creation, the step that fans out into LLM
    spend. Three rings: per-cookie (the everyone-gets-N-a-day rule; clearing
    cookies resets it, deliberately), per-IP backstop, and a global daily
    ceiling. Counters live in shared storage per UTC day; disabled (caps of 0)
    unless configured, and fails open — a storage hiccup must not block runs."""
    if not (RATE_RUNS_PER_UID_DAY or RATE_RUNS_PER_IP_DAY or RATE_RUNS_GLOBAL_DAY) \
            or not storage.REMOTE:
        return
    from datetime import date

    ip = _req_ip(request)
    day = date.today().isoformat()
    try:
        if RATE_RUNS_GLOBAL_DAY and storage.incr_with_day_ttl(f"rl:all:{day}") > RATE_RUNS_GLOBAL_DAY:
            raise HTTPException(429, "The beta has hit today's global run budget. Come back tomorrow.")
        if RATE_RUNS_PER_UID_DAY and storage.incr_with_day_ttl(f"rl:uid:{day}:{uid}") > RATE_RUNS_PER_UID_DAY:
            raise HTTPException(429, f"That's your {RATE_RUNS_PER_UID_DAY} runs for today — the beta caps everyone so the free tier survives. Come back tomorrow.")
        if RATE_RUNS_PER_IP_DAY and storage.incr_with_day_ttl(f"rl:ip:{day}:{telemetry.ip_hash(ip)}") > RATE_RUNS_PER_IP_DAY:
            raise HTTPException(429, "You've used today's runs for this connection. Come back tomorrow.")
    except storage.StorageError:
        return


def uuid4_str() -> str:
    import uuid

    return str(uuid.uuid4())[:8]


@app.post("/api/runs/{run_id}/subtopics")
def post_subtopics(run_id: str, request: Request):
    p = _pipeline(run_id, refresh=True)
    _meter(request, run_id)
    try:
        subs = p.subtopics()
    except LLMError as exc:
        raise HTTPException(502, str(exc))
    return {"subtopics": subs}


@app.put("/api/runs/{run_id}/subtopics")
def put_subtopics(run_id: str, body: SubtopicsUpdate):
    p = _pipeline(run_id, refresh=True)
    before = list(p.state["artifacts"].get("subtopics", []))
    after = p.update_subtopics([s.strip() for s in body.subtopics if s.strip()])
    # Human correction: which machine-proposed angles survived contact with
    # the user. Before/after pairs are preference data.
    telemetry.track("subtopics_edited", run_id, before=before, after=after)
    return {"subtopics": after}


@app.post("/api/runs/{run_id}/papers")
def post_papers(run_id: str, request: Request, body: RerollPapersInput | None = None):
    p = _pipeline(run_id, refresh=True)
    _meter(request, run_id)
    if body and body.exclude_ids:
        papers = p.state["artifacts"].get("papers", [])
        keep = [d for d in papers if d["arxiv_id"] not in set(body.exclude_ids)]
        p.state["artifacts"]["papers"] = keep
        p._invalidate("ideas")
        p.save()
        telemetry.track("papers_struck", run_id, ids=list(body.exclude_ids)[:12])
        # Human relevance signal → persistent reputation (propagates to similar
        # papers). Best-effort; must never block the reroll.
        try:
            from . import reputation
            reputation.record_strikes(list(body.exclude_ids))
        except Exception:
            pass
    try:
        papers = p.fetch_papers(exclude_ids=list(body.exclude_ids) if body and body.exclude_ids else None)
    except RuntimeError as exc:
        raise HTTPException(400, str(exc))
    except Exception as exc:
        raise HTTPException(502, f"arXiv retrieval failed: {exc}")
    return {"papers": papers}


@app.post("/api/runs/{run_id}/cards")
def post_cards(run_id: str, request: Request):
    p = _pipeline(run_id, refresh=True)
    _meter(request, run_id)
    try:
        cards = p.build_cards()
    except RuntimeError as exc:
        raise HTTPException(400, str(exc))
    except LLMError as exc:
        raise HTTPException(502, str(exc))
    return {"cards": cards}


@app.post("/api/runs/{run_id}/ideas")
def post_ideas(run_id: str, request: Request):
    p = _pipeline(run_id, refresh=True)
    _meter(request, run_id)
    try:
        ideas = p.generate_ideas()
    except RuntimeError as exc:
        raise HTTPException(400, str(exc))
    except LLMError as exc:
        raise HTTPException(502, str(exc))
    return {"count": len(ideas), "ideas": ideas}


@app.get("/api/runs/{run_id}/ideas")
def get_ideas(run_id: str):
    p = _pipeline(run_id)
    ideas = p.state["artifacts"].get("ideas", [])
    return {"count": len(ideas), "ideas": ideas}


@app.patch("/api/runs/{run_id}/ideas/{idea_id}")
def patch_idea(run_id: str, idea_id: str, body: IdeaCorrectInput):
    p = _pipeline(run_id, refresh=True)
    before = next((i.get("summary") for i in p.state["artifacts"].get("ideas", [])
                   if i.get("global_id") == idea_id), None)
    try:
        updated = p.update_idea_summary(idea_id, body.summary.strip())
    except ValueError as exc:
        raise HTTPException(404, str(exc))
    # A rewritten direction is the strongest correction signal we get.
    telemetry.track("direction_rewritten", run_id, idea_id=idea_id,
                    before=(before or "")[:400], after=body.summary.strip()[:400])
    return {"idea": updated, "note": "Clusters are now stale; re-run clustering."}


@app.post("/api/runs/{run_id}/ideas/reroll")
def post_reroll_batch(run_id: str, body: BatchRerollInput, request: Request):
    p = _pipeline(run_id, refresh=True)
    _meter(request, run_id)
    telemetry.track("batch_rerolled", run_id, batch_id=body.batch_id)
    try:
        new_ideas = p.reroll_idea_batch(body.batch_id)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except LLMError as exc:
        raise HTTPException(502, str(exc))
    return {"batch_id": body.batch_id, "new_ideas": new_ideas, "all": p.state["artifacts"]["ideas"]}


@app.post("/api/runs/{run_id}/clusters")
def post_clusters(run_id: str, request: Request):
    p = _pipeline(run_id, refresh=True)
    _meter(request, run_id)
    try:
        data = p.cluster_and_rank()
    except RuntimeError as exc:
        raise HTTPException(400, str(exc))
    except LLMError as exc:
        raise HTTPException(502, str(exc))
    return {
        "n_clusters": data["n_clusters"],
        "noise_count": data["noise_count"],
        "clusters": [
            {
                "label": c["label"],
                "size": c["size"],
                "rank": c["rank"],
                "opportunity_score": c["opportunity_score"],
                "scores": c["scores"],
                "source_titles": c["source_titles"],
                "members": [
                    {
                        "global_id": m.get("global_id"),
                        "summary": m["summary"],
                        "lens": m["lens"],
                        "difficulty": m["difficulty"],
                        "compute": m["compute"],
                        "novelty_estimate": m["novelty_estimate"],
                        "source_paper_title": m["source_paper_title"],
                    }
                    for m in c["members"]
                ],
            }
            for c in data["clusters"]
        ],
    }


@app.get("/api/runs/{run_id}/graph")
def get_graph(run_id: str):
    return _pipeline(run_id).graph()


@app.get("/api/runs/{run_id}/convergence/{label}")
def get_convergence(run_id: str, label: int, request: Request):
    try:
        text = _pipeline(run_id).convergence_explanation(label)
        _meter(request, run_id)
    except ValueError as exc:
        raise HTTPException(404, str(exc))
    except LLMError as exc:
        raise HTTPException(502, str(exc))
    return {"label": label, "explanation": text}


@app.post("/api/runs/{run_id}/steer")
def post_steer(run_id: str, body: SteerInput):
    p = _pipeline(run_id, refresh=True)
    msg = body.message.strip()
    if not msg:
        raise HTTPException(400, "Empty steering message")
    p.state["steering_queue"].append(msg)
    p.log_event("steer_queued", msg)
    p.save()
    # Free-text course corrections are labeled dissatisfaction with the
    # current stage output — keep them verbatim.
    telemetry.track("steered", run_id, message=msg[:400], status=p.state.get("status"))
    return {
        "queued": True,
        "queue_length": len(p.state["steering_queue"]),
        "note": "Applied at the next stage boundary.",
    }


@app.get("/api/runs/{run_id}/progress")
def get_progress(run_id: str):
    p = _pipeline(run_id)
    return {
        "status": p.state.get("status"),
        "meta_progress": p.state.get("meta_progress"),
        "live": p.live_tail(),
        "events": p.state.get("events", [])[-6:],
        "steering_queue": len(p.state["steering_queue"]),
        "counts": {
            "papers": len(p.state["artifacts"].get("papers", [])),
            "cards": len(p.state["artifacts"].get("cards", [])),
            "ideas": len(p.state["artifacts"].get("ideas", [])),
            "subtopics": len(p.state["artifacts"].get("subtopics", [])),
            "clusters": p.state["artifacts"].get("clusters", {}).get("n_clusters", 0),
        },
        "steering_queue_msgs": p.state.get("steering_queue", []),
        "active_steering": p.state.get("active_steering"),
        "reroll_counts": p.state.get("reroll_counts", {}),
        "jobs": p.state.get("jobs", {}),
        "recent_events": p.state["events"][-8:],
    }


@app.post("/api/runs/{run_id}/deep_dive")
def post_deep_dive(run_id: str, body: DeepDiveInput, request: Request):
    p = _pipeline(run_id, refresh=True)
    _meter(request, run_id)
    try:
        result = p.deep_dive(body.idea_text)
    except LLMError as exc:
        raise HTTPException(502, str(exc))
    # The picked direction (one out of ~100 generated) plus its verdict.
    telemetry.track("direction_picked", run_id, idea=body.idea_text[:400],
                    verdict=result.get("verdict"), confidence=result.get("confidence"),
                    works_found=len(result.get("closest_works", [])),
                    retrieved=result.get("retrieved_count"))
    return result


@app.post("/api/runs/{run_id}/proposal")
def post_proposal(run_id: str, body: ProposalInput, request: Request):
    p = _pipeline(run_id, refresh=True)
    _meter(request, run_id)
    try:
        result = p.proposal(body.idea_text, novelty=None)
    except LLMError as exc:
        raise HTTPException(502, str(exc))
    gates = (result["sections"].get("meta") or {}).get("gates") or {}
    telemetry.track("proposal_drafted", run_id, idea=body.idea_text[:400],
                    shrunk=bool(gates.get("shrunk")),
                    gates_failed=sum(1 for g in gates.get("gates", []) if g.get("verdict") == "FAIL"))
    return {
        "sections": result["sections"],
        "markdown": result["markdown"],
        "path": result["path"],
    }


@app.post("/api/runs/{run_id}/gates/prefetch")
def post_gates_prefetch(run_id: str, request: Request, body: dict | None = Body(default=None)):
    """Warm the constraint-gate cache while the user reads the verdict.

    This endpoint is deliberately forgiving/idempotent: older clients and
    page-resume races may call it with an absent/stale idea. In those cases it
    returns a non-spending 200 instead of a noisy 422/404-style failure. A real
    gates run still goes through _meter().
    """
    try:
        p = _pipeline(run_id, refresh=True)
    except HTTPException as exc:
        if exc.status_code == 404:
            telemetry.track("gates_prefetch_skip", run_id, reason="unknown_run")
            return {"cached": False, "skipped": "unknown_run"}
        raise
    idea_text = (body or {}).get("idea_text") if isinstance(body, dict) else None
    idea_text = idea_text.strip() if isinstance(idea_text, str) else ""
    if not idea_text:
        telemetry.track("gates_prefetch_skip", run_id, reason="missing_idea")
        return {"cached": False, "skipped": "missing_idea"}
    if idea_text in p.state["artifacts"].get("gates", {}):
        return {"cached": True}
    novelty = p.state["artifacts"].get("deep_dives", {}).get(idea_text)
    if not novelty:
        telemetry.track("gates_prefetch_skip", run_id, reason="no_deep_dive")
        return {"cached": False, "skipped": "no_deep_dive"}
    _meter(request, run_id)
    try:
        from . import stages

        gates = stages.run_gates(
            p._client(), idea_text, p.state.get("level", "undergraduate"), novelty
        )
    except LLMError:
        return {"cached": False}
    if gates:
        p._merge_artifact("gates", idea_text, gates)
    return {"cached": bool(gates)}


@app.post("/api/runs/{run_id}/proposal/audit")
def post_proposal_audit(run_id: str, body: ProposalInput, request: Request):
    """Second half of drafting: the reviewer-model self-audit. The UI calls
    this right after rendering the draft and upgrades the sheet in place."""
    p = _pipeline(run_id, refresh=True)
    existing = p.state.get("artifacts", {}).get("proposals", {}).get(body.idea_text)
    audit = (existing or {}).get("meta", {}).get("audit") if isinstance(existing, dict) else None
    if audit:
        sources = p.state.get("artifacts", {}).get("dataset_sources", {}).get(body.idea_text, [])
        novelty = p.state.get("artifacts", {}).get("deep_dives", {}).get(body.idea_text)
        markdown, _ = p._write_proposal_md(body.idea_text, existing, novelty, sources)
        return {"sections": existing, "audit": audit, "markdown": markdown, "cached": True}
    _meter(request, run_id)
    try:
        result = p.audit_proposal(body.idea_text)
    except RuntimeError as exc:
        raise HTTPException(400, str(exc))
    except LLMError as exc:
        raise HTTPException(502, str(exc))
    telemetry.track("proposal_audited", run_id,
                    total=(result["audit"] or {}).get("total"))
    return {"sections": result["sections"], "audit": result["audit"], "markdown": result["markdown"]}


@app.post("/api/runs/{run_id}/proposal/review")
def post_proposal_review(run_id: str, body: ProposalReviewInput, request: Request):
    """Ingest an external review: distill guardrails + revise the proposal."""
    p = _pipeline(run_id, refresh=True)
    _meter(request, run_id)
    try:
        result = p.review_proposal(body.idea_text, body.review, learn=_may_teach(request))
    except RuntimeError as exc:
        raise HTTPException(400, str(exc))
    except LLMError as exc:
        raise HTTPException(502, str(exc))
    # Pasted external reviews are expert labels on our output — keep the text.
    telemetry.track("review_ingested", run_id, chars=len(body.review),
                    review=body.review[:2000],
                    guardrails_added=len(result["guardrails_added"]))
    return {
        "revised": result["revised"],
        "learned": result.get("learned", True),
        "learn_error": result.get("learn_error"),
        "guardrails_added": result["guardrails_added"],
        "sections": result["sections"],
        "path": result["path"],
    }


@app.get("/api/guardrails")
def get_guardrails():
    return {"guardrails": guardrails.load()}


def _admin_header(request: Request) -> bool:
    return bool(ADMIN_TOKEN) and request.headers.get("x-admin-token", "") == ADMIN_TOKEN


def _may_teach(request: Request) -> bool:
    """Only organization staff and the platform admin add to the shared rule store,
    which every later proposal follows; anyone else's review revises their own draft."""
    if _admin_header(request):
        return True
    try:
        sess = org_routes.session_user(request)
    except Exception:
        return False
    return bool(sess) and sess[1].get("role") in orgs.STAFF and sess[1].get("status") != "suspended"


@app.delete("/api/guardrails/{name}")
def delete_guardrail(name: str, request: Request):
    if not _admin_header(request):
        raise HTTPException(403, "Admin token required")
    try:
        removed = guardrails.remove(name)
    except storage.StorageError as exc:
        raise HTTPException(503, f"Rule store unavailable: {exc}")
    if not removed:
        raise HTTPException(404, f"No guardrail named: {name}")
    return {"removed": name}


@app.get("/api/runs/{run_id}/proposal/download")
def get_proposal_download(run_id: str, idea: str):
    p = _pipeline(run_id)
    safe = "".join(ch for ch in idea[:40] if ch.isalnum() or ch in " -").strip().replace(" ", "_")
    name = f"proposal_{safe or 'idea'}.md"
    path = p.dir / name
    if not path.exists() and storage.REMOTE:
        # Drafted on a different instance: the markdown lives in shared storage.
        md = storage.get(f"runmd:{run_id}:{name}")
        if md:
            from fastapi.responses import Response

            return Response(md, media_type="text/markdown",
                            headers={"Content-Disposition": f'attachment; filename="{name}"'})
    if not path.exists():
        raise HTTPException(404, "Proposal not generated yet")
    return FileResponse(path, media_type="text/markdown", filename=path.name)


@app.get("/api/runs/{run_id}")
def get_state(run_id: str):
    p = _pipeline(run_id)
    state = copy_state(p.state)
    return {"state": state}


def copy_state(state: dict) -> dict:
    import copy

    slim = copy.deepcopy(state)
    slim.get("artifacts", {}).pop("ideas", None)
    return slim


UI_PATH = Path(__file__).parent / "static" / "index.html"
LANDING_PATH = UI_PATH.parent / "landing.html"
STATIC_DIR = UI_PATH.parent

# mtime-keyed page cache: UI edits stay live without a restart, but unchanged
# pages don't pay a disk read per request.
_page_cache: dict[str, tuple[float, str]] = {}


def _page(path: Path, fallback: str) -> HTMLResponse:
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return HTMLResponse(fallback)
    cached = _page_cache.get(str(path))
    if not cached or cached[0] != mtime:
        cached = (mtime, path.read_text(encoding="utf-8"))
        _page_cache[str(path)] = cached
    return HTMLResponse(cached[1])


@app.get("/")
def landing():
    # Landing page; falls back to the app if landing.html is absent.
    if LANDING_PATH.exists():
        return _page(LANDING_PATH, "<h1>Lacuna</h1>")
    return _page(UI_PATH, "<h1>Lacuna</h1><p>static/index.html missing</p>")


@app.get("/app")
def index():
    return _page(UI_PATH, "<h1>Lacuna</h1><p>static/index.html missing</p>")


@app.get("/launch")
def launch_film():
    return _page(STATIC_DIR / "launch.html", "<h1>launch film missing</h1>")


@app.get("/favicon.ico")
def favicon():
    path = STATIC_DIR / "favicon.svg"
    if not path.is_file():
        raise HTTPException(404, "Not found")
    return FileResponse(path, media_type="image/svg+xml",
                        headers={"Cache-Control": "public, max-age=86400"})


_stats_memo: dict = {"at": 0.0, "val": None}


@app.get("/api/stats")
def stats():
    """Real numbers for the landing page — never marketing copy.

    Cached 15s in-process and 60s in Redis: a cold Vercel instance used to
    HGETALL every run and reload the whole corpus (p90 4.9s) on every land.
    """
    import time as _t

    now = _t.time()
    if _stats_memo["val"] and now - _stats_memo["at"] < 15:
        return _stats_memo["val"]
    if storage.REMOTE:
        try:
            raw = storage.get("stats:pub")
            if raw:
                payload = json.loads(raw)
                _stats_memo.update(at=now, val=payload)
                return payload
        except (storage.StorageError, json.JSONDecodeError):
            pass
    payload = _compute_stats()
    _stats_memo.update(at=now, val=payload)
    if storage.REMOTE:
        try:
            storage.set("stats:pub", json.dumps(payload), ttl_seconds=60)
        except storage.StorageError:
            pass
    return payload


def _compute_stats() -> dict:
    from . import corpus

    runs = proposals = 0
    if storage.REMOTE:
        try:
            metas = storage.hgetall_json("runs:meta").values()
            runs = len(metas)
            proposals = sum(1 for m in metas if m.get("proposal_idea"))
        except storage.StorageError:
            pass
    else:
        for d in RUNS_DIR.iterdir():
            sp = d / "state.json"
            if not (d.is_dir() and sp.exists()):
                continue
            runs += 1
            try:
                st = json.loads(sp.read_text())
                proposals += len(st.get("artifacts", {}).get("proposals", {}))
            except (json.JSONDecodeError, OSError):
                continue
    return {
        "papers_indexed": corpus.size(),
        "guardrails_learned": len(guardrails.load()),
        "runs": runs,
        "proposals": proposals,
    }


@app.get("/static/{filename}")
def static_asset(filename: str):
    path = (STATIC_DIR / filename).resolve()
    if not path.is_file() or path.parent != STATIC_DIR.resolve():
        raise HTTPException(404, "Not found")
    # Assets change during development; a short shared max-age keeps reloads
    # cheap without ever serving day-old UI. FileResponse adds an ETag.
    return FileResponse(path, headers={"Cache-Control": "public, max-age=300"})


# Organization pages and APIs (/{org}, /{org}/app, /{org}/admin, /api/org/...).
# Registered last: /{slug} is a catch-all for one-segment paths, so every
# fixed route above must win first.
app.include_router(org_routes.router)
