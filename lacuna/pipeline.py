"""Run orchestrator: state machine over immutable per-stage artifacts.

Implements the pipeline from the business spec:
  Stage 0 idea -> Stage 1 subtopics -> Stage 2 diverse papers + cards ->
  Stage 3 ideas (10 lenses x papers) -> Stage 4 clusters + ranking ->
  Stage 6 selection (client-side) -> Stage 7 deep dive -> Stage 8 proposal.

Steering: messages queued via steer() are consumed by the next stage call.
Rerolls: regenerating a stage discards only that stage's outputs and its
downstream dependents (scoped invalidation).
"""

import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from concurrent.futures import TimeoutError as FuturesTimeout
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import corpus
from . import guardrails
from . import reputation
from . import stages
from . import storage
from .arxiv_client import ArxivFetcher, Paper, select_diverse
from .config import (
    ARXIV_SURVEY_BUDGET_S,
    ARXIV_SURVEY_QUERIES,
    CORPUS_K,
    DIVERSE_K,
    IDEA_BATCH_SIZE,
    IDEA_BUDGET_S,
    IDEAS_PER_PAPER,
    LLM_WORKERS,
    PAPER_SCREEN,
    RELEVANCE_MIN_SIM,
    RUNS_DIR,
    TRIAGE_MIN_TOKEN_OVERLAP,
    VENUE_EVIDENCE_BOOST,
    VENUE_RETRIEVAL,
)
from .llm import LLMClient, LLMError

# Stage dependency order for scoped invalidation: reverting a key drops everything after it.
STAGE_ORDER = ["subtopics", "papers", "cards", "ideas", "clusters", "deep_dives", "proposals"]
DOWNSTREAM = {
    "subtopics": ["papers", "cards", "ideas", "clusters", "deep_dives", "proposals"],
    "papers": ["cards", "ideas", "clusters", "deep_dives", "proposals"],
    "ideas": ["clusters", "deep_dives", "proposals"],
}


def _relevance_filter(
    papers: list[Paper],
    idea: str,
    min_sim: float | None = None,
) -> list[Paper]:
    """Drop retrieved papers whose embedding is too far from the research idea.

    arXiv keyword search matches on single words (e.g. 'lithium' pulls in
    astronomy); this keeps the diverse-10 selection honest. Similarity is
    measured against the full idea only - short subtopic phrases embed too
    close to keyword impostors to be safe targets. Embeddings are cached on
    the Paper for select_diverse to reuse.
    """
    from . import embedder

    min_sim = RELEVANCE_MIN_SIM if min_sim is None else min_sim
    # Deterministic lexical triage cheaply removes obvious cross-field results
    # before an embedding call. It is deliberately permissive (one meaningful
    # token) and falls back to all papers, preserving legacy recall.
    import re
    terms = {x for x in re.findall(r"[a-zA-Z][a-zA-Z0-9_-]{2,}", idea.lower()) if x not in {"with", "from", "that", "this", "research", "using", "study"}}
    triaged = [p for p in papers if not terms or sum(t in (p.title + " " + p.abstract).lower() for t in terms) >= TRIAGE_MIN_TOKEN_OVERLAP]
    papers = triaged or papers
    target = embedder.encode([idea])[0]
    matrix = embedder.encode([f"{p.title}. {p.abstract}" for p in papers])
    for p, row in zip(papers, matrix):
        p.embedding = row
    sims = matrix @ target
    # Evidence-aware order is consumed by select_diverse's cluster leaders.
    # A small venue boost breaks close semantic ties; it cannot rescue an
    # off-topic paper because the similarity threshold is applied first.
    kept = [(p, float(s)) for p, s in zip(papers, sims) if float(s) >= min_sim]
    def evidence(item):
        p, sim = item
        venue = (getattr(p, "venue", "") or "").lower()
        prestigious = any(v in venue for v in ("neurips", "iclr", "icml", "acl", "cvpr", "nature", "science"))
        return sim + (VENUE_EVIDENCE_BOOST if prestigious else 0.0) + min(getattr(p, "citations", 0), 200) / 10000
    kept.sort(key=evidence, reverse=True)
    return [p for p, _ in kept] or papers[: DIVERSE_K]


def _base_id(paper_id: str) -> str:
    """arXiv ids without their version suffix; other ids unchanged."""
    pid = paper_id or ""
    return re.sub(r"v\d+$", "", pid) if re.search(r"\d(v\d+)$", pid) else pid


class Pipeline:
    def __init__(self, run_id: str):
        self.run_id = run_id
        self.dir = Path(RUNS_DIR) / run_id
        self.state_path = self.dir / "state.json"
        self.state: dict = {}
        self._llm: LLMClient | None = None
        # Stages for different ideas (deep dives, proposals) may run concurrently
        # against one Pipeline; all state writes funnel through this lock.
        self._save_lock = threading.Lock()
        self._live: dict = {}
        # Token spend since the last save, flushed to the org ledger by save()
        # when the run belongs to an organization (see orgs.py).
        self._usage_lock = threading.Lock()
        self._usage = [0, 0]
        self._org_meta: dict | None = None
        self.load()

    # ---------- persistence ----------

    def load(self) -> None:
        if storage.REMOTE:
            raw = storage.get_json(f"run:{self.run_id}")
            if isinstance(raw, dict) and raw.get("run_id"):
                self.state = raw
                self._mark_stale_jobs()
                return
        # Atomic saves use per-thread tmp names; a crash can strand them.
        if self.dir.exists():
            for stray in self.dir.glob("state.tmp*"):
                stray.unlink(missing_ok=True)
        if not storage.REMOTE and self.state_path.exists():
            self.state = json.loads(self.state_path.read_text())
        else:
            self.state = {
                "run_id": self.run_id,
                "idea": "",
                "created_at": None,
                "goal": None,
                "level": "undergraduate",
                "status": "new",
                "steering_queue": [],
                "artifacts": {},
                "reroll_counts": {"papers": 0, "ideas_batch": {}},
                "events": [],
            }
        self._mark_stale_jobs()

    def _mark_stale_jobs(self) -> None:
        # Background jobs live in threads that die with the server process;
        # any job still marked "running" after a reload was interrupted.
        stale = [
            key for key, job in self.state.get("jobs", {}).items()
            if job.get("status") == "running"
        ]
        for key in stale:
            self.state["jobs"][key] = {
                "status": "failed",
                "kind": self.state["jobs"][key].get("kind", "unknown"),
                "error": "interrupted by server restart; retry",
            }
        if stale:
            self.save()

    def save(self) -> None:
        self._persist()
        self._sync_org()

    def _on_usage(self, tokens_in: int, tokens_out: int) -> None:
        with self._usage_lock:
            self._usage[0] += int(tokens_in)
            self._usage[1] += int(tokens_out)
            # Lifetime total for the run (every run, org or not): cost reporting.
            total = self.state.setdefault("usage_total", [0, 0])
            total[0] += int(tokens_in)
            total[1] += int(tokens_out)

    def _sync_org(self) -> None:
        """Org runs only: keep the org's run index current and flush token
        spend to its ledger. Best-effort — accounting never fails a stage."""
        org = self.state.get("org")
        if not org or not self.state.get("idea"):
            return
        arts = self.state.get("artifacts", {})
        meta = {
            "run_id": self.run_id,
            "uid": self.state.get("uid"),
            "cid": self.state.get("cid"),
            "idea": (self.state.get("idea") or "")[:400],
            "level": self.state.get("level"),
            "status": self.state.get("status"),
            "created_at": self.state.get("created_at"),
            "papers": len(arts.get("papers", [])),
            "ideas": len(arts.get("ideas", [])),
            "verdicts": len(arts.get("deep_dives", {})),
            "proposals": [k[:300] for k in arts.get("proposals", {})][:6],
        }
        with self._usage_lock:
            tin, tout = self._usage
            self._usage = [0, 0]
        changed = meta != self._org_meta
        if not changed and not (tin or tout):
            return
        try:
            from . import orgs

            stamped = {**meta, "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
            orgs.sync_run(org, stamped, self.state.get("uid"), tin, tout)
            self._org_meta = meta
        except Exception:
            with self._usage_lock:  # keep the spend for the next save
                self._usage[0] += tin
                self._usage[1] += tout

    def _persist(self) -> None:
        with self._save_lock:
            if storage.REMOTE:
                payload = json.dumps(self.state, default=str)
                proposals = list(self.state.get("artifacts", {}).get("proposals", {}).keys())
                meta = {
                    "run_id": self.run_id,
                    "idea": self.state.get("idea"),
                    "status": self.state.get("status"),
                    "created_at": self.state.get("created_at"),
                    "proposal_idea": proposals[0] if proposals else None,
                    "uid": self.state.get("uid"),
                }
                for attempt in (1, 2):  # a dropped save silently breaks the run; retry once, then surface
                    try:
                        # 30-day TTL, refreshed on every save: active runs stay,
                        # abandoned ones expire so beta traffic can't grow run
                        # state without bound. The palette entry rides its own key.
                        # Org runs are coursework staff review later: keep
                        # them 400 days instead of the beta's 30.
                        ttl = 34560000 if self.state.get("org") else 2592000
                        storage.pipeline([
                            ["SET", f"run:{self.run_id}", payload, "EX", ttl],
                            ["HSET", "runs:meta", self.run_id, json.dumps(meta)],
                        ])
                        return
                    except storage.StorageError:
                        if attempt == 2:
                            raise
            self.dir.mkdir(parents=True, exist_ok=True)
            tmp = self.state_path.with_suffix(f".tmp{threading.get_ident()}")
            tmp.write_text(json.dumps(self.state, indent=2, default=str))
            tmp.replace(self.state_path)

    def _merge_artifact(self, category: str, key: str, value) -> None:
        """Prefetch threads land results via read-merge-write, so a save that
        happened meanwhile (another thread, or another instance when state is
        in Redis) is not clobbered by this thread's stale snapshot."""
        with self._save_lock:
            if storage.REMOTE:
                raw = storage.get_json(f"run:{self.run_id}")
                if isinstance(raw, dict) and raw.get("run_id"):
                    self.state = raw
            self.state.setdefault("artifacts", {}).setdefault(category, {})[key] = value
        self.save()

    def log_event(self, kind: str, detail: str) -> None:
        self.state["events"].append(
            {
                "kind": kind,
                "detail": detail[:200],
                "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
        )

    # ---------- helpers ----------

    def _client(self) -> LLMClient:
        # One client (and one HTTP connection pool) per run instead of per stage call.
        # The sink receives streamed tokens so /progress pollers can show the
        # model thinking live; buffers are in-memory only, keyed per thread so
        # parallel fan-out calls don't interleave into word salad.
        if self._llm is None:
            self._llm = LLMClient(model=None, sink=self._live_sink, on_usage=self._on_usage)
        # Free text follows the language the question was asked in (set by subtopics()).
        self._llm.output_language = self.state.get("language")
        return self._llm

    def _live_sink(self, chunk: str) -> None:
        import time as _time

        tid = threading.get_ident()
        ent = self._live.setdefault(tid, {"t": 0.0, "text": ""})
        ent["text"] = (ent["text"] + chunk)[-600:]
        ent["t"] = _time.time()

    def live_tail(self) -> list[str]:
        import time as _time

        now = _time.time()
        fresh = sorted(
            (e for e in self._live.values() if now - e["t"] < 6.0),
            key=lambda e: e["t"], reverse=True,
        )
        return [e["text"][-320:] for e in fresh[:2]]

    def _consume_steering(self) -> str | None:
        msgs = self.state["steering_queue"]
        if not msgs:
            current = self.state.get("active_steering")
            return current
        merged = [m for m in msgs if m]
        self.state["steering_queue"] = []
        if not merged:
            return self.state.get("active_steering")
        prior = self.state.get("active_steering")
        combined = "; ".join([prior, *merged]) if prior else " ".join(merged)
        self.state["active_steering"] = combined
        self.log_event("steer_applied", combined)
        return combined

    @staticmethod
    def _paper_from_dict(d: dict) -> Paper:
        p = Paper(d["arxiv_id"], d["title"], d["abstract"], d.get("authors", []), d.get("url", ""))
        p.source, p.venue = d.get("source", "arxiv"), d.get("venue", "arXiv")
        p.year, p.citations = d.get("year"), d.get("citations", 0)
        return p

    def _invalidate(self, scope: str) -> None:
        for key in DOWNSTREAM.get(scope, []):
            self.state["artifacts"].pop(key, None)

    # ---------- stages ----------

    def start(self, idea: str, goal: str | None = None, level: str = "undergraduate") -> dict:
        self.state.update(
            {
                "idea": idea,
                "goal": goal,
                "level": level,
                "status": "ready",
                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
        )
        self.save()
        return self.state

    def _idea_for_search(self) -> str:
        """The question as retrieval should see it: English (arXiv, OpenAlex and the
        embedding filters work on English), falling back to the original text."""
        return self.state.get("idea_en") or self.state["idea"]

    def subtopics(self) -> list[str]:
        client = self._client()
        if not self.state.get("language"):
            lang, idea_en = stages.detect_language(client, self.state["idea"])
            self.state["language"], self.state["idea_en"] = lang, idea_en
            client.output_language = lang
        steering = self._consume_steering()
        user_input = self.state["idea"]
        if steering:
            user_input = f"{user_input}\n\nAdditional guidance: {steering}"
        subs = stages.interpret_subtopics(client, user_input, self.state.get("level"))
        self.state["artifacts"]["subtopics"] = subs
        self.state["status"] = "subtopics_done"
        self.save()
        return subs

    def update_subtopics(self, subtopics: list[str]) -> list[str]:
        self._invalidate("subtopics")
        self.state["artifacts"]["subtopics"] = subtopics
        self.log_event("subtopics_edited", ", ".join(subtopics))
        self.save()
        return subtopics

    def fetch_papers(self, exclude_ids: list[str] | None = None) -> list[dict]:
        subs = self.state["artifacts"].get("subtopics")
        if not subs:
            raise RuntimeError("Run subtopics first")
        # Papers the student struck stay out of this run for good; without this the
        # deterministic survey + diverse pick would hand the same paper back.
        if exclude_ids:
            struck = set(self.state.get("struck_ids", [])) | {_base_id(i) for i in exclude_ids}
            self.state["struck_ids"] = sorted(struck)
        struck = set(self.state.get("struck_ids", []))

        fetcher = ArxivFetcher()
        pool: dict[str, Paper] = {}
        # Cap the fan-out: idea + the most distinctive subtopics. arXiv paces at
        # 3s/request behind a global lock, so every extra query is ~3s of serial
        # wait — and past ~6 queries the diverse-10 pick barely changes.
        queries = [self._idea_for_search()] + list(subs)[:ARXIV_SURVEY_QUERIES - 1]

        errors: list[str] = []

        def search_one(q: str) -> list[Paper]:
            try:
                return fetcher.search(q, max_results=12)
            except Exception as exc:
                errors.append(str(exc))
                return []

        def venue_one() -> list[Paper]:
            if not VENUE_RETRIEVAL:
                return []
            try:
                from . import venue_client
                return venue_client.search(self._idea_for_search())
            except Exception as exc:
                # Venue enrichment is never a retrieval dependency.
                self.log_event("venue_unavailable", str(exc))
                return []

        # Corpus-first: seed the pool from the local cross-run index instantly,
        # so even if arXiv is slow or blocking Vercel's IP the user isn't staring
        # at an empty survey. arXiv results merge in as they arrive.
        try:
            for p in corpus.search(self._idea_for_search(), k=CORPUS_K):
                pool.setdefault(p.arxiv_id.split("v")[0], p)
        except Exception:
            pass

        # Stream per-query progress AND bound the total wait. arXiv's rate limit
        # gives the survey a brutal long tail (p90 ~150s when it throttles us);
        # a hard budget collapses that — we proceed with whatever landed plus the
        # corpus seed. Stragglers keep running but we stop waiting on them.
        self.state["meta_progress"] = {"stage": "survey", "done": 0, "total": len(queries)}
        self.save()
        n_live = 0
        # NOT a `with` block: its __exit__ calls shutdown(wait=True), which would
        # block on the stragglers and defeat the budget. We shut down without
        # waiting so slow arXiv requests are abandoned once the budget is spent.
        xpool = ThreadPoolExecutor(max_workers=6)
        futs = {xpool.submit(search_one, q): q for q in queries}
        venue_future = xpool.submit(venue_one)
        try:
            for fut in as_completed(futs, timeout=ARXIV_SURVEY_BUDGET_S):
                q = futs[fut]
                results = fut.result()
                n_live += len(results)
                for p in results:
                    pool.setdefault(p.arxiv_id.split("v")[0], p)
                self.state["meta_progress"]["done"] += 1
                self.log_event("arxiv_query", f"“{q[:48]}” → {len(results)} papers · {len(pool)} unique so far")
        except FuturesTimeout:
            done = self.state["meta_progress"]["done"]
            self.log_event("arxiv_survey_capped",
                           f"arXiv slow; proceeded after {done}/{len(queries)} queries with {len(pool)} papers")
        finally:
            xpool.shutdown(wait=False, cancel_futures=True)
        # Do not spend extra wall-clock budget on enrichment. If it completed
        # in parallel, merge the metadata-rich candidates; otherwise arXiv is
        # still a complete, backwards-compatible survey.
        if venue_future.done():
            try:
                venue_papers = venue_future.result()
                for p in venue_papers:
                    pool.setdefault(p.arxiv_id, p)
                if venue_papers:
                    self.log_event("venue_metadata", f"merged {len(venue_papers)} peer-reviewed venue records")
            except Exception:
                pass
        self.state.pop("meta_progress", None)

        if not n_live and pool:
            self.log_event("corpus_fallback", f"arXiv slow/blocked; corpus supplied {len(pool)} papers")

        # IDs differ across arXiv/OpenAlex/OpenReview. Collapse normalized title
        # duplicates before embeddings and preserve the record with richer venue
        # evidence, preventing the same work from occupying diverse slots twice.
        title_seen: dict[str, Paper] = {}
        for p in pool.values():
            title_key = " ".join("".join(c if c.isalnum() else " " for c in p.title.lower()).split())
            prior = title_seen.get(title_key)
            if prior is None or (getattr(p, "source", "arxiv") != "arxiv" and getattr(prior, "source", "arxiv") == "arxiv"):
                title_seen[title_key] = p
        candidates = list(title_seen.values())
        if not candidates:
            # Distinguish "your topic found nothing" from "arXiv refused us" -
            # the second is transient and rephrasing would be the wrong advice.
            if len(errors) >= len(queries):
                self.log_event("arxiv_unreachable", errors[0][:180] if errors else "all queries failed")
                self.save()  # the raise below would otherwise drop the event
                raise RuntimeError(
                    "arXiv is rate-limiting or unreachable right now. Wait a few minutes and "
                    "press continue again - previously searched topics still work from cache."
                )
            raise RuntimeError("arXiv returned no results for this idea; try rephrasing.")

        steering = self._consume_steering()
        all_candidates = list(candidates)
        candidates = _relevance_filter(candidates, self._idea_for_search())
        # Index everything we saw (embeddings were just computed and are cached
        # on the Paper objects, so this is pure disk append). Off the request
        # path: the user is waiting on selection, not on our memory.
        threading.Thread(target=corpus.add, args=(all_candidates,), daemon=True).start()
        if struck:
            candidates = [c for c in candidates if _base_id(c.arxiv_id) not in struck]
            if not candidates:
                self.save()  # keep the strikes even though this reroll has nothing left
                raise RuntimeError("Every remaining paper on this topic has been struck; "
                                   "edit the search angles to widen the search.")
        if not candidates:
            raise RuntimeError("arXiv results were all off-topic; try rephrasing the idea.")
        # Reputation: drop candidates users have repeatedly struck (or that are
        # strongly similar to known-struck papers). Embeddings are cached on the
        # Paper objects from the relevance filter, so this reads them, not re-embeds.
        before_rep = len(candidates)
        candidates = reputation.filter_candidates(
            candidates,
            lambda ps: np.stack([p.embedding for p in ps]),
        )
        if len(candidates) < before_rep:
            self.log_event("reputation_filter", f"dropped {before_rep - len(candidates)} low-reputation papers")
        selected = select_diverse(candidates)
        selected = self._screen_selected(selected, candidates)
        if steering:
            # A steering message between retrieval and selection biases the query mix next
            # round; here we keep the deterministic diverse pick but record it.
            self.log_event("steer_noted_for_papers", steering)

        self.state["artifacts"]["papers"] = [p.to_dict() for p in selected]
        self.state["status"] = "papers_done"
        self.save()
        return self.state["artifacts"]["papers"]

    def _screen_selected(self, selected: list[Paper], candidates: list[Paper]) -> list[Paper]:
        """LLM-screen the diverse pick and backfill dropped slots from the pool.

        Skipped (papers pass through unscreened) when disabled or when no API key
        is configured — paper retrieval must stay usable without an LLM.
        """
        if not PAPER_SCREEN:
            return selected
        try:
            client = self._client()
        except Exception:
            return selected

        kept, dropped = stages.screen_papers(client, self.state["idea"], selected)
        if not dropped:
            return selected
        if not kept:
            # A screen that rejects the entire diverse pick is broken, not strict.
            self.log_event("papers_screen_ignored", "screen rejected all selected papers")
            return selected
        self.log_event(
            "papers_screened_out", "; ".join(p.title[:80] for p in dropped)
        )

        target_k = len(selected)
        seen = {p.arxiv_id for p in selected}
        for _ in range(2):
            if len(kept) >= target_k:
                break
            remaining = [p for p in candidates if p.arxiv_id not in seen]
            if not remaining:
                break
            refill = select_diverse(remaining, k=target_k - len(kept))
            seen.update(p.arxiv_id for p in refill)
            ok, rejected = stages.screen_papers(client, self.state["idea"], refill)
            if rejected:
                self.log_event(
                    "papers_screened_out", "; ".join(p.title[:80] for p in rejected)
                )
            kept.extend(ok)
        return kept

    def build_cards(self) -> list[dict]:
        papers = [self._paper_from_dict(p) for p in self.state["artifacts"].get("papers", [])]
        if not papers:
            raise RuntimeError("Fetch papers first")
        client = self._client()

        def one(paper: Paper) -> dict:
            try:
                return stages.build_paper_card(client, paper)
            except Exception as exc:
                return {"arxiv_id": paper.arxiv_id, "basic_idea": f"(card generation failed: {exc})"}

        # meta_progress is read from memory by /progress pollers - the UI shows
        # per-card completion live, so waiting is never a blank screen.
        self.state["meta_progress"] = {"stage": "cards", "done": 0, "total": len(papers)}
        cards = [None] * len(papers)
        with ThreadPoolExecutor(max_workers=min(LLM_WORKERS, len(papers))) as pool:
            futs = {pool.submit(one, paper): i for i, paper in enumerate(papers)}
            for fut in as_completed(futs):
                cards[futs[fut]] = fut.result()
                self.state["meta_progress"]["done"] += 1
        self.state.pop("meta_progress", None)
        self.state["artifacts"]["cards"] = cards
        self.state["status"] = "cards_done"
        self.save()
        return cards

    def generate_ideas(self) -> list[dict]:
        papers = [self._paper_from_dict(p) for p in self.state["artifacts"].get("papers", [])]
        if not papers:
            raise RuntimeError("Fetch papers first")
        client = self._client()
        existing = self.state["artifacts"].get("ideas", [])
        exclude = [i["summary"] for i in existing][-30:]
        steering = self._consume_steering()

        jobs = []
        for lens_start in range(0, IDEAS_PER_PAPER, IDEA_BATCH_SIZE):
            batch_lenses = stages.LENSES[lens_start : lens_start + IDEA_BATCH_SIZE]
            for paper in papers:
                jobs.append((paper, lens_start, batch_lenses))

        def one(job):
            paper, lens_start, batch_lenses = job
            try:
                ideas = stages.generate_ideas_for_paper(
                    client,
                    paper,
                    batch_lenses,
                    steering=steering,
                    temperature=0.8,
                    exclude_summaries=exclude,
                    research_question=self.state["idea"],
                    level=self.state.get("level"),
                )
            except Exception as exc:
                self.log_event("idea_batch_failed", f"{paper.arxiv_id} lenses {lens_start}: {exc}")
                ideas = []
            for idea in ideas:
                idea["lens_index"] = lens_start
            return {"batch_id": f"{paper.arxiv_id}:{lens_start}", "ideas": ideas}

        self.state["meta_progress"] = {"stage": "ideas", "done": 0, "total": len(jobs)}
        batches = [None] * len(jobs)
        # Same budget pattern as the arXiv survey: do not `with` the pool —
        # shutdown(wait=True) would block on hung Azure calls and defeat the cap.
        workers = min(LLM_WORKERS, max(len(jobs), 1))
        xpool = ThreadPoolExecutor(max_workers=workers)
        futs = {xpool.submit(one, job): i for i, job in enumerate(jobs)}
        try:
            for fut in as_completed(futs, timeout=IDEA_BUDGET_S or None):
                batches[futs[fut]] = fut.result()
                self.state["meta_progress"]["done"] += 1
        except FuturesTimeout:
            done = self.state["meta_progress"]["done"]
            self.log_event(
                "idea_gen_capped",
                f"ideation slow; proceeded after {done}/{len(jobs)} batches",
            )
        finally:
            xpool.shutdown(wait=False, cancel_futures=True)

        all_ideas = []
        for b in batches:
            if b:
                all_ideas.extend(b["ideas"])
        if not all_ideas:
            self.state.pop("meta_progress", None)
            raise RuntimeError(
                "Ideation timed out before any batch finished. Wait a moment and generate again."
            )
        for idx, idea in enumerate(all_ideas):
            idea.setdefault("global_id", f"i{idx}")
        self.state["artifacts"]["ideas"] = all_ideas
        self.state.pop("meta_progress", None)
        self.state["status"] = "ideas_done"
        self.save()
        return all_ideas

    def reroll_idea_batch(self, batch_id: str) -> list[dict]:
        papers_by_id = {p["arxiv_id"]: self._paper_from_dict(p) for p in self.state["artifacts"].get("papers", [])}
        arxiv_id, lens_start_str = batch_id.rsplit(":", 1)
        lens_start = int(lens_start_str)
        paper = papers_by_id.get(arxiv_id)
        if paper is None:
            raise ValueError(f"Unknown batch paper: {arxiv_id}")
        batch_lenses = stages.LENSES[lens_start : lens_start + IDEA_BATCH_SIZE]

        remaining = [
            i for i in self.state["artifacts"].get("ideas", [])
            if f"{i['source_paper_id']}:{i.get('lens_index', -1)}" != batch_id
        ]
        exclude = [i["summary"] for i in self.state["artifacts"]["ideas"]]
        client = self._client()
        new_ideas = stages.generate_ideas_for_paper(
            client,
            paper,
            batch_lenses,
            steering=self.state.get("active_steering"),
            temperature=0.9,
            exclude_summaries=exclude[-20:],
            research_question=self.state["idea"],
            level=self.state.get("level"),
        )
        for idea in new_ideas:
            idea["lens_index"] = lens_start
        count = self.state["reroll_counts"].setdefault("ideas_batch", {})
        count[batch_id] = count.get(batch_id, 0) + 1
        self.log_event("batch_rerolled", batch_id)

        merged = remaining + new_ideas
        for idx, idea in enumerate(merged):
            idea.setdefault("global_id", f"i{idx}")
        self.state["artifacts"]["ideas"] = merged
        self.state["artifacts"].pop("clusters", None)
        self.save()
        return new_ideas

    def update_idea_summary(self, global_id: str, new_text: str) -> dict:
        ideas = self.state["artifacts"].get("ideas", [])
        target = next((i for i in ideas if i.get("global_id") == global_id), None)
        if target is None:
            raise ValueError(f"Unknown idea id: {global_id}")
        old = target["summary"]
        target["summary"] = new_text.strip()[:400]
        self.state["artifacts"]["ideas"] = ideas
        # clusters and everything downstream are stale now
        self._invalidate("ideas")
        self.log_event("idea_corrected", f"{global_id}: {old[:60]} -> {new_text[:60]}")
        self.save()
        return target

    def cluster_and_rank(self) -> dict:
        ideas = self.state["artifacts"].get("ideas", [])
        if len(ideas) < 5:
            raise RuntimeError("Generate ideas first")
        labels, n_clusters = stages.cluster_ideas(ideas)

        clusters_map: dict[int, list[dict]] = {}
        noise: list[dict] = []
        for label, idea in zip(labels, ideas):
            if label == -1:
                noise.append(idea)
                continue
            clusters_map.setdefault(label, []).append(idea)

        clusters = []
        for label, members in clusters_map.items():
            clusters.append(
                {
                    "label": label,
                    "size": len(members),
                    "members": members,
                    "source_titles": sorted({m["source_paper_title"] for m in members}),
                }
            )
        clusters.sort(key=lambda c: c["size"], reverse=True)

        client = self._client()
        ranked = stages.rank_opportunities(
            client, clusters, goal=self.state.get("goal"),
            research_question=self.state["idea"],
        )
        self.state["artifacts"]["clusters"] = {
            "clusters": ranked,
            "noise_count": len(noise),
            "n_clusters": n_clusters,
        }
        self.state["status"] = "clusters_done"
        self.save()
        return self.state["artifacts"]["clusters"]

    def convergence_explanation(self, label: int) -> str:
        clusters = self.state["artifacts"].get("clusters", {}).get("clusters", [])
        cluster = next((c for c in clusters if c["label"] == label), None)
        if cluster is None:
            raise ValueError(f"Unknown cluster label: {label}")
        cache_key = f"convergence_{label}"
        cached = self.state["artifacts"].get(cache_key)
        if cached:
            return cached
        explanation = stages.explain_convergence(self._client(), cluster)
        self.state["artifacts"][cache_key] = explanation
        self.save()
        return explanation

    def _source_paper_for_idea(self, idea_text: str) -> Paper | None:
        """Find the paper an idea was generated from, by matching its summary prefix."""
        for idea in self.state["artifacts"].get("ideas", []):
            if idea.get("summary") == idea_text:
                pid = idea.get("source_paper_id")
                if pid:
                    for p in self.state["artifacts"].get("papers", []):
                        if p["arxiv_id"] == pid:
                            return self._paper_from_dict(p)
                return None
        return None

    def deep_dive(self, idea_text: str) -> dict:
        # Dataset research is needed by the proposal but independent of the dive,
        # so it prefetches in the background and hides behind the dive's latency.
        threading.Thread(
            target=self._prefetch_dataset_research, args=(idea_text,), daemon=True
        ).start()
        result = stages.deep_dive(
            self._client(),
            idea_text,
            source_paper=self._source_paper_for_idea(idea_text),
        )
        dives = self.state["artifacts"].setdefault("deep_dives", {})
        dives[idea_text] = result
        self.state["status"] = "deep_dive_done"
        self.save()
        # The constraint gates only need the idea + novelty verdict, both known
        # now — and the user always reads the verdict before asking for the
        # draft. Prefetching here removes the reasoning-model gates call
        # (~15-20s) from the click-to-proposal wait entirely.
        threading.Thread(
            target=self._prefetch_gates, args=(idea_text, result), daemon=True
        ).start()
        return result

    def _prefetch_dataset_research(self, idea_text: str) -> None:
        try:
            if idea_text in self.state["artifacts"].get("dataset_research", {}):
                return
            excerpts, sources = stages.research_datasets(self._client(), idea_text)
            self._merge_artifact("dataset_research", idea_text, {"excerpts": excerpts, "sources": sources})
        except Exception:
            pass  # best-effort; proposal() recomputes when the prefetch is absent

    def _prefetch_gates(self, idea_text: str, novelty: dict | None) -> None:
        try:
            if idea_text in self.state["artifacts"].get("gates", {}):
                return
            gates = stages.run_gates(
                self._client(), idea_text, self.state.get("level", "undergraduate"), novelty
            )
            if gates:
                self._merge_artifact("gates", idea_text, gates)
        except Exception:
            pass  # best-effort; draft_proposal reruns the gates when absent

    def proposal(self, idea_text: str, novelty: dict | None = None, with_dataset_research: bool = True) -> dict:
        if novelty is None:
            dives = self.state["artifacts"].get("deep_dives", {})
            novelty = dives.get(idea_text)
        source_paper = self._source_paper_for_idea(idea_text)
        prefetched = self.state["artifacts"].get("dataset_research", {}).get(idea_text)
        if not with_dataset_research:
            dataset_research, dataset_sources = "", []
        elif prefetched:
            dataset_research, dataset_sources = prefetched["excerpts"], prefetched["sources"]
        else:
            dataset_research, dataset_sources = stages.research_datasets(self._client(), idea_text)
            self.state["artifacts"].setdefault("dataset_research", {})[idea_text] = {
                "excerpts": dataset_research, "sources": dataset_sources,
            }
        # with_audit=False: the draft returns immediately and the client calls
        # audit_proposal() as a second request — the reasoning-model audit is
        # the slowest call in the pipeline and should not block first paint.
        proposal = stages.draft_proposal(
            self._client(),
            idea_text,
            novelty,
            self.state.get("level", "undergraduate"),
            source_paper=source_paper,
            dataset_research=dataset_research,
            learned_guardrails=guardrails.rules(),
            gates=self.state["artifacts"].get("gates", {}).get(idea_text),
            with_audit=False,
        )
        proposals = self.state["artifacts"].setdefault("proposals", {})
        proposals[idea_text] = proposal
        self.state["artifacts"].setdefault("dataset_sources", {})[idea_text] = dataset_sources
        self.state["status"] = "proposal_done"
        self.save()

        markdown, out_path = self._write_proposal_md(idea_text, proposal, novelty, dataset_sources)
        return {"sections": proposal, "markdown": markdown, "path": str(out_path)}

    def audit_proposal(self, idea_text: str) -> dict:
        """Second half of drafting: the reasoning-model self-audit, run after
        the draft has already been returned and rendered."""
        proposals = self.state["artifacts"].get("proposals", {})
        if idea_text not in proposals:
            raise RuntimeError("Draft the proposal first")
        proposal = proposals[idea_text]
        novelty = self.state["artifacts"].get("deep_dives", {}).get(idea_text)
        revised, audit = stages.audit_proposal(
            self._client(),
            idea_text,
            proposal,
            novelty,
            self.state.get("level", "undergraduate"),
            source_paper=self._source_paper_for_idea(idea_text),
            learned_guardrails=guardrails.rules(),
        )
        meta = proposal.setdefault("meta", {})
        if revised:
            revised["meta"] = meta
            proposal = revised
        proposal["meta"]["audit"] = audit
        proposals[idea_text] = proposal
        self.save()
        sources = self.state["artifacts"].get("dataset_sources", {}).get(idea_text, [])
        markdown, out_path = self._write_proposal_md(idea_text, proposal, novelty, sources)
        return {"sections": proposal, "audit": audit, "markdown": markdown, "path": str(out_path)}

    def review_proposal(self, idea_text: str, review_text: str, learn: bool = True) -> dict:
        """Ingest an external review of a drafted proposal.

        Two effects: the review's generalizable failure modes are distilled into
        the global guardrail store (improving every future proposal on every
        run), and this proposal is rewritten to address the review directly.
        The store is shared by every user, so the server passes learn=False for
        anonymous reviews: they revise this proposal only.
        """
        proposals = self.state["artifacts"].get("proposals", {})
        if idea_text not in proposals:
            raise RuntimeError("Draft a proposal for this idea first")
        client = self._client()

        added = []
        learn_error = None
        if learn:
            # A storage or model failure while learning must not cost the student the
            # revision: it is logged and reported, and the revision still runs.
            try:
                new_rules = stages.distill_guardrails(client, review_text, guardrails.rules())
                # At the cap, fold the new rules in by one reviewer-model merge instead of
                # dropping them; any merge failure keeps the old store (guardrails.add).
                _, added = guardrails.add(
                    new_rules, learned_from=f"run {self.run_id}",
                    consolidate=lambda pool, cap: stages.merge_guardrails(
                        client, pool, cap, max_chars=guardrails.RULE_MAX_CHARS,
                        max_covers=guardrails.MERGE_MAX_COVERS),
                    on_event=self.log_event,
                )
            except (storage.StorageError, LLMError, OSError) as exc:
                learn_error = f"{type(exc).__name__}: {exc}"[:300]
                self.log_event("guardrails_failed", learn_error)
        if added:
            self.log_event("guardrails_learned", "; ".join(g["name"] for g in added))

        revised = stages.revise_with_review(
            client, idea_text, proposals[idea_text], review_text,
            self.state.get("level", "undergraduate"),
        )
        if revised:
            proposals[idea_text] = revised
        self.log_event("proposal_reviewed", f"revised={bool(revised)}, new_guardrails={len(added)}")
        self.save()

        novelty = self.state["artifacts"].get("deep_dives", {}).get(idea_text)
        dataset_sources = self.state["artifacts"].get("dataset_sources", {}).get(idea_text, [])
        markdown, out_path = self._write_proposal_md(
            idea_text, proposals[idea_text], novelty, dataset_sources
        )
        return {
            "revised": bool(revised),
            "guardrails_added": added,
            "learned": learn,
            "learn_error": learn_error,
            "sections": proposals[idea_text],
            "markdown": markdown,
            "path": str(out_path),
        }

    def _write_proposal_md(self, idea_text, proposal, novelty, dataset_sources):
        markdown = stages.render_proposal_markdown(idea_text, proposal, novelty, dataset_sources)
        safe = "".join(ch for ch in idea_text[:40] if ch.isalnum() or ch in " -").strip().replace(" ", "_")
        name = f"proposal_{safe or 'idea'}.md"
        if storage.REMOTE:
            # The download route may be served by a different instance than the
            # one that drafted, so the markdown lives in shared storage.
            try:
                storage.set(f"runmd:{self.run_id}:{name}", markdown)
            except storage.StorageError:
                pass
        out_path = self.dir / name
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            out_path.write_text(markdown)
        except OSError:
            pass
        return markdown, out_path

    # ---------- graph ----------

    def graph(self) -> dict:
        """Nodes and edges for the opportunity graph. Node size ~ cluster size."""
        clusters_data = self.state["artifacts"].get("clusters")
        if not clusters_data:
            raise RuntimeError("Cluster first")
        nodes, edges = [], []
        clusters = clusters_data["clusters"]
        for c in clusters:
            nodes.append(
                {
                    "label": c["label"],
                    "size": c["size"],
                    "score": c["opportunity_score"],
                    "rank": c["rank"],
                    "top_summary": c["members"][0]["summary"][:120],
                    "sources": c["source_titles"],
                    "members": [
                        {"summary": m["summary"], "lens": m.get("lens", "")}
                        for m in c["members"][:10]
                    ],
                }
            )
        # Edges: inter-cluster similarity between representative members
        reps = []
        for c in clusters:
            matrix_member = c["members"][0]
            reps.append((c["label"], matrix_member))
        texts = [f"{m['summary']} {m.get('grounding', '')}" for _, m in reps]
        if len(texts) > 1:
            from . import embedder

            matrix = embedder.encode(texts)
            sims = matrix @ matrix.T
            for i in range(len(clusters)):
                for j in range(i + 1, len(clusters)):
                    w = float(sims[i, j])
                    if w > 0.45:
                        edges.append(
                            {
                                "source": clusters[i]["label"],
                                "target": clusters[j]["label"],
                                "weight": round(w, 3),
                            }
                        )
        edges.sort(key=lambda e: e["weight"], reverse=True)
        return {"nodes": nodes, "edges": edges[:40], "noise_count": clusters_data["noise_count"]}
