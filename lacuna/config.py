import os
import tempfile
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent

# On Vercel the repo directory is read-only; anything writable moves to /tmp
# (per-instance scratch — durable state goes through storage.py to Redis).
IS_VERCEL = bool(os.environ.get("VERCEL"))
WRITE_BASE = Path("/tmp/lacuna") if IS_VERCEL else BASE_DIR

RUNS_DIR = WRITE_BASE / "runs"
try:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
except OSError:
    pass

# Upstash Redis (REST): set automatically by the Vercel Marketplace integration.
# When active, run state / guardrails / corpus / arXiv cache live in Redis.
# Backend defaults to files locally and redis on Vercel; LACUNA_STORAGE=redis
# forces redis for local testing of the deployed configuration.
REDIS_URL = os.environ.get("UPSTASH_REDIS_REST_URL") or os.environ.get("KV_REST_API_URL") or ""
REDIS_TOKEN = os.environ.get("UPSTASH_REDIS_REST_TOKEN") or os.environ.get("KV_REST_API_TOKEN") or ""
STORAGE_BACKEND = os.environ.get("LACUNA_STORAGE") or ("redis" if IS_VERCEL else "local")

AZURE_ENDPOINT = os.environ.get(
    "LACUNA_AZURE_ENDPOINT",
    "https://lacuna-resource.services.ai.azure.com/openai/v1/chat/completions",
)
API_KEY = os.environ.get("LACUNA_AZURE_API_KEY", "")
MAIN_MODEL = os.environ.get("LACUNA_MAIN_MODEL", "grok-4-1-fast-reasoning")
RANK_MODEL = os.environ.get("LACUNA_RANK_MODEL", "grok-4-1-fast-reasoning")

EMBED_MODEL = os.environ.get("LACUNA_EMBED_MODEL", "all-MiniLM-L6-v2")
# "local" = sentence-transformers (needs torch; fine on your machine).
# "azure" = an embeddings deployment on the same Azure AI Foundry resource
# (e.g. text-embedding-3-small) — required on Vercel, where torch cannot fit
# inside the 250MB function bundle.
EMBED_BACKEND = os.environ.get("LACUNA_EMBED_BACKEND", "azure" if IS_VERCEL else "local")
EMBED_DEPLOYMENT = os.environ.get("LACUNA_EMBED_DEPLOYMENT", "text-embedding-3-small")
CLUSTER_EPS = float(os.environ.get("LACUNA_CLUSTER_EPS", "0.42"))
CLUSTER_MIN_SAMPLES = int(os.environ.get("LACUNA_CLUSTER_MIN_SAMPLES", "3"))

ARXIV_MAX_RESULTS = int(os.environ.get("LACUNA_ARXIV_MAX_RESULTS", "60"))
# Global minimum spacing between arXiv API requests (their ToS asks for 3s;
# bursting parallel queries gets the whole machine 429-blocked for a while).
ARXIV_MIN_INTERVAL = float(os.environ.get("LACUNA_ARXIV_MIN_INTERVAL", "3.0"))
# Machine-wide pacing file shared by every local process (server, CLI, benchmark), and
# how long all of them pause arXiv after it answers 429.
ARXIV_PACE_FILE = Path(os.environ.get("LACUNA_ARXIV_PACE_FILE", Path(tempfile.gettempdir()) / "lacuna-arxiv-pace.lock"))
ARXIV_BACKOFF_SECONDS = float(os.environ.get("LACUNA_ARXIV_BACKOFF", "180"))

# Local cache of arXiv search results: repeated topics stop hitting the API,
# and a stale entry is served when arXiv is down or rate-limiting us.
ARXIV_CACHE = os.environ.get("LACUNA_ARXIV_CACHE", "1").lower() not in ("0", "false", "no")
ARXIV_CACHE_DIR = Path(os.environ.get("LACUNA_ARXIV_CACHE_DIR", WRITE_BASE / ".arxiv_cache"))
ARXIV_CACHE_TTL_DAYS = float(os.environ.get("LACUNA_ARXIV_CACHE_TTL_DAYS", "7"))
DIVERSE_K = int(os.environ.get("LACUNA_DIVERSE_K", "10"))
# Survey fan-out and wall-clock budget. arXiv paces at 3s/request behind a
# global lock, so query count × 3s is the floor; the budget caps the long tail
# when arXiv throttles us (beta telemetry saw p90 ~150s). Past the budget the
# survey proceeds with whatever landed plus the corpus seed.
ARXIV_SURVEY_QUERIES = int(os.environ.get("LACUNA_ARXIV_SURVEY_QUERIES", "6"))
ARXIV_SURVEY_BUDGET_S = float(os.environ.get("LACUNA_ARXIV_SURVEY_BUDGET_S", "35"))

# Scholarly venue enrichment is deliberately optional: OpenAlex provides
# metadata for peer-reviewed work while OpenReview supplies recent conference
# submissions. Both are cached and failures never block the arXiv-first path.
VENUE_RETRIEVAL = os.environ.get("LACUNA_VENUE_RETRIEVAL", "1").lower() not in ("0", "false", "no")
VENUE_MAX_RESULTS = int(os.environ.get("LACUNA_VENUE_MAX_RESULTS", "16"))
VENUE_CACHE_TTL_DAYS = float(os.environ.get("LACUNA_VENUE_CACHE_TTL_DAYS", "14"))
VENUE_TIMEOUT_S = float(os.environ.get("LACUNA_VENUE_TIMEOUT_S", "5"))
# Ranking favors evidence from selective venues, but never lets venue prestige
# outrank semantic relevance.
VENUE_EVIDENCE_BOOST = float(os.environ.get("LACUNA_VENUE_EVIDENCE_BOOST", "0.06"))

# Cheap deterministic triage keeps very weak lexical matches from consuming
# embedding/LLM work. Set to 0 to retain legacy all-candidate behavior.
TRIAGE_MIN_TOKEN_OVERLAP = int(os.environ.get("LACUNA_TRIAGE_MIN_TOKEN_OVERLAP", "1"))

# Paper reputation: human strikes become a persistent, similarity-propagating
# relevance signal (reputation.py). Conservative — a paper drops only at
# REPUTATION_DROP badness (≈2 direct strikes, or strong similarity to a
# heavily-struck paper), and never below the diversity target.
REPUTATION = os.environ.get("LACUNA_REPUTATION", "1").lower() not in ("0", "false", "no")
REPUTATION_DROP = float(os.environ.get("LACUNA_REPUTATION_DROP", "1.6"))
REPUTATION_MIN_SIM = float(os.environ.get("LACUNA_REPUTATION_MIN_SIM", "0.55"))

# Cross-run semantic paper corpus (smart RAG): every fetched paper is indexed
# with its embedding, and retrieval merges local semantic hits into the pool -
# instant for repeat/adjacent topics, and a full fallback when arXiv blocks us.
CORPUS = os.environ.get("LACUNA_CORPUS", "1").lower() not in ("0", "false", "no")
CORPUS_DIR = Path(os.environ.get("LACUNA_CORPUS_DIR", WRITE_BASE / ".arxiv_cache" / "corpus"))
CORPUS_K = int(os.environ.get("LACUNA_CORPUS_K", "25"))
CORPUS_MIN_SIM = float(os.environ.get("LACUNA_CORPUS_MIN_SIM", "0.30"))
IDEAS_PER_PAPER = 10
# Lenses per LLM call. At 10 (all lenses) each paper is one call: the paper text
# and instructions are the bulk of the input, so fewer batches = fewer times we
# pay for them. Drop to 5 if idea quality degrades late in the batch.
IDEA_BATCH_SIZE = int(os.environ.get("LACUNA_IDEA_BATCH_SIZE", "10"))
# Wall-clock budget for idea generation. 10 papers × one 10-lens call, 8
# workers: the typical run finishes in ~20s, but a single hung Azure call used
# to pin the stage to REQUEST_TIMEOUT (p90 136s in beta). Past this budget we
# proceed with whatever batches landed (same pattern as ARXIV_SURVEY_BUDGET_S).
# 0 waits for every batch.
IDEA_BUDGET_S = float(os.environ.get("LACUNA_IDEA_BUDGET_S", "55"))

# Papers must be at least this similar to the idea (or one of its subtopics) to survive
# the relevance filter; keyword search alone lets single-word matches through.
# Papers below this similarity to the idea are dropped before selection. The
# azure floor is higher than it was (0.25 -> 0.30): beta feedback flagged
# loosely-relevant papers slipping through, and text-embedding-3-small packs
# related work tighter than MiniLM, so a stricter floor still keeps real hits.
RELEVANCE_MIN_SIM = float(
    os.environ.get("LACUNA_RELEVANCE_MIN_SIM", "0.35" if EMBED_BACKEND == "local" else "0.30")
)
LLM_WORKERS = int(os.environ.get("LACUNA_LLM_WORKERS", "8"))
# LLM pass that screens the diverse-selected papers for keyword impostors the
# embedding filter missed (short jargon-heavy titles from unrelated fields).
PAPER_SCREEN = os.environ.get("LACUNA_PAPER_SCREEN", "1").lower() not in ("0", "false", "no")

# Learned guardrails: generalizable failure modes distilled from external proposal
# reviews, persisted globally and injected into every future proposal prompt.
GUARDRAILS_PATH = Path(os.environ.get("LACUNA_GUARDRAILS_PATH", WRITE_BASE / "guardrails.json"))
GUARDRAILS_SEED = BASE_DIR / "lacuna" / "guardrails.seed.json"

# Beta telemetry: stage timings, human corrections, and client behavior,
# appended to a day-keyed event stream (see telemetry.py). The export endpoint
# requires LACUNA_ADMIN_TOKEN; without a token, export is disabled.
TELEMETRY = os.environ.get("LACUNA_TELEMETRY", "1").lower() not in ("0", "false", "no")
ADMIN_TOKEN = os.environ.get("LACUNA_ADMIN_TOKEN", "")

# Public-beta faucets: caps on run creation (the step that fans out into LLM
# spend). 0 disables a cap. Counters live in storage, per UTC day. The uid cap
# rides a random cookie — clearing cookies resets it, which is fine: it deters
# casual overuse while the IP cap backstops determined abuse.
RATE_RUNS_PER_UID_DAY = int(os.environ.get("LACUNA_RATE_RUNS_PER_UID_DAY", "5"))
RATE_RUNS_PER_IP_DAY = int(os.environ.get("LACUNA_RATE_RUNS_PER_IP_DAY", "0"))
RATE_RUNS_GLOBAL_DAY = int(os.environ.get("LACUNA_RATE_RUNS_GLOBAL_DAY", "0"))

# Per-run cap on the EXPENSIVE stages (every LLM-spending endpoint), so a valid
# run_id isn't a blank check for unlimited calls. A clean run is ~9 actions;
# 45 leaves generous room for rerolls/edits. Daily volume per person is bounded
# by the run-creation caps above (runs/day × this).
ACTIONS_PER_RUN = int(os.environ.get("LACUNA_ACTIONS_PER_RUN", "45"))
GUARDRAILS_MAX = int(os.environ.get("LACUNA_GUARDRAILS_MAX", "40"))
# When a review would push the learned store past GUARDRAILS_MAX, one reviewer-model
# call merges overlapping rules (old + new) into at most GUARDRAILS_MERGE_TO rules,
# with every old rule mapped to a merged one (guardrails.add, stages.merge_guardrails).
# Off = the old hard cap: new rules past the cap are dropped.
GUARDRAILS_CONSOLIDATE = os.environ.get("LACUNA_GUARDRAILS_CONSOLIDATE", "1").lower() not in ("0", "false", "no")
GUARDRAILS_MERGE_TO = int(os.environ.get("LACUNA_GUARDRAILS_MERGE_TO", "30"))
# Second LLM pass that reviews the drafted proposal for known failure modes and revises it.
PROPOSAL_REVIEW = os.environ.get("LACUNA_PROPOSAL_REVIEW", "1").lower() not in ("0", "false", "no")
# Deployment for the reviewer-role passes (_revise_proposal, revise_with_review,
# distill_guardrails). Point this at a reasoning deployment so the checker stays
# smart while MAIN_MODEL runs fast; unset = same model as everything else.
REVIEW_MODEL = os.environ.get("LACUNA_REVIEW_MODEL") or None

# Organizations (orgs.py): accounts, classrooms, and the per-student token
# ledger behind /{org}/admin. Locally the store is one JSON file under ORG_DIR;
# with redis storage it lives in Upstash next to run state.
ORG_DIR = Path(os.environ.get("LACUNA_ORG_DIR", WRITE_BASE / "orgdata"))
SESSION_TTL_DAYS = int(os.environ.get("LACUNA_SESSION_TTL_DAYS", "30"))
INVITE_TTL_DAYS = int(os.environ.get("LACUNA_INVITE_TTL_DAYS", "14"))
# Defaults a new org starts with; each org edits its own in the dashboard.
# A clean run is ~100K tokens, so 2M is roughly 20 runs per student.
ORG_TOKEN_BUDGET = int(os.environ.get("LACUNA_ORG_TOKEN_BUDGET", "2000000"))
ORG_RUNS_PER_DAY = int(os.environ.get("LACUNA_ORG_RUNS_PER_DAY", "5"))
# USD per 1M tokens, used only to show an estimated cost next to token counts.
PRICE_IN_PER_M = float(os.environ.get("LACUNA_PRICE_IN_PER_M", "0.20"))
PRICE_OUT_PER_M = float(os.environ.get("LACUNA_PRICE_OUT_PER_M", "0.50"))

# Reasoning deployments ignore/reject sampling controls and JSON mode.
REQUEST_TIMEOUT = 240.0
MAX_RETRIES = 2


def is_reasoning_model(model: str | None) -> bool:
    name = (model or "").lower()
    return any(tag in name for tag in ("reasoning", "o1", "o3", "o4-", "r1"))


# OpenAlex charges searches against a daily budget: about $0.10/day per IP without
# a key (shared by everyone behind that IP), $1/day with a free key. Set this in
# production; the deployed instance shares its egress IP with other tenants.
OPENALEX_API_KEY = os.environ.get("LACUNA_OPENALEX_KEY", "").strip()
# OpenAlex searches per prior-work check: the first N of the plan's queries. OpenAlex
# requires every word to match, so the long English restatement rarely finds anything;
# on the 24 development ideas, the first two queries showed the source as often as all
# six searches (eval/results/tune_openalex.log). Each search costs $0.001 with a key.
OPENALEX_QUERIES = int(os.environ.get("LACUNA_OPENALEX_QUERIES", "2"))
