# Deploying Lacuna to Vercel (lacuna.exealabs.org)

The repo is Vercel-ready: `api/index.py` exposes the FastAPI app, `vercel.json`
routes everything to it (maxDuration 300s — fits the Hobby plan's fluid-compute
limit), and `requirements.txt` is the deploy dependency set (deliberately no
torch: embeddings run on an Azure deployment instead, see below).

## One-time setup

1. **Deploy an embeddings model on the Azure resource.** In Azure AI Foundry,
   deploy `text-embedding-3-small` on lacuna-resource (same flow as the grok
   deployments). Without it, paper retrieval fails on Vercel — the sentence-
   transformers model cannot ship inside a serverless bundle.

2. **Create the Vercel project.** `vercel link` (or import the GitHub repo in
   the dashboard — pushes to main then auto-deploy).

3. **Attach Upstash Redis.** Vercel dashboard → Storage → Create → Upstash for
   Redis → free plan. This injects `UPSTASH_REDIS_REST_URL` / `_TOKEN` into the
   project. All durable state (runs, corpus, guardrails, arXiv cache, rate
   counters) lives here; the deploy seeds the guardrail library from
   `lacuna/guardrails.seed.json` on first read.

4. **Set env vars** (Project → Settings → Environment Variables):

   | Variable | Value |
   |---|---|
   | `LACUNA_AZURE_API_KEY` | the resource key |
   | `LACUNA_MAIN_MODEL` | `grok-4-1-fast-non-reasoning` |
   | `LACUNA_RANK_MODEL` | `grok-4-1-fast-non-reasoning` |
   | `LACUNA_REVIEW_MODEL` | `grok-4-1-fast-reasoning` |
   | `LACUNA_RATE_RUNS_PER_IP_DAY` | `10` (public-beta faucet) |
   | `LACUNA_RATE_RUNS_GLOBAL_DAY` | `150` (hard daily spend ceiling) |

   Per-person limit: everyone gets 5 runs/day via an anonymous `lac_uid`
   cookie (default, `LACUNA_RATE_RUNS_PER_UID_DAY`). Clearing cookies resets
   it — deliberate: it deters casual overuse, the IP cap catches the rest.
   | `LACUNA_ADMIN_TOKEN` | random hex; gates the telemetry/run export endpoints |
   | `LACUNA_ACTIONS_PER_RUN` | `45` (per-run cap on LLM-spending stages) |

   Also enable **Web Analytics** and **Speed Insights** on the project's
   Analytics tabs in the dashboard — the pages already load Vercel's plain-HTML
   snippets (`/_vercel/insights` + `/_vercel/speed-insights`).

### Pulling beta data (training set)

```bash
# a day's event stream: timings, corrections, picks, reviews, UI behavior
curl "https://<host>/api/t/export?day=20260826&token=$LACUNA_ADMIN_TOKEN"
# a full run state (idea -> subtopics -> papers -> ideas -> proposal)
curl "https://<host>/api/t/run_export?run_id=<id>&token=$LACUNA_ADMIN_TOKEN"
# run ids come from /api/runs
```

   `LACUNA_AZURE_ENDPOINT`, `LACUNA_EMBED_BACKEND=azure`, and
   `LACUNA_EMBED_DEPLOYMENT=text-embedding-3-small` have correct defaults on
   Vercel; set them only to override.

5. **Domain.** Project → Settings → Domains → add `lacuna.exealabs.org`, then
   at the DNS provider for exealabs.org add a CNAME:
   `lacuna → cname.vercel-dns.com`.

## What changes when deployed

- Storage: run state, guardrails, corpus, and the arXiv query cache live in
  Upstash; `/tmp` acts as a warm per-instance tier on top. Locally nothing
  changes (files, exactly as before). `LACUNA_STORAGE=redis` locally simulates
  the deployed configuration against the same Upstash instance.
- Embeddings: Azure `text-embedding-3-small` (1536-dim). The Redis corpus is
  namespaced by embedding dimension, so it starts fresh rather than mixing
  vector spaces with the local 384-dim corpus.
- arXiv pacing is best-effort (SET NX in Redis) since instances may not share
  an egress IP; the shared cache + corpus absorb most retrieval anyway.
- The live token feed degrades gracefully: it is in-memory per instance, so
  polls served by another instance show stage progress without the raw tokens.
- Free-beta caps return HTTP 429 with a plain-language message once the per-IP
  or global daily run budget is spent.

## Cost profile (free beta)

- Vercel Hobby: fluid compute, 300s max duration — a full run's longest single
  request (idea generation) is ~60-90s, well inside it.
- Upstash free: 500K commands/month. A clean run costs ~60-120 commands
  (saves ×2, batched telemetry, cache reads, corpus appends) → 4,000+ runs of
  headroom per month. Corpus chunks ship columnar+zlib metadata and float16
  vectors, so cold-start transfer stays a few MB.
- Azure grok ($0.20/1M in, $0.50/1M out): a full run pushes ≈70K input +
  ≈28K output tokens across all stages → **≈3¢ per run**. Embeddings
  (text-embedding-3-small, $0.02/1M): ≈38K tokens/run → less than 0.1¢.
  Worst case at the caps: 150 runs/day ≈ $4.50/day.

## Organizations (STEM Fellowship and others)

An organization gets its own pages at `https://<host>/<slug>`: a sign-in/join
portal, the app at `/<slug>/app`, and the staff dashboard at `/<slug>/admin`.
STEM Fellowship (`stemfellowship`) is seeded from `lacuna/orgs.seed.json` and
appears on first visit; its admin account exists but has no password yet.

Lacuna does not send email. To give an admin access, mint a one-time link and
send it to them yourself (it lets them choose a password, expires in 14 days):

```bash
curl -X POST "https://<host>/api/platform/orgs/stemfellowship/invite" \
  -H "x-admin-token: $LACUNA_ADMIN_TOKEN" -H "content-type: application/json" \
  -d '{"email": "admin@example.org"}'
# -> {"invite_url": "https://<host>/stemfellowship/invite/..."}
```

Run it again any time an admin is locked out. From there the admin creates
classrooms, hands out join codes, and adds staff from the dashboard.

A new organization:

```bash
curl -X POST "https://<host>/api/platform/orgs" \
  -H "x-admin-token: $LACUNA_ADMIN_TOKEN" -H "content-type: application/json" \
  -d '{"slug": "riverside", "name": "Riverside High",
       "admin_email": "head@riverside.example", "admin_name": "Head Teacher"}'
```

Notes for a deploy that carries a class:

- `LACUNA_ADMIN_TOKEN` must be set, or the platform endpoints refuse everything.
- Org members are exempt from the public per-IP and global run caps (a
  classroom shares one IP); the org's own runs-per-day and token allowance
  apply instead, both editable in the dashboard's Settings.
- Upstash commands: an org run costs roughly 60-90 more commands than an
  anonymous one (ledger flushes, run index, session and allowance checks). A
  class of 30 doing a few runs a day will pass the free tier's 500K/month;
  move the database to pay-as-you-go before a cohort starts.
- Org runs are kept 400 days (beta runs still expire after 30).
- Token prices shown in the dashboard come from `LACUNA_PRICE_IN_PER_M` /
  `LACUNA_PRICE_OUT_PER_M`; update them if the model deployment changes.
