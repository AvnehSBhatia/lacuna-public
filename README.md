# Lacuna

Lacuna takes a student from a vague research interest to a project proposal that has been checked for prior work and for feasibility. It runs at <https://lacuna.exealabs.org>.

A run has six steps, and nothing runs until the student moves on. Every step can be edited first.

1. **Angles.** The model turns the interest into four to six search phrases.
2. **Papers.** Lacuna searches arXiv and OpenAlex and keeps ten papers that cover different approaches. The student can strike any of them.
3. **Directions.** The model writes ten ideas per paper, one per *lens* (for example "fix a stated weakness" or "import a technique from another field"). Lacuna clusters the 100 ideas and ranks them by fit to the original question.
4. **Verdicts.** For each idea the student picks, Lacuna searches arXiv and OpenAlex for work that already does it and labels the idea *already published*, *partial* or *none found*, naming the closest paper (`lacuna/prior_work.py`).
5. **Proposal.** A reasoning model checks the idea against six feasibility gates and shrinks it until all pass. Lacuna then drafts eleven sections and audits the draft on 15 items.
6. **Review.** A pasted outside review revises the proposal and adds general lessons to a shared list of rules that later proposals follow.

Questions can be written in any language the model reads. Search runs in English; everything the student reads comes back in their language.

Schools can run Lacuna as an organization with classrooms, join codes, teams, token allowances and exports. STEM Fellowship is the first organization using it.

## Run it locally

Python 3.11 to 3.13.

```bash
python -m venv .venv
.venv/bin/pip install -e ".[local,dev]"
cp .env.example .env    # set LACUNA_AZURE_ENDPOINT, LACUNA_AZURE_API_KEY and LACUNA_OPENALEX_KEY
.venv/bin/uvicorn lacuna.server:app --port 8765
```

The landing page is at <http://127.0.0.1:8765/> and the app at `/app`.

Lacuna calls any OpenAI-compatible chat endpoint. We use Grok 4.1 Fast on Azure AI Foundry (`LACUNA_MAIN_MODEL`), with its reasoning variant for the gates and the audit (`LACUNA_REVIEW_MODEL`). Embeddings use a local `all-MiniLM-L6-v2` by default, or an Azure deployment with `LACUNA_EMBED_BACKEND=azure`.

OpenAlex charges searches against a daily budget: about $0.10 per IP per day without a key, $1 with a free key from <https://openalex.org/settings/api>. Set `LACUNA_OPENALEX_KEY`. Requests to arXiv are spaced 3 seconds apart on one machine-wide clock, and after a 429 Lacuna stops asking arXiv for three minutes (`LACUNA_ARXIV_BACKOFF`) and serves cached results instead.

## Command line

```bash
.venv/bin/python -m lacuna novelty "Use a satellite's orbit as the trust anchor to re-authenticate laser links after keys leak."
.venv/bin/python -m lacuna run "small language models and math reasoning" --level undergraduate --audit
```

Add `--json` for machine-readable output.

## Tests

```bash
.venv/bin/python -m pytest tests          # offline: organizations, token accounting, venue client
.venv/bin/python tests/e2e_live.py        # against a running server; makes real model and arXiv calls
```

## The prior-work benchmark

`eval/` holds the benchmark from our COLING 2027 demo paper: 120 ideas rewritten from arXiv papers submitted in October and November 2026, translations into Chinese, Spanish, Hindi and Arabic, short and near-miss versions, and 36 controls with no known source. `eval/README.md` lists the commands that produce every number in the paper.

## More

- `CLAUDE.md`: architecture, persistence, rate limits and the proposal latency contract.
- `DEPLOY.md`: deploying to Vercel with Upstash Redis.

## License

MIT. See `LICENSE`.
