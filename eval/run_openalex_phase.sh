#!/bin/bash
# The OpenAlex conditions. v2_full reuses the cached plan and the cached arXiv results
# from run_arxiv_phase.sh. Rows go to <set>.oa.jsonl so the two phases never write one file.
# Needs LACUNA_OPENALEX_KEY in .env. A free key has $1/day (reset at midnight UTC); each
# search costs $0.001, so when the budget runs low this waits for the reset instead of
# writing blocked rows.
cd "$(dirname "$0")/.."
grep -q "^LACUNA_OPENALEX_KEY=." .env || { echo "set LACUNA_OPENALEX_KEY in .env first"; exit 1; }
export LACUNA_ARXIV_MIN_INTERVAL=5 PYTHONIOENCODING=utf-8 LACUNA_EMBED_BACKEND=azure
budget() {  # remaining USD today, or 0 if OpenAlex does not answer
  .venv/bin/python - <<'EOF'
import requests
from lacuna.config import OPENALEX_API_KEY as K
try:
    r = requests.get("https://api.openalex.org/works", params={"filter": "publication_year:2026", "per_page": 1, "select": "id", "api_key": K}, timeout=30)
    print(r.headers.get("X-RateLimit-Remaining-USD", "0") if r.ok else "0")
except Exception:
    print("0")
EOF
}
wait_budget() {  # need $0.15 to start a set; otherwise sleep until 00:10 UTC
  while :; do
    left=$(budget)
    awk "BEGIN{exit !($left >= 0.15)}" && return
    secs=$(( ( $(date -u -v+1d -v0H -v10M -v0S +%s) - $(date -u +%s) ) % 86400 ))
    echo "$(date +%H:%M) OpenAlex budget \$$left; sleeping ${secs}s until the reset"
    sleep "$secs"
  done
}
run() {
  out=$1; shift
  for attempt in 1 2 3; do
    wait_budget
    .venv/bin/python eval/run_prior_work.py "$@" --out "eval/results/$out.oa.jsonl" --workers 4 --redo-blocked 2>&1 | grep -v Warn | tail -1
    b=$(grep -cE '"(openalex|arxiv)_blocked": true' "eval/results/$out.oa.jsonl")
    echo "$(date +%H:%M) $out attempt $attempt: $b blocked rows"
    [ "$b" = "0" ] && return
    sleep 300
  done
}
C=openalex_naive,v2_openalex,v2_full
run dev_en --split dev --lang en --conds $C
run test_en --split test --lang en --conds $C
if [ -f eval/data/venue_ideas.jsonl ]; then
  run venue --set venue --split all --conds $C
fi
run controls --set controls --conds $C
run test_xx --split test --lang xx --conds $C
run test_nearmiss --split test --lang nearmiss --conds $C
run test_short --split test --lang short --conds $C
echo "$(date +%H:%M) OpenAlex phase done"
