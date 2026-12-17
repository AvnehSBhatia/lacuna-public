#!/bin/bash
# Experiments added after the first harsh reviews (paid from prepaid OpenAlex credit):
# ablation (previous queries + OpenAlex), the AI Scientist novelty loop, same-field
# controls, and the reworded ideas. Separate output files; never touches the phase files.
cd "$(dirname "$0")/.."
export LACUNA_ARXIV_MIN_INTERVAL=5 PYTHONIOENCODING=utf-8 LACUNA_EMBED_BACKEND=azure
PY=.venv/bin/python
left() {  # daily + prepaid USD left
  $PY - <<'EOF'
import requests
from lacuna.config import OPENALEX_API_KEY as K
try:
    h = requests.get("https://api.openalex.org/works", params={"filter": "publication_year:2026", "per_page": 1, "select": "id", "api_key": K}, timeout=30).headers
    print(float(h.get("X-RateLimit-Remaining-USD", 0)) + float(h.get("X-RateLimit-Prepaid-Remaining-USD", 0)))
except Exception:
    print(0)
EOF
}
guard() { l=$(left); echo "$(date +%H:%M) OpenAlex left \$$l before: $*"; awk "BEGIN{exit !($l >= $1)}"; }
step() { echo "$(date +%H:%M) start: $*"; "$@" 2>&1 | grep -v Warn | tail -2; }

guard 0.25 ablation && step $PY eval/run_prior_work.py --split test --lang en --conds deployed_oa --out eval/results/test_en.ablation.jsonl --workers 4 --redo-blocked
guard 0.30 ai_scientist && step $PY eval/baseline_ais.py --set ideas --split test --lang en --budget-usd 0.30
guard 0.10 controls_same && step $PY eval/run_prior_work.py --set controls_same --conds llm_only,deployed,v2_arxiv,v2_openalex,v2_full --out eval/results/controls_same.jsonl --workers 3 --redo-blocked
step $PY eval/run_prior_work.py --split test --lang reworded --conds deployed,v2_arxiv --out eval/results/test_reworded.jsonl --workers 3 --redo-blocked
guard 0.20 reworded_oa && step $PY eval/run_prior_work.py --split test --lang reworded --conds v2_openalex,v2_full --out eval/results/test_reworded.oa.jsonl --workers 4 --redo-blocked
guard 0.12 ais_controls && step $PY eval/baseline_ais.py --set controls --budget-usd 0.10
guard 0.12 ais_venue && step $PY eval/baseline_ais.py --set venue --split all --budget-usd 0.10
step $PY eval/overlap.py
echo "$(date +%H:%M) extra experiments done"
