#!/bin/bash
# Rerun rows that arXiv refused, after the phase scripts and run_extra.sh have finished.
# arXiv's API refuses requests in bursts; a refused row is marked arxiv_blocked and scored as
# missing. This loop retries every set with --redo-blocked, waiting 20 minutes between rounds,
# until nothing is blocked or 10 rounds pass. OpenAlex results are cached, so the reruns cost
# almost nothing there (a zero-hit OpenAlex search is not cached and is sent again).
cd "$(dirname "$0")/.."
export LACUNA_ARXIV_MIN_INTERVAL=5 PYTHONIOENCODING=utf-8 LACUNA_EMBED_BACKEND=azure
PY=.venv/bin/python
while pgrep -f "[r]un_arxiv_phase.sh|[r]un_openalex_phase.sh|[r]un_extra.sh" >/dev/null; do sleep 300; done
echo "$(date +%H:%M) phases finished; retrying blocked rows"

go() {  # file, then run_prior_work arguments
  local f=$1; shift
  [ -f "eval/results/$f" ] || return 0
  $PY eval/run_prior_work.py "$@" --out "eval/results/$f" --workers 2 --redo-blocked 2>&1 | grep -v Warn | tail -1
}
blocked() {
  $PY - <<'EOF'
import json, glob
n = 0
for f in glob.glob("eval/results/*.jsonl"):
    if any(s in f for s in ("facets", "rep2", "rep3", "ais", "human")):
        continue
    n += sum(1 for l in open(f) if '"arxiv_blocked": true' in l)
print(n)
EOF
}
for round in 1 2 3 4 5 6 7 8 9 10; do
  echo "$(date +%H:%M) round $round: $(blocked) blocked rows"
  go test_xx.jsonl           --split test --lang xx       --conds llm_only,arxiv_naive,deployed,v2_arxiv
  go test_xx.oa.jsonl        --split test --lang xx       --conds openalex_naive,v2_openalex,v2_full
  go test_nearmiss.jsonl     --split test --lang nearmiss --conds llm_only,deployed,v2_arxiv
  go test_nearmiss.oa.jsonl  --split test --lang nearmiss --conds openalex_naive,v2_openalex,v2_full
  go test_short.jsonl        --split test --lang short    --conds llm_only,deployed,v2_arxiv
  go test_short.oa.jsonl     --split test --lang short    --conds openalex_naive,v2_openalex,v2_full
  go venue.jsonl             --set venue --split all      --conds llm_only,arxiv_naive,deployed,v2_arxiv
  go venue.oa.jsonl          --set venue --split all      --conds openalex_naive,v2_openalex,v2_full
  go controls_same.jsonl     --set controls_same          --conds llm_only,deployed,v2_arxiv,v2_openalex,v2_full
  go test_reworded.jsonl     --split test --lang reworded --conds deployed,v2_arxiv
  go test_reworded.oa.jsonl  --split test --lang reworded --conds v2_openalex,v2_full
  b=$(blocked)
  echo "$(date +%H:%M) after round $round: $b blocked rows"
  [ "$b" = "0" ] && break
  sleep 1200
done
echo "$(date +%H:%M) retry loop done"
