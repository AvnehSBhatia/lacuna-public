#!/bin/bash
# Conditions that need arXiv only. Rows that ran during a 429 back-off are rerun.
cd "$(dirname "$0")/.."
export LACUNA_ARXIV_MIN_INTERVAL=5 PYTHONIOENCODING=utf-8 LACUNA_EMBED_BACKEND=azure  # embed as the live site does
run() {  # out, then runner args
  out=$1; shift
  for attempt in 1 2 3 4 5; do
    .venv/bin/python eval/run_prior_work.py "$@" --out "eval/results/$out.jsonl" --workers 3 --redo-blocked 2>&1 | grep -v Warn | tail -1
    b=$(grep -c '"arxiv_blocked": true' "eval/results/$out.jsonl")
    echo "$(date +%H:%M) $out attempt $attempt: $b blocked rows"
    [ "$b" = "0" ] && return
    sleep 420
  done
}
run dev_en       --set ideas --split dev  --lang en       --conds llm_only,arxiv_naive,deployed,v2_arxiv
run test_en      --set ideas --split test --lang en       --conds llm_only,arxiv_naive,deployed,v2_arxiv
run controls     --set controls                           --conds llm_only,arxiv_naive,deployed,v2_arxiv
run test_xx      --set ideas --split test --lang xx       --conds llm_only,arxiv_naive,deployed,v2_arxiv
run test_nearmiss --set ideas --split test --lang nearmiss --conds llm_only,deployed,v2_arxiv
run test_short   --set ideas --split test --lang short    --conds llm_only,deployed,v2_arxiv
# Journal and conference papers with no arXiv version (needs build_venue_set.py + venue_ideas.jsonl).
[ -f eval/data/venue_ideas.jsonl ] && run venue --set venue --split all --conds llm_only,arxiv_naive,deployed,v2_arxiv
echo "$(date +%H:%M) arXiv phase done"
