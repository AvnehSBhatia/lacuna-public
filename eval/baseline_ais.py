"""Baseline: The AI Scientist's iterative novelty check, run on the prior-work benchmark.

Reimplements check_idea_novelty from SakanaAI/AI-Scientist (Lu et al., 2024,
"The AI Scientist: Towards Fully Automated Open-Ended Scientific Discovery"),
ai_scientist/generate_ideas.py, Apache License 2.0,
https://github.com/SakanaAI/AI-Scientist. The two prompts below (novelty_system_msg,
novelty_prompt) are copied from that file; the only wording change is the search
engine's name (Semantic Scholar -> OpenAlex).

The loop, as in the original:
  - up to max_num_iterations rounds, one growing multi-turn chat (msg_history);
  - each round the model sees the idea and the results of the LAST query only
    (empty in round 1), and either writes "Decision made: novel." /
    "Decision made: not novel." or emits {"Query": ...};
  - a query returns the top 10 papers with abstracts;
  - an exception in a round (bad JSON, failed search) skips to the next round;
  - running out of rounds leaves novel = False in the original. We record that
    case as decision "undecided" (and keep the original flag in ais_novel).

Differences from the original, all forced by our setting or cost-neutral:
  - Search backend: Semantic Scholar answers 429 without a key, so searches go to
    OpenAlex (lacuna.prior_work.search_openalex, 10 results: title, venue, year,
    abstract cut to 1000 characters as in the original's own OpenAlex engine).
    Authors and citation counts are not in our OpenAlex records, so those two
    fields are left out of each result line.
  - Results are cached on disk (run_prior_work.cached_openalex, limit 10), so a
    rerun costs no OpenAlex budget.
  - The template slots {task_description} and <experiment.py>{code}</experiment.py>
    hold an AI Scientist template's task and code; a student idea has neither, so
    the task description is empty and the code block is dropped. The idea is the
    idea text instead of the original's idea JSON.
  - Model: our main model through lacuna.llm.LLMClient (the original defaulted to
    GPT-4o), temperature 0.75 and max_tokens 4096 as in the original's
    get_response_from_llm.
  - --max-rounds defaults to 5; the original default is 10 (max_num_iterations).
  - In the final round the original still runs the search it asked for, but the
    loop ends and never shows the results; we skip that search (same decisions,
    one search cheaper per undecided item).

Output rows (eval/results/<set>.ais.jsonl, cond "ai_scientist") use score.py's fields:
  overlap        "already_published" when it decided not novel, else "none_found"
  in_pool        found: the source appeared in any search result
  gold_rank      1-based rank of the source in the first result list it appeared in
                 (every result list stays in the model's chat history)
  match_is_gold  the source was in the results the model was reading when it decided
                 (so score.py's flagged = decided not novel with the source in view)
  match_title    the paper the model's decision text names, if any (cited)
  cited_is_gold  that cited paper is the source (stricter flagged: decided not novel
                 AND cited the source)
plus decision, rounds, searches (live OpenAlex calls), queries, tokens.

Usage:
  .venv/bin/python eval/baseline_ais.py --set ideas --split dev --lang en --limit 2
  .venv/bin/python eval/baseline_ais.py --set ideas --split test --lang en --budget-usd 0.45
  .venv/bin/python eval/score.py eval/results/test_en.jsonl eval/results/test_en.oa.jsonl eval/results/test_en.ais.jsonl
"""

import argparse
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
import run_prior_work as rpw  # noqa: E402  (sets the eval env vars and sys.path)

from lacuna import prior_work as pw  # noqa: E402
from lacuna.config import API_KEY, AZURE_ENDPOINT, is_reasoning_model  # noqa: E402
from lacuna.llm import LLMClient, LLMError  # noqa: E402

COND = "ai_scientist"
PRICE_PER_SEARCH = 0.001
RESULT_LIMIT = 10

# ---- Prompts from SakanaAI/AI-Scientist ai_scientist/generate_ideas.py (Apache-2.0). ----
# Changed: "Semantic Scholar API" -> "OpenAlex API". Template slots for the task
# description and experiment.py are dropped (see module docstring).
novelty_system_msg = """You are an ambitious AI PhD student who is looking to publish a paper that will contribute significantly to the field.
You have an idea and you want to check if it is novel or not. I.e., not overlapping significantly with existing literature or already well explored.
Be a harsh critic for novelty, ensure there is a sufficient contribution in the idea for a new conference or workshop paper.
You will be given access to the OpenAlex API, which you may use to survey the literature and find relevant papers to help you make your decision.
The top 10 results for any search query will be presented to you with the abstracts.

You will be given {num_rounds} to decide on the paper, but you do not need to use them all.
At any round, you may exit early and decide on the novelty of the idea.
Decide a paper idea is novel if after sufficient searching, you have not found a paper that significantly overlaps with your idea.
Decide a paper idea is not novel, if you have found a paper that significantly overlaps with your idea.
"""

novelty_prompt = '''Round {current_round}/{num_rounds}.
You have this idea:

"""
{idea}
"""

The results of the last query are (empty on first round):
"""
{last_query_results}
"""

Respond in the following format:

THOUGHT:
<THOUGHT>

RESPONSE:
```json
<JSON>
```

In <THOUGHT>, first briefly reason over the idea and identify any query that could help you make your decision.
If you have made your decision, add "Decision made: novel." or "Decision made: not novel." to your thoughts.

In <JSON>, respond in JSON format with ONLY the following field:
- "Query": An optional search query to search the literature (e.g. attention is all you need). You must make a query if you have not decided this round.
A query will work best if you are able to recall the exact name of the paper you are looking for, or the authors.
This JSON will be automatically parsed, so ensure the format is precise.'''
# ---- end of copied prompts ----


class BudgetExceeded(Exception):
    pass


class Budget:
    """Live OpenAlex searches across all threads; cache hits are free."""

    def __init__(self, usd):
        self.usd, self.spent, self.lock = usd, 0, threading.Lock()

    def take(self):
        with self.lock:
            if self.usd is not None and (self.spent + 1) * PRICE_PER_SEARCH > self.usd + 1e-9:
                raise BudgetExceeded(f"{self.spent} searches = ${self.spent * PRICE_PER_SEARCH:.3f}")
            self.spent += 1


def get_response_from_llm(client, msg, system_message, msg_history, temperature=0.75, max_tokens=4096):
    """Multi-turn chat, as the original's get_response_from_llm (LLMClient.chat is single-turn)."""
    messages = [{"role": "system", "content": system_message}] + msg_history + [{"role": "user", "content": msg}]
    payload = {"model": client.model, "messages": messages, "temperature": temperature}
    if not is_reasoning_model(client.model):
        payload["max_tokens"] = max_tokens
    last = None
    for attempt in range(3):
        try:
            r = client._session.post(AZURE_ENDPOINT, json=payload, timeout=180,
                                     headers={"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"})
            if r.status_code != 200:
                last = f"HTTP {r.status_code}"
                time.sleep(2 * (attempt + 1))
                continue
            body = r.json()
            text = body["choices"][0]["message"]["content"] or ""
            client._report(body.get("usage"), payload, len(text))
            text = client._strip_think(text)
            return text, msg_history + [{"role": "user", "content": msg}, {"role": "assistant", "content": text}]
        except Exception as exc:  # network errors: retry
            last = repr(exc)[:200]
            time.sleep(2 * (attempt + 1))
    raise LLMError(f"chat failed: {last}")


def extract_json_between_markers(llm_output):
    """Same logic as ai_scientist.llm.extract_json_between_markers."""
    matches = re.findall(r"```json(.*?)```", llm_output, re.DOTALL)
    if not matches:
        matches = re.findall(r"\{.*?\}", llm_output, re.DOTALL)
    for js in matches:
        js = js.strip()
        try:
            return json.loads(js)
        except json.JSONDecodeError:
            try:
                return json.loads(re.sub(r"[\x00-\x1F\x7F]", "", js))
            except json.JSONDecodeError:
                continue
    return None


def _cache_file(query):
    return rpw._CACHE / "openalex" / (rpw._ckey("oa", query, str(RESULT_LIMIT)) + ".json")


def search_for_papers(query, budget):
    """OpenAlex stand-in for the original's Semantic Scholar search. Returns (papers, live)."""
    if not query:
        return None, False
    live = not _cache_file(query).exists()
    if live:
        budget.take()
    papers = rpw.cached_openalex(query, RESULT_LIMIT)
    return (papers or None), live


def format_papers(papers):
    out = []
    for i, p in enumerate(papers):
        abstract = (p.abstract or "")[:1000]
        out.append(f"{i}: {p.title}. {p.venue or 'Unknown'}, {p.year}.\nAbstract: {abstract}")
    return "\n\n".join(out)


def cited_paper(text, seen):
    """The paper the decision text names: a title from the results it has seen, or an index
    into the last result list ("paper 3", "result 0", "[2]")."""
    low = pw._norm_title(text)
    best = None
    for p in reversed(seen):  # latest results first
        nt = pw._norm_title(p.title)
        if not nt:
            continue
        head = " ".join(nt.split()[:8])
        if nt in low or (len(head) > 25 and head in low):
            return p
        for q in re.findall(r'["“‘*]([^"”’*]{15,300})["”’*]', text):
            if pw.title_match(q, p.title, 0.85):
                best = best or p
    return best


def run_item(item, max_rounds, budget):
    used = {"in": 0, "out": 0}

    def count(tin, tout):
        used["in"] += tin
        used["out"] += tout

    client = LLMClient(on_usage=count)
    idea, gold = item["text"], item.get("gold")
    is_gold = lambda p: rpw.is_gold(p, gold)
    t0 = time.time()
    system = novelty_system_msg.format(num_rounds=max_rounds)
    msg_history, papers_str, last_papers = [], "", []
    seen, queries = [], []
    decision, decided_round, text_at_decision = "undecided", None, ""
    gold_rank, searches, errors = None, 0, 0
    for j in range(max_rounds):
        try:
            text, msg_history = get_response_from_llm(
                client,
                novelty_prompt.format(current_round=j + 1, num_rounds=max_rounds, idea=idea,
                                      last_query_results=papers_str),
                system_message=system, msg_history=msg_history)
            if "decision made: novel" in text.lower():
                decision, decided_round, text_at_decision = "novel", j + 1, text
                break
            if "decision made: not novel" in text.lower():
                decision, decided_round, text_at_decision = "not_novel", j + 1, text
                break
            json_output = extract_json_between_markers(text)
            assert json_output is not None, "Failed to extract JSON from LLM output"
            query = json_output["Query"]
            if j == max_rounds - 1:
                break  # the original searches here but never shows the results
            queries.append(query)
            papers, live = search_for_papers(query, budget)
            searches += live
            if papers is None:
                papers_str, last_papers = "No papers found.", []
                continue
            last_papers = papers
            for i, p in enumerate(papers):
                if gold_rank is None and is_gold(p):
                    gold_rank = i + 1
            seen.extend(papers)
            papers_str = format_papers(papers)
        except BudgetExceeded:
            raise
        except LLMError:
            raise
        except Exception as exc:  # as the original: log and go to the next round
            errors += 1
            print(f"  [{item['key']}] round {j + 1} error: {repr(exc)[:150]}", flush=True)
            continue
    cite = cited_paper(text_at_decision, seen) if decision == "not_novel" else None
    return {
        "key": item["key"], "cond": COND, "lang": item["lang"],
        "overlap": "already_published" if decision == "not_novel" else "none_found",
        "decision": decision, "ais_novel": decision == "novel", "decided_round": decided_round,
        "rounds": len([m for m in msg_history if m["role"] == "assistant"]), "max_rounds": max_rounds,
        "in_pool": any(is_gold(p) for p in seen), "pool_size": len(pw.merge(list(seen))),
        "gold_rank": gold_rank,
        "match_is_gold": decision == "not_novel" and any(is_gold(p) for p in last_papers),
        "match_title": cite.title if cite is not None else None,
        "cited_is_gold": bool(cite is not None and is_gold(cite)),
        "searches": searches, "queries": queries, "round_errors": errors,
        "verdict": text_at_decision[-600:],
        "tokens_in": used["in"], "tokens_out": used["out"], "seconds": round(time.time() - t0, 1),
    }


def default_out(args):
    name = f"{args.split}_{args.lang}" if args.set == "ideas" else args.set
    return ROOT / "eval" / "results" / f"{name}.ais.jsonl"


def main():
    ap = argparse.ArgumentParser(description="AI Scientist novelty check baseline (OpenAlex backend)")
    ap.add_argument("--set", choices=["ideas", "venue", "controls"], default="ideas")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--lang", choices=["en", "xx", "short", "nearmiss"], default="en")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-rounds", type=int, default=5,
                    help="rounds per idea (the original's max_num_iterations default is 10)")
    ap.add_argument("--budget-usd", type=float, default=None,
                    help="stop once live OpenAlex searches x $0.001 would exceed this")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = Path(args.out) if args.out else default_out(args)
    if out.name.endswith(".jsonl") and not out.name.endswith(".ais.jsonl"):
        sys.exit("refusing to write a non-.ais.jsonl file (the benchmark phases own those)")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["key"] for l in out.open()} if out.exists() else set()
    items = [it for it in rpw.load_items(args) if it["key"] not in done]
    budget = Budget(args.budget_usd)
    print(f"{len(items)} items to run ({len(done)} done), max_rounds={args.max_rounds}, "
          f"budget={'none' if args.budget_usd is None else f'${args.budget_usd:.3f}'} -> {out}", flush=True)
    stop = threading.Event()
    lock = threading.Lock()
    tok = {"in": 0, "out": 0}
    n = 0

    def job(it):
        if stop.is_set():
            return None
        try:
            return run_item(it, args.max_rounds, budget)
        except BudgetExceeded as exc:
            stop.set()
            print(f"BUDGET REACHED ({exc}); {it['key']} not written, rerun resumes it", flush=True)
            return None

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool, out.open("a") as fh:
        for fut in [pool.submit(job, it) for it in items]:
            try:
                row = fut.result()
            except Exception as exc:
                print("ITEM FAILED:", repr(exc)[:300], flush=True)
                continue
            if row is None:
                continue
            with lock:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
                n += 1
                tok["in"] += row["tokens_in"]
                tok["out"] += row["tokens_out"]
            print(f"{n}/{len(items)} {row['key']} {row['decision']} r={row['rounds']} found={row['in_pool']} "
                  f"flag={row['overlap'] == 'already_published' and row['match_is_gold']} cited_gold={row['cited_is_gold']} "
                  f"| live searches {budget.spent} (${budget.spent * PRICE_PER_SEARCH:.3f}) "
                  f"tokens in={tok['in']} out={tok['out']} {time.time() - t0:.0f}s", flush=True)
    print(f"done: {n} rows, {budget.spent} live OpenAlex searches = ${budget.spent * PRICE_PER_SEARCH:.3f}", flush=True)


if __name__ == "__main__":
    main()
