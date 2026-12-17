# Prior-work detection benchmark

This folder measures one thing: when a paper has already done an idea, does Lacuna's prior-work check find that paper and say so?

## Data (`data/`)

- `papers.jsonl`: 120 arXiv papers submitted between 1 October and 30 November 2026, ten from each of twelve primary categories, sampled by `build_set.py` (seed 2027). Surveys, reviews and position papers are skipped. 24 are `dev`, 96 are `test`.
- `ideas.jsonl`: each paper's core idea rewritten as a student's proposal (`idea_en`, two or three sentences, at most 60 words, no coined names or results). Test ideas also have a translation (`idea_xx`) into Chinese, Spanish, Hindi or Arabic, 24 per language.
- `variants.jsonl`: `idea_short` (one sentence, at most 20 words) and `idea_nearmiss` (same problem, a core approach the abstract does not use; `nearmiss_changed` names the swap).
- `controls.jsonl`: 36 ideas that join the method of one paper with the problem of a paper from another category. No source exists.
- `controls_same.jsonl`: 36 ideas built the same way but within one field: the method of one test paper joined with the problem of a different test paper in the same primary category, three per category. Same writing rules as the ideas (two or three sentences, at most 60 words, no coined names, no results); the combination is something neither source does. Rows carry `kind: "same_field"` alongside the `controls.jsonl` fields. Cross-category controls can be dismissed on topic alone, so these are the harder false-alarm test. No source exists.
- `venue_papers.jsonl` / `venue_ideas.jsonl`: journal and conference papers from the same window with no arXiv version (no arXiv location in OpenAlex and no arXiv paper with the same title), three from each of twelve fields, sampled by `build_venue_set.py`. They test whether the check finds work that arXiv search cannot.

Ideas, translations, variants and controls were written by Claude Opus 5.5 from titles and abstracts. The arXiv sets use only arXiv metadata (CC0); the venue set uses OpenAlex metadata (CC0).

## Conditions (`run_prior_work.py`)

| name | what it does |
|---|---|
| `llm_only` | asks the model whether the idea is published and for the title; no search |
| `arxiv_naive` | the idea text as one arXiv query |
| `openalex_naive` | the idea text as one OpenAlex search (zero hits count as a miss; only a refused request is `openalex_blocked`) |
| `deployed` | the check that was live before this work: model-written arXiv queries, 8 closest by embedding |
| `v2_arxiv` | the new check, arXiv half only |
| `v2_openalex` | the new check, OpenAlex half only |
| `v2_full` | the new check as Lacuna runs it: arXiv and OpenAlex merged, reranked, 8 shown |

Every searching condition sends its 8 closest works to the same labeling prompt (`lacuna/prior_work.py`, `assess`), so differences come from retrieval. Query plans and OpenAlex results are cached per idea and per query under `cache/`, so conditions run on different days share one plan and one OpenAlex pool.

## Tuning on the development ideas

Only the 24 `dev` ideas were used to choose settings. The planner prompt (`PLAN_VERSION` in `lacuna/prior_work.py`) went through three versions, with the source counted as found when it is anywhere in the arXiv pool (`tune_arxiv.py`):

- v1, five queries of 3 to 6 words, function words stripped: 11 of 24 (8 results per query), 13 of 24 (20 per query).
- v2, 6 to 12 words: the same items as v1 on the first 9 ideas, so the run was stopped.
- v3, the previous check's unbounded keyword strings, required to be English, sent as written (`results/tune_v3.log`). arXiv refused 73 of the searches in the last 9 ideas, so only the 15 ideas where every search succeeded count: v3 found 10, v1 found 4 and the previous check found 9. v3 found every source v1 found. Stripping function words made no difference for v3.

The previous check found 18 of 24 sources on arXiv against 11 for v1; it found 7 that v1 missed and v1 found none it missed. Its queries were long and full of the idea's own terms, which arXiv's term-matching ranker rewards. v3 is frozen for the test sets. arXiv also refused requests spaced 3.5 s apart after a long day of runs, so the test sets space them 5 s apart.

The number of OpenAlex searches was chosen the same way, offline from the cached results of the dev run (`tune_openalex.py`, `results/tune_openalex.log`). OpenAlex requires every word of a search to match, so the English restatement alone returned nothing for 10 of 24 ideas and put the source in the OpenAlex pool for 3. After merging with arXiv and reranking, the source was among the 8 shown for 22 of 24 ideas with all six searches (the restatement plus five queries), and for 22 to 23 with any setting that kept at least the first query. The rule was the smallest setting within one idea of all six on both the OpenAlex pool and the shown list: the first two queries (21 and 22 of 24, against 22 and 22). Lacuna and the benchmark now send those two (`LACUNA_OPENALEX_QUERIES=2`). With two searches the new check on dev found 23 of 24 sources and flagged 18, the same as with six.

## Measures (`score.py`)

- `found`: the source paper is in the retrieved pool.
- `shown`: it is among the 8 works shown.
- `flagged`: the label is `already_published` and the named closest work is the source.
- `noticed`: the label is `already_published` or `partial`, naming the source.
- `any_ap`: the label is `already_published`. On controls this is the false-alarm rate (an upper bound); on near misses it is the error rate.

The source is matched by arXiv id, or by normalized title similarity of at least 0.9 for OpenAlex records (0.8 for titles the model recalls in `llm_only`). Wilson 95% intervals; exact McNemar test against `v2_full` on shared items.

Rows that ran while arXiv answered 429 or OpenAlex's daily budget was exhausted are marked `arxiv_blocked` / `openalex_blocked`. `score.py` drops them and `--redo-blocked` reruns them.

## Commands

The benchmark embeds with the same Azure deployment as the live site (`LACUNA_EMBED_BACKEND=azure`) and spaces arXiv requests 5 s apart.

```bash
eval/run_arxiv_phase.sh        # every condition that needs arXiv, all sets
eval/run_openalex_phase.sh     # openalex_naive, v2_openalex and v2_full, all sets (needs LACUNA_OPENALEX_KEY)
.venv/bin/python eval/build_venue_set.py   # once, before both phases (needs LACUNA_OPENALEX_KEY)
.venv/bin/python eval/score.py eval/results/test_en.jsonl
.venv/bin/python eval/score.py eval/results/test_xx.jsonl --by lang
.venv/bin/python eval/score.py eval/results/controls.jsonl
```

A check makes two model calls (the query plan and the label), five arXiv searches and two OpenAlex searches at $0.001 each against a free key's $1 daily budget. The model cost per check is reported in the paper from the token counts in the result files.

## Results

Filled in from `results/` once the runs finish.

## Human check (`build_judge_items.py`, `judge.py`, `score_human.py`)

A person reads an idea and one paper the new check (`v2_full`) named as closest, and answers "Does this paper already do this idea?" with one key: `1` yes (same problem and same core approach), `2` partly (the problem or the approach), `3` no, `S` skip or unsure, `Backspace` back.

- Items (`data/judge_items.jsonl`, at most 60, seed 2027): every non-blocked `v2_full` row in `test_en`, `test_xx`, `venue`, `controls` and `test_nearmiss` (once it exists) that names a work, in strata: labeled `already_published` naming a work that is not the source, controls labeled `already_published`, near misses labeled `already_published` (all of these first), 15 rows flagged correctly (named work is the source) as a sanity anchor, then `partial` rows naming a non-source work and controls labeled `partial`, sampled in proportion when they do not all fit. The idea shown is the English text from the data files (for `test_xx`, the original English idea); an English idea and its translation that named the same paper are one item. Titles, venues, years and abstracts come from the local caches only. Item ids are stable, items already judged are always kept, and reruns keep the order of items already listed, so rebuild whenever more results land.
- The page shows only the idea and the paper (title, venue, year, abstract), never the system's label or the item's stratum. Each answer is appended to `results/human_judgments.jsonl` the moment it is given (item id, answer, UTC time, seconds on the item); the page resumes at the first unanswered item. A second judge types a name on the start screen or passes `--judge`, and gets `results/human_judgments.<name>.jsonl`.
- `score_human.py` reports, per judge: precision of `already_published` labels (strict = yes, lenient = yes or partly), on the judged sample and weighted by each stratum's size among the `v2_full` rows; how often a named work that is not the source is genuine prior work; control false alarms as judged (an `already_published` label on a control the judge does not call yes) next to the benchmark's count; and, with two judges, raw agreement and Cohen's kappa (three-way and yes vs not). Skips are left out of every denominator.

```bash
.venv/bin/python eval/build_judge_items.py     # rerun as results land
.venv/bin/python eval/judge.py                 # opens the browser; the author's answers
.venv/bin/python eval/judge.py --judge sahil   # a second judge, separate file
.venv/bin/python eval/score_human.py           # add --json for machine-readable output
```

## Reproducing the paper's numbers

Every number in the COLING 2027 paper is a LaTeX macro written by `paper/tools/make_numbers.py` from the files in `results/`. It needs no API key and makes no network calls:

```bash
python paper/tools/make_numbers.py   # writes paper/numbers.tex, the two generated tables and paper/fig/rsi.pdf
```

It also reads the benchmark files in `data/` for the set sizes. Figure 3 (`paper/tools/make_fig_rsi.py`, run by `make_numbers.py`) needs matplotlib.

The scripts behind each result file:

| script | what it produces |
|---|---|
| `run_prior_work.py` | every condition on the English, translated, short, near-miss, control and venue sets (`test_*.jsonl`, `controls*.jsonl`, `venue*.jsonl`; `.oa` files hold the OpenAlex runs) |
| `baseline_ais.py` | the AI Scientist novelty check, adapted (`*.ais.jsonl`) |
| `separation.py` | AUROC of the labels, test ideas against controls (`separation.json`) |
| `stability.py` | relabeling the same retrieved works twice more (`stability.json`) |
| `overlap.py`, `leakage.py` | word overlap with the source abstract, BM25 ranks, overlap terciles (`overlap.json`, `leakage.json`) |
| `build_reworded.py`, `build_paraphrase.py` | ideas rewritten without the abstract's content words (`data/reworded.jsonl`) |
| `facets.py` | an alternative per-facet labeler, not used in the paper's tables (`*.facets.jsonl`) |
| `build_judge_items.py`, `judge.py`, `score_human.py` | the author's blind check of named works (`human_judgments.jsonl`, `human_check.json`) |
| `rsi.py`, `rsi2.py` | the self-improvement loop, without and with the acceptance test (`rsi.json`, `rsi2.json`) |
| `rsi_xjudge.py`, `rsi_cjudge.py` | blind pairwise judges from two other model families (`rsi_xjudge.json`, `rsi_cjudge.json`) |
| `rsi_lenmatch.py` | the same comparison with every draft held to 600 words (`rsi_lenmatch.json`) |
| `rsi3.py` | the larger outside-judge test of the round-one rules on 184 ideas, planned in `RSI3_PREREG.md` (`rsi3.json`, `rsi3.jsonl`) |
| `rsi3b.py` | the same test with claims of work not done barred in both arms, planned in `RSI3B_PREREG.md` (`rsi3b.json`, `rsi3b.jsonl`, spot check in `rsi3b_spotcheck.json`) |
| `check_links.py` | HTTP check of every URL in the rsi3b drafts; dead means 404 or 410 (`rsi3b_links.json`) |
| `live_usage.py` | use of the public instance as totals only, with lower and upper bounds (`live_usage.json`); it reads production storage read-only, so only the maintainers can rerun it |

Rerunning the scripts themselves needs the keys in `.env.example` and makes paid model calls.
