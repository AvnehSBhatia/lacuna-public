# RSI3 pre-registration: do review-loop rules make proposals better for judges outside the drafting family?

Written 2026-12-16, before any judged model call of this study. The script is `eval/rsi3.py`. Raw records go to `eval/results/rsi3.jsonl` and the summary to `eval/results/rsi3.json`. Any deviation from this plan is logged at the end of this file, with the date and the reason.

## Background

Earlier runs (rsi.py, rsi2.py) drafted 9 held-out ideas with and without rules learned by Lacuna's review loop. The Grok reviewer, from the family that wrote the rules, scored drafts with rules higher (6.6 to 7.3, p = 0.02, 9 ideas). Judges from two other families (DeepSeek-V4.1-Flash and Claude Opus 5.5) did not prefer drafts with rules more often than chance. Those judge tests had 27 pairs from 9 ideas, three samples per idea, so pairs were not independent and power was low. Rules also lengthened drafts (610 to 816 words).

## Hypothesis

H1: under the same word limit, a proposal drafted with the fixed rule set is preferred over one drafted without rules by blind judges from model families other than the drafter's (xAI Grok) more often than chance.

H0: the share of decided pairs that favour the rules draft is 0.5.

## Fixed rule set

The 16 rules accepted in rsi2 round 0 (called "round one" in the paper), read from `eval/results/rsi2.json` (`_state.rounds["0"].accepted_rules`). They were distilled from reviews of 4 training ideas (aerodynamics, hypersonics, reinforcement learning) and passed the acceptance test on the other 4 training ideas. No idea in this study was used to learn or accept them. This is the same set used in `rsi_lenmatch.py`.

## Held-out ideas

All ideas that pass these fixed filters, no hand selection:

1. `eval/data/ideas.jsonl` (120 benchmark ideas from arXiv papers, Oct-Nov 2026, test and dev splits), using `idea_en`.
2. `eval/data/controls.jsonl` (36 cross-category combinations) and `eval/data/controls_same.jsonl` (36 same-category combinations), kept only if both the method paper and the problem paper are in an allowed category.
3. `eval/data/venue_ideas.jsonl` (36 journal and conference ideas).

Exclusions, fixed in advance to keep the fields away from the learning fields (aerodynamics, fluid surrogates, reinforcement learning):

- arXiv categories `physics.flu-dyn` and `cs.RO` are excluded.
- Any idea whose text matches the regex `reinforcement|\bRL\b|reward|polic(y|ies)|airfoil|aerodynam|hypersonic|fluid|turbulen|\bCFD\b|navier` (case-insensitive) is excluded.

This gives 96 benchmark ideas, 24 cross-category controls, 30 same-category controls and 34 venue ideas: N = 184. The saved team runs in `runs/` were not used: of the 28 ideas there not already used by rsi.py, all but three are in the learning fields (airfoils, reinforcement learning) and those three repeat old held-out fields.

Processing order is a seeded shuffle (seed 2027) of the 184 ideas, so a budget stop would leave a random subset.

## Drafting (identical inputs for both arms)

- Model and call: `stages.draft_proposal` exactly as in rsi.py: `LACUNA_MAIN_MODEL` drafts, the self-audit rewrite runs (`with_audit=True`) with the review model, the same rules go to both the draft and the audit in the rules arm, English output, storage local, every non-model network call blocked.
- Context per idea: the idea text, level `undergraduate`, and gates computed once per idea by `stages.run_gates` (with recheck, as in production's prefetch) and shared by both arms. No novelty findings, no source paper and no dataset excerpts are passed to either arm. Benchmark ideas restate a published paper, so a real novelty search would name that paper and turn the draft into a replication. Leaving these out keeps the two arms identical and avoids that.
- Length: both arms get the same hard word limit, appended to the system prompt of every drafting call (draft and self-audit rewrite), never to any reviewer or judge call. The text is `rsi_lenmatch.LENGTH_NOTE` with a limit of 600 words.
- One draft per arm per idea, so each idea gives exactly one independent pair.

## Primary outcome and test (the only confirmatory test)

Judges: DeepSeek-V4.1-Flash (reasoning effort high, temperature 0, Lacuna's endpoint) and Claude Opus 5.5 (effort high, structured JSON output, no refusal fallback). Prompts are `rsi_xjudge.JUDGE_SYSTEM` and `rsi_xjudge.JUDGE_USER`, unchanged. The judge sees the undergraduate profile and the two proposals as A and B, nothing else.

Each judge sees each pair in both orders. Per judge, a pair is a rules win (+1) or loss (-1) only if both orders pick the same draft. Anything else is a tie (0). A judgment that still fails after retries also makes that judge's pair result a tie; the count is reported.

Pair score = DeepSeek result + Claude result, from -2 to +2. A pair is decided if the score is not 0, and favours rules if the score is positive.

Statistic: k = decided pairs favouring rules, n = decided pairs. Exact two-sided binomial test of k against Binomial(n, 0.5), alpha 0.05. Report k/n with a Wilson 95% interval.

Decision rule: the gain is confirmed if p < 0.05 and k/n > 0.5. If p < 0.05 and k/n < 0.5, the judges prefer drafts without rules. Otherwise the result is null: the test does not show a difference.

## Power

From the earlier judged pairs (rsi_xjudge, rsi_cjudge, rsi_lenmatch), about 80% of pairs are decided under this pair score (4 to 6 ties in 27). With N = 184, about 147 pairs are expected to be decided. Exact two-sided binomial power at alpha 0.05 with n = 147 decided: about 0.65 if the true share is 0.60, 0.82 if 0.62, 0.95 if 0.65, and above 0.99 if 0.70. So the study can detect a moderate preference (65% of decided pairs) with high power, and a small one (60%) only about two times in three. A null result therefore rules out a large preference but not a small one. The Wilson interval is reported so readers can see which shares remain plausible.

## Stopping rule

Run all 184 ideas once. No look at judge outcomes before all judgments are done (the progress log prints only counts and cost). Failed calls are retried; reruns resume by record key. Budget cap $60 for the whole study. If the cap is hit, stop, analyse the completed pairs in processing order, and log it as a deviation.

Pilot: two ideas from the excluded category `physics.flu-dyn` (dev split), run end to end to measure cost. They are never part of any analysis.

## Secondary analyses (all exploratory, no multiplicity claim)

1. Each judge alone: order-consistent pair results, wins, losses, ties, exact sign test, Wilson interval.
2. In-family reviewer: Grok reasoning reviewer (`rsi.review`, six criteria, temperature 0.2) scores every draft. Mean per arm, paired per-idea difference, Wilcoxon signed-rank test (normal approximation with tie correction), and per-criterion change.
3. Length: words per draft per arm (mean, median, max), share of pairs where the rules draft is longer, the primary pair score split by whether the rules draft is longer, the primary test restricted to pairs whose lengths differ by at most 10% of the longer draft, and a logistic regression of each judge's decided pair results on log(words rules / words none). Its intercept estimates the rules effect at equal length.
4. By idea source (benchmark, cross-category control, same-category control, venue).
5. Position bias (share of judgments picking A, share of pairs whose two orders disagree) and agreement between the two judges on pair results.

## Cost accounting

Tokens are stored per record. Grok is priced at $0.20/M in, $0.50/M out (list price, as rsi.py). DeepSeek-V4.1-Flash is priced at the assumed upper bound $0.30/M in, $1.20/M out (as rsi_xjudge.py). Claude Opus 5.5 at $4/M in, $20/M out. The report recomputes cost from the jsonl.

## Known limits, stated in advance

- Model judges, not mentors or students.
- Claude Opus 5.5 also wrote the benchmark ideas and this study's code. It never sees which arm is which.
- Context is lighter than production (no novelty search, no dataset excerpts), the same for both arms.
- The word limit makes drafts shorter than production drafts. Rules may still lengthen drafts under the limit, which secondary analysis 3 checks.

## Deviations

All logged 2026-12-16. None changes the primary test.

1. Worker counts. Drafting started with 12 parallel workers. After 48 drafts it was slow (about 144 s per draft), so the run was stopped and resumed with 24 drafting workers and 16 judge workers. The drafts in flight when it stopped were discarded and redrafted from scratch on resume. No outcome had been computed or viewed. Worker counts are not part of the design.
2. Claude refusals. Claude Opus 5.5 refused 13 of 368 judgments (12 with stop reason category "bio", 1 "cyber"), in 9 pairs. Each was retried once more by a rerun and refused again. As pre-registered, Claude's result for those 9 pairs counts as a tie.
3. Added after data collection, before any outcome was viewed: (a) a sensitivity version of the primary test that drops the 9 pairs with a refused judgment, labelled exploratory; (b) the cost of refused Claude calls, which the run logged with zero tokens, is now added from the token counts in their error text.
