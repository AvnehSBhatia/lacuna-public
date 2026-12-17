"""Paraphrased test ideas: how a student might restate an idea in plain words (version 2).

The reworded set (build_reworded.py) banned every content word of the source abstract, so it
also removed the field's own terms; no student writes like that. This set sits between the two:
the idea's technical terms stay exactly as they are and only ordinary wording and sentence
structure change.

Version 1 (kept as eval/data/paraphrase.v1.jsonl) showed the rewriter the abstract, and a
skeptical check found it imported abstract detail the idea lacked (W4A4, SE(3)-equivariant,
'laser links'), drifted on technical words ('censoring' -> 'data truncation', 'probability' ->
'odds', 850 micron -> 'millimetre'), declared field terms that were not in the text (101 of 478),
and wrote in a thesaurus style that opened half the items with Propose / Suggest. The LLM judge
caught none of the imports. Version 2:

1. Field terms come from the ORIGINAL IDEA (the reasoning model lists them, shown only the idea:
   task and method names, objects of study, and every word with a precise statistical, physical
   or mathematical meaning, plus numbers with units). A term is kept only if it is a verbatim
   substring of the idea; the paraphrase must contain every kept term verbatim.
2. The rewriter (REWRITE_MODEL, the main model by default) never sees the title or abstract. It is told which ordinary idea
   words also occur in the paper, so it can reword those to reach the overlap band.
3. Programmatic checks on every attempt (any failure rejects it and is fed back):
   imported   - a content-word stem absent from the idea but present in the source title +
                abstract, unless it is in the small generic allowlist ALLOW_IMPORT (printed);
   new_name   - a capitalized (not sentence-initial) or mixed-case token / acronym absent from
                the idea;  new_number - a digit-bearing token absent from the idea;
   new_symbol - a character other than letters, digits and . , ; : ' " ( ) - ? ! absent from
                the idea;  dropped_number - a digit-bearing token of the idea missing;
   missing_term - a field term not verbatim in the paraphrase;
   copied     - a run of 4+ words shared with the title/abstract, unless all its non-stopwords
                are field-term words;  near_copy - the same for a run of 8+ words shared with the
                original idea (a paraphrase must actually reword);
   first_person, bad_opening (starts with Propose / Suggest / Develop), long_sentence (> 28
   words), too_long (> 60 words).
   out_of_band (soft) - overlap with the source (overlap.py's `overlap`) outside 25-55%.
   Each item gets an opening hint from a rotating list so openings vary.
4. The reasoning model (LACUNA_REVIEW_MODEL) judges the best passing attempt, shown only the
   original idea and the paraphrase: same problem, same approach, added details (list), changed
   technical meaning (list), stilted thesaurus swaps (list). If it objects, one more rewrite round
   gets its notes and is judged again.

`keep` = passes every hard programmatic check and the judge (same problem, same approach, nothing
added, no changed meaning, no stilted swaps). `in_band` = overlap in [25%, 55%]; run the items
with keep and in_band.

Usage: .venv/bin/python eval/build_paraphrase.py [--limit N] [--force] [--report]
Writes eval/data/paraphrase.jsonl (resumable: items already written are skipped).
"""

import argparse
import json
import os
import random
import re
import statistics
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from lacuna import config  # noqa: E402
from lacuna.llm import LLMClient  # noqa: E402
from overlap import STOPWORDS, overlap, per_item, shared_words, source_text, stem, stems, summary  # noqa: E402

DATA = ROOT / "eval" / "data"
OUT = DATA / "paraphrase.jsonl"
BAND = (0.25, 0.55)
MAX_WORDS = 60
MAX_SENT_WORDS = 28
NGRAM = 4
IDEA_NGRAM = 8      # near_copy: a run this long shared with the original idea
TERM_WORDS = 5
MAX_TERMS = 8
RETRIES = 3          # extra programmatic-feedback attempts per round
JUDGE_ROUNDS = 2     # rewrite rounds that end in a judge call
JUDGE_MODEL = config.REVIEW_MODEL or "grok-4-1-fast-reasoning"
# The rewriter is the fast main model. The reasoning model rewrote better in a pilot but spent
# about 3K output tokens per call (about $0.007 per item), too much for the $0.40 budget.
REWRITE_MODEL = os.environ.get("PARAPHRASE_REWRITE_MODEL") or config.MAIN_MODEL
BUDGET = 0.38        # dollars for this run; new calls stop past it

# Ordinary words a restatement may use even when the abstract has them and the idea does not.
ALLOW_IMPORT = sorted("""
approach method technique way idea task problem setting model system framework work result
use make build create design test check measure evaluate assess compare show find study examine
help improve new existing current different instead rather whether simple better each single
multiple given case
""".split())

# Verbs with a technical sense that the pilot rewriter swapped into looser ones (predict ->
# guess, train -> teach, translate -> shift, averaged -> combined); never offered for rewording.
KEEP_VERBS = ["train", "predict", "estimate", "translate", "average", "fine-tune", "verify", "sample",
              "decode", "fit", "classify", "optimize", "regress", "infer", "simulate"]
KEEP_STEMS = {stem(f) for v in KEEP_VERBS for f in (v, v + "s", v + "d", v + "ed", v + "ing", v + "ion", v + "ions")}
BAD_OPENINGS = {"propose", "proposes", "suggest", "suggests", "develop", "develops"}
FIRST_PERSON = re.compile(r"\b(I|we|We|WE|our|Our|ours|my|My|me|us|let's|Let's)\b")
PLAIN_CHARS = set(".,;:'\"()-?!’‘“”")
OPENINGS = [
    "Open with the setting or object of study (for example 'For ...', 'In ...', 'When ...')",
    "Open with a plain verb that says what to do (for example Build, Train, Test, Measure, Use, "
    "Compare, Turn, Give, Replace; whichever fits the idea)",
    "Open with the goal (for example 'To ...' or 'The goal is ...')",
    "Open with the main object or method as the subject of the sentence",
]
HARD = ["imported", "new_name", "new_number", "new_symbol", "dropped_number", "missing_term",
        "copied", "near_copy", "first_person", "bad_opening", "long_sentence", "too_long", "empty"]

_lock = threading.Lock()
_tokens = {"terms_in": 0, "terms_out": 0, "main_in": 0, "main_out": 0, "judge_in": 0, "judge_out": 0}


class OverBudget(Exception):
    pass


def cost(t: dict) -> float:
    # grok-4-1-fast list price (reasoning and non-reasoning): $0.20 / M input, $0.50 / M output.
    tin = t["terms_in"] + t["main_in"] + t["judge_in"]
    tout = t["terms_out"] + t["main_out"] + t["judge_out"]
    return tin * 0.20e-6 + tout * 0.50e-6


def _usage(prefix):
    def add(tin, tout):
        with _lock:
            _tokens[prefix + "_in"] += tin
            _tokens[prefix + "_out"] += tout
    return add


def _check_budget():
    if cost(_tokens) > BUDGET:
        raise OverBudget(f"spent ${cost(_tokens):.3f} > ${BUDGET}")


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def _norm(text: str) -> str:
    return " ".join((text or "").lower().split())


def _forms(w: str) -> set[str]:
    """Spellings that count as the same word for the import check (the light stemmer misses
    some pairs, e.g. use / uses)."""
    out = {w, stem(w)}
    for suf in ("es", "s", "ed", "d", "ing"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            out.add(w[: -len(suf)])
            out.add(stem(w[: -len(suf)]))
    return out


def _vocab(text: str) -> set[str]:
    out = set()
    for w in re.findall(r"[a-z][a-z0-9]*", (text or "").lower()):
        out |= _forms(w)
    return out


ALLOW_FORMS = set().union(*(_forms(w) for w in ALLOW_IMPORT))


def imported_words(text: str, idea: str, source: str) -> list[str]:
    """Non-stopword words of the paraphrase absent from the idea (in every spelling form) but
    present in the source title + abstract, minus ALLOW_IMPORT. Generic research words are NOT
    exempt here (unlike overlap.py): 'baseline' or 'dataset' taken from the abstract is detail."""
    own, src = _vocab(idea), _vocab(source)
    seen, out = set(), []
    for w in re.findall(r"[a-z][a-z0-9]*", text.lower()):
        if len(w) < 2 or w in STOPWORDS or w in seen:
            continue
        f = _forms(w)
        if f & own or f & ALLOW_FORMS:
            continue
        if f & src:
            seen.add(w)
            out.append(w)
    return out


def _tokens_with_pos(text: str) -> list[tuple[str, bool]]:
    """(token, sentence_initial) for whitespace tokens, edge punctuation stripped."""
    out, initial = [], True
    for raw in text.split():
        tok = raw.strip(".,;:'\"()?!’‘“”")
        if tok:
            out.append((tok, initial))
        initial = raw.endswith((".", "?", "!", ".\"", ".”"))
    return out


def surface_flags(text: str, idea: str) -> dict:
    """Names, numbers and symbols the paraphrase has but the idea does not, and the idea's
    numbers the paraphrase dropped."""
    idea_low = idea.lower()
    idea_parts = {p for t, _ in _tokens_with_pos(idea) for p in re.split(r"[-/()]", t.lower()) if p}
    new_name, new_number = [], []
    for tok, initial in _tokens_with_pos(text):
        for i, part in enumerate(p for p in re.split(r"[-/()]", tok) if p):
            first = initial and i == 0
            if any(c.isdigit() for c in part):
                if part.lower() not in idea_parts and part.lower() not in idea_low:
                    new_number.append(part)
            elif any(c.isupper() for c in part[1:]):
                if part not in idea:
                    new_name.append(part)
            elif part[:1].isupper() and not first:
                if part.lower() not in idea_parts:
                    new_name.append(part)
    idea_nums = {p.lower() for t, _ in _tokens_with_pos(idea) for p in re.split(r"[-/()]", t)
                 if any(c.isdigit() for c in p)}
    text_low = text.lower()
    dropped = sorted(n for n in idea_nums if not re.search(r"(?<![a-z0-9])" + re.escape(n) + r"(?![a-z0-9])", text_low))
    syms = sorted({c for c in text if not (c.isalnum() or c.isspace() or c in PLAIN_CHARS)} - set(idea))
    return {"new_name": new_name, "new_number": new_number, "new_symbol": syms, "dropped_number": dropped}


def term_present(term: str, text: str) -> bool:
    return re.search(r"(?<![a-z0-9])" + re.escape(_norm(term)) + r"(?![a-z0-9])", _norm(text)) is not None


def copied_runs(text: str, source: str, terms: list[str], n: int = NGRAM) -> list[str]:
    """Maximal runs of n+ words the text shares verbatim with the source (case and punctuation
    ignored), leading/trailing stopwords trimmed. A run is allowed when all its non-stopword
    words belong to field terms (the terms are fixed, so joining two of them with 'of the' is not
    copying)."""
    sw = _words(source)
    src = {tuple(sw[i:i + n]) for i in range(len(sw) - n + 1)}
    tw = _words(text)
    hits = [i for i in range(len(tw) - n + 1)
            if tuple(tw[i:i + n]) in src and not all(w in STOPWORDS for w in tw[i:i + n])]
    runs, start, end = [], None, None
    for i in hits:
        if start is not None and i <= end:
            end = i + n
        else:
            if start is not None:
                runs.append(tw[start:end])
            start, end = i, i + n
    if start is not None:
        runs.append(tw[start:end])
    term_words = {w for t in terms for w in _words(t)}
    out = []
    for w in runs:
        while w and w[0] in STOPWORDS:
            w = w[1:]
        while w and w[-1] in STOPWORDS:
            w = w[:-1]
        if len(w) >= n and not all(x in STOPWORDS or x in term_words for x in w):
            out.append(" ".join(w))
    return out


def sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.?!])\s+", text.strip()) if s]


def check(text: str, idea: str, paper: dict, terms: list[str]) -> dict:
    src = source_text(paper)
    flags = surface_flags(text, idea)
    det = {
        "imported": imported_words(text, idea, src),
        **flags,
        "missing_term": [t for t in terms if not term_present(t, text)],
        "copied": copied_runs(text, src, terms),
        "near_copy": copied_runs(text, idea, terms, IDEA_NGRAM),
        "first_person": sorted(set(m for m in FIRST_PERSON.findall(text) if not re.search(r"\b" + re.escape(m) + r"\b", idea))),
        "bad_opening": [text.split()[0]] if text.split() and text.split()[0].lower().strip(",.") in BAD_OPENINGS else [],
        "long_sentence": [len(s.split()) for s in sentences(text) if len(s.split()) > MAX_SENT_WORDS],
        "too_long": [len(text.split())] if len(text.split()) > MAX_WORDS else [],
        "empty": ["empty"] if len(text.split()) < 8 else [],
    }
    ov = round(overlap(text, src), 4)
    fails = [k for k in HARD if det[k]]
    soft = [] if BAND[0] <= ov <= BAND[1] else ["out_of_band"]
    return {"idea": text, "overlap": ov, "n_content": len(stems(text)), "shared": shared_words(text, src),
            "words": len(text.split()), "fails": fails, "soft": soft,
            "details": {k: v for k, v in det.items() if v}}


# ---------------------------------------------------------------- prompts

TERMS_SYSTEM = "You identify the technical terms in a research idea. Respond as strict JSON."

TERMS_PROMPT = (
    "Research idea:\n\"{idea}\"\n\n"
    "List the field terms of this idea: the words and short phrases a student must keep exactly "
    "to state it correctly. Include:\n"
    "(a) names of tasks, method families, model types and objects of study (for example "
    "'speculative decoding', 'block diffusion drafter', 'multilingual benchmarks', "
    "'language-model agents');\n"
    "(b) EVERY word or phrase with a precise technical meaning in statistics, physics, mathematics, "
    "computing or the idea's field, even when it looks like an everyday word (for example "
    "'censoring', 'probability', 'smooth', 'variance', 'calibrated', 'equivariant', 'frozen', "
    "'token');\n"
    "(c) every number together with its unit (for example '850 micron').\n"
    "Copy each term exactly as it appears in the idea: same letters, same word forms, same "
    "hyphens, at most {tw} words, at most {mt} terms, no term inside another. Do not list ordinary "
    "words or general nouns that have a plain synonym with the same meaning (build, measure, test, "
    "shrink, spread, scores, record, weak capabilities); list only what a careful reader would "
    "call a technical term.\n\n"
    'Return JSON: {{"field_terms": ["term", ...]}}'
)

SYSTEM = ("You restate research ideas in plain words, the way a student explains an idea to a "
          "classmate, keeping the meaning exactly. Respond as strict JSON.")


def rewrite_prompt(idea: str, terms: list[str], shared_plain: list[str], need: int, opening: str,
                   feedback: str | None, previous: str | None) -> str:
    term_list = "\n".join(f"- {t}" for t in terms) or "- (none)"
    text = (
        f"Research idea:\n\"{idea}\"\n\n"
        f"Field terms (each must appear in your text exactly as written, letter for letter):\n{term_list}\n\n"
        "Restate the idea in a student's plain voice.\n"
        "Rules:\n"
        "1. Keep every field term exactly. Any other word with a precise technical meaning "
        "(statistical, physical, mathematical, a unit, a number) also stays exactly as in the idea.\n"
        "2. Change only ordinary wording and sentence structure. Use common everyday words. Never "
        "replace a plain word with a rarer or fancier one ('hues' for 'colors', 'sleek' for "
        "'smooth', 'odds' for 'probability', 'matchups' for 'comparisons' are all wrong). If no "
        "equally plain word exists, keep the original word and change the sentence around it.\n"
        "3. Keep as they are the verbs that name a technical operation (" + ", ".join(KEEP_VERBS) + ") "
        "and keep every question the idea wants tested as a question ('test whether', 'measure how "
        "often'); never turn something to be tested into a statement that it is true.\n"
        "4. Say only what the idea says. Add no names, acronyms, numbers, examples, methods, steps, "
        "settings or details, and leave out nothing that matters.\n"
        f"5. Clear sentences of at most 25 words each (whole sentences, not fragments), 2 to 4 "
        f"sentences, at most {MAX_WORDS - 5} words in total. Do not repeat any run of 8 words from "
        "the idea outside the field terms. No first person (I, we, our). No dashes, slashes or symbols the idea does "
        "not use.\n"
        f"6. {opening}. Do not begin with Propose, Suggest or Develop.\n"
    )
    if need > 0:
        text += (f"7. These ordinary words of the idea also appear in the source paper: "
                 f"{', '.join(shared_plain)}. Replace or restructure away at least {need} of them "
                 "using plain everyday words with the same meaning; keep the rest, and keep any "
                 "word that has no same-meaning plain swap.\n")
    else:
        text += "7. Keep the idea's own ordinary words where a plain swap does not exist; reorder sentences freely.\n"
    if previous and feedback:
        text += f"\nYour previous restatement was:\n\"{previous}\"\n\nProblems: {feedback}\n"
    return text + '\nReturn JSON: {"idea": "the restated idea"}'


def _need(idea: str, src: str, terms: list[str]) -> tuple[list[str], int]:
    """Ordinary (non-term) idea words shared with the source, and how many to replace so that
    overlap falls to about the band's middle if each replaced word becomes a non-shared word."""
    term_words = {w for t in terms for w in _words(t)}
    plain = [w for w in shared_words(idea, src) if w not in term_words and stem(w) not in KEEP_STEMS]
    n_all = len(stems(idea))
    n_shared = round(overlap(idea, src) * n_all)
    target = 0.50
    need = 0
    while need < len(plain) and (n_shared - need) / max(1, n_all) > target:
        need += 1
    return plain, need


def feedback_for(att: dict, idea: str, src: str, terms: list[str]) -> str:
    d, notes = att["details"], []
    if "imported" in d:
        notes.append(f"These words are not in the idea, so they add or change content: {', '.join(d['imported'])}. "
                     "Remove them; use only the idea's own content, in plain words.")
    if "new_name" in d or "new_number" in d or "new_symbol" in d:
        notes.append("It adds names, numbers or symbols the idea does not have: "
                     f"{', '.join(d.get('new_name', []) + d.get('new_number', []) + d.get('new_symbol', []))}. Remove them.")
    if "dropped_number" in d:
        notes.append(f"It drops these numbers of the idea: {', '.join(d['dropped_number'])}. Keep them exactly.")
    if "missing_term" in d:
        notes.append(f"These field terms are missing or altered: {'; '.join(d['missing_term'])}. "
                     "Copy each one exactly as written in the list.")
    if "copied" in d:
        notes.append(f"It copies these runs of the paper's wording: {'; '.join(d['copied'])}. Restructure them.")
    if "near_copy" in d:
        notes.append(f"It repeats these runs of the idea word for word: {'; '.join(d['near_copy'])}. "
                     "Say them in a different order or with other plain words (field terms stay).")
    if "first_person" in d:
        notes.append("Do not use first person.")
    if "bad_opening" in d:
        notes.append("Do not begin with Propose, Suggest or Develop.")
    if "long_sentence" in d:
        notes.append(f"A sentence has {max(d['long_sentence'])} words; split it so each has at most 25.")
    if "too_long" in d:
        notes.append(f"It is {att['words']} words; keep it under {MAX_WORDS - 5}.")
    if att["overlap"] > BAND[1]:
        term_words = {w for t in terms for w in _words(t)}
        outside = [w for w in att["shared"] if w not in term_words]
        n_all, n_shared = att["n_content"], round(att["overlap"] * att["n_content"])
        need = max(1, n_shared - int(BAND[1] * n_all))
        notes.append(f"It still shares too many words with the paper ({att['overlap']:.0%}; aim for "
                     f"{BAND[0]:.0%}-{BAND[1]:.0%}). Replace at least {need} of these ordinary shared "
                     f"words with plain everyday words or restructure around them: {', '.join(outside) or 'none'}. "
                     "Keep the field terms.")
    elif att["overlap"] < BAND[0]:
        term_words = {w for t in terms for w in _words(t)}
        plain = [w for w in shared_words(idea, src) if w not in term_words and w not in att["shared"]]
        notes.append(f"It moved too far from the idea's wording ({att['overlap']:.0%}; aim for "
                     f"{BAND[0]:.0%}-{BAND[1]:.0%}). Put back some of the idea's own words: {', '.join(plain[:8]) or 'any'}.")
    return " ".join(notes)


JUDGE_SYSTEM = "You check restatements of research ideas with care. Respond as strict JSON."

JUDGE = (
    "Original research idea:\n\"{idea}\"\n\n"
    "A restatement of it:\n\"{para}\"\n\n"
    "Compare the restatement with the original only.\n"
    "1. same_problem: does it address the same problem?\n"
    "2. same_approach: does it propose the same core approach?\n"
    "3. added_details: list every piece of content in the restatement that the original does not "
    "state or directly imply: a name, acronym, number, unit, method, step, condition, example, "
    "claim, or a term more specific than the original's. Plain rewording is not an added detail.\n"
    "4. changed_meaning: list every place where a reader in the field would now understand a "
    "different or less precise technical thing: a word with a precise meaning (statistical, "
    "physical, mathematical, a unit or quantity, a defined method, role or task) replaced by one "
    "with a different or looser meaning (for example censoring -> truncation, probability -> "
    "odds, micron -> millimetre, trainer -> teacher), a technical qualifier dropped (pretrained, "
    "controlled, exactly), or a claim's strength, direction or scope changed. Ordinary words "
    "swapped for plain synonyms with the same meaning in context are NOT changes (evaluate -> "
    "test, stop -> prevent, rules -> guidelines, build -> create). Give each as "
    "'original -> restatement'.\n"
    "5. stilted: list words that are rarer, fancier or odd in context, which a student would "
    "not naturally write (for example colors -> hues, comparisons -> matchups, deadlock -> "
    "stalemate, changing -> fickle, gain -> profit). Common synonyms (stop / prevent, look / "
    "check, read / access) are fine.\n\n"
    'Return JSON: {{"same_problem": true|false, "same_approach": true|false, "added_details": [...], '
    '"changed_meaning": [...], "stilted": [...], "note": "one short sentence"}}'
)


def _as_bool(v) -> bool:
    return v is True or str(v).strip().lower() == "true"


def _as_list(v) -> list[str]:
    if isinstance(v, list):
        return [str(x) for x in v if str(x).strip() and str(x).strip().lower() not in ("none", "n/a")]
    return [str(v)] if v and str(v).strip().lower() not in ("none", "n/a", "false", "[]") else []


def judge(idea: str, para: str) -> dict:
    _check_budget()
    client = LLMClient(model=JUDGE_MODEL, on_usage=_usage("judge"))
    out = client.chat_json(JUDGE_SYSTEM, JUDGE.format(idea=idea, para=para), temperature=0.0,
                           required_keys=["same_problem", "same_approach"])
    j = {"same_problem": _as_bool(out.get("same_problem")),
         "same_approach": _as_bool(out.get("same_approach")),
         "added_details": _as_list(out.get("added_details")),
         "changed_meaning": _as_list(out.get("changed_meaning")),
         "stilted": _as_list(out.get("stilted")),
         "note": str(out.get("note", ""))[:300]}
    j["fails"] = ([] if j["same_problem"] else ["judge_problem"]) + \
                 ([] if j["same_approach"] else ["judge_approach"]) + \
                 (["judge_added"] if j["added_details"] else []) + \
                 (["judge_meaning"] if j["changed_meaning"] else []) + \
                 (["judge_stilted"] if j["stilted"] else [])
    j["pass"] = not j["fails"]
    return j


def judge_feedback(j: dict) -> str:
    notes = []
    if not j["same_problem"] or not j["same_approach"]:
        notes.append(f"A reviewer says it no longer states the same problem and approach: {j['note']}")
    if j["added_details"]:
        notes.append(f"A reviewer found added content the idea lacks: {'; '.join(j['added_details'])}. Remove it.")
    if j["changed_meaning"]:
        notes.append(f"A reviewer found changed technical meaning: {'; '.join(j['changed_meaning'])}. "
                     "Use the idea's exact technical words there.")
    if j["stilted"]:
        notes.append(f"A reviewer found fancy or odd word swaps: {'; '.join(j['stilted'])}. Use plain "
                     "everyday words or keep the idea's word.")
    return " ".join(notes)


def extract_terms(idea: str) -> tuple[list[str], list[str]]:
    """Field terms from the original idea; returns (kept, rejected as not verbatim / too long)."""
    _check_budget()
    client = LLMClient(model=JUDGE_MODEL, on_usage=_usage("terms"))
    out = client.chat_json(TERMS_SYSTEM, TERMS_PROMPT.format(idea=idea, tw=TERM_WORDS, mt=MAX_TERMS),
                           temperature=0.0, required_keys=["field_terms"])
    raw = out.get("field_terms") if isinstance(out.get("field_terms"), list) else []
    kept, rejected = [], []
    for t in (str(x).strip().strip(".,;:\"'") for x in raw):
        if not t:
            continue
        if term_present(t, idea) and len(_words(t)) <= TERM_WORDS:
            kept.append(t)
        else:
            rejected.append(t)
    # No term inside another (keep the longer), no duplicates.
    kept = sorted(set(kept), key=lambda t: -len(t))
    final = []
    for t in kept:
        if not any(term_present(t, f) for f in final):
            final.append(t)
    order = {t: _norm(idea).find(_norm(t)) for t in final}
    return sorted(final, key=lambda t: order[t])[:MAX_TERMS], rejected


def _rank(att: dict) -> tuple:
    dist = max(BAND[0] - att["overlap"], att["overlap"] - BAND[1], 0.0)
    return (len(att["fails"]), dist)


def rewrite_round(client, paper, idea, terms, opening, feedback, previous, attempts) -> dict:
    src = source_text(paper)
    plain, need = _need(idea, src, terms)
    text, fb = previous, feedback
    round_atts = []
    for attempt in range(1 + RETRIES):
        _check_budget()
        out = client.chat_json(SYSTEM, rewrite_prompt(idea, terms, plain, need, opening, fb, text),
                               temperature=0.7 if (attempt == 0 and not previous) else 0.5,
                               required_keys=["idea"])
        text = " ".join(str(out.get("idea") or "").split())
        att = check(text, idea, paper, terms)
        round_atts.append(att)
        attempts.append(att)
        # Chasing the band with many retries pushed the rewriter into meaning-changing swaps in a
        # pilot, so one band retry at most; the hard checks get all retries.
        if not att["fails"] and (not att["soft"] or attempt >= 1):
            break
        fb = feedback_for(att, idea, src, terms)
    return min(reversed(round_atts), key=_rank)


def build_one(paper: dict, idea: str, index: int) -> dict:
    terms, rejected = extract_terms(idea)
    opening = OPENINGS[index % len(OPENINGS)]
    client = LLMClient(model=REWRITE_MODEL, on_usage=_usage("main"))
    attempts, judges = [], []
    best, fb, prev = None, None, None
    for rnd in range(JUDGE_ROUNDS):
        cand = rewrite_round(client, paper, idea, terms, opening, fb, prev, attempts)
        if cand["fails"]:
            if best is None:
                best = cand
            break  # no attempt passed the programmatic checks; nothing to judge
        j = judge(idea, cand["idea"])
        j["round"] = rnd
        judges.append(j)
        best = {**cand, "judge": j}
        if j["pass"]:
            break
        fb, prev = judge_feedback(j), cand["idea"]
    j = best.get("judge")
    keep = not best["fails"] and bool(j and j["pass"])
    reasons = best["fails"] if best["fails"] else (j["fails"] if j else [])
    return {
        "arxiv_id": paper["arxiv_id"],
        "idea_en": idea,
        "idea_paraphrase": best["idea"],
        "overlap_en": round(overlap(idea, source_text(paper)), 4),
        "overlap_paraphrase": best["overlap"],
        "field_terms": terms,
        "terms_rejected": rejected,
        "shared": best["shared"],
        "words": best["words"],
        "fails": best["fails"],
        "details": best["details"],
        "in_band": BAND[0] <= best["overlap"] <= BAND[1],
        "opening_hint": opening,
        "n_attempts": len(attempts),
        "attempts": attempts,
        "judges": judges,
        "judge": j,
        "keep": keep,
        "drop_reasons": [] if keep else reasons,
    }


# ---------------------------------------------------------------- report

def report(allr: list[dict], papers: dict, seed: int = 7) -> None:
    print(f"\nimport allowlist ({len(ALLOW_IMPORT)} words): {' '.join(ALLOW_IMPORT)}")
    kept = [r for r in allr if r["keep"]]
    kb = [r for r in kept if r["in_band"]]
    print(f"\n{len(allr)} items; kept {len(kept)} (programmatic checks + judge); kept and in "
          f"{BAND[0]:.0%}-{BAND[1]:.0%}: {len(kb)}; all items in band: {sum(r['in_band'] for r in allr)}")
    for name, rows in (("kept", kept), ("kept+in_band", kb)):
        s = summary(per_item({r["arxiv_id"]: r["idea_paraphrase"] for r in rows}, papers))
        if s.get("n"):
            print(f"  overlap with source, {name} (n={s['n']}): mean {s['source_mean']:.1%} median "
                  f"{s['source_median']:.1%} min {s['source_min']:.1%} max {s['source_max']:.1%}; "
                  f"same items' English {statistics.mean(r['overlap_en'] for r in rows):.1%}; "
                  f"random abstracts {s['random_mean']:.1%}")
    print("\ndrop reasons (final candidate of each dropped item; an item can have several):")
    for k, v in Counter(x for r in allr for x in r["drop_reasons"]).most_common():
        print(f"  {k:<16} {v}")
    print("programmatic failures over all attempts (attempts with that failure):")
    atts = [a for r in allr for a in r["attempts"]]
    for k, v in Counter(x for a in atts for x in a["fails"] + a["soft"]).most_common():
        print(f"  {k:<16} {v} of {len(atts)}")
    js = [j for r in allr for j in r["judges"]]
    print(f"judge calls {len(js)}: " + ", ".join(f"{k} {v}" for k, v in
                                                 Counter(x for j in js for x in j["fails"]).most_common())
          + f"; passed {sum(j['pass'] for j in js)}")
    nt = sum(len(r["field_terms"]) for r in allr)
    print(f"\nfield terms: {nt} declared (all verbatim in the original idea by construction), "
          f"{sum(1 for r in allr for t in r['field_terms'] if term_present(t, r['idea_paraphrase']))} "
          f"verbatim in the final paraphrase; in kept items {sum(len(r['field_terms']) for r in kept)} declared, "
          f"{sum(1 for r in kept for t in r['field_terms'] if term_present(t, r['idea_paraphrase']))} verbatim; "
          f"proposed but not verbatim in the idea (dropped): {sum(len(r['terms_rejected']) for r in allr)}")
    print(f"kept items with any imported word: {sum(1 for r in kept if r['details'].get('imported'))}; "
          f"first words of kept: {Counter(r['idea_paraphrase'].split()[0] for r in kept).most_common(8)}")
    print(f"kept: words mean {statistics.mean(r['words'] for r in kept) if kept else 0:.1f}, "
          f"attempts mean {statistics.mean(r['n_attempts'] for r in allr):.2f}")
    rng = random.Random(seed)
    print("\n8 random kept examples:")
    for r in rng.sample(kept, min(8, len(kept))):
        print(f"\n[{r['arxiv_id']}] overlap {r['overlap_en']:.0%} -> {r['overlap_paraphrase']:.0%}  terms: {r['field_terms']}")
        print(f"  ORIGINAL:   {r['idea_en']}")
        print(f"  PARAPHRASE: {r['idea_paraphrase']}")


def main():
    global BUDGET
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--force", action="store_true", help="rebuild items already in the output")
    ap.add_argument("--report", action="store_true", help="only print the report for the output file")
    ap.add_argument("--budget", type=float, default=BUDGET)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    BUDGET = args.budget
    out = Path(args.out)
    papers = {json.loads(l)["arxiv_id"]: json.loads(l) for l in (DATA / "papers.jsonl").open()}
    ideas = [json.loads(l) for l in (DATA / "ideas.jsonl").open()]
    test = [r for r in ideas if papers[r["arxiv_id"]]["split"] == "test"]
    index = {r["arxiv_id"]: i for i, r in enumerate(test)}
    if args.report:
        report([json.loads(l) for l in out.open()], papers)
        return
    todo = test[: args.limit] if args.limit else test
    done = {}
    if out.exists() and not args.force:
        done = {json.loads(l)["arxiv_id"]: json.loads(l) for l in out.open()}
    todo = [r for r in todo if r["arxiv_id"] not in done]
    print(f"{len(todo)} to build, {len(done)} already in {out}; judge/terms model {JUDGE_MODEL}, "
          f"rewriter {REWRITE_MODEL}; budget ${BUDGET}", flush=True)
    rows = dict(done)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(build_one, papers[r["arxiv_id"]], r["idea_en"], index[r["arxiv_id"]]): r["arxiv_id"]
                for r in todo}
        for i, f in enumerate(futs, 1):
            try:
                rows[futs[f]] = f.result()
            except Exception as exc:
                print("FAILED", futs[f], repr(exc)[:200], flush=True)
                continue
            if i % 10 == 0 or i == len(futs):
                print(f"{i}/{len(futs)}  tokens {_tokens}  ~${cost(_tokens):.3f}", flush=True)
    order = [r["arxiv_id"] for r in test if r["arxiv_id"] in rows]
    tmp = out.with_suffix(".jsonl.tmp")
    tmp.write_text("".join(json.dumps(rows[k], ensure_ascii=False) + "\n" for k in order))
    os.replace(tmp, out)
    report([rows[k] for k in order], papers)
    print(f"\nthis run: tokens {_tokens}, about ${cost(_tokens):.3f}")


if __name__ == "__main__":
    main()
