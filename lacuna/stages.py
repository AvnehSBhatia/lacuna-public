"""Stage logic: subtopic interpretation, paper cards, 10x10 ideation, clustering, ranking.

Every stage function is pure with respect to the run: it takes inputs, calls the
LLM or embedder, and returns data. The orchestrator persists artifacts.
"""

import json
import re

import numpy as np

from . import embedder
from .arxiv_client import Paper
from .config import CLUSTER_EPS, CLUSTER_MIN_SAMPLES, PROPOSAL_REVIEW, REVIEW_MODEL
from .llm import LLMClient, LLMError, english_only


def _review_client(fallback: LLMClient) -> LLMClient:
    """Client for reviewer-role passes: REVIEW_MODEL when configured, else the caller's.

    The reviewer's job is catching subtle errors (arithmetic, tautologies), so it
    warrants a reasoning deployment even when the drafting model runs fast.
    Falls back silently if the review deployment can't be constructed.
    """
    if not REVIEW_MODEL or REVIEW_MODEL == fallback.model:
        return fallback
    # One reviewer client per run client (not a process-wide singleton), so
    # its token usage is attributed to the same run as the drafting calls.
    peer = getattr(fallback, "_review_peer", None)
    if peer is None:
        try:
            peer = LLMClient(model=REVIEW_MODEL, on_usage=getattr(fallback, "on_usage", None))
        except LLMError:
            return fallback
        fallback._review_peer = peer
    peer.output_language = getattr(fallback, "output_language", None)
    return peer


LENSES = [
    ("Continuation", "Extend this paper's work one step further. What is the obvious-but-unbuilt next experiment?"),
    ("Limitation attack", "Pick a concrete stated weakness and design a project that fixes it."),
    ("Architecture change", "Swap or improve one component of their method. What would you replace and why?"),
    ("Combination", "Merge this paper's technique with a different technique to unlock something neither can do alone."),
    ("Cross-domain transfer", "Import an idea, dataset type, or training trick from another field into this paper's problem."),
    ("Generalization", "Test their approach in a new setting where it should be stressed: new scale, modality, or population."),
    ("Efficiency", "Cut the compute, data, or latency cost of their method by a meaningful factor."),
    ("Physics / domain constraints", "Add domain structure (physical laws, symmetries, constraints) the paper ignores."),
    ("Benchmark / testing idea", "Design an evaluation, dataset, or benchmark that exposes what current methods hide."),
    ("Contrarian", "Identify an assumption everyone in this line of work accepts and challenge it experimentally."),
]


def _paper_block(paper: Paper, max_abstract: int = 800) -> str:
    authors = ", ".join(paper.authors[:3]) + (" et al." if len(paper.authors) > 3 else "")
    abstract = paper.abstract[:max_abstract]
    return f"[{paper.arxiv_id}] {paper.title}\nAuthors: {authors}\nAbstract: {abstract}"


_EN_FUNCTION_WORDS = frozenset(
    "the a an of and or to in on for with by from at as is are be how what why which can using use "
    "do does that this these those it its into about between my i we our".split()
)


def _looks_english(text: str) -> bool:
    """Cheap guard for the no-call path: short keyword phrases ("diffusion airfoil
    design") and sentences with English function words count as English."""
    words = re.findall(r"[a-zA-Z']+", text.lower())
    hits = sum(w in _EN_FUNCTION_WORDS for w in words)
    foreign = sum(w in _NON_EN_HINTS for w in words)
    if len(words) <= 4:
        # Too short to judge: English keyword phrases ("batteries and ML", "airfoil design")
        # skip the call only when every word is plain English-looking; anything with a
        # foreign function word or no English function word and 3+ words costs one call.
        return foreign == 0 and (hits > 0 or len(words) <= 2 or all(w.endswith(("s", "ing", "ion", "ics", "al", "er")) or len(w) <= 3 for w in words))
    return hits / len(words) >= 0.12 and foreign < 2


# Frequent function words of languages often typed without accents.
_NON_EN_HINTS = frozenset(
    "el la los las de del que y en para con por una uno como sobre "  # Spanish
    "yang dan untuk dengan dari pada dalam adalah ini itu "  # Indonesian / Malay
    "ki ka ke hai mein aur se ko par kaise kya "  # romanized Hindi
    "le les des du et pour avec dans sur est une "  # French
    "der das und mit fur von zu ist ein eine "  # German
    "os um uma com em na da "  # Portuguese (words that are not also English)
    .split()
)


def detect_language(client: LLMClient, text: str) -> tuple[str, str]:
    """(English name of the language `text` is in, an English rendering of it).

    ASCII text that reads as English (enough common English function words) is
    taken as English without a call. Anything else, including unaccented Spanish,
    Indonesian or romanized Hindi, costs one small call, which also yields the
    English version that retrieval searches with (arXiv and OpenAlex index English).
    """
    if all(ord(ch) < 128 for ch in text) and _looks_english(text):
        return "English", text
    try:
        with english_only():
            out = client.chat_json(
                "You identify languages and translate research questions. Respond as strict JSON.",
                f"Text: \"{text[:600]}\"\n\nGive the English name of the language it is written in "
                '(with the script if it matters, e.g. "Chinese (Simplified)"), and a faithful English '
                "translation that keeps its technical terms.\n\n"
                'Return JSON: {"language": "...", "english": "..."}',
                temperature=0.0, required_keys=["language", "english"],
            )
        lang = str(out.get("language") or "English").strip()[:40] or "English"
        return lang, str(out.get("english") or text).strip()
    except LLMError:
        return "English", text


def interpret_subtopics(client: LLMClient, idea: str, level: str | None = None) -> list[str]:
    system = (
        "You are a research advisor turning a researcher's interest into arXiv "
        "search angles. Respond as strict JSON."
    )
    user = (
        f"Research interest: \"{idea}\"\n"
        f"Researcher level: {level or 'undergraduate'}\n\n"
        "Break this into 4-6 distinct search angles for THIS interest, not a "
        "syllabus of the surrounding field. Each angle is 2-6 words naming a "
        "specific method, dataset type, population, mechanism, or constraint "
        "someone would actually type into arXiv.\n\n"
        "Rules:\n"
        "- Honor distinctive nouns in the interest (named methods, places, "
        "populations, product constraints). When the interest has any, at least "
        "half the angles must contain one of those nouns.\n"
        "- Do NOT emit sibling subfields of a broad discipline (do not turn "
        "\"economics\" into Micro / Macro / Labor / Game Theory). Pick 4 concrete "
        "problem-shaped angles inside the interest instead.\n"
        "- Do NOT emit process or meta chips: validation, implementation "
        "strategies, data-collection challenges, \"identify a prior project\", "
        "\"analyze existing methodology\".\n"
        "- Prefer dropping a weak angle over padding. 4 excellent angles beat "
        "8 textbook headings.\n"
        "- Adapt scope to the level: for high school, favor observable/public-data "
        "questions and explainable methods; for undergraduate, favor reproducible "
        "extensions; for advanced, include a technically discriminating frontier. "
        "Do not dumb down the topic or choose inaccessible data merely to sound advanced.\n"
        "- If the interest already names a technique plus a domain, the angles "
        "are variants of THAT pairing, not a tour of the domain.\n"
        "- Write the angles in English even if the interest is in another language.\n\n"
        'Return JSON: {"subtopics": ["...", "..."]}'
    )
    with english_only():  # the angles are arXiv queries, whatever language the interest is in
        out = client.chat_json(system, user, temperature=0.4, required_keys=["subtopics"])
    subs = [s.strip() for s in out.get("subtopics", []) if isinstance(s, str) and s.strip()]
    return subs[:6] if subs else [idea.strip()[:60]]


def screen_papers(
    client: LLMClient, idea: str, papers: list[Paper]
) -> tuple[list[Paper], list[Paper]]:
    """LLM relevance screen over candidate papers. Returns (kept, dropped).

    The embedding filter catches most keyword impostors, but short jargon-heavy
    titles from unrelated fields (numerics papers, shared technical terms) can
    still embed close enough to slip through. Fails open: any LLM or parse
    problem keeps the full list. Rejecting every paper is a legal verdict here
    (small refill batches can be all impostors); callers screening a primary
    selection should treat an empty `kept` as a broken screen and ignore it.
    """
    if not papers:
        return [], []
    system = (
        "You screen a shortlist of arXiv papers that will seed research ideation "
        "around an idea. The shortlist is deliberately DIVERSE: papers about the "
        "idea's application domain without its core technique, papers about the "
        "technique in a nearby domain, and adjacent methods are all valuable — "
        "keep them. Flag ONLY keyword impostors: papers from a genuinely different "
        "research field or problem that matched because a word is shared across "
        "fields (e.g. 'diffusion' as a PDE/population term vs. generative diffusion "
        "models, 'lithium' in astronomy vs. batteries). When unsure, keep. "
        "Respond as strict JSON."
    )
    listing = "\n".join(
        f"[{i}] {p.title}\n    {p.abstract[:300]}" for i, p in enumerate(papers)
    )
    user = (
        f'Research idea: "{idea}"\n\n'
        f"Candidate papers:\n{listing}\n\n"
        "Which candidates are keyword impostors from an unrelated field or problem? "
        "An empty list means none are.\n"
        'Return JSON: {"irrelevant": [{"index": <int>, "reason": "<short reason>"}]}'
    )
    try:
        out = client.chat_json(system, user, temperature=0.1)
        bad = {
            int(entry["index"])
            for entry in out.get("irrelevant", [])
            if isinstance(entry, dict) and 0 <= int(entry.get("index", -1)) < len(papers)
        }
    except (LLMError, TypeError, ValueError, KeyError):
        return list(papers), []
    kept = [p for i, p in enumerate(papers) if i not in bad]
    dropped = [p for i, p in enumerate(papers) if i in bad]
    return kept, dropped


def build_paper_card(client: LLMClient, paper: Paper) -> dict:
    system = (
        "You write scannable summaries of ML/science papers for students deciding "
        "what to research. Be concrete and honest; never invent results. Respond as strict JSON."
    )
    user = (
        f"Paper:\n{_paper_block(paper)}\n\n"
        "Produce a card with exactly these fields:\n"
        "- basic_idea: plain-language explanation of what the paper does (2-3 sentences)\n"
        "- what_they_built: the concrete artifact/system/result\n"
        "- why_it_matters: significance without hype\n"
        "- weaknesses: 1-2 genuine limitations, ideally ones the authors themselves state\n"
        "- directions_preview: one sentence on the most promising open direction\n\n"
        'Return JSON: {"basic_idea": "...", "what_they_built": "...", '
        '"why_it_matters": "...", "weaknesses": ["..."], "directions_preview": "..."}'
    )
    out = client.chat_json(
        system, user, temperature=0.3,
        required_keys=["basic_idea", "what_they_built", "why_it_matters", "directions_preview"],
    )
    out["arxiv_id"] = paper.arxiv_id
    return out


def generate_ideas_for_paper(
    client: LLMClient,
    paper: Paper,
    batch_lenses: list[tuple[str, str]],
    steering: str | None = None,
    temperature: float = 0.75,
    exclude_summaries: list[str] | None = None,
    research_question: str | None = None,
    level: str | None = None,
) -> list[dict]:
    lens_text = "\n".join(
        f"{i + 1}. {name}: {instruction}" for i, (name, instruction) in enumerate(batch_lenses)
    )
    steer = (
        f"\n\nThe researcher added this guidance - honor it when relevant:\n\"{steering}\"\n"
        if steering
        else ""
    )
    exclude = ""
    if exclude_summaries:
        listed = "\n".join(f"- {s}" for s in exclude_summaries)
        exclude = (
            "\n\nDo NOT repeat or trivially rephrase these already-generated ideas "
            f"for this paper:\n{listed}"
        )
    anchor = (
        "Ground each idea in the paper's own text: prefer building on its stated limitations, "
        "future-work remarks, or explicit assumptions over generic improvements."
    )
    question = ""
    if research_question:
        question = (
            f"\n\nThe researcher's original question: \"{research_question}\"\n"
            "Every idea must directly advance THAT question. The paper is raw material for the "
            "question, not the other way round: an idea that extends the paper but abandons the "
            "question's distinctive concepts (a named technique, representation, or target "
            "domain the researcher specified) is wrong, even if interesting. When the paper is "
            "from an adjacent area, the idea must say how its method transfers INTO the "
            "question's stated technique and domain. At least half of this batch must use the "
            "question's distinctive concepts explicitly. Do not generate ideas that abandon the user's specific concepts; keep them central."
        )
    budget = ""
    if level:
        profile = LEVEL_PROFILES.get(level, LEVEL_PROFILES["undergraduate"])
        budget = (
            f"\n\nStudent level / budget: {profile}\n"
            "Each idea must already be a project this student could finish: name a public "
            "dataset or data property obtainable this month without a lengthy access approval "
            "(no UK Biobank / hospital EHR / unreleased weights as a load-bearing dependency); "
            "a numeric outcome that could prove the idea wrong; a method that fits THIS paper's "
            "task (not 'because it is novel'); an evaluation split independent of the training "
            "signal; and a first week that does not wait on a stranger's approval. Prefer a "
            "small finishable extension over population-scale or cluster-scale plans. The "
            "proposal gates will shrink anything that fails these — do not generate that shape."
        )

    system = (
        "You are a research ideation engine generating concrete, buildable project ideas. "
        "Ideas must be specific enough that a student could start next week. "
        "Each idea must target the SAME task the source paper actually addresses - do not "
        "quietly swap it for an adjacent task (e.g. diagnostics vs forecasting are different "
        "problems with different labels). "
        "Write summary in plain, layman's language: a smart reader outside this subfield, with "
        "no background in the paper's methods, should understand what would be built and why on "
        "one read, with no lookups. Every method name, model type, or acronym must be immediately "
        "followed by a short plain-English gloss in parentheses the first time it appears - never "
        "drop a bare technical term and move on. For example, instead of \"fine-tune a VAE on "
        "SDF encodings to reduce mode collapse\", write \"fine-tune a VAE (a model that learns a "
        "compressed representation of shapes it can then generate variations of) on SDF encodings "
        "(a way of representing a shape's outline as distances) to stop it from producing the "
        "same few shapes over and over\". Do this for EVERY technical term, not just one. Keep "
        "dataset names, paper-specific terms, and numbers exact - gloss them, don't drop them. "
        "Never sacrifice technical precision for plainness - the idea must stay specific enough "
        "to build; it should just also be readable by someone outside the field. "
        "Never invent papers or citations. Respond as strict JSON."
    )
    user = (
        f"Source paper:\n{_paper_block(paper)}\n\n"
        f"Generate {len(batch_lenses)} research ideas through these lenses:\n{lens_text}\n"
        f"{anchor}{question}{steer}{exclude}{budget}\n"
        "If an idea depends on datasets, name only real public datasets that plausibly contain "
        "the labels/measurements the paper's task needs; if unsure, describe the required data "
        "properties instead of naming a dataset.\n"
        "Each idea needs: summary (1-2 sentences, specific, in plain layman's language with "
        "parenthetical glosses per above - it will run longer than a jargon version, that's "
        "expected), lens (the lens name), "
        "difficulty (1-5), compute (low/medium/high), novelty_estimate (low/medium/high), "
        "grounding (short quote or paraphrase from the paper that anchors it).\n\n"
        'Return JSON: {"ideas": [{"summary": "...", "lens": "...", "difficulty": 3, '
        '"compute": "medium", "novelty_estimate": "high", "grounding": "..."}]}'
    )
    out = client.chat_json(system, user, temperature=temperature, required_keys=["ideas"])
    ideas = []
    for item in out.get("ideas", []):
        if not isinstance(item, dict) or not item.get("summary"):
            continue
        ideas.append(
            {
                "summary": str(item["summary"])[:600],
                "lens": str(item.get("lens", "")),
                "difficulty": _clamp_int(item.get("difficulty"), 1, 5),
                "compute": _clamp_enum(item.get("compute"), ("low", "medium", "high"), "medium"),
                "novelty_estimate": _clamp_enum(
                    item.get("novelty_estimate"), ("low", "medium", "high"), "medium"
                ),
                "grounding": str(item.get("grounding", ""))[:300],
                "source_paper_id": paper.arxiv_id,
                "source_paper_title": paper.title,
            }
        )
    return ideas


def _clamp_int(value, lo: int, hi: int) -> int:
    try:
        v = int(value)
    except (TypeError, ValueError):
        return (lo + hi) // 2
    return max(lo, min(hi, v))


def _clamp_enum(value, allowed: tuple[str, ...], default: str) -> str:
    """Snap a model-emitted label onto its enum; smaller models embellish
    ('medium-to-high', 'Low (CPU only)') and downstream code compares exactly."""
    raw = str(value or "").strip().lower()
    for a in allowed:
        if raw.startswith(a):
            return a
    return default


def cluster_ideas(ideas: list[dict]) -> tuple[list[int], int]:
    """Cluster idea embeddings; returns labels (-1 for noise) and count of clusters."""
    texts = [_idea_text(i) for i in ideas]
    matrix = embedder.encode(texts)
    labels = _dbscan(matrix, eps=CLUSTER_EPS, min_samples=CLUSTER_MIN_SAMPLES)
    n_clusters = len(set(labels) - {-1})
    return labels.tolist(), n_clusters


def _idea_text(idea: dict) -> str:
    parts = [idea["summary"], idea.get("lens", ""), idea.get("grounding", "")]
    return ". ".join(p for p in parts if p)


def _dbscan(matrix: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    """Minimal DBSCAN over precomputed cosine distances. Pure numpy — the
    radius lookup sklearn used to do is a row-wise threshold, and sklearn
    can't ship in the serverless bundle."""
    dist = 1.0 - (matrix @ matrix.T)
    np.fill_diagonal(dist, np.inf)  # a point is not its own neighbor
    neighbors = [np.where(row <= eps)[0] for row in dist]

    labels = np.full(len(matrix), -1, dtype=int)
    cluster_id = 0
    for i in range(len(matrix)):
        if labels[i] != -1 or len(neighbors[i]) + 1 < min_samples:
            continue
        labels[i] = cluster_id
        queue = [j for j in neighbors[i]]
        while queue:
            j = queue.pop()
            if labels[j] == -1:
                labels[j] = cluster_id
                if len(neighbors[j]) + 1 >= min_samples:
                    queue.extend(neighbors[j])
        cluster_id += 1
    return labels


def rank_opportunities(
    client: LLMClient,
    clusters: list[dict],
    goal: str | None = None,
    research_question: str | None = None,
) -> list[dict]:
    """Score clusters 0-100 on six factors; returns clusters sorted by total score."""
    listing = []
    for c in clusters:
        member_lines = "\n".join(f"  - ({m['lens']}) {m['summary']}" for m in c["members"])
        sources = ", ".join(sorted({m["source_paper_title"] for m in c["members"]}))
        listing.append(f"Cluster {c['label']} ({c['size']} ideas)\n{member_lines}\nPapers: {sources}")

    goal_line = f"\nThe researcher's stated goal is: {goal}. Weight that factor slightly higher." if goal else ""
    question_line = (
        f"\nThe researcher's original question: \"{research_question}\". question_fit measures how "
        "directly a cluster's ideas serve THIS question, using its distinctive concepts (named "
        "techniques, representations, target domain) — a cluster of generically-good ideas that "
        "drops those concepts scores LOW on question_fit."
        if research_question else ""
    )

    system = (
        "You score research opportunity clusters for a tool that helps students pick projects. "
        "Be discriminating: most clusters should land between 40 and 80, reserve 90+ for "
        "genuinely exciting convergence. Respond as strict JSON."
    )
    user = (
        "Below are clusters of independently-generated research ideas. For each cluster, score "
        "0-100 on: convergence (do multiple papers point the same way?), diversity (do those "
        "papers use different methods?), novelty_potential, specificity, feasibility, impact, "
        "question_fit (see above; 50 if no question given)."
        f"{goal_line}{question_line}\n\n{chr(10).join(listing)}\n\n"
        'Return JSON: {"scores": [{"label": <cluster label>, "convergence": 0-100, '
        '"diversity": 0-100, "novelty_potential": 0-100, "specificity": 0-100, '
        '"feasibility": 0-100, "impact": 0-100, "question_fit": 0-100}]}. Include every cluster.'
    )
    out = client.chat_json(system, user, temperature=0.2, required_keys=["scores"])

    by_label = {s.get("label"): s for s in out.get("scores", []) if isinstance(s, dict)}
    factors = ("convergence", "diversity", "novelty_potential", "specificity", "feasibility",
               "impact", "question_fit")
    # question_fit is double-weighted: an idea that abandons the researcher's
    # stated concepts must not outrank one that serves them.
    weights = {"question_fit": 2.0}
    wsum = sum(weights.get(f, 1.0) for f in factors)
    max_size = max((c["size"] for c in clusters), default=1) or 1
    n_papers = len({m.get("source_paper_id") for c in clusters for m in c["members"]} or {1})
    scored = []
    for c in clusters:
        s = by_label.get(c["label"], {})
        vals = {f: _clamp_int(s.get(f), 0, 100) for f in factors}
        llm_avg = sum(v * weights.get(f, 1.0) for f, v in vals.items()) / wsum
        # Structural signals break LLM score ties: cluster size (independent
        # convergence) and distinct source papers (diversity of origin).
        size_sig = 100.0 * c["size"] / max_size
        src_count = len({m.get("source_paper_id") for m in c["members"]})
        src_sig = 100.0 * src_count / max(1, n_papers)
        total = round(0.7 * llm_avg + 0.2 * size_sig + 0.1 * src_sig, 1)
        scored.append({**c, "scores": vals, "opportunity_score": total})
    scored.sort(key=lambda x: x["opportunity_score"], reverse=True)
    for rank, c in enumerate(scored):
        c["rank"] = rank + 1
    return scored


def explain_convergence(client: LLMClient, cluster: dict) -> str:
    members = "\n".join(f"- ({m['lens']}) {m['summary']}" for m in cluster["members"][:12])
    sources = "\n".join(f"- {t}" for t in sorted({m["source_paper_title"] for m in cluster["members"]}))
    system = (
        "You explain research trends crisply to students. Ground every claim in the listed "
        "ideas and papers; do not invent additional context."
    )
    user = (
        f"These {cluster['size']} ideas were generated independently from different papers "
        f"and clustered together:\n{members}\n\nThey came from these papers:\n{sources}\n\n"
        "In 3-4 sentences: why did independent analysis of different papers converge here? "
        "What does the convergence signal? Do not claim more independence than the evidence shows."
    )
    return client.chat(system, user, temperature=0.4, max_tokens=350)


def _truncate(text, limit: int) -> str:
    """Cap length without cutting mid-word; these strings are rendered verbatim."""
    text = str(text)
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0]
    return (cut or text[:limit]) + "…"


def deep_dive(
    client: LLMClient,
    idea_text: str,
    extra_queries: list[str] | None = None,
    source_paper: "Paper | None" = None,
) -> dict:
    """Stage 7: decompose the idea into search queries, retrieve, then assess novelty.

    When the idea was generated from a known source paper, that paper is passed
    in: it is expected to be the closest work, and the assessment must state
    what the idea adds beyond it.
    """
    from . import prior_work

    # Queries are written in English whatever language the idea is in, and the
    # pool merges arXiv with OpenAlex (journals and conferences arXiv lacks).
    # eval/run_prior_work.py measures this against the arXiv-only version.
    plan = prior_work.english_queries(client, idea_text)
    if extra_queries:
        plan["queries"].extend(extra_queries)
    found = prior_work.gather(client, idea_text, plan=plan)["pool"]
    queries = plan["queries"]

    if source_paper:
        source_base = source_paper.arxiv_id.split("v")[0]
        found = [
            p for p in found
            if p.arxiv_id.split("v")[0] != source_base and not prior_work.title_match(p.title, source_paper.title)
        ]
    closest = prior_work.rank(plan["idea_en"], found, k=8)

    # The source paper, when known, is always candidate #1 in the assessment.
    candidates = ([source_paper] if source_paper else []) + closest[: 7 if source_paper else 8]
    assessed = prior_work.assess(client, idea_text, candidates, source_paper)
    out = assessed["raw"]

    id_by_index = {i + 1: p for i, p in enumerate(candidates)}
    closest_out = []
    for w in out.get("closest_works", []):
        idx = w.get("index") if isinstance(w.get("index"), int) else None
        if idx in id_by_index:
            p = id_by_index[idx]
            closest_out.append(
                {
                    "title": p.title,
                    "url": p.url,
                    "arxiv_id": p.arxiv_id,
                    "is_source_paper": bool(source_paper and idx == 1),
                    "similar_because": _truncate(w.get("similar_because", ""), 300),
                    "different_because": _truncate(w.get("different_because", ""), 300),
                }
            )
    confidence = _clamp_confidence(out.get("confidence"))
    main_risk = str(out.get("main_risk", ""))
    overlap = assessed["overlap"]
    match = id_by_index.get(assessed["match_index"]) if assessed["match_index"] else None
    if overlap == "already_published" and match is not None:
        # Someone already did the core of this idea: novelty confidence cannot
        # stay above Low, whatever label the model attached.
        confidence = "Low"
    if len(found) < 5:
        # A near-empty retrieval is a failed search (arXiv rate limit, bad
        # queries), not evidence of novelty; the assessment saw almost nothing.
        confidence = "Low"
        main_risk = (
            f"Retrieval returned only {len(found)} works (arXiv search may have failed "
            "or been rate-limited), so this assessment is nearly blind - rerun the deep "
            f"dive before trusting it. {main_risk}"
        ).strip()

    return {
        "idea_text": idea_text,
        "queries_used": queries,
        "retrieved_count": len(found),
        "closest_works": closest_out,
        "confidence": confidence,
        "contribution_type": str(out.get("contribution_type", "unknown")),
        "main_risk": main_risk,
        "verdict": str(out.get("verdict", "")),
        "overlap": overlap,
        "overlap_match": (
            {"title": match.title, "url": match.url, "arxiv_id": match.arxiv_id,
             "venue": getattr(match, "venue", "") or "", "is_source_paper": bool(source_paper and match is source_paper)}
            if match is not None else None
        ),
        "idea_en": plan["idea_en"],
        "sources_searched": sorted({getattr(p, "source", "arxiv") for p in found}),
        "sources": [{"title": p.title, "url": p.url, "arxiv_id": p.arxiv_id} for p in candidates],
    }


def _clamp_confidence(value) -> str:
    """Force the novelty confidence to its enum; models like to append reasoning."""
    raw = str(value or "").strip().lower()
    for key, label in (("medium-high", "Medium-High"), ("medium high", "Medium-High"),
                       ("medium", "Medium"), ("high", "High"), ("low", "Low")):
        if raw.startswith(key):
            return label
    return "Unknown"


def suggest_search_queries(client: LLMClient, idea_text: str) -> list[str]:
    system = "You decompose research ideas into literature-search queries. Respond as strict JSON."
    user = (
        f"Idea: \"{idea_text}\"\n\n"
        "Write 5 arXiv search queries: one for the exact concept, two for the individual "
        "components or technique pairings, one phrased the way an EXISTING paper already "
        "applying the idea's core technique to its problem domain would title itself "
        "(this is the query most likely to expose prior art), and one analogous-technique "
        "query from an adjacent field. "
        "Queries are keyword strings, no boolean operators.\n\n"
        'Return JSON: {"queries": ["...", "..."]}'
    )
    out = client.chat_json(system, user, temperature=0.4, required_keys=["queries"])
    return [q for q in out.get("queries", []) if isinstance(q, str)][:5]


def search_arxiv_many(queries: list[str], per_query: int = 8) -> list[Paper]:
    from concurrent.futures import ThreadPoolExecutor

    from .arxiv_client import ArxivFetcher

    fetcher = ArxivFetcher()

    def one(q: str) -> list[Paper]:
        try:
            return fetcher.search(q, max_results=per_query)
        except Exception:
            return []

    seen: set[str] = set()
    all_papers: list[Paper] = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for results in pool.map(one, queries):
            for p in results:
                key = p.arxiv_id.split("v")[0]
                if key not in seen:
                    seen.add(key)
                    all_papers.append(p)
    return all_papers


def _closest_works(idea_text: str, candidates: list[Paper], k: int = 8) -> list[Paper]:
    if not candidates:
        return []
    target = embedder.encode([idea_text])[0]
    matrix = embedder.encode([f"{p.title}. {p.abstract}" for p in candidates])
    sims = matrix @ target
    order = np.argsort(sims)[::-1]
    return [candidates[int(i)] for i in order[:k]]


def _section_text(v) -> str:
    """A proposal section as plain text. Models sometimes return a section as a list
    or as objects ({"name", "trigger", "fallback"} risks); never show a Python repr."""
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    if isinstance(v, dict):
        lead_key = next((k for k in ("name", "risk", "title", "gate") if k in v), None)
        lead = _section_text(v.get(lead_key)).replace("_", " ").strip() if lead_key else ""
        parts = [f"{str(k).replace('_', ' ')} {_section_text(x).strip()}" for k, x in v.items()
                 if k != lead_key and _section_text(x).strip()]
        body = "; ".join(parts)
        text = f"{lead[:1].upper() + lead[1:]}: {body}" if lead else body[:1].upper() + body[1:]
        return text + ("." if text and not text.endswith(".") else "")
    if isinstance(v, (list, tuple)):
        items = [_section_text(x).strip() for x in v]
        items = [x for x in items if x]
        return " ".join(f"{i + 1}) {x}" for i, x in enumerate(items)) if len(items) > 1 else (items[0] if items else "")
    return str(v)


PROPOSAL_SECTIONS = [
    "claim",
    "kill_condition",
    "why_not_already_done",
    "method",
    "resources",
    "data",
    "evaluation",
    "baselines",
    "risks",
    "timeline",
    "expected_findings",
]

# The gates need concrete INPUTS; the user gives us a level, we state the
# budget/background assumptions explicitly (they are printed in Resources).
LEVEL_PROFILES = {
    "high school": (
        "BUDGET: $0; a laptop plus free Colab (T4, ~9h sessions); 6 hours/week for 8 weeks. "
        "BACKGROUND: comfortable with Python; learning ML tooling from scratch."
    ),
    "undergraduate": (
        "BUDGET: $50; one consumer GPU (12GB RTX-3060-class) or Colab Pro; 10 hours/week "
        "for 10 weeks. BACKGROUND: has trained small models in PyTorch; no cluster access."
    ),
    "advanced": (
        "BUDGET: $500; limited hours on one A100 40GB plus a workstation; 20 hours/week "
        "for 12 weeks. BACKGROUND: can reimplement papers from equations; knows the area."
    ),
}

GATES = [
    ("resource_reality", "List every physical, financial, computational thing the experiment "
     "needs, including invisible ones (access approvals, consumables, failed attempts). "
     "Convert compute to THE STATED hardware with the slowdown factor and memory ceiling. "
     "FAIL if any load-bearing item is a wish."),
    ("falsifiability", "State the claim as one sentence that could be WRONG, and the result "
     "that would prove it wrong. Reject 'X matches Y' (matching a baseline is the null "
     "result); demand beats-baseline on a named axis with a number, control of a previously "
     "uncontrolled property, or coverage no prior method reaches. FAIL if no specific "
     "outcome would force abandoning the idea."),
    ("method_fit", "For the central technique: what does it actually represent, what property "
     "of THIS problem makes that representation correct, and what is the simplest method "
     "that might also work? If the fit argument is thin, DEMOTE the fancy technique to an "
     "ablation and make the simple method the main experiment. FAIL if the fit argument "
     "reduces to 'it is novel'."),
    ("non_circular_evaluation", "Name the training signal and the evaluation metric and the "
     "line between them. Require held-out data the model never influenced, a different "
     "instrument/simulator than the training signal, or a generalization split on an axis "
     "never conditioned on. FAIL if the only evidence of success is the loss going down."),
    ("dependency_decoupling", "List every dependency outside the researcher's control (data "
     "requests, unreleased code, approvals, shared equipment). Anything whose failure kills "
     "the project must be resolved in week 1 or replaced by something controlled; a "
     "synthetic fallback is valid only if it still tests the claim. FAIL if the critical "
     "path routes through a stranger's goodwill."),
    ("timeline_honesty", "Break the plan into weeks of the STATED hours. One deliverable per "
     "week and how slippage would be noticed. Triple every estimate involving fabrication, "
     "hardware bring-up, data cleaning, or first-time tools. The one week that can end the "
     "project goes FIRST. FAIL if there is no slack or the risky week is last."),
]

AUDIT_ITEMS = [
    "claim_falsifiable", "kill_condition_preregistered", "resources_owned",
    "compute_on_stated_hardware", "method_fit_argued", "baseline_is_a_threat",
    "evaluation_independent", "generalization_split", "thresholds_preregistered",
    "dependencies_have_fallbacks", "riskiest_week_first", "new_tool_estimates_tripled",
    "success_failure_distinguishable", "skeptic_objection_addressed", "outcome_predicted",
]


def _learned_block(learned_guardrails: list[str] | None, framing: str) -> str:
    if not learned_guardrails:
        return ""
    rules = "\n".join(f"- {r}" for r in learned_guardrails)
    return f"\n\n{framing}\n{rules}\n\n"


def _gate_once(client: LLMClient, idea_text: str, level: str, novelty: dict | None) -> dict | None:
    """One pass of the six gates over `idea_text`: verdicts, and a rewrite on FAIL."""
    profile = LEVEL_PROFILES.get(level, LEVEL_PROFILES["undergraduate"])
    gate_text = "\n".join(f"GATE {i + 1} - {name.upper()}: {desc}" for i, (name, desc) in enumerate(GATES))
    novelty_note = ""
    if novelty and novelty.get("verdict"):
        novelty_note = f"\nNovelty check verdict (use for gate 2/3 context): {novelty['verdict']}"
    system = (
        "You are an adversarial research advisor. Your job is to find the thing that kills "
        "this project before money is spent. Be adversarial, not encouraging. It is normal "
        "and correct for the idea to shrink substantially: a small project that finishes "
        "beats a large one that can only be described. Respond as strict JSON."
    )
    user = (
        f'IDEA: "{idea_text}"\n{profile}{novelty_note}\n\n'
        f"Work these gates IN ORDER:\n{gate_text}\n\n"
        "For each gate: verdict PASS or FAIL with a one-sentence note naming the specific "
        "issue. If any gate FAILS, rewrite the idea into the largest version that passes "
        "ALL six gates under the stated budget - shrinking scope, swapping unattainable "
        "resources for controlled ones, demoting unfit techniques to ablations. "
        'Return JSON: {"gates": [{"gate": "resource_reality", "verdict": "PASS", '
        '"note": "..."}, ...six entries...], "revised_idea": "<the idea that passes all '
        'gates - the original if nothing failed>", "shrunk": true/false}'
    )
    try:
        out = client.chat_json(system, user, temperature=0.2, required_keys=["gates", "revised_idea"])
    except LLMError:
        return None
    gates = []
    for g in out.get("gates", []):
        if isinstance(g, dict):
            gates.append({
                "gate": str(g.get("gate", "")).strip().lower().replace(" ", "_")[:40],
                "verdict": "FAIL" if "fail" in str(g.get("verdict", "")).lower() else "PASS",
                "note": _truncate(g.get("note", ""), 220),
            })
    revised = str(out.get("revised_idea") or "").strip() or idea_text
    failed = any(g["verdict"] == "FAIL" for g in gates)
    return {"gates": gates, "revised_idea": revised,
            "shrunk": (bool(out.get("shrunk")) or failed) and revised != idea_text}


def run_gates(client: LLMClient, idea_text: str, level: str, novelty: dict | None = None,
              recheck: bool = True) -> dict | None:
    """Work the six constraint gates IN ORDER before any drafting.

    A proposal that fails a gate does not need better wording, it needs a
    different experiment - so on FAIL the idea is rewritten (shrunk) to fit, and
    the rewrite is gated once more. The drafted idea is always one that has been
    through the gates: the rewrite, with any gate it still fails reported in
    `still_failing` (the draft treats those as open risks). Returns
    {"gates": [...first pass...], "recheck": [...] | None, "still_failing": [...],
     "revised_idea": str, "shrunk": bool} or None on LLM failure.
    """
    client = _review_client(client)
    first = _gate_once(client, idea_text, level, novelty)
    if first is None:
        return None
    first.update({"recheck": None, "still_failing": []})
    if not first["shrunk"]:
        return first
    if not recheck:  # synchronous fallback: keep first paint fast, and say it was not rechecked
        first["still_failing"] = ["unchecked"]
        return first
    second = _gate_once(client, first["revised_idea"], level, novelty)
    if second is None:  # the rewrite stands, unverified; say so rather than claim it passed
        first["still_failing"] = ["unchecked"]
        return first
    first["recheck"] = second["gates"]
    first["still_failing"] = [g["gate"] for g in second["gates"] if g["verdict"] == "FAIL"]
    return first


def _novelty_block(novelty: dict | None) -> str:
    if not novelty:
        return ""
    cw = "\n".join(
        f"- {w['title']}: similar because {w['similar_because']}; different because {w['different_because']}"
        for w in novelty.get("closest_works", [])
    )
    overlap = ""
    m = novelty.get("overlap_match")
    if novelty.get("overlap") == "already_published" and m:
        overlap = (
            f"\nOVERLAP: \"{m.get('title')}\" already does this idea's core. The proposal must "
            "either differ from it on a named axis (and say which) or be framed as a replication."
        )
    elif novelty.get("overlap") == "partial" and m:
        overlap = f"\nPartial overlap with \"{m.get('title')}\": state exactly what it leaves undone."
    return (
        f"\n\nNovelty check findings (the why_not_already_done section must reflect these "
        f"honestly - name the closest work and the exact thing it does not do):\n{cw}\n"
        f"Confidence: {novelty.get('confidence')}. Main risk: {novelty.get('main_risk')}.{overlap}"
    )


def _source_block(source_paper: "Paper | None") -> str:
    if not source_paper:
        return ""
    return (
        f"\n\nThe idea originated from this source paper (work building on it is an "
        f"extension, not an independent discovery):\n{_paper_block(source_paper, max_abstract=600)}"
    )


def draft_proposal(
    client: LLMClient,
    idea_text: str,
    novelty: dict | None,
    level: str,
    source_paper: "Paper | None" = None,
    dataset_research: str | None = None,
    learned_guardrails: list[str] | None = None,
    gates: dict | None = None,
    with_audit: bool = True,
) -> dict:
    novelty_block = _novelty_block(novelty)
    source_block = _source_block(source_paper)
    dataset_block = ""
    if dataset_research:
        dataset_block = (
            "\n\nDataset literature excerpts (the data section may only claim properties "
            "these excerpts support; mark anything else UNVERIFIED):\n" + dataset_research
        )

    # Gates first: constraints determine which questions are askable. The
    # pipeline prefetches them during the deep dive; run them here only when
    # that prefetch hasn't landed.
    if gates is None:
        # The background prefetch did not land: gate once, on the critical path only once.
        gates = run_gates(client, idea_text, level, novelty, recheck=False)
    working_idea = gates["revised_idea"] if gates and gates.get("shrunk") else idea_text
    gate_block = ""
    if gates:
        lines = "\n".join(f"- {g['gate']}: {g['verdict']} - {g['note']}" for g in gates["gates"])
        gate_block = (
            f"\n\nConstraint gate results (already worked; the proposal must be consistent "
            f"with every note):\n{lines}"
        )
        if gates.get("shrunk"):
            gate_block += (
                f"\nThe idea was SHRUNK to pass the gates. Draft THIS version, not the "
                f"original: \"{working_idea}\""
            )
            still = [g for g in (gates.get("recheck") or []) if g["verdict"] == "FAIL"]
            if still:
                gate_block += "\nOn a second check the shrunk version still FAILS these gates; " \
                    "name each as a risk with its mitigation:\n" + "\n".join(
                        f"- {g['gate']}: {g['note']}" for g in still)

    profile = LEVEL_PROFILES.get(level, LEVEL_PROFILES["undergraduate"])
    system = (
        "You write research proposals as pre-registered bets: the author is honest, in "
        "advance and in writing, about what would count as losing. Write plainly; a peer "
        "must be able to reimplement the method and check every number. Respond as strict JSON."
    )
    user = (
        f'Research idea: "{working_idea}"\nAssumed resources - {profile}'
        f"{gate_block}{novelty_block}{source_block}{dataset_block}"
        + _learned_block(
            learned_guardrails,
            "Hard requirements learned from external reviews of past proposals (apply "
            "each wherever relevant):",
        )
        + "\nWrite the proposal with these sections, in this thinking order:\n"
        "- claim: ONE sentence that could be false, naming the axis and the number. Never "
        "'matches existing X' - matching a baseline is the null result.\n"
        "- kill_condition: the specific result that forces abandoning the project, written "
        "before any data exists.\n"
        "- why_not_already_done: name the closest prior work and the exact thing it does "
        "not do. 'No one has tried it' is not a gap.\n"
        "- method: the SIMPLEST version that could work, reimplementable by a peer. Any "
        "additional complexity separately, with the argument for why it earns its place "
        "and the ablation that will test whether it did. Demoted techniques stay demoted.\n"
        "- resources: hardware, money, time, access - with the arithmetic shown, compute "
        "converted to the stated hardware with the slowdown factor, consumables and a "
        "failure allowance included.\n"
        "- data: what it is, where it comes from, whether it exists TODAY, and what the "
        "project becomes if it does not.\n"
        "- evaluation: metric, units, threshold chosen NOW, and the split - with the reason "
        "the metric is independent of the training signal, plus one generalization split "
        "along an axis never conditioned on.\n"
        "- baselines: the dumbest reasonable thing that might win. If none can be named, "
        "the problem is not understood yet.\n"
        "- risks: only project-ending risks, each with the specific trigger that says it "
        "fired and a concrete fallback that still tests the claim.\n"
        "- timeline: week by week at the stated hours, riskiest week FIRST, one deliverable "
        "per week, estimates for new tools or fabrication tripled, slack included.\n"
        "- expected_findings: an honest prediction recorded in advance.\n\n"
        'Return JSON with exactly these keys: {"claim": "...", "kill_condition": "...", '
        '"why_not_already_done": "...", "method": "...", "resources": "...", "data": "...", '
        '"evaluation": "...", "baselines": "...", "risks": "...", "timeline": "...", '
        '"expected_findings": "..."}'
    )
    out = client.chat_json(system, user, temperature=0.4, required_keys=PROPOSAL_SECTIONS)
    proposal = {key: _section_text(out.get(key, "")) for key in PROPOSAL_SECTIONS}
    audit = None

    if PROPOSAL_REVIEW and with_audit:
        try:
            revised, audit = _revise_proposal(
                _review_client(client), working_idea, proposal, novelty_block, source_block,
                level, learned_guardrails=learned_guardrails,
            )
            if revised:
                proposal = revised
        except LLMError:
            pass  # the unaudited draft is still a valid artifact

    proposal["meta"] = {
        "gates": gates,
        "audit": audit,
        "working_idea": working_idea if working_idea != idea_text else None,
    }
    return proposal


def audit_proposal(
    client: LLMClient,
    idea_text: str,
    proposal: dict,
    novelty: dict | None,
    level: str,
    source_paper: "Paper | None" = None,
    learned_guardrails: list[str] | None = None,
) -> tuple[dict | None, dict | None]:
    """The self-audit as a standalone pass, so the UI can render the draft
    immediately and upgrade it in place when the reviewer finishes — the
    reasoning-model rewrite is the slowest call in the pipeline and no longer
    blocks first paint of the proposal."""
    working = proposal.get("meta", {}).get("working_idea") or idea_text
    return _revise_proposal(
        _review_client(client), working, proposal,
        _novelty_block(novelty), _source_block(source_paper),
        level, learned_guardrails=learned_guardrails,
    )


def _revise_proposal(
    client: LLMClient,
    idea_text: str,
    proposal: dict,
    novelty_block: str,
    source_block: str,
    level: str,
    learned_guardrails: list[str] | None = None,
) -> tuple[dict | None, dict | None]:
    """Self-audit pass: score the 15 rubric items 0-2 and rewrite to fix them.

    0 = absent, 1 = present but vague, 2 = specific and checkable. Any 0 on
    claim_falsifiable, resources_owned, evaluation_independent, or
    dependencies_have_fallbacks is disqualifying regardless of total - the
    rewrite must clear those four. Returns (revised or None, audit or None).
    """
    items = "\n".join(f"{i + 1}. {name}" for i, name in enumerate(AUDIT_ITEMS))
    system = (
        "You audit a research proposal against a fixed rubric, then rewrite it so every "
        "item scores 2. Do not soften the audit: if the proposal is weak, the scores say "
        "so and the rewrite fixes the substance, not the wording. A claim that cannot be "
        "wrong, a resource the author does not have, an evaluation that measures itself, "
        "or a dependency on a stranger are each disqualifying on their own. "
        "Respond as strict JSON."
    )
    user = (
        f'Idea: "{idea_text}"{novelty_block}{source_block}\n\n'
        f"Proposal JSON:\n{json.dumps({k: v for k, v in proposal.items() if k != 'meta'}, indent=1)}\n\n"
        f"Rubric (score each 0, 1, or 2):\n{items}"
        + _learned_block(
            learned_guardrails,
            "Also enforce these rules learned from external reviews of past proposals:",
        )
        + '\nReturn JSON: {"audit": {"claim_falsifiable": 0-2, ... all 15 items ...}, '
        '"total": <sum>, "revisions": {<ONLY the section keys whose content must change '
        "for every rubric item to score 2, each rewritten in full>}}. Do NOT repeat "
        'sections that already score 2 — leave them out of "revisions" entirely; an '
        "empty revisions object is the correct answer for a clean proposal."
    )
    # Emitting only the changed sections instead of the full proposal cuts the
    # reasoning model's output tokens (the bulk of this call's latency) by
    # 2-4x on a typical draft.
    out = client.chat_json(system, user, temperature=0.3, required_keys=["audit"])
    raw_audit = out.get("audit") if isinstance(out.get("audit"), dict) else {}
    scores = {k: _clamp_int(raw_audit.get(k), 0, 2) for k in AUDIT_ITEMS}
    audit = {"scores": scores, "total": sum(scores.values())}
    revs = out.get("revisions") if isinstance(out.get("revisions"), dict) else {}
    revised = {key: _section_text(proposal.get(key, "")) for key in PROPOSAL_SECTIONS}
    changed = False
    for key in PROPOSAL_SECTIONS:
        v = _section_text(revs.get(key, "")).strip()
        if v and v != revised[key]:
            revised[key] = v
            changed = True
    return (revised if changed else None), audit


def distill_guardrails(
    client: LLMClient, review_text: str, existing_rules: list[str]
) -> list[dict]:
    """Extract generalizable failure modes from an external proposal review.

    Only rules that transfer across research domains are kept: the point is that
    a review of a battery proposal should improve future aerodynamics proposals.
    Idea-specific criticisms belong in the revision pass, not the store.
    """
    client = _review_client(client)
    existing = "\n".join(f"- {r}" for r in existing_rules) or "(none yet)"
    system = (
        "You maintain a library of proposal-writing guardrails for a research ideation "
        "engine. Given an external review of one generated proposal, extract ONLY the "
        "failure modes that would recur across unrelated research domains, phrased as "
        "domain-general rules: no domain nouns (no airfoils, batteries, proteins), no "
        "references to the specific idea. Each rule is one imperative sentence a proposal "
        "writer can follow. Skip criticisms that are specific to this one idea, and skip "
        "anything the existing library already covers - return only genuinely new rules. "
        "Write every rule in English, whatever language the review is in. "
        "Praise and neutral commentary yield nothing. Respond as strict JSON."
    )
    user = (
        f"Existing guardrail library:\n{existing}\n\n"
        f"External review of a generated proposal:\n---\n{review_text[:12000]}\n---\n\n"
        'Return JSON: {"guardrails": [{"name": "<short-kebab-case-slug>", '
        '"rule": "<one imperative sentence, domain-general>"}]}. '
        "An empty list is a valid answer."
    )
    with english_only():  # the store is shared by every user, whatever this run's language
        out = client.chat_json(system, user, temperature=0.2)
    result = []
    for g in out.get("guardrails", []):
        if isinstance(g, dict) and str(g.get("rule", "")).strip():
            result.append({"name": str(g.get("name", "")), "rule": str(g["rule"])})
    return result


class GuardrailMergeError(ValueError):
    """The merge call's output failed validation; the caller keeps the old store."""


_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")


def merge_guardrails(
    client: LLMClient, rules: list[dict], cap: int, max_chars: int = 400, max_covers: int = 4
) -> list[dict]:
    """Merge overlapping learned guardrails into at most `cap` rules (one reviewer call).

    Mirrors eval/rsi2.py's consolidation: the model returns merged rules, each
    with the numbers of the input rules it replaces ("covers"). The mapping is
    checked here, not trusted: every input rule must be covered, every merged
    rule must cover at least one input rule (no invented requirements), every
    number stated in an input rule must survive in a merged rule that covers it,
    there are at most `cap` rules, and none is longer than `max_chars`. Any
    violation raises GuardrailMergeError; LLM failures raise LLMError.
    Returns [{"name", "rule", "covers": [input indices, 0-based]}].
    """
    client = _review_client(client)
    n = len(rules)
    numbered = "\n".join(f"{i + 1}. {g['rule']}" for i, g in enumerate(rules))
    system = (
        "You maintain a library of proposal-writing guardrails for a research ideation engine. "
        "The library has grown past its size limit. Merge rules that overlap into single rules "
        f"so the library has AT MOST {cap} rules, without losing any distinct requirement: "
        "every specific check, number or condition stated in an old rule must survive in some "
        "merged rule. Keep the rules domain-general (no domain nouns, no references to a "
        "specific idea), one or two imperative sentences each, "
        f"under {max_chars} characters. One merged rule may replace at most {max_covers} old "
        "rules. Do not add requirements that no old rule states. Write every rule in English. "
        "Respond as strict JSON."
    )
    user = (
        f"Current library ({n} rules, numbered):\n{numbered}\n\n"
        'Return JSON: {"rules": [{"name": "<short-kebab-case-slug>", "rule": "<text>", '
        '"covers": [<numbers of the old rules this one replaces or keeps>]}]}. '
        f'Every old rule number from 1 to {n} must appear in at least one "covers" list. '
        f"At most {cap} rules."
    )
    with english_only():  # the merged rules are shared by every user, whatever this run's language
        out = client.chat_json(system, user, temperature=0.2, required_keys=["rules"])
    raw = out.get("rules") if isinstance(out, dict) else None
    if not isinstance(raw, list) or not raw:
        raise GuardrailMergeError("no rules returned")

    merged: list[dict] = []
    names: set[str] = set()
    for g in raw:
        if not isinstance(g, dict):
            raise GuardrailMergeError("merged rule is not an object")
        text = str(g.get("rule", "")).strip()
        if not text:
            raise GuardrailMergeError("merged rule with empty text")
        if len(text) > max_chars:
            raise GuardrailMergeError(f"merged rule longer than {max_chars} characters")
        cov_raw = g.get("covers")
        if not isinstance(cov_raw, list) or not cov_raw:
            raise GuardrailMergeError("merged rule covers no old rule")
        cov: set[int] = set()
        for c in cov_raw:
            s = str(c).strip()
            if not s.isdigit() or not 1 <= int(s) <= n:
                raise GuardrailMergeError(f"invalid old-rule number in covers: {s[:20]!r}")
            cov.add(int(s) - 1)
        if len(cov) > max_covers:
            raise GuardrailMergeError(f"merged rule replaces {len(cov)} old rules (limit {max_covers})")
        name = str(g.get("name", "")).strip().lower().replace(" ", "-")[:60] or f"merged-{len(merged) + 1}"
        base, k = name, 2
        while name in names:
            name = f"{base[:56]}-{k}"
            k += 1
        names.add(name)
        merged.append({"name": name, "rule": text, "covers": sorted(cov)})

    if len(merged) > cap:
        raise GuardrailMergeError(f"{len(merged)} rules, more than {cap}")
    if len(merged) < -(-n // max_covers):
        raise GuardrailMergeError(f"{n} rules collapsed into {len(merged)}")
    covered = set().union(*(m["covers"] for m in merged))
    uncovered = [i + 1 for i in range(n) if i not in covered]
    if uncovered:
        raise GuardrailMergeError(f"old rules not covered: {uncovered}")
    for i, g in enumerate(rules):
        carriers = " ".join(m["rule"] for m in merged if i in m["covers"])
        have = set(_NUMBER_RE.findall(carriers))
        lost = [x for x in _NUMBER_RE.findall(g["rule"]) if x not in have]
        if lost:
            raise GuardrailMergeError(f"old rule {i + 1} lost number(s) {sorted(set(lost))}")
    return merged


def revise_with_review(
    client: LLMClient,
    idea_text: str,
    proposal: dict,
    review_text: str,
    level: str,
) -> dict | None:
    """Rewrite a proposal to address a specific external review of it.

    Same contract as _revise_proposal: returns None (caller keeps the original)
    if the rewrite drops any section.
    """
    client = _review_client(client)
    system = (
        "You revise a research proposal to address an external review of it. Fix every "
        "issue the review raises that you judge valid; where the review offers alternative "
        "re-scopings, pick the single most defensible one and make the whole proposal "
        "consistent with that choice - do not hedge between alternatives. Where the review "
        "is wrong or does not apply, keep the original text (do not mention the "
        "disagreement in the proposal). Keep everything the review praised or did not "
        "question. Keep the proposal achievable at the stated experience level. "
        "Respond as strict JSON."
    )
    user = (
        f"Experience level: {level}\nResearch idea: \"{idea_text}\"\n\n"
        f"Current proposal JSON:\n{json.dumps(proposal, indent=1)}\n\n"
        f"External review:\n---\n{review_text[:12000]}\n---\n\n"
        "Return the revised proposal as JSON with exactly the same keys as the current "
        "proposal."
    )
    out = client.chat_json(system, user, temperature=0.3, required_keys=PROPOSAL_SECTIONS)
    revised = {key: _section_text(out.get(key, "")) for key in PROPOSAL_SECTIONS}
    if any(not revised[key].strip() for key in PROPOSAL_SECTIONS):
        return None
    return revised


def research_datasets(client: LLMClient, idea_text: str) -> tuple[str, list[dict]]:
    """Retrieve real dataset-related literature excerpts to ground the data section.

    Returns (excerpts_block, sources). Prevents the classic failure of describing
    datasets from model memory (wrong sizes, invented features).
    """
    system = "You write precise literature-search queries. Respond as strict JSON."
    user = (
        f"Research idea: \"{idea_text}\"\n\n"
        "Write 3 arXiv queries most likely to surface papers that USE or DESCRIBE public "
        "datasets relevant to this idea (benchmark papers, dataset papers, surveys). "
        "English keyword strings only, even if the idea is in another language.\n\n"
        'Return JSON: {"queries": ["...", "..."]}'
    )
    with english_only():
        queries = [q for q in client.chat_json(system, user, temperature=0.3).get("queries", []) if isinstance(q, str)][:3]
    candidates = search_arxiv_many(queries, per_query=6)
    if not candidates:
        return "", []

    target = embedder.encode([idea_text])[0]
    matrix = embedder.encode([f"{p.title}. {p.abstract}" for p in candidates])
    sims = matrix @ target
    order = np.argsort(sims)[::-1]
    # Dataset/benchmark papers legitimately sit further from the idea than direct
    # prior art, so the floor is looser than the main relevance filter's — but a
    # paper this far off is keyword noise, not a grounding source.
    top = [candidates[int(i)] for i in order[:4] if float(sims[int(i)]) >= 0.3]
    if not top:
        return "", []

    excerpts = "\n\n".join(
        f"[DS{i + 1}] {p.title}\nAbstract excerpt: {p.abstract[:500]}"
        for i, p in enumerate(top)
    )
    sources = [{"title": p.title, "url": p.url, "arxiv_id": p.arxiv_id} for p in top]
    return excerpts, sources


def render_proposal_markdown(
    idea_text: str,
    proposal: dict,
    novelty: dict | None,
    dataset_sources: list[dict] | None = None,
) -> str:
    titles = {
        "claim": "Claim",
        "kill_condition": "Kill Condition",
        "why_not_already_done": "Why This Is Not Already Done",
        "method": "Method",
        "resources": "Resources",
        "data": "Data",
        "evaluation": "Evaluation",
        "baselines": "Baselines",
        "risks": "Risks",
        "timeline": "Timeline",
        "expected_findings": "What I Expect to Find",
    }
    lines = [f"# {idea_text}", ""]
    meta = proposal.get("meta") or {}
    gates = meta.get("gates") or {}
    if gates.get("gates"):
        verdicts = " · ".join(f"{g['gate']} {g['verdict']}" for g in gates["gates"])
        lines += ["*Constraint gates: " + verdicts + ".*"]
        if gates.get("shrunk"):
            still = gates.get("still_failing") or []
            if gates.get("recheck") is not None and not still:
                lines += ["*The idea was narrowed after the first check; the narrower version passed all six gates on a second check.*"]
            elif gates.get("recheck") is not None:
                lines += ["*The idea was narrowed after the first check; on a second check it still fails: "
                          + ", ".join(still) + " (see Risks).*"]
            else:
                lines += ["*The idea was narrowed to fit the gates; the narrower version was not checked again.*"]
        lines.append("")
    audit = meta.get("audit") or {}
    if audit.get("total") is not None:
        t = audit["total"]
        band = "fundable" if t >= 26 else "one real weakness" if t >= 20 else "shape right, substance thin" if t >= 14 else "did not survive its own constraints"
        lines += [f"*Self-audit: {t}/30 - {band}.*", ""]
    if novelty:
        retrieved = novelty.get("retrieved_count")
        scope = (
            f" Assessed against {retrieved} retrieved works (arXiv and OpenAlex)."
            if retrieved is not None
            else ""
        )
        # Match the app's verdict card: a confidence level is shown only when it was forced low
        # (already published, or too few works to judge). On partial / none found it reads as
        # reassurance the search cannot give, so the sheet names the label instead.
        _ov = novelty.get("overlap")
        _forced_low = _ov == "already_published" or (retrieved is not None and retrieved < 5)
        _lead = (f"Confidence: {novelty.get('confidence', 'Unknown')}." if _forced_low or not _ov
                 else {"partial": "Partly done before.", "none_found": "Nothing close found."}.get(_ov, ""))
        lines += [
            "## Novelty Assessment",
            f"*{_lead}{scope} "
            f"Absence of retrieved prior art is weak evidence of novelty: this is a "
            f"literature-based assessment, not a guarantee the idea has never been attempted.*",
            "",
        ]
        for w in novelty.get("closest_works", []):
            lines += [
                f"- **[{w['title']}]({w['url']})**",
                f"  - Similar because: {w['similar_because']}",
                f"  - Different because: {w['different_because']}",
            ]
        if novelty.get("main_risk"):
            lines += ["", f"**Main risk:** {novelty['main_risk']}"]
        lines.append("")
    for key in PROPOSAL_SECTIONS:
        lines += [f"## {titles[key]}", "", proposal.get(key, ""), ""]
    if dataset_sources:
        lines += [
            "## Dataset Sources (retrieved)",
            "",
            "*The data section above is grounded in these retrieved papers; verify all dataset claims against them.*",
            "",
        ]
        lines += [f"- [{s['title']}]({s['url']})" for s in dataset_sources]
        lines.append("")
    lines += [
        "---",
        "*Generated by Lacuna. Novelty claims are literature-based estimates, not guarantees.*",
    ]
    return "\n".join(lines)
