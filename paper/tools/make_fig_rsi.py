"""Figure: the review loop, scored by its own reviewer and by two outside judges.

Usage: python3 tools/make_fig_rsi.py   (from paper_coling/; make_numbers.py also runs it)
Reads eval/results/rsi2.json, rsi_lenmatch.json(l), rsi_xjudge.json and rsi_cjudge.json.
Writes fig/rsi.pdf. No number is typed here: every point and interval comes from those files.

(a) Mean held-out score from the Grok reviewer (1-10) with 95% bootstrap intervals over ideas
    (the same bootstrap as eval/rsi.py: 10,000 resamples, seed 0). Rounds whose new rules the
    acceptance test rejected are drawn hollow. The last pair was drafted under a word limit.
(b) Share of counted pairs in which an outside judge preferred the round-one draft over the
    draft without rules, with the Wilson 95% intervals stored in the result files.
"""
import json
import random
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent.parent
RES = HERE.parent / "eval" / "results"
OUT = HERE / "fig" / "rsi.pdf"

# Okabe-Ito colours (colourblind-safe).
BLUE, ORANGE, GREY = "#0072B2", "#D55E00", "#555555"


def bootstrap_ci(values, n=10000, seed=0):
    """Same procedure as eval/rsi.py bootstrap_ci."""
    rng = random.Random(seed)
    k = len(values)
    means = sorted(sum(rng.choice(values) for _ in range(k)) / k for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def main():
    r2 = json.load((RES / "rsi2.json").open())
    hm, rt = r2["heldout_main_reviewer"], r2["rounds_table"]
    lm = json.load((RES / "rsi_lenmatch.json").open())
    xj = json.load((RES / "rsi_xjudge.json").open())
    cj = json.load((RES / "rsi_cjudge.json").open())

    # Panel (a): no rules, then rounds 1-4.
    conds = ["none"] + [f"r{k}" for k in range(len(rt))]
    labels = ["0"] + [str(k + 1) for k in range(len(rt))]
    means = [hm[c]["mean"] for c in conds]
    cis = [hm[c]["ci95"] for c in conds]
    rejected = [False] + [r["rules_at_end"] == r["rules_at_start"] for r in rt]

    # Word-limited pair: per-idea means from the draft records, same bootstrap.
    per = defaultdict(lambda: defaultdict(list))
    for line in (RES / "rsi_lenmatch.jsonl").open():
        j = json.loads(line)
        if j.get("kind") == "draft" and j.get("score") is not None:
            per[j["cond"]][j["idea"]].append(j["score"])
    lim = []
    for c in ("none", "r0"):
        vals = [sum(v) / len(v) for v in per[c].values()]
        lim.append((sum(vals) / len(vals), bootstrap_ci(vals)))
    assert abs(lim[0][0] - lm["grok"]["mean_none"]) < 0.01 and abs(lim[1][0] - lm["grok"]["mean_r0"]) < 0.01

    # Panel (b): outside judges, round one against no rules.
    rows = [
        ("DeepSeek", xj["comparisons"]["rsi2:none_vs_r0"]),
        ("Claude", cj["comparisons"]["rsi2:none_vs_r0"]),
        (f"DeepSeek\n\u2264{lm['word_limit']} words", {"treatment_wins": lm["judge"]["r0_wins"],
                                               "treatment_losses": lm["judge"]["none_wins"],
                                               "wilson95": lm["judge"]["wilson95_r0_win_rate"]}),
        (f"Claude\n\u2264{lm['word_limit']} words", cj["comparisons"]["len600:none_vs_r0"]),
    ]

    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "pdf.fonttype": 42, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    })
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.0, 1.55), gridspec_kw={"width_ratios": [0.9, 1.1]})

    xs = list(range(len(conds)))
    for x, m, (lo, hi), rej in zip(xs, means, cis, rejected):
        a.errorbar(x, m, yerr=[[m - lo], [hi - m]], fmt="o", ms=3.6, color=BLUE, capsize=1.6, lw=0.8,
                   mfc="white" if rej else BLUE, mec=BLUE, mew=0.9)
    gap = len(conds) + 0.6
    for i, (m, (lo, hi)) in enumerate(lim):
        a.errorbar(gap + i, m, yerr=[[m - lo], [hi - m]], fmt="s", ms=3.2, color=ORANGE, capsize=1.6, lw=0.8)
    a.axvline(len(conds) - 0.2, color=GREY, lw=0.4, ls=":")
    a.set_xticks(xs + [gap, gap + 1])
    a.set_xticklabels(labels + ["0", "1"])
    a.set_xlabel("Rounds of rules")
    a.text(gap + 0.5, 1.0, f"\u2264{lm['word_limit']} words", transform=a.get_xaxis_transform(),
           ha="center", va="bottom", fontsize=7.5, color=ORANGE)
    a.set_ylabel("Reviewer score")
    a.set_ylim(5.8, 8.0)
    a.set_xlim(-0.6, gap + 1.6)
    a.set_title("(a) Grok reviewer", loc="left", pad=11)

    ys = list(range(len(rows)))[::-1]
    for y, (name, c) in zip(ys, rows):
        w, l = c["treatment_wins"], c["treatment_losses"]
        p = w / (w + l)
        lo, hi = c["wilson95"]
        col = BLUE if str(lm["word_limit"]) not in name else ORANGE
        lim_row = col == ORANGE  # word-limited rows use squares, as in panel (a)
        b.errorbar(100 * p, y, xerr=[[100 * (p - lo)], [100 * (hi - p)]], fmt="s" if lim_row else "o",
                   ms=3.2, color=col,
                   capsize=1.6, lw=0.8)
    b.axvline(50, color=GREY, lw=0.6, ls="--")
    b.text(50, 1.0, "chance", transform=b.get_xaxis_transform(), ha="center", va="bottom", fontsize=7.5, color=GREY)
    b.set_yticks(ys)
    b.set_yticklabels([r[0] for r in rows])
    b.set_xlim(15, 90)
    b.set_xticks([25, 50, 75])
    b.set_xlabel("Prefers rules (%)")
    b.set_title("(b) Outside judges", loc="right", pad=11)
    for ax in (a, b):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout(pad=0.25, w_pad=0.6)
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
