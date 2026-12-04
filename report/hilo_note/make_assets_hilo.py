"""Assets of the exploratory HILO note, generated from results/exp_14_analysis.json
(docs/hilo_exploratory_protocol.md). Prose numbers reach main.tex through \\hilo{key}.

Usage:  python report/hilo_note/make_assets_hilo.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).parent.parent.parent
FIG = Path(__file__).parent / "figures"
FIG.mkdir(exist_ok=True)
A = json.load(open(ROOT / "results" / "exp_14_analysis.json"))
P1, P2 = A["part1"], A["part2"]
HAS_P2 = P2.get("status") == "complete"

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight", "axes.grid": True,
                     "grid.alpha": 0.25, "grid.linewidth": 0.5, "pdf.fonttype": 42})
# The paper's arm colours (Okabe-Ito), plus two Tol colours for arms the paper does not plot.
COL = {"eps-PF": "#0072B2", "UCB": "#009E73", "EI": "#E69F00", "LogEI": "#CC79A7",
       "Exploit": "#D55E00", "eps-RS": "#000000", "Random": "#999999",
       "LogNEI": "#882255", "Explore": "#999933"}
MARK = {"EI": "o", "LogEI": "s", "LogNEI": "D", "UCB": "^", "Exploit": "v", "eps-RS": "P",
        "eps-PF": "X", "Random": ".", "Explore": "*"}
SAVE = {"metadata": {"CreationDate": None}}


def name(a: str) -> str:
    return "UCB ($\\beta{=}2$)" if a == "UCB" else a


def fig_part1() -> None:
    T = [str(t) for t in P1["budgets"]]
    x = np.arange(len(T))
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 1.48))
    for k, a in enumerate(P1["arms"]):
        off = (k - (len(P1["arms"]) - 1) / 2) * 0.025  # separates coinciding markers
        axes[0].plot(x + off, [P1["mean_rank"][t][a] for t in T], color=COL[a],
                     marker=MARK[a], ms=3, lw=0.9, label=name(a))
    axes[0].set_xticks(x, T)
    axes[0].set_xlabel("evaluations $T$")
    axes[0].set_ylabel("mean rank (1 = best)")
    axes[0].invert_yaxis()
    arms = [a for a in P1["arms"] if a not in ("EI", "Explore", "Random")]
    w = 0.8 / len(arms)
    for i, a in enumerate(arms):
        d = [P1["diff_vs_EI"][t][a] for t in T]
        m = np.array([v["diff"] for v in d])
        lo = m - np.array([v["ci95"][0] for v in d])
        hi = np.array([v["ci95"][1] for v in d]) - m
        axes[1].errorbar(x + (i - (len(arms) - 1) / 2) * w, m, yerr=[lo, hi], fmt=MARK[a],
                         color=COL[a], ms=3, lw=0.9, capsize=1.5, label=name(a))
    axes[1].axhline(0, color="k", lw=0.6)
    axes[1].set_xticks(x, T)
    axes[1].set_xlabel("evaluations $T$")
    axes[1].set_ylabel("log regret minus EI's")
    h, lab = axes[0].get_legend_handles_labels()
    for ax in axes:
        ax.tick_params(labelsize=6.5)
        ax.xaxis.label.set_size(7)
        ax.yaxis.label.set_size(7)
    fig.legend(h, lab, loc="upper center", ncol=8, frameon=False, fontsize=6.3,
               handlelength=1.0, columnspacing=0.6, handletextpad=0.3)
    fig.tight_layout(rect=(0, 0, 1, 0.90), pad=0.3, w_pad=1.0)
    fig.savefig(FIG / "h_fig_part1.pdf", **SAVE)
    plt.close(fig)


def half_up(x: float) -> str:
    """Two decimals, halves rounded up (mean ranks over eight combinations are eighths)."""
    from decimal import ROUND_HALF_UP, Decimal
    return str(Decimal(str(x)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def fig_part2() -> None:
    titles = {"recommendation": "recommended design", "best_evaluated": "best design evaluated",
              "experienced": "designs proposed on the way"}
    T = [str(t) for t in P2["budgets"]]
    x = np.arange(len(T))
    fig, axes = plt.subplots(1, 3, figsize=(5.525, 1.48), sharey=True)
    for ax, m in zip(axes, P2["metrics"], strict=True):
        for k, a in enumerate(P2["arms"]):
            off = (k - (len(P2["arms"]) - 1) / 2) * 0.025  # separates coinciding markers
            ax.plot(x + off, [P2["mean_rank"][m][t]["ranks"][a] for t in T], color=COL[a],
                    marker=MARK[a], ms=3, lw=0.9, label=name(a))
        ax.set_xticks(x, T)
        ax.set_xlabel("evaluations $T$", fontsize=7)
        ax.tick_params(labelsize=6.5)
        ax.set_title(titles[m], fontsize=7)
    axes[0].set_ylabel("mean rank by regret\n(1 = best)", fontsize=7)
    axes[0].invert_yaxis()
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=7, frameon=False, fontsize=6.3,
               handlelength=1.0, columnspacing=0.7, handletextpad=0.3)
    fig.tight_layout(rect=(0, 0, 1, 0.89), pad=0.3, w_pad=0.6)
    fig.savefig(FIG / "h_fig_part2.pdf", **SAVE)
    plt.close(fig)


def tab_part2() -> str:
    cells = P2["cells"]["recommendation"]["40"]
    arms = P2["arms"]
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Regret of the recommended design after 40 evaluations, as a percentage "
             "of the objective's range: mean over 30 seeds, with the arm's rank in the row in "
             "parentheses (1 is best). The recommended design is the evaluated point with the "
             "highest posterior mean. Noise is the standard deviation of the observation "
             "noise as a share of the range. Synthetic objectives. Exploratory.}",
             "\\label{tab:h-part2}", "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}",
             "\\begin{tabular}{llr" + "r" * len(arms) + "}", "\\toprule",
             "Problem & $d$ & Noise & " + " & ".join(name(a) for a in arms) + " \\\\",
             "\\midrule"]
    for p, d in P2["problems"].items():
        for nf in P2["noise"]:
            row = cells[f"{p}|{nf}"]
            vals = [f"{100 * row[a]['mean_over_range']:.1f} ({row[a]['rank']:.0f})" for a in arms]
            lines.append(f"{p} & {d} & {100 * nf:.0f}\\% & " + " & ".join(vals) + " \\\\")
    mr = P2["mean_rank"]["recommendation"]["40"]["ranks"]
    lines += ["\\midrule", "Mean rank & & & " + " & ".join(half_up(mr[a]) for a in arms) + " \\\\",
              "\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


SOURCES = [
    ("\\citet{liao2026homi}", "mid-air keyboard", "10 per method", "2", "not stated",
     "learned rule + EI"),
    ("\\citet{chan2022hilo}", "3D touch technique", "40 per designer", "4",
     "mean of 36 trials", "hypervolume impr."),
    ("\\citet{dudley2019crowd}", "map search", "10 per worker, pooled", "5",
     "fitted noise variance", "EI"),
    ("\\citet{kim2017hilbo}", "step frequency", "20 per person", "1",
     "fitted noise variance", "EI"),
    ("\\citet{kadner2021adaptifont}", "reading font", "95 per person", "3",
     "small fixed noise term", "UCB"),
    ("\\citet{koyama2020gallery}", "photo enhancement", "15 plane queries", "12",
     "preference likelihood", "EI over planes"),
    ("\\citet{xu2023hip}", "hip exoskeleton", "61 per run", "4", "window averaging", "EI"),
]


def tab_sources() -> str:
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{What seven human-in-the-loop optimisation studies report: evaluations, "
             "number of design parameters, how noise is handled, and the acquisition rule. "
             "The evaluation counts are not all of one kind: one study pools workers into "
             "one model and one asks preference queries.}",
             "\\label{tab:h-sources}", "\\footnotesize", "\\setlength{\\tabcolsep}{3.5pt}",
             "\\begin{tabular}{@{}llrrll@{}}", "\\toprule",
             "Study & Task & Evaluations & Param. & Noise handling & Acquisition \\\\",
             "\\midrule"]
    for row in SOURCES:
        lines.append(" & ".join(row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def pm(x: float) -> str:
    return f"{x:+.2f}".replace("-", "$-$").replace("+", "$+$")


def numbers() -> dict[str, str]:
    N: dict[str, str] = {}
    N["p1.n.problems"] = str(len(P1["problems"]))
    N["p1.clips"] = str(P1["n_negative_clips"])
    for t in map(str, P1["budgets"]):
        order = sorted(P1["arms"], key=lambda a: P1["mean_rank"][t][a])
        N[f"p1.{t}.best"] = name(order[0]) if P1["mean_rank"][t][order[0]] < \
            P1["mean_rank"][t][order[1]] else " and ".join(
                name(a) for a in order if P1["mean_rank"][t][a] == P1["mean_rank"][t][order[0]])
        for a in P1["arms"]:
            N[f"p1.{t}.rank.{a}"] = f"{P1['mean_rank'][t][a]:.2f}"
            if a != "EI":
                d = P1["diff_vs_EI"][t][a]
                N[f"p1.{t}.diff.{a}"] = pm(d["diff"])
                N[f"p1.{t}.ci.{a}"] = f"[${d['ci95'][0]:+.2f}$, ${d['ci95'][1]:+.2f}$]"
    for t in map(str, P1["budgets"]):
        pp = P1["per_problem"]
        gap = {a: {p: pp[p][t][a]["mean"] - pp[p][t]["EI"]["mean"] for p in P1["problems"]}
               for a in ("eps-RS", "eps-PF", "Exploit")}
        for a, g in gap.items():
            N[f"p1.{t}.nahead.{a}"] = str(sum(v < 0 for v in g.values()))
        far = [p for p in P1["problems"] if all(gap[a][p] > 1.0 for a in gap)]
        N[f"p1.{t}.farbehind"] = " and ".join(far) if far else "no problem"
        N[f"p1.{t}.nfarbehind"] = str(len(far))
    for p, v in A["design"].items():
        for nf, r in v["noise_sd_over_gap"].items():
            N[f"design.{p}.sdgap.{nf}"] = f"{r:.2f}" if r < 1 else f"{r:.1f}"
    # next-study arithmetic: 16 model-guided proposals after 4 initial designs
    N["next.p_no_random.eps01"] = f"{0.9 ** 16:.2f}"
    N["next.mean_random.eps01"] = f"{0.1 * 16:.1f}"
    N["p2.status"] = "complete" if HAS_P2 else "pending"
    if HAS_P2:
        N["p2.clips"] = str(P2["n_negative_clips"])
        rec = P2["cells"]["recommendation"]["40"]
        for grp, keep in (("d2", lambda d: d == 2), ("d46", lambda d: d >= 4)):
            vals = [100 * v["EI"]["mean_over_range"] for k, v in rec.items()
                    if keep(P2["problem_info"][k.split("|")[0]]["dim"])]
            N[f"p2.rec.EI.{grp}.min"] = f"{min(vals):.0f}"
            N[f"p2.rec.EI.{grp}.max"] = f"{max(vals):.0f}"
        for m in P2["metrics"]:
            for t in map(str, P2["budgets"]):
                blk = P2["mean_rank"][m][t]
                N[f"p2.{m}.{t}.ncomb"] = str(blk["n_combinations"])
                order = sorted(P2["arms"], key=lambda a: blk["ranks"][a])
                rk = blk["ranks"]
                N[f"p2.{m}.{t}.best"] = " and ".join(
                    name(a) for a in order if rk[a] == rk[order[0]])
                N[f"p2.{m}.{t}.worst"] = " and ".join(
                    name(a) for a in order if rk[a] == rk[order[-1]])
                for a in P2["arms"]:
                    N[f"p2.{m}.{t}.rank.{a}"] = half_up(blk["ranks"][a])
        for a, per in P2["within_interval_counts"].items():
            for ref, v in per.items():
                N[f"p2.within.{a}.{ref}.zero"] = str(v["n_contains_zero"])
                N[f"p2.within.{a}.{ref}.worse"] = str(v["n_arm_worse"])
                N[f"p2.within.{a}.{ref}.better"] = str(v["n_arm_better"])
                N[f"p2.within.{a}.{ref}.worse_high"] = str(v["n_arm_worse_high_noise"])
                N[f"p2.within.{a}.{ref}.worse_low"] = str(v["n_arm_worse_low_noise"])
                N[f"p2.within.{a}.{ref}.n"] = str(v["n_combinations"])
        for m in ("experienced", "best_evaluated"):
            for ref in ("EI", "LogNEI"):
                for a, per in P2["diff"][m][ref].items():
                    N[f"p2.{m}.{a}.{ref}.better"] = str(sum(v["arm_better"] for v in per.values()))
                    N[f"p2.{m}.{a}.{ref}.worse"] = str(sum(v["arm_worse"] for v in per.values()))
    return N


def main() -> None:
    fig_part1()
    out = {"h_tab_sources.tex": tab_sources()}
    if HAS_P2:
        fig_part2()
        out["h_tab_part2.tex"] = tab_part2()
    for k, v in out.items():
        (FIG / k).write_text(v)
    N = numbers()
    lines = ["% Generated by make_assets_hilo.py from results/exp_14_analysis.json. Do not edit.",
             "\\makeatletter",
             "\\newcommand{\\hilo}[1]{\\ifcsname hilo@#1\\endcsname\\csname hilo@#1\\endcsname"
             "\\else\\errmessage{undefined note number: #1}\\fi}"]
    lines += [f"\\expandafter\\def\\csname hilo@{k}\\endcsname{{{N[k]}}}" for k in sorted(N)]
    lines += ["\\makeatother", ""]
    (FIG / "h_numbers.tex").write_text("\n".join(lines))
    (FIG / "h_numbers.json").write_text(json.dumps(N, indent=1, sort_keys=True))
    print(f"note assets written; part 2 {'included' if HAS_P2 else 'pending'}; {len(N)} numbers")


if __name__ == "__main__":
    main()
