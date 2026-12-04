"""Round-2 assets (docs/posthoc_protocol_r2.md, Part 2): figures, tables and prose numbers
for the sections added in Version 2, generated from results/exp_13_analysis.json and
results/exp_13_curves.json. Every output file name starts with ``r2_``. No file written
by make_assets.py is opened for writing here, so every existing asset stays
byte-identical. Nothing is typed by hand: prose numbers reach main.tex through the
``\\rtwo{key}`` macros of figures/r2_numbers.tex.

Usage:  python report/phase3_paper/make_assets_r2.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).parent.parent.parent
FIG = Path(__file__).parent / "figures"
A = json.load(open(ROOT / "results" / "exp_13_analysis.json"))
CV = json.load(open(ROOT / "results" / "exp_13_curves.json"))
META = A["meta"]
DIMS = META["dims"]
PROBLEMS = list(DIMS)
DEATH10 = META["groups"]["all10"]
HAS_SCHED = {o: "UCB-sched" in META["arms"][o] for o in ("grad", "nsga")}
ANY_SCHED = any(HAS_SCHED.values())
HAS_RS_NSGA = "eps-RS" in META["arms"]["nsga"]
INTERIM = bool(META["interim"])
BASE = A["A9_their_runs"]  # this study's measures on their published runs 1 to 30
A10, BASE10 = A["A10"], A["A9_their_runs"]["A10"]  # Amendment R2-A4
THEIR_NAME = {"EI": "EI", "UCB-sched": "UCB", "Exploit": "Exploit", "eps-RS": "eps-RS",
              "eps-PF-exact": "eps-PF"}

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight", "axes.grid": True,
                     "grid.alpha": 0.25, "grid.linewidth": 0.5, "pdf.fonttype": 42})

# Okabe-Ito palette plus grey. The first five assignments are those of make_assets.py.
COL = {"eps-PF": "#0072B2", "UCB": "#009E73", "EI": "#E69F00", "LogEI": "#CC79A7",
       "Exploit": "#D55E00", "eps-PF-exact": "#56B4E9", "eps-RS": "#000000",
       "UCB-sched": "#F0E442", "Random": "#999999"}
OPT_NAME = {"nsga": "NSGA-II", "grad": "gradient-based"}


def arm_name(arm: str, tex: bool = True) -> str:
    if arm == "UCB":
        if not ANY_SCHED:
            return "UCB"
        return "UCB ($\\beta{=}2$)" if tex else "UCB (beta = 2)"
    return {"UCB-sched": "UCB (schedule)", "eps-PF-exact": "eps-PF (exact front)"}.get(arm, arm)


def prose_name(arm: str) -> str:
    """Arm name in running prose: the round-1 name 'exact-front eps-PF' is kept."""
    return "exact-front eps-PF" if arm == "eps-PF-exact" else arm_name(arm)


def sci(x: float) -> str:
    """Regret value for tables: two significant figures."""
    if x == 0:
        return "0"
    if x >= 0.0995:
        return f"{x:.2f}"
    mant, exp = f"{x:.1e}".split("e")
    return f"{mant}e{int(exp)}"


def sci_tex(x: float) -> str:
    s = sci(x)
    if "e" in s:
        mant, exp = s.split("e")
        return f"${mant}\\mathrm{{e}}{{{exp}}}$"
    return f"${s}$"


def pm(x: float, nd: int = 2) -> str:
    return f"{x:+.{nd}f}".replace("-", "$-$").replace("+", "$+$")


def ci(v: dict, key: str = "diff") -> str:
    lo, hi = v["ci95"]
    # a value that would print as -0.00 or +0.00 is given with three decimals
    x = v[key]
    val = f"{x:+.3f}" if (x != 0 and abs(x) < 0.005) else f"{x:+.2f}"
    return f"${val}$ [${lo:+.2f}$, ${hi:+.2f}$]"


def interim_note() -> str:
    return " Interim: computed on the arms complete at the time of this build." if INTERIM else ""


# =============================== FIGURES: convergence (A5) ===============================
def _draw(ax, opt: str, p: str, arms: list[str]) -> None:
    n_init = CV["meta"]["n_init"][p]
    x = np.arange(1, 251)
    for a in arms:
        c = CV[opt][p][a]
        ax.fill_between(x, c["q25"], c["q75"], color=COL[a], alpha=0.13, linewidth=0)
    for a in arms:
        c = CV[opt][p][a]
        ls = "--" if a == "Random" else "-"
        (line,) = ax.plot(x, c["median"], color=COL[a], lw=1.2, ls=ls, label=arm_name(a))
        if a == "UCB-sched":  # yellow needs an outline to read on white
            line.set_path_effects([pe.Stroke(linewidth=2.0, foreground="#555555"), pe.Normal()])
    ax.axvline(n_init, color="k", lw=0.6, ls=":")
    ax.set_yscale("log")
    ax.set_title(f"{p} ($d={DIMS[p]}$)", fontsize=8)
    ax.set_xlim(1, 250)


def curve_arms(opt: str, main: bool) -> list[str]:
    have = META["arms"][opt]
    if opt == "nsga":
        want = ["EI", "LogEI", "UCB", "UCB-sched", "Exploit", "eps-PF-exact", "eps-RS"]
        if not main:
            want.insert(5, "eps-PF")
    else:
        want = ["EI", "LogEI", "UCB", "UCB-sched", "Exploit", "eps-PF", "eps-RS", "Random"]
    return [a for a in want if a in have]


def fig_main() -> None:
    probs = META["main_curve_problems"]
    arms = curve_arms("nsga", main=True)
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.25))
    for ax, p in zip(axes, probs, strict=True):
        _draw(ax, "nsga", p, arms)
        ax.set_xlabel("evaluations")
    axes[0].set_ylabel("median regret")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=len(arms), frameon=False, fontsize=7.5,
               handlelength=1.6, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(FIG / "r2_fig_convergence_main.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def fig_appendix(opt: str) -> None:
    arms = curve_arms(opt, main=False)
    fig, axes = plt.subplots(3, 4, figsize=(7.2, 6.0))
    flat = axes.ravel()
    for ax, p in zip(flat[:11], PROBLEMS, strict=True):
        _draw(ax, opt, p, arms)
    for ax in flat[8:11]:
        ax.set_xlabel("evaluations")
    for ax in axes[:, 0]:
        ax.set_ylabel("median regret")
    flat[11].axis("off")
    h, lab = flat[0].get_legend_handles_labels()
    flat[11].legend(h, lab, loc="center", frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / f"r2_fig_convergence_app_{opt}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


# =============================== TABLES ===============================
def tab_table2(opt: str, label: str, compact: bool = False) -> str:
    """A1, primary variant. compact: medians only (main text); else median over unscaled MAD."""
    blk = A["A1"][opt]
    arms = list(blk["arms"])
    what = ("Median regret at $T=250$" if compact else
            "Median regret at $T=250$ (upper value) and unscaled MAD (lower value)")
    more = (" The MADs are in Table~\\ref{tab:r2-table2-nsga-full}." if compact else "")
    lines = ["\\begin{table}[t]", "\\centering",
             f"\\caption{{{what} over the 30 seeds, {OPT_NAME[opt]} optimiser, constructed as "
             "Table~2 of De~Ath et al.\\ is, with arms as columns. Dark shading marks the "
             "lowest median of a row. Light shading marks arms that a one-sided paired "
             "Wilcoxon signed-rank test with Holm--Bonferroni correction over the other arms "
             f"of the row does not separate from it at $0.05$.{more} Post hoc."
             f"{interim_note()}}}",
             f"\\label{{{label}}}", "\\scriptsize", "\\setlength{\\tabcolsep}{3.5pt}",
             "\\begin{tabular}{lr" + "r" * len(arms) + "}", "\\toprule",
             "Problem & $d$ & " + " & ".join(arm_name(a) for a in arms) + " \\\\", "\\midrule"]
    for p in PROBLEMS:
        b = blk["problems"][p]
        top, bot = [], []
        for a in arms:
            shade = ("\\cellcolor{black!28}" if a == b["best"] else
                     "\\cellcolor{black!10}" if a in b["primary"]["equivalent"] else "")
            top.append(shade + sci_tex(b["median"][a]))
            bot.append(shade + sci_tex(b["mad_unscaled"][a]))
        lines.append(f"{p} & {DIMS[p]} & " + " & ".join(top) + " \\\\")
        if not compact:
            lines.append(" & & " + " & ".join(bot) + " \\\\[1.5pt]")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def tab_code_variant() -> str:
    """A1, appendix variant: equivalence sets as his released code computes them."""
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Equivalence sets of Tables~\\ref{tab:r2-table2-nsga} and "
             "\\ref{tab:r2-table2-grad} under the two variants of the test. Text variant: "
             "one-sided test, as the paper of De~Ath et al.\\ states it. Code variant: "
             "two-sided test, as their released code computes it (finding F3); under the code "
             "variant the MAD is also "
             "multiplied by $1.4826$ (finding F2), which rescales the lower values of "
             "Tables~\\ref{tab:r2-table2-nsga} and~\\ref{tab:r2-table2-grad} and changes "
             f"nothing else. Post hoc.{interim_note()}}}",
             "\\label{tab:r2-code-variant}", "\\scriptsize",
             "\\begin{tabular}{@{}llp{0.14\\textwidth}p{0.25\\textwidth}p{0.25\\textwidth}@{}}",
             "\\toprule",
             "Optimiser & Problem & Lowest median & Equivalent, text variant & "
             "Equivalent, code variant \\\\", "\\midrule"]
    for opt in ("nsga", "grad"):
        for p in PROBLEMS:
            b = A["A1"][opt]["problems"][p]
            e1 = ", ".join(arm_name(a) for a in b["primary"]["equivalent"]) or "none"
            e2 = ", ".join(arm_name(a) for a in b["code"]["equivalent"]) or "none"
            lines.append(f"{OPT_NAME[opt]} & {p} & {arm_name(b['best'])} & {e1} & {e2} \\\\")
        if opt == "nsga":
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def n_code_variant_changes() -> int:
    n = 0
    for opt in ("nsga", "grad"):
        for p in PROBLEMS:
            b = A["A1"][opt]["problems"][p]
            n += int(set(b["primary"]["equivalent"]) != set(b["code"]["equivalent"]))
    return n


def tab_sidebyside_app() -> str:
    a2 = A["A2"]
    methods = a2["methods_available"]
    ro = A["reference_optima"]
    bf = ro["BraninForrester"]["difference"]
    lines = ["\\begin{table}[p]", "\\centering",
             "\\caption{Side by side with the published runs of De~Ath et al.: median regret "
             "(unscaled MAD) at $T=250$ for their 51 runs, their runs 1 to 30 (the initial "
             "designs this study's 30 seeds start from) and this study's NSGA-II arm. Their "
             "columns are recomputed with this study's reference optimum. They equal the "
             "medians of their Table~2 except on logSixHumpCamel (finding F1) and on "
             f"BraninForrester, where their stored optimum is rounded to five decimals and "
             f"lies {sci_tex(bf)} from ours. Within a problem the lowest median of each "
             "column is in bold; on WangFreitas the medians of the methods other than eps-RS "
             "agree to the printed precision. "
             f"Post hoc.{interim_note()}}}",
             "\\label{tab:r2-sidebyside-full}", "\\scriptsize",
             "\\begin{tabular}{llrrr}", "\\toprule",
             "Problem & Method & their 51 runs & their runs 1--30 & this study, 30 seeds \\\\",
             "\\midrule"]
    for p in DEATH10:
        row = a2["problems"][p]["methods"]
        low = {k: min(row[m][k]["median"] for m in methods) for k in ("his51", "his30", "ours30")}
        for i, m in enumerate(methods):
            v = row[m]
            cells = [(f"{{\\boldmath {sci_tex(v[k]['median'])}}}" if v[k]["median"] == low[k]
                      else sci_tex(v[k]["median"])) + f" ({sci_tex(v[k]['mad'])})"
                     for k in ("his51", "his30", "ours30")]
            lines.append(f"{p if i == 0 else ''} & {arm_name(m)} & " + " & ".join(cells) + " \\\\")
        lines.append("\\addlinespace[2pt]")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def budget_rows(opt: str) -> list[str]:
    want = (["eps-PF-exact", "eps-RS", "eps-PF"] if opt == "nsga" else ["eps-PF", "eps-RS"])
    return [a for a in want if a in META["arms"][opt]]


def budget_label(opt: str, a: str) -> str:
    return arm_name(a) + (" (pre-registered)" if (opt == "nsga" and a == "eps-PF") else "")


def tab_budget_full(opt: str) -> str:
    lines = ["\\begin{table}[t]", "\\centering",
             f"\\caption{{Mean log regret by evaluation budget $T$ under the {OPT_NAME[opt]} "
             "optimiser, per arm, over the ten problems of De~Ath et al.\\ and their low- "
             "($d\\leq2$) and high-dimensional ($d\\geq6$) subsets. Lower is better. "
             f"Post hoc.{interim_note()}}}",
             f"\\label{{tab:r2-budget-full-{opt}}}", "\\footnotesize",
             "\\setlength{\\tabcolsep}{4pt}",
             "\\begin{tabular}{l" + "r" * 12 + "}", "\\toprule",
             " & \\multicolumn{4}{c}{All 10} & \\multicolumn{4}{c}{High-$d$} & "
             "\\multicolumn{4}{c}{Low-$d$} \\\\",
             "Arm & " + " & ".join(["50", "100", "150", "250"] * 3) + " \\\\", "\\midrule"]
    m = A["A4"][opt]["mean_log_regret"]
    for a in META["arms"][opt]:
        cells = [f"${m[g][a][t]:+.2f}$" for g in ("all10", "highd", "lowd")
                 for t in ("50", "100", "150", "250")]
        lines.append(f"{arm_name(a)} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def tab_budget_main() -> str:
    lines = ["\\begin{table}[htbp]", "\\centering",
             "\\caption{Advantage of the eps-greedy arms over EI by evaluation budget $T$: "
             "difference in mean log regret over the ten problems of De~Ath et al.\\ (EI minus "
             "the arm, positive when the arm is better). First line: 95\\% bootstrap interval "
             "that resamples seeds within problems. Second line: the interval that resamples "
             "problems, as in Section~\\ref{sec:h3}. The pre-registered eps-PF shares EI's "
             f"acquisition search; the exact-front arm does not. Post hoc.{interim_note()}}}",
             "\\label{tab:r2-budget}", "\\scriptsize", "\\setlength{\\tabcolsep}{2.5pt}",
             "\\begin{tabular}{llrrrr}", "\\toprule",
             "Optimiser & Arm & $T=50$ & $T=100$ & $T=150$ & $T=250$ \\\\", "\\midrule"]
    ts = ("50", "100", "150", "250")
    for opt in ("nsga", "grad"):
        adv = A["A4"][opt]["advantage_over_EI"]["all10"]
        for i, a in enumerate(budget_rows(opt)):
            c1 = [ci(adv[a][t]) for t in ts]
            c2 = [f"[${adv[a][t]['ci95_problems'][0]:+.2f}$, "
                  f"${adv[a][t]['ci95_problems'][1]:+.2f}$]" for t in ts]
            lines.append(f"{OPT_NAME[opt] if i == 0 else ''} & {budget_label(opt, a)} & "
                         + " & ".join(c1) + " \\\\")
            lines.append(" & \\quad over problems & " + " & ".join(c2) + " \\\\[1.5pt]")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]


def family_note() -> str:
    """Holm families behind the counts, per optimiser, as the analysis forms them."""
    c = A["A3"]["C1"]["numbers"]
    bits = []
    for opt in ("nsga", "grad"):
        n = len(c[opt]["counts_of_10"]) * len(c[opt]["comparators"])
        bits.append(f"{WORDS[n]} comparison{'s' if n != 1 else ''} per problem under "
                    f"{'NSGA-II' if opt == 'nsga' else 'the gradient-based optimiser'}")
    ns = [len(c[opt]["counts_of_10"]) * len(c[opt]["comparators"]) for opt in ("nsga", "grad")]
    inner = (f"{WORDS[ns[0]]} comparison{'s' if ns[0] != 1 else ''} per problem under each "
             "optimiser" if ns[0] == ns[1] else " and ".join(bits))
    return ("The Holm family is the eps-greedy arms of the rules with their comparators under "
            "that optimiser (" + inner + "); the pre-registered arm is tested on its own.")


def tab_budget_counts() -> str:
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{The eps-greedy arms against EI by evaluation budget $T$, in two "
             "scale-free forms. The first is the number of the ten problems of De~Ath et al.\\ "
             "on which the arm is at least as effective as EI (definition in "
             f"Table~\\ref{{tab:r2-rules}}). {family_note()} "
             "The second is the probability that a run of the arm "
             "ends with lower regret than a run of EI, averaged over the ten problems, with a "
             "95\\% bootstrap interval that resamples seeds within problems. "
             f"Post hoc.{interim_note()}}}",
             "\\label{tab:r2-budget-counts}", "\\scriptsize", "\\setlength{\\tabcolsep}{4pt}",
             "\\begin{tabular}{llrrrr}", "\\toprule",
             "Optimiser & Arm & $T=50$ & $T=100$ & $T=150$ & $T=250$ \\\\", "\\midrule"]
    c1 = A["A3"]["C1"]["numbers"]
    ts = ("50", "100", "150", "250")
    for opt in ("nsga", "grad"):
        poi = A["A4"][opt]["prob_improvement_over_EI"]
        for i, a in enumerate(budget_rows(opt)):
            if opt == "nsga" and a == "eps-PF":
                cnt = c1["nsga"]["preregistered_eps_PF"]["vs_EI_of_10_by_budget"]
            else:
                cnt = c1[opt]["counts_of_10_by_budget"][a]["EI"]
            lines.append(f"{OPT_NAME[opt] if i == 0 else ''} & {budget_label(opt, a)}: "
                         "problems of 10 & " + " & ".join(str(cnt[t]) for t in ts) + " \\\\")
            lines.append(" & \\quad probability & " + " & ".join(
                f"{poi[a][t]['prob']:.2f} [{poi[a][t]['ci95'][0]:.2f}, {poi[a][t]['ci95'][1]:.2f}]"
                for t in ts) + " \\\\[1.5pt]")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def tab_s1() -> str:
    n = A["A3"]["S1"]["numbers"]["nsga"]
    arms = [x for x in n if x != "eps-PF"]
    which = ("the exact-front eps-PF arm" if arms == ["eps-PF-exact"]
             else "each eps-greedy arm of the rules")
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Per-problem numbers behind row S1 of Table~\\ref{tab:r2-claims}: median "
             f"regret of EI and of {which} under NSGA-II at $T=50$ and "
             "$T=250$. The last two columns say whether EI has the higher median at $T=50$ "
             "and whether the ratio of "
             "EI's median to the arm's shrinks by $T=250$. On WangFreitas the medians of EI "
             "and of the exact-front eps-PF arm agree to the printed precision, and most of "
             "their runs stall. "
             f"Post hoc.{interim_note()}}}",
             "\\label{tab:r2-s1}", "\\footnotesize",
             "\\begin{tabular}{lrrrrcc}", "\\toprule",
             " & \\multicolumn{2}{c}{$T=50$} & \\multicolumn{2}{c}{$T=250$} & EI behind & "
             "Ratio \\\\",
             "Problem & EI & arm & EI & arm & at $T=50$ & shrinks \\\\", "\\midrule"]
    for i, x in enumerate(arms):
        if len(arms) > 1:
            if i:
                lines.append("\\midrule")
            lines.append(f"\\multicolumn{{7}}{{l}}{{\\emph{{{arm_name(x)}}}}} \\\\")
        for p, v in n[x]["per_problem"].items():
            lines.append(f"{p} & {sci_tex(v['EI_median_50'])} & {sci_tex(v['arm_median_50'])} & "
                         f"{sci_tex(v['EI_median_250'])} & {sci_tex(v['arm_median_250'])} & "
                         f"{'yes' if v['EI_slower_at_50'] else 'no'} & "
                         f"{'yes' if v['ratio_shrinks'] else 'no'} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def pval(x: float) -> str:
    return "$<0.001$" if x < 0.001 else f"{x:.3f}"


def n_family_c1() -> str:
    c = A["A3"]["C1"]["numbers"]["nsga"]
    n = len(c["counts_of_10"]) * len(c["comparators"])
    return "one comparison" if n == 1 else f"{WORDS[n]} comparisons"


def tab_c1() -> str:
    c1 = A["A3"]["C1"]["numbers"]["nsga"]
    ex = c1["per_problem"]
    pre = c1["preregistered_eps_PF"]["per_problem"]
    arms = list(c1["counts_of_10"])  # status-setting arms
    head = " & ".join(f"\\multicolumn{{3}}{{c}}{{{arm_name(x)}}}" for x in arms)
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Per-problem numbers behind row C1 of Table~\\ref{tab:r2-claims}, "
             "NSGA-II, $T=250$: median regret of EI and of each eps-greedy arm, a $p$-value, "
             "and whether the arm counts as at least as effective as EI. The $p$-value comes "
             "from the one-sided paired Wilcoxon test whose alternative is that EI is better. "
             "For the status-setting arms it is Holm-adjusted over their comparisons on that "
             f"problem ({n_family_c1()}); the pre-registered arm is tested on its own. "
             f"Post hoc.{interim_note()}}}",
             "\\label{tab:r2-c1}", "\\scriptsize" if len(arms) > 1 else "\\footnotesize",
             "\\setlength{\\tabcolsep}{4pt}",
             "\\begin{tabular}{lr" + "rrc" * (len(arms) + 1) + "}", "\\toprule",
             " & & " + head + " & \\multicolumn{3}{c}{eps-PF (pre-registered)} \\\\",
             "Problem & EI" + " & median & $p$ & at least" * (len(arms) + 1) + " \\\\",
             "\\midrule"]
    for p in DEATH10:
        first = ex[p][f"{arms[0]}|EI"]
        cells = [sci_tex(first["median_y"])]
        for x in arms:
            a = ex[p][f"{x}|EI"]
            cells += [sci_tex(a["median_x"]), pval(a["p_holm_y_better"]),
                      "yes" if a["at_least_as_effective"] else "no"]
        b = pre[p]
        cells += [sci_tex(b["median_x"]), pval(b["p_holm_y_better"]),
                  "yes" if b["at_least_as_effective"] else "no"]
        lines.append(f"{p} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


IMPL_FACTS = [
    ("EI, UCB and Exploit return the member of the NSGA-II $(\\mu,\\sigma)$ front with the "
     "best acquisition value. eFront and eRandom build the same front and take their exploit "
     "step from it. PI does not use the front.",
     "\\texttt{acq\\_func\\_optimisers.py}, classes at lines 88, 100 and 176; eFront at 121, "
     "eRandom at 135; PI at 189"),
    ("Exploit step of eFront and eRandom: the front member with the best posterior mean.",
     "\\texttt{egreedy\\_acq\\_funcs\\_minimize.py}, lines 50 and 98"),
    ("Front: the non-dominated subset of the archive of points the optimiser evaluated, "
     "an archive sized for $5000d$ evaluations.",
     "\\texttt{nsga2\\_pareto\\_front.py}, lines 107 to 109, 122 to 123 and 137; "
     "\\texttt{optimizer.py}, line 174 (budget $5000d$)"),
    ("Surrogate: GPy regression with a Mat\\'ern-5/2 kernel without ARD, no output "
     "normaliser, Gaussian noise fixed at $10^{-6}$, ten restarts. A footnote of their "
     "paper (p.~11) says the observations are standardised as part of the GP modelling; "
     "we did not find that step in the released code.",
     "\\texttt{optimizer.py}, lines 263 to 273"),
    ("UCB: $\\beta_t$ of Theorem~2 of \\citet{srinivas2010gpucb} with $a=b=1$, "
     "$\\delta=0.01$, $t$ the number of evaluations so far plus one, and $r$ the longest "
     "side of the problem's box.",
     "\\texttt{standard\\_acq\\_funcs\\_minimize.py}, lines 113, 170, 176 to 182; "
     "\\texttt{acq\\_func\\_optimisers.py}, line 114"),
    ("Stored optimum of BraninForrester: $-16.64402$, five decimals.",
     "\\texttt{test\\_problems/synthetic\\_problems.py}, line 175"),
]


def tab_impl() -> str:
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Facts about the released code of De~Ath et al.\\ (repository "
             "\\texttt{georgedeath/egreedy}, commit \\texttt{4ab1a991}) on which this paper "
             "relies beyond the four confirmed findings. We read them from the code. They were "
             "not put to the authors. The stored BraninForrester value appears, without "
             "comment, in the notes the first author read; that it is rounded was not raised.}",
             "\\label{tab:r2-impl}", "\\footnotesize",
             "\\begin{tabular}{@{}p{0.52\\textwidth}p{0.43\\textwidth}@{}}", "\\toprule",
             "Fact & File and line \\\\", "\\midrule"]
    for fact, where in IMPL_FACTS:
        lines.append(f"{fact} & {where} \\\\")
        lines.append("\\addlinespace[2pt]")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def tab_ucb() -> str | None:
    """A6: UCB (schedule) against the other arms. Written only when an arm is complete."""
    if not ANY_SCHED:
        return None
    lines = ["\\begin{table}[htbp]", "\\centering",
             "\\caption{UCB (schedule) against the other arms at $T=250$, over the ten problems "
             "of De~Ath et al.\\ and their high- ($d\\geq6$) and low-dimensional ($d\\leq2$) "
             "subsets. The difference in mean log regret is UCB (schedule) minus the other "
             "arm, negative when the schedule arm is better, with a 95\\% bootstrap interval "
             "that resamples seeds within problems; the line below gives the interval that "
             "resamples problems. The probability is that a run of UCB (schedule) ends with "
             "lower regret than a run of the other arm, with a seed-level interval. "
             f"Post hoc.{interim_note()}}}",
             "\\label{tab:r2-ucb}", "\\scriptsize", "\\setlength{\\tabcolsep}{4pt}",
             "\\begin{tabular}{lllrrr}", "\\toprule",
             "Optimiser & Other arm & & All 10 & High-$d$ & Low-$d$ \\\\", "\\midrule"]
    groups = ("all10", "highd", "lowd")
    for opt in ("nsga", "grad"):
        blk = A["A6"][opt]
        if blk["status"] != "complete":
            continue
        for i, (o, v) in enumerate(blk["pairs"].items()):
            d = [v[g]["diff_mean_log_regret"] for g in groups]
            pr = [v[g]["prob_improvement"] for g in groups]
            lines.append(f"{OPT_NAME[opt] if i == 0 else ''} & {arm_name(o)} & difference & "
                         + " & ".join(ci(x) for x in d) + " \\\\")
            lines.append(" & & \\quad over problems & " + " & ".join(
                f"[${x['ci95_problems'][0]:+.2f}$, ${x['ci95_problems'][1]:+.2f}$]" for x in d)
                + " \\\\")
            def prob_cell(x):
                if 0 < x["prob"] < 0.005:  # would print as 0.00: three decimals throughout
                    return (f"${x['prob']:.3f}$ [${x['ci95'][0]:.3f}$, "
                            f"${x['ci95'][1]:.3f}$]")
                return ci(x, "prob").replace("+", "")
            lines.append(" & & probability & " + " & ".join(prob_cell(x) for x in pr)
                         + " \\\\[1.5pt]")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


# =============================== CLAIMS TABLE (A3) ===============================
def pct(x: float) -> str:
    return f"{100 * x:.0f}\\%"


def cidx(v: dict, key: str = "diff") -> str:
    """value (seed-level interval; problem-level interval), each labelled"""
    lo, hi = v["ci95"]
    out = f"${v[key]:+.2f}$ (seeds within problems [${lo:+.2f}$, ${hi:+.2f}$]"
    if "ci95_problems" in v:
        pl, ph = v["ci95_problems"]
        out += f"; over problems [${pl:+.2f}$, ${ph:+.2f}$]"
    return out + ")"


def and_join(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def their(key: str, sub: str | None = None) -> str:
    """Word that the status rule yields on their published runs 1 to 30 (Amendment R2-A3)."""
    w = BASE["status_words"][key]
    return w[sub] if sub else w


def claims_rows() -> list[tuple[str, str, str, str]]:
    a3 = A["A3"]
    rows = []
    b1, begs = BASE["B1"], BASE["status_arms"]
    epf = "exact-front eps-PF"
    his_run = ", ".join(prose_name(m) for m in a3["C3"]["numbers"]["his_methods"]["arms"])

    # C1
    n = a3["C1"]["numbers"]
    cn, cg = n["nsga"]["counts_of_10"], n["grad"]["counts_of_10"]
    pre = n["nsga"]["preregistered_eps_PF"]
    advs = n["nsga"]["advantage_over_EI_all10_by_budget"]
    cbs = n["nsga"]["counts_of_10_by_budget"]
    has_s = all("UCB-sched" in v for v in cn.values())
    head = ("NSGA-II, $T=250$, problems of 10 on which the arm is at least as effective as EI"
            + (" and as UCB (schedule)" if has_s else "") + ": ")
    parts = [f"{prose_name(x)} {v['EI']}" + (f" and {v['UCB-sched']}" if has_s else "")
             for x, v in cn.items()]
    has_sg = all("UCB-sched" in v for v in cg.values())
    grad_txt = ("Gradient-based, against EI" + (" and UCB (schedule)" if has_sg else "") + ": "
                + ", ".join(f"{prose_name(x)} {v['EI']}"
                            + (f" and {v['UCB-sched']}" if has_sg else "")
                            for x, v in cg.items()))
    bud_txt = ("Budget (NSGA-II, against EI): advantage in mean log regret at $T=50$ and "
               "$T=250$, " + ", ".join(
                   f"{prose_name(x)} ${advs[x]['50']['diff']:+.2f}$ and "
                   f"${advs[x]['250']['diff']:+.2f}$" for x in advs)
               + "; at least as effective at $T=50$ on "
               + and_join([str(cbs[x]['EI']['50']) for x in advs]) + " of 10")
    badv = b1["advantage_over_EI"]["all10"]
    base_txt = ("Their runs: " + ", ".join(
        f"{THEIR_NAME[x]} ${badv[x]['50']['diff']:+.2f}$ and ${badv[x]['250']['diff']:+.2f}$"
        for x in begs) + " (Table~\\ref{tab:r2-baseline})")
    ev = (head + ", ".join(parts) + f"; the pre-registered eps-PF against EI {pre['vs_EI_of_10']}. "
          + grad_txt + ". " + bud_txt
          + " (Tables~\\ref{tab:r2-budget} and~\\ref{tab:r2-budget-counts}). " + base_txt + ".")
    by = a3["C1"]["status_T250_by_comparator"]
    if a3["C1"]["status_T250"] is None:
        st = (f"Against EI at $T=250$: {by['EI']}. Against UCB under their schedule: "
              f"{by['UCB-sched']}. ")
    else:
        st = f"$T=250$: {a3['C1']['status_T250']}"
        w2 = A10["nsga"]["D7_C1_counts_family_of_two"]["word_T250"]
        st += (f" ({w2} with two comparisons per arm). " if w2 and w2 != a3["C1"]["status_T250"]
               else ". ")
    st += (f"Budget: {a3['C1']['status_budget']} under our measure. "
           f"Their runs: {their('C1_T250')}; budget {their('C1_budget')} in point estimate.")
    rows.append(("C1", "eps-greedy algorithms are generally at least as effective as "
                 "conventional acquisition functions (e.g.\\ EI and UCB), particularly with a "
                 "limited budget (Abstract).", ev, st))

    # C2
    n = a3["C2"]["numbers"]
    nb = n["nsga"]["n_of_3_d10_by_comparator"]
    fx = n["nsga"]["n_of_3_d10_vs_fixed_beta_UCB"]
    ag = A["A4"]["nsga"]["advantage_over_EI"]
    ucb_fixed = arm_name("UCB") if ANY_SCHED else "UCB with $\\beta=2$"
    status_arms = [x for x in nb if x != "eps-PF"]
    c2_s = all("UCB-sched" in nb[x] for x in status_arms)
    arm_txt = ("problems on which the arm has a lower median than EI"
               + (" and than UCB (schedule)" if c2_s else "") + ": "
               + ", ".join(f"{prose_name(x)} {nb[x]['EI']}"
                           + (f" and {nb[x]['UCB-sched']}" if c2_s else "")
                           for x in status_arms))
    gb = n["grad"]["n_of_3_d10_by_comparator"]
    if any("UCB-sched" in v for v in gb.values()):
        grad_txt = ("Gradient-based, against EI and UCB (schedule): "
                    + ", ".join(f"{prose_name(x)} {v['EI']} and {v['UCB-sched']}"
                                for x, v in gb.items()))
    else:
        grad_txt = ("Gradient-based, against EI: "
                    + ", ".join(f"{prose_name(x)} {v['EI']}" for x, v in gb.items()))
    blead = BASE["B3"]["lead_over_EI"]
    nowf_lead = A10["nsga"]["lead_over_EI_lowd_without_WangFreitas"]
    pg_all = A10["nsga"]["prob_improvement_over_EI_by_group"]
    bpg_all = BASE10["prob_improvement_over_EI_by_group"]

    def two(fn, arms):
        return ", ".join(f"{nm} {fn(x)}" for x, nm in arms)

    ours_arms = [(x, prose_name(x)) for x in status_arms]
    their_arms = [(x, THEIR_NAME[x]) for x in begs]
    ev = (f"Their three $d=10$ problems, NSGA-II, {arm_txt}; the pre-registered eps-PF, "
          f"against EI, {nb['eps-PF']['EI']}"
          + ". Outside the rules, lead over EI in mean log regret at $d\\leq2$ and "
          "$d\\geq6$: "
          + two(lambda x: f"${ag['lowd'][x]['250']['diff']:+.2f}$ ($"
                          + f"{nowf_lead[x]['diff']:+.2f}$ without WangFreitas) and "
                          f"${ag['highd'][x]['250']['diff']:+.2f}$", ours_arms)
          + "; probability that a run ends below a run of EI: "
          + two(lambda x: f"{pg_all[x]['lowd']['prob']:.2f} and "
                          f"{pg_all[x]['highd']['prob']:.2f}", ours_arms)
          + " (their runs: Table~\\ref{tab:r2-baseline}).")
    by = a3["C2"]["status_by_comparator"]
    st = (f"Against EI: {by['EI']}. Against UCB under their schedule: {by['UCB-sched']}."
          if a3["C2"]["status"] is None
          else a3["C2"]["status"].capitalize() + " by the rule (medians at $d=10$).")
    st += (f" Their runs: {their('C2')}. Whether the lead is larger in higher $d$ is outside "
           "the rule.")
    rows.append(("C2", "In higher dimensions eps-greedy approaches have improved performance "
                 "over conventional approaches (Abstract). Our reading of their Table~2: at "
                 "$d=10$ the three lowest medians are eps-RS, eps-PF and Exploit.", ev, st))

    # C3
    n = a3["C3"]["numbers"]
    al, hm, ei = n["all_nsga_arms"], n["his_methods"], n["either_eps_PF_arm_among_every_arm"]
    wf = a3["S3"]["numbers"]["nsga"]
    wf_lo = min(v["stall_fraction"] for k, v in wf.items() if not k.startswith("_"))
    cands = al["candidates"]
    if len(cands) == 1:
        subj = f"{prose_name(cands[0])} has"
        alone = ""
    else:
        subj = ("an eps-greedy arm of the rules ("
                + " or ".join(prose_name(c) for c in cands) + ") has")
        alone = " Alone: " + ", ".join(
            f"{prose_name(c)} {al['by_arm'][c]['n_lowest_median_of_10']} and "
            f"{al['by_arm'][c]['n_not_separated_of_10']}" for c in cands) + "."
    ev = (f"Among the NSGA-II arms other than the pre-registered eps-PF, {subj} the "
          "lowest median on "
          f"{al['n_lowest_median_of_10']} of 10 problems and is not separated from it on "
          f"{al['n_not_separated_of_10']} more (together {al['n_of_4_highd']} of the 4 with "
          "$d\\geq6$)."
          + alone)
    if al["WangFreitas_hit"]:
        if wf_lo > 0.5:  # every arm stalls on most runs: the lowest median is nominal
            ev += (" One of them is WangFreitas, where at least "
                   f"{int(100 * wf_lo)}\\% of the runs of every arm stall; without it the "
                   f"count is {al['n_of_9_without_WangFreitas']} of 9.")
        else:
            ev += (" One of them is WangFreitas (row S3); without it the count is "
                   f"{al['n_of_9_without_WangFreitas']} of 9.")
    bc3 = BASE["B4"]["C3"]
    all_here = len(hm["arms"]) == len(BASE["methods"])
    ev += (" Among "
           + (f"the {WORDS[len(hm['arms'])]} of their methods run here"
              if all_here else f"their methods run here ({his_run})")
           + f": {hm['n_of_10']} of 10; in their runs: {bc3['n_of_10']} of 10.")
    st = a3["C3"]["status"].capitalize() + (", at the threshold of the rule."
                                            if a3["C3"]["at_threshold"] else ".")
    st += f" Their runs: {their('C3')}."
    rows.append(("C3", "The Abstract suggests that the most effective strategy, particularly "
                 "in higher dimensions, is mostly greedy with occasional exploration; the "
                 "Conclusion calls this an effective strategy.", ev, st))

    # C4
    n = a3["C4"]["numbers"]["his_methods"]
    ev = (f"Among their methods run here, Exploit has the lowest median or is not separated "
          f"from it on {n['n_of_3_d10']} of the 3 problems with $d=10$ and on "
          f"{n['n_of_4_highd']} of the 4 with $d\\geq6$. The pre-registered criterion H2a, a "
          "different rule on the same question, was not met (Section~\\ref{sec:h2a}). Exploit "
          "was not run under the exact-front mechanics. "
          f"Their runs, among {WORDS[len(BASE['methods'])]} methods: "
          f"{BASE['B4']['C4']['n_of_3_d10']} of 3 and {BASE['B4']['C4']['n_of_4_highd']} of 4")
    like = BASE10["D4"]["C4_among_methods_with_an_arm_here"]
    if len(like["methods"]) < len(BASE["methods"]):
        ev += (f"; among the {WORDS[len(like['methods'])]} run here: {like['n_of_3_d10']} of 3 "
               f"and {like['n_of_4_highd']} of 4")
    ev += "."
    rows.append(("C4", "Pure exploitation is competitive on most of the higher-dimensional "
                 "problems, attributed to exploration induced by an inaccurate surrogate "
                 "(Sec.~4; Conclusion).", ev,
                 f"Performance: {a3['C4']['status_performance']} by the post-hoc rule at "
                 "$d=10$" + (", at its threshold" if n["n_of_3_d10"] == 2 else "")
                 + f"; H2a not met. Their runs: {their('C4_performance')}. "
                 "Mechanism: not tested."))

    # C5
    rows.append(("C5", "The algorithms are not sensitive to the precise value of $\\epsilon$ "
                 "(Conclusion; Sec.~4).",
                 "Only $\\epsilon=0.1$ was run. Two untransformed problems exist under the "
                 "gradient-based optimiser and are outside the analysed scope.", "Not tested."))

    # S1
    n = a3["S1"]["numbers"]["nsga"]
    s1_arms = [x for x in n if x != "eps-PF"]
    vp = n["eps-PF"]
    wf_s1 = a3["S3"]["numbers"]["nsga"]
    bits = []
    for x in s1_arms:
        v = n[x]
        t = f"{prose_name(x)} {v['n_a_of_10']} and {v['n_b_of_10']}"
        wfp = v["per_problem"]["WangFreitas"]
        bits.append(t)
    ev = ("NSGA-II, problems of 10 on which EI has the higher median regret at $T=50$, and "
          "on which its ratio to the arm shrinks by $T=250$: " + "; ".join(bits)
          + " (Table~\\ref{tab:r2-s1})"
          + f"; the pre-registered eps-PF {vp['n_a_of_10']} and {vp['n_b_of_10']}.")
    sg = a3["S1"]["numbers"]["grad"]
    ev += (" Gradient-based: "
           + ", ".join(f"{prose_name(x)} {w['n_a_of_10']} and {w['n_b_of_10']}"
                       for x, w in sg.items()) + ".")
    bs1 = BASE["B5"]["S1"]["numbers"]
    ev += (" Their runs: " + ", ".join(
        f"{THEIR_NAME[x]} {bs1[x]['n_a_of_10']} and {bs1[x]['n_b_of_10']}" for x in begs)
        + ".")
    s1_edge = (a3["S1"]["status"] == "partly consistent"
               and all(n[x]["n_both_of_10"] < 4 for x in s1_arms)
               and min(max(n[x]["n_a_of_10"], n[x]["n_b_of_10"]) for x in s1_arms) == 6)
    rows.append(("S1", "EI tends to improve more slowly at first and then catches up to a "
                 "varying degree (Sec.~4).", ev,
                 f"{a3['S1']['status'].capitalize()}"
                 + (", at the threshold of the rule" if s1_edge else "")
                 + (" (every arm has to reach the second level; Table~\\ref{tab:r2-rules})"
                    if (a3["S1"]["status"] == "not consistent" and any(
                        max(n[x]["n_a_of_10"], n[x]["n_b_of_10"]) >= 6 or n[x]["n_both_of_10"] >= 4
                        for x in s1_arms)) else "")
                 + f". Their runs: {their('S1')}."))

    # S2
    s2 = a3["S2"]["numbers"]["nsga"]
    if s2["status"] == "complete":
        ev = (f"Their four problems with $d\\geq6$, NSGA-II: UCB (schedule) has a higher "
              f"median regret than {and_join([prose_name(o) for o in s2['poor_vs']])} on "
              f"{s2['n_poor_of_4']} of 4, and {arm_name('UCB')} is significantly better than "
              f"UCB (schedule) on {s2['n_fixed_beta_significantly_better_of_4']} of 4 "
              "(Tables~\\ref{tab:r2-ucb} and~\\ref{tab:r2-table2-nsga}). Outside the rules: "
              "UCB (schedule) is behind " + arm_name("UCB") + " in mean log regret by "
              f"${abs(A['A6']['nsga']['pairs']['UCB']['lowd']['diff_mean_log_regret']['diff']):.2f}$ "
              "at $d\\leq2$ and "
              f"${abs(A['A6']['nsga']['pairs']['UCB']['highd']['diff_mean_log_regret']['diff']):.2f}$ "
              "at $d\\geq6$, and one of its runs ends below a run of that arm with "
              "probability "
              f"{A['A6']['nsga']['pairs']['UCB']['lowd']['prob_improvement']['prob']:.2f} and "
              f"{A['A6']['nsga']['pairs']['UCB']['highd']['prob_improvement']['prob']:.2f}.")
        for g_ in ("lowd", "highd"):  # the sentence above says "behind"
            assert A["A6"]["nsga"]["pairs"]["UCB"][g_]["diff_mean_log_regret"]["diff"] > 0
        s2g = a3["S2"]["numbers"]["grad"]
        if s2g["status"] == "complete":
            ev += (" Gradient-based: UCB (schedule) has a higher median regret than "
                   f"{and_join([prose_name(o) for o in s2g['poor_vs']])} on "
                   f"{s2g['n_poor_of_4']} of 4, and {arm_name('UCB')} is significantly "
                   f"better on {s2g['n_fixed_beta_significantly_better_of_4']} of 4.")
        st = (f"Schedule part: {a3['S2']['status_schedule']}. Over-exploration: not "
              "tested. Their runs: no baseline (no fixed $\\beta$).")
    else:
        ev = "The UCB arms of this study use a fixed $\\beta=2$, so their schedule is not tested."
        st = "Not tested."
    rows.append(("S2", "UCB performs poorly on the higher-dimensional problems, possibly "
                 "because its $\\beta_t$ schedule over-explores as the dimension grows "
                 "(Sec.~4).", ev, st))

    # S3
    g, w = a3["S3"]["numbers"]["grad"], a3["S3"]["numbers"]["nsga"]
    low_g = prose_name(g["_lowest_median_arm"])
    if HAS_RS_NSGA:
        ev = (f"Stalled runs of 30 on WangFreitas (final regret at least 1). NSGA-II: "
              f"Exploit {w['Exploit']['n_stalled_of_30']}, eps-RS "
              f"{w['eps-RS']['n_stalled_of_30']}, {epf} "
              f"{w['eps-PF-exact']['n_stalled_of_30']}; lowest median: "
              f"{prose_name(w['_lowest_median_arm'])}. Gradient-based: Exploit "
              f"{g['Exploit']['n_stalled_of_30']}, eps-RS {g['eps-RS']['n_stalled_of_30']}; "
              f"lowest median: {low_g}.")
        st = a3["S3"]["status"].capitalize() + "."
    else:
        ev = (f"Runs of 30 that end with a regret of at least 1 on WangFreitas. "
              f"Gradient-based: Exploit {g['Exploit']['n_stalled_of_30']}, eps-RS "
              f"{g['eps-RS']['n_stalled_of_30']}, Random {g['Random']['n_stalled_of_30']}; the "
              f"lowest median there belongs to {low_g}, not to eps-RS. NSGA-II, which has no "
              f"eps-RS arm: Exploit {w['Exploit']['n_stalled_of_30']}, {epf} "
              f"{w['eps-PF-exact']['n_stalled_of_30']}.")
        st = "Not tested under NSGA-II."
    bs3 = BASE["B5"]["S3"]["numbers"]
    s51 = BASE10["D4"]["S3_all_51_runs"]["numbers"]
    ev += (f" Their runs 1 to 30: Exploit {bs3['Exploit']['n_stalled_of_30']}, eps-RS "
           f"{bs3['eps-RS']['n_stalled_of_30']}; lowest median: "
           f"{THEIR_NAME[bs3['_lowest_median_method']]}. Their 51 runs: "
           f"{s51['Exploit']['n_stalled_of_51']} and {s51['eps-RS']['n_stalled_of_51']}.")
    st += (f" Their runs: {their('S3')}"
           + (", at the threshold of the rule." if BASE10["D4"]["S3_runs_1_to_30_at_threshold"]
              else "."))
    rows.append(("S3", "On WangFreitas, Exploit does not find the vicinity of the optimum, "
                 "exploratory moves let some eps-greedy runs converge, and eps-RS is the most "
                 "effective method (Sec.~4; Table~2).", ev, st))

    # E and R: statements without a status rule
    e = a3["E_epsPF_vs_epsRS"]["numbers"]
    bits = []
    for opt in ("nsga", "grad"):
        lab = OPT_NAME[opt] if opt == "nsga" else OPT_NAME[opt].capitalize()
        if "all10" in e[opt]:
            d = e[opt]["all10"]["diff_mean_log_regret"]
            bits.append(f"{lab}, {prose_name(e[opt]['arms'][0])}: {cidx(d)}")
        else:
            bits.append(f"{lab}: no eps-RS arm")
    e_ev = ("eps-PF minus eps-RS in mean log regret over their ten problems, negative when "
            "eps-PF is better. " + ". ".join(bits) + ".")
    rows.append(("E", "eps-PF and eps-RS perform almost equivalently (Conclusion).",
                 e_ev, "No status rule."))
    rows.append(("R", "The results are borne out on two real-world problems (Abstract).",
                 "Only the synthetic problems were run.", "Not tested."))
    return rows


def tab_claims() -> str:
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Statements that we extracted from De~Ath et al.\\ (2021), in our wording "
             "except for C1, against this study's evidence. "
             "Statuses rest on the NSGA-II arms and follow the rules of "
             "Table~\\ref{tab:r2-rules}; they are post hoc and not blind (see text). "
             "`Their runs' is the word the same rule gives on their "
             "published runs 1 to 30 (Table~\\ref{tab:r2-baseline}); it sets no status. "
             "Only the exact-front eps-PF arm uses the front mechanics of their code."
             f"{interim_note()}}}",
             "\\label{tab:r2-claims}", "\\scriptsize", "\\setlength{\\tabcolsep}{4pt}",
             "\\begin{tabular}{@{}lp{0.25\\textwidth}p{0.485\\textwidth}"
             ">{\\raggedright\\arraybackslash}p{0.19\\textwidth}@{}}",
             "\\toprule", " & Their statement & Evidence in this study & Status \\\\",
             "\\midrule"]
    for key, claim, ev, st in claims_rows():
        lines.append(f"{key} & {claim} & {ev} & {st} \\\\")
        lines.append("\\addlinespace[1.5pt]")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


RULES = [
    ("C1", "Count of their ten problems on which each eps-greedy arm is at least as effective "
           "as EI and as UCB under their schedule at $T=250$. Budget part: the All-10 "
           "advantage over EI in mean log regret at $T=50$ against $T=250$, with the same "
           "counts at $T=50$ and $T=100$ reported.",
     "$T=250$: consistent if every available eps-greedy arm reaches 8 of 10 against both "
     "comparators; "
     "partly consistent if 5 of 10 against both, or 8 against one; otherwise not consistent. "
     "Budget: consistent if the advantage is larger at $T=50$ for every available eps-greedy "
     "arm; not "
     "consistent if smaller for every one; otherwise partly consistent."),
    ("C2", "On each of their three $d=10$ problems, whether each eps-greedy arm has a lower "
           "median regret than both EI and UCB under their schedule.",
     "Consistent if every available eps-greedy arm does so on all three; partly consistent "
     "if at least "
     "one does so on two; otherwise not consistent."),
    ("C3", "Count of their ten problems on which an eps-greedy arm has the lowest median or is "
           "in the equivalent set, among their methods run here and among all NSGA-II arms "
           "other than the pre-registered eps-PF.",
     "For each reading: consistent from 8 of 10, partly consistent from 5, otherwise not "
     "consistent. The less favourable reading sets the status."),
    ("C4", "Count of their three $d=10$ problems on which Exploit has the lowest median or is in "
           "the equivalent set among their methods run here; the count over their four "
           "problems with $d\\geq6$ is reported beside it. The mechanism needs a "
           "measurement of surrogate accuracy.",
     "Performance: consistent from 2 of 3, partly consistent at 1, not consistent at 0. "
     "Mechanism: not tested."),
    ("C5", "Needs a sweep over $\\epsilon$ and untransformed problems.", "Not tested."),
    ("S1", "Per problem and eps-greedy arm: (a) EI has the higher median regret at $T=50$; "
           "(b) the log ratio of EI's median to the arm's is smaller at $T=250$ than at "
           "$T=50$.",
     "Consistent if (a) and (b) both hold on 6 of 10 problems for every available eps-greedy "
     "arm; "
     "partly consistent if one of them holds on 6, or both on 4; otherwise not consistent."),
    ("S2", "Schedule part, on their four problems with $d\\geq6$: UCB under their schedule "
           "against UCB with $\\beta=2$, one-sided paired Wilcoxon test with Holm correction "
           "over the four. Poor part, reported without a status: the count of the four on "
           "which UCB under their schedule has a higher median than EI, Exploit and every "
           "available eps-greedy arm.",
     "Consistent if $\\beta=2$ is significantly better on 3 of 4; partly consistent on 2; "
     "otherwise not consistent."),
    ("S3", "WangFreitas: share of seeds whose regret at $T=250$ is at least 1, per arm.",
     "Consistent if more than half of the Exploit seeds and fewer than half of the eps-RS "
     "seeds stall; partly consistent if only the first holds; otherwise not consistent."),
]


def rules_arm_note() -> str:
    """What the amendment fixed after the interim results, and what it means for the statuses."""
    a3 = A["A3"]
    t = (" These arm sets and the split of statuses by comparator were written down in an "
         "amendment after the first results had been read (Appendix~\\ref{app:prereg}).")
    if "eps-RS" not in META["arms"]["nsga"]:
        t += (" No eps-RS arm exists under NSGA-II in this build, so the statuses of C1, C2, "
              "C3 and S1 rest on the exact-front arm alone.")
    c2 = a3["C2"]["numbers"]["nsga"]["n_of_3_d10_by_comparator"]["eps-PF"]["EI"]
    s1 = a3["S1"]["numbers"]["nsga"]["eps-PF"]
    a, b = s1["n_a_of_10"], s1["n_b_of_10"]
    c2_status = a3["C2"]["status"] or a3["C2"]["status_by_comparator"]["EI"]
    c2_below = c2_status == "consistent" and c2 < 3
    s1_below = ((a3["S1"]["status"] == "consistent" and s1["n_both_of_10"] < 6)
                or (a3["S1"]["status"] == "partly consistent"
                    and not (max(a, b) >= 6 or s1["n_both_of_10"] >= 4)))
    parts = ([f"{c2} of 3 for C2"] if c2_below else []) + (
        [f"{a} and {b} of 10 for S1"] if s1_below else [])
    if parts:
        which = " and of ".join((["C2"] if c2_below else []) + (["S1"] if s1_below else []))
        t += (" The counts of the pre-registered eps-PF arm (" + "; ".join(parts) + ") are "
              f"below the thresholds that the status{'es' if len(parts) > 1 else ''} of "
              f"{which} need{'s' if len(parts) == 1 else ''}.")
    return t


def tab_rules() -> str:
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Criteria and status rules behind Table~\\ref{tab:r2-claims}, as written "
             "in the round-2 protocol before the per-problem medians and tests were computed "
             "and with the $T=250$ results of the earlier sections known. They apply to the "
             "NSGA-II arms. The eps-greedy arms of the rules are the exact-front eps-PF arm "
             "and an eps-RS arm; the pre-registered eps-PF arm sets no status and is reported "
             f"beside them.{rules_arm_note()} An arm is at least as effective as another when "
             "it has a lower "
             "median regret, or when a one-sided paired Wilcoxon test does not reject at "
             "$0.05$ after Holm correction over the comparisons made for that claim on that "
             "problem. The equivalent set is "
             "that of Table~\\ref{tab:r2-table2-nsga}, recomputed on the arms named. A part "
             "of a claim that needs an arm this study did not run is not tested, and a status "
             "is given per comparator while one comparator is missing. Because the label at "
             "least as effective rests on non-rejection, a larger Holm family makes it "
             "easier to obtain. Where a rule names every available arm in its first clause "
             "and a later clause names no arm, the later clause was applied to every arm as "
             "well; this decides S1, which would be partly consistent if one arm sufficed. "
             "Table~\\ref{tab:r2-baseline} applies the same rules to their "
             "published runs.}",
             "\\label{tab:r2-rules}", "\\scriptsize",
             "\\begin{tabular}{@{}lp{0.46\\textwidth}p{0.44\\textwidth}@{}}", "\\toprule",
             " & Criterion & Status rule \\\\", "\\midrule"]
    for key, crit, rule in RULES:
        lines.append(f"{key} & {crit} & {rule} \\\\")
        lines.append("\\addlinespace[2pt]")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def tab_timeline() -> str:
    prov = json.load(open(ROOT / "results" / "exp_13_provenance.json"))
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Event order of round 2, from the git history of the author's working "
             "repository, in days relative to the Phase-3 freeze $F$ as in "
             "Table~\\ref{tab:timeline}. Rows are in commit order.}",
             "\\label{tab:r2-timeline}", "\\footnotesize",
             "\\begin{tabular}{p{5.6cm}llp{5.4cm}}", "\\toprule",
             "Event & Commit & Day & Data in existence / analyses visible \\\\", "\\midrule"]
    for r in prov["events"]:
        if not META["exp13_arms_included"] and ("arms" in r["event"] or "Cells of" in r["event"]):
            continue
        lines.append(f"{r['event']} & \\texttt{{{r['commit']}}} & $F{{+}}{r['day']}$ & "
                     f"{r['state']} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def tab_baseline() -> str:
    """Amendments R2-A3 and R2-A4: the measures and rules on their published runs beside
    this study's."""
    a3, a4n = A["A3"], A["A4"]["nsga"]
    b1, b2, b3, b4, b5 = (BASE[k] for k in ("B1", "B2", "B3", "B4", "B5"))
    begs = BASE["status_arms"]
    ours = [x for x in begs if x in META["arms"]["nsga"]]
    o10 = A10["nsga"]

    def both(fn_their, fn_ours, sep="; "):
        return (sep.join(f"{THEIR_NAME[x]}~{fn_their(x)}" for x in begs),
                sep.join((f"{prose_name(x)}~" if len(ours) > 1 else "") + fn_ours(x)
                         for x in ours))

    def word(w):
        return "not tested" if w is None else w

    def pr(v):
        return f"{v['prob']:.2f} [{v['ci95'][0]:.2f}, {v['ci95'][1]:.2f}]"

    c1 = a3["C1"]["numbers"]["nsga"]
    rows = []
    rows.append(("C1", "Problems of 10 on which the method is at least as effective as EI and "
                 "as their UCB, $T=250$",
                 *both(lambda x: f"{b2['counts_of_10'][x]['EI']} and "
                                 f"{b2['counts_of_10'][x]['UCB-sched']}",
                       lambda x: f"{c1['counts_of_10'][x]['EI']} and "
                                 + str(c1['counts_of_10'][x].get('UCB-sched', 'not run')))))
    rows.append(("", "Word of the rule, $T=250$", b2["status_T250"],
                 word(a3["C1"]["status_T250"])))
    for pair in (("50", "250"), ("100", "150")):
        rows.append(("", f"Advantage over EI in mean log regret at $T={pair[0]}$ and "
                     f"$T={pair[1]}$",
                     *both(lambda x: " and ".join(ci(b1["advantage_over_EI"]["all10"][x][t])
                                                  for t in pair),
                           lambda x: " and ".join(ci(a4n["advantage_over_EI"]["all10"][x][t])
                                                  for t in pair))))
    rows.append(("", "Change of the advantage, $T=50$ minus $T=250$, same seeds at both "
                 "budgets",
                 *both(lambda x: ci(BASE10["change_50_minus_250"][x]),
                       lambda x: ci(o10["change_50_minus_250"][x]))))
    rows.append(("", "The change without WangFreitas",
                 *both(lambda x: ci(BASE10["change_50_minus_250_without_WangFreitas"][x]),
                       lambda x: ci(o10["change_50_minus_250_without_WangFreitas"][x]))))
    rows.append(("", "Problems of 10 at least as effective as EI at $T=50$",
                 *both(lambda x: str(b2["counts_of_10_by_budget"][x]["EI"]["50"]),
                       lambda x: str(c1["counts_of_10_by_budget"][x]["EI"]["50"]))))
    rows.append(("", "Probability that a run ends below a run of EI, $T=50$ and $T=250$",
                 *both(lambda x: " and ".join(pr(b1["prob_improvement_over_EI"][x][t])
                                              for t in ("50", "250")),
                       lambda x: " and ".join(pr(a4n["prob_improvement_over_EI"][x][t])
                                              for t in ("50", "250")))))
    rows.append(("", "Word of the rule, limited-budget qualifier (point estimates at $T=50$ "
                 "and $T=250$)", b2["status_budget"], a3["C1"]["status_budget"]))
    c2 = a3["C2"]["numbers"]["nsga"]["n_of_3_d10_by_comparator"]
    rows.append(("C2", "Problems of 3 at $d=10$ with a lower median than EI and than their UCB",
                 *both(lambda x: f"{b3['n_of_3_d10_by_comparator'][x]['EI']} and "
                                 f"{b3['n_of_3_d10_by_comparator'][x]['UCB-sched']}",
                       lambda x: f"{c2[x]['EI']} and " + str(c2[x].get('UCB-sched', 'not run')))))
    rows.append(("", "Word of the rule", b3["status"], word(a3["C2"]["status"])))
    rows.append(("", "Outside the rule: lead over EI in mean log regret at $d\\leq2$ and at "
                 "$d\\geq6$, $T=250$",
                 *both(lambda x: " and ".join(ci(b3["lead_over_EI"][g][x])
                                              for g in ("lowd", "highd")),
                       lambda x: " and ".join(ci(a4n["advantage_over_EI"][g][x]["250"])
                                              for g in ("lowd", "highd")))))
    rows.append(("", "The lead at $d\\leq2$ without WangFreitas",
                 *both(lambda x: ci(BASE10["lead_over_EI_lowd_without_WangFreitas"][x]),
                       lambda x: ci(o10["lead_over_EI_lowd_without_WangFreitas"][x]))))
    rows.append(("", "Probability that a run ends below a run of EI at $d\\leq2$, $d\\geq6$ "
                 "and $d=10$, $T=250$",
                 *both(lambda x: ", ".join(pr(BASE10["prob_improvement_over_EI_by_group"][x][g])
                                           for g in ("lowd", "highd", "d10")),
                       lambda x: ", ".join(pr(o10["prob_improvement_over_EI_by_group"][x][g])
                                           for g in ("lowd", "highd", "d10")))))
    hm = a3["C3"]["numbers"]["his_methods"]
    n_their = WORDS[len(BASE["methods"])]
    rows.append(("C3", "Problems of 10 on which an eps-greedy method has the lowest median or "
                 "is not separated from it",
                 f"{b4['C3']['n_of_10']} among {n_their} of their methods ("
                 + ", ".join(f"{THEIR_NAME[x]} alone {b4['C3']['by_arm'][x]['n_of_10']}"
                             for x in begs) + ")",
                 f"{hm['n_of_10']} among their methods run here; "
                 f"{a3['C3']['numbers']['all_nsga_arms']['n_of_10']} among the NSGA-II arms "
                 "other than the pre-registered eps-PF"))
    rows.append(("", "Word of the rule", b4["C3"]["status"],
                 f"{a3['C3']['status']} (the less favourable of the two readings)"))
    c4 = a3["C4"]["numbers"]["his_methods"]
    like = BASE10["D4"]["C4_among_methods_with_an_arm_here"]
    their_c4 = (f"{b4['C4']['n_of_3_d10']} and {b4['C4']['n_of_4_highd']} among {n_their} "
                "methods")
    if len(like["methods"]) < len(BASE["methods"]):
        their_c4 += (f"; {like['n_of_3_d10']} and {like['n_of_4_highd']} among the "
                     f"{WORDS[len(like['methods'])]} that have an arm here")
    rows.append(("C4", "Problems on which Exploit has the lowest median or is not separated "
                 "from it: of 3 at $d=10$ and of 4 at $d\\geq6$", their_c4,
                 f"{c4['n_of_3_d10']} and {c4['n_of_4_highd']} among "
                 f"{WORDS[len(c4['arms'])]} methods"))
    rows.append(("", "Word of the rule, performance", b4["C4"]["status_performance"],
                 a3["C4"]["status_performance"]))
    s1b, s1o = b5["S1"]["numbers"], a3["S1"]["numbers"]["nsga"]

    def s1txt(v):
        wf = v["per_problem"]["WangFreitas"]
        t = f"{v['n_a_of_10']} and {v['n_b_of_10']}"
        if wf["EI_slower_at_50"] or wf["ratio_shrinks"]:
            t += (f" ({v['n_a_of_10'] - int(wf['EI_slower_at_50'])} and "
                  f"{v['n_b_of_10'] - int(wf['ratio_shrinks'])} of 9 without WangFreitas)")
        return t

    rows.append(("S1", "Problems of 10 with (a) EI behind at $T=50$ and (b) the ratio to the "
                 "method shrinking by $T=250$",
                 *both(lambda x: s1txt(s1b[x]), lambda x: s1txt(s1o[x]))))
    rows.append(("", "Word of the rule", b5["S1"]["status"], a3["S1"]["status"]))
    s3b, s3o = b5["S3"]["numbers"], a3["S3"]["numbers"]["nsga"]
    d4 = BASE10["D4"]
    rows.append(("S3", "Runs of 30 that end with a regret of at least 1 on WangFreitas",
                 "; ".join(f"{THEIR_NAME[m]}~{s3b[m]['n_stalled_of_30']}" for m in BASE["methods"]),
                 "; ".join(f"{prose_name(m)}~{s3o[m]['n_stalled_of_30']}"
                           for m in META["his_methods_nsga"] if m in s3o)))
    rows.append(("", "Word of the rule", b5["S3"]["status"]
                 + (" (eps-RS at exactly half, the threshold of the rule)"
                    if d4["S3_runs_1_to_30_at_threshold"] else ""), a3["S3"]["status"]))
    s51 = d4["S3_all_51_runs"]
    rows.append(("", "The same over all 51 published runs, and the word of the rule",
                 "; ".join(f"{THEIR_NAME[m]}~{s51['numbers'][m]['n_stalled_of_51']}"
                           for m in BASE["methods"]) + f"; {s51['status']}", "no counterpart"))
    for g, gname in (("all10", "all ten problems"), ("lowd", "$d\\leq2$"), ("highd", "$d\\geq6$")):
        rows.append(("" if g != "all10" else "Means", f"Mean log regret at $T=250$, {gname}",
                     "; ".join(f"{THEIR_NAME[m]}~${b1['mean_log_regret'][g][m]['250']:+.2f}$"
                               for m in BASE["methods"]),
                     "; ".join(f"{prose_name(m)}~${a4n['mean_log_regret'][g][m]['250']:+.2f}$"
                               for m in META["his_methods_nsga"]
                               if m in a4n["mean_log_regret"][g])))
    fam_their = len(begs) * len(b2["comparators"])
    fam_ours = len(c1["counts_of_10"]) * len(c1["comparators"])
    fam = (f"The Holm family of the C1 counts has {WORDS[fam_their]} comparisons per problem "
           "on their runs" + (f" and {WORDS[fam_ours]} for this study in this build."
                              if fam_ours != fam_their else " and for this study."))
    d6 = BASE10["D6_C1_counts_family_of_two"]
    d7 = o10["D7_C1_counts_family_of_two"]
    fam += (" With two comparisons per method their counts at $T=250$ are "
            + "; ".join(f"{THEIR_NAME[x]}~{d6[x]['EI']['250']} and {d6[x]['UCB-sched']['250']}"
                        for x in begs)
            + ", and this study's "
            + "; ".join(f"{prose_name(x)}~{d7['counts'][x]['EI']['250']} and "
                        f"{d7['counts'][x]['UCB-sched']['250']}" for x in d7["counts"])
            + (f", for which the rule gives {d7['word_T250']}." if d7["word_T250"] else "."))
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{This study's measures and status rules applied to the published runs 1 "
             "to 30 of De~Ath et al., whose initial designs this study's 30 seeds use, beside "
             "the corresponding quantities for this study's NSGA-II arms. Their eps-PF stands "
             "beside exact-front eps-PF and their UCB beside UCB (schedule). This baseline "
             "sets no status. It was added by protocol "
             "amendments, each after a recomputation of part of it had been seen "
             "(Appendix~\\ref{app:prereg}). Differences in mean log regret are EI minus the "
             "method, positive when the method is better. Intervals are 95\\% intervals that "
             f"resample runs within problems. {fam} Post hoc.{interim_note()}}}",
             "\\label{tab:r2-baseline}", "\\scriptsize", "\\setlength{\\tabcolsep}{4pt}",
             "\\begin{tabular}{@{}l>{\\raggedright\\arraybackslash}p{0.25\\textwidth}"
             ">{\\raggedright\\arraybackslash}p{0.32\\textwidth}"
             ">{\\raggedright\\arraybackslash}p{0.33\\textwidth}@{}}",
             "\\toprule",
             " & Quantity & Their runs 1 to 30 & This study, NSGA-II \\\\", "\\midrule"]
    for key, q, t_, o_ in rows:
        lines.append(f"{key} & {q} & {t_} & {o_} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def baseline_numbers(N: dict[str, str]) -> None:
    """Macros for Amendment R2-A3 (their published runs 1 to 30)."""
    a3, a4 = A["A3"], A["A4"]
    b1, b2, b3, b4, b5 = (BASE[k] for k in ("B1", "B2", "B3", "B4", "B5"))
    begs = BASE["status_arms"]
    for x in begs:
        nm = THEIR_NAME[x]
        for t in ("50", "100", "150", "250"):
            d = b1["advantage_over_EI"]["all10"][x][t]
            N[f"base.adv.{nm}.{t}"] = pm(d["diff"])
            N[f"base.adv.{nm}.{t}.ci"] = f"[${d['ci95'][0]:+.2f}$, ${d['ci95'][1]:+.2f}$]"
            N[f"base.poi.{nm}.{t}"] = f"{b1['prob_improvement_over_EI'][x][t]['prob']:.2f}"
            N[f"base.c1.{nm}.EI.{t}"] = str(b2["counts_of_10_by_budget"][x]["EI"][t])
            N[f"base.c1.{nm}.UCB.{t}"] = str(b2["counts_of_10_by_budget"][x]["UCB-sched"][t])
        for g in ("lowd", "highd"):
            d = b3["lead_over_EI"][g][x]
            N[f"base.lead.{g}.{nm}"] = pm(d["diff"])
            N[f"base.lead.{g}.{nm}.ci"] = f"[${d['ci95'][0]:+.2f}$, ${d['ci95'][1]:+.2f}$]"
        N[f"base.s1.{nm}.a"] = str(b5["S1"]["numbers"][x]["n_a_of_10"])
        N[f"base.s1.{nm}.b"] = str(b5["S1"]["numbers"][x]["n_b_of_10"])
        N[f"base.c3.{nm}.n10"] = str(b4["C3"]["by_arm"][x]["n_of_10"])
    N["base.c3.n10"] = str(b4["C3"]["n_of_10"])
    N["base.c4.n3"] = str(b4["C4"]["n_of_3_d10"])
    N["base.c4.n4"] = str(b4["C4"]["n_of_4_highd"])
    for m in BASE["methods"]:
        N[f"base.s3.{THEIR_NAME[m]}.nstall"] = str(b5["S3"]["numbers"][m]["n_stalled_of_30"])
        for g in ("all10", "lowd", "highd"):
            N[f"base.m.{g}.{THEIR_NAME[m]}"] = pm(b1["mean_log_regret"][g][m]["250"])
    # Exploit behind EI at d <= 2, as a positive gap, in their runs and in this study
    gap = -b1["advantage_over_EI"]["lowd"]["Exploit"]["250"]["diff"]
    assert gap > 0
    N["base.gap.lowd.Exploit"] = f"{gap:.2f}"
    for opt in ("nsga", "grad"):
        g_ = -a4[opt]["advantage_over_EI"]["lowd"]["Exploit"]["250"]["diff"]
        assert g_ > 0
        N[f"gap.{opt}.lowd.Exploit"] = f"{g_:.2f}"
    words = BASE["status_words"]
    for k_, key in (("C1T250", "C1_T250"), ("C1budget", "C1_budget"), ("C2", "C2"),
                    ("C3", "C3"), ("C4", "C4_performance"), ("S1", "S1"), ("S3", "S3")):
        N[f"base.word.{k_}"] = words[key]
    # rows on which the rule gives the same word on their runs and on this study's arms
    ours = {"C1 at $T=250$": a3["C1"]["status_T250"], "C2": a3["C2"]["status"],
            "C3": a3["C3"]["status"], "C4": a3["C4"]["status_performance"],
            "S1": a3["S1"]["status"],
            "S3": None if a3["S3"]["status"] == "not tested" else a3["S3"]["status"]}
    theirs = {"C1 at $T=250$": words["C1_T250"], "C2": words["C2"], "C3": words["C3"],
              "C4": words["C4_performance"], "S1": words["S1"], "S3": words["S3"]}
    same = [k for k in ours if ours[k] is not None and ours[k] == theirs[k]]
    diff = [k for k in ours if ours[k] is not None and ours[k] != theirs[k]]
    N["base.same.list"] = and_join(same) if same else "no row"
    N["base.diff.list"] = and_join(diff) if diff else "no other row"
    N["base.budget.same"] = ("the same word" if words["C1_budget"] == a3["C1"]["status_budget"]
                             else "a different word")
    # which of their eps-greedy methods has the larger advantage at T = 50 than at T = 250
    N["base.order.three"] = ", ".join(THEIR_NAME[m] for m in BASE["B6"]["order_best_first"])
    # the same three in this study (EI, Exploit and UCB under their schedule), if all exist
    mine = A["A4"]["nsga"]["mean_log_regret"]["all10"]
    three = [m for m in ("EI", "UCB-sched", "Exploit") if m in mine]
    if len(three) == 3:
        order_here = sorted(three, key=lambda m: mine[m]["250"])
        N["base.order.same"] = (", as do EI, Exploit and UCB (schedule) here"
                                if order_here == BASE["B6"]["order_best_first"] else
                                ", against " + ", ".join(prose_name(m) for m in order_here)
                                + " here")
    else:
        N["base.order.same"] = ""
    # Amendment R2-A4
    names = {"eps-PF-exact": "eps-PF", "eps-RS": "eps-RS"}
    chg = BASE10["change_50_minus_250"]
    for x, nm in names.items():
        N[f"base.chg.{nm}"] = pm(chg[x]["diff"])
        N[f"base.chg.{nm}.ci"] = f"[${chg[x]['ci95'][0]:+.2f}$, ${chg[x]['ci95'][1]:+.2f}$]"
        for g in ("lowd", "highd", "d10"):
            v = BASE10["prob_improvement_over_EI_by_group"][x][g]
            N[f"base.poig.{nm}.{g}"] = f"{v['prob']:.2f}"
        N[f"base.leadnowf.{nm}"] = pm(BASE10["lead_over_EI_lowd_without_WangFreitas"][x]["diff"])
    sep = [names[x] for x in names if chg[x]["excludes_zero"]]
    if not sep:
        N["base.budget.phrase"] = ("does not separate the two budgets for either of their "
                                   "eps-greedy methods")
    elif len(sep) == 2:
        N["base.budget.phrase"] = "separates the two budgets for both of their eps-greedy methods"
    else:
        N["base.budget.phrase"] = f"separates the two budgets for {sep[0]} only"
    # Amendment R2-A5, D5: the change without WangFreitas, and what the text may say
    nowf = BASE10["change_50_minus_250_without_WangFreitas"]
    for x, nm in names.items():
        N[f"base.chg.nowf.{nm}"] = pm(nowf[x]["diff"])
        N[f"base.chg.nowf.{nm}.ci"] = (f"[${nowf[x]['ci95'][0]:+.2f}$, "
                                       f"${nowf[x]['ci95'][1]:+.2f}$]")
    pos = [names[x] for x in names if nowf[x]["ci95"][0] > 0]
    neg = [names[x] for x in names if nowf[x]["ci95"][1] < 0]
    if len(pos) == 2:
        N["base.budget.nowf"] = "is consistent with the qualifier for both"
    elif len(neg) == 2:
        N["base.budget.nowf"] = "is not consistent with the qualifier for either"
    elif pos and not neg:
        N["base.budget.nowf"] = f"is consistent with the qualifier for {pos[0]} only"
    elif neg and not pos:
        N["base.budget.nowf"] = f"is not consistent with the qualifier for {neg[0]}"
    elif pos and neg:
        N["base.budget.nowf"] = (f"is consistent with the qualifier for {pos[0]} and not for "
                                 f"{neg[0]}")
    else:
        N["base.budget.nowf"] = "does not separate them either"
    N["base.budget.abstract"] = (
        "does not separate the two budgets over all ten problems and is consistent with the "
        "qualifier without WangFreitas" if (not sep and len(pos) == 2)
        else N["base.budget.phrase"])
    for opt in ("nsga", "grad"):
        for a, c in A10[opt]["lead_over_EI_lowd_without_WangFreitas"].items():
            N[f"leadnowf.{opt}.{a}"] = pm(c["diff"])
        d7_ = A10[opt]["D7_C1_counts_family_of_two"]
        for x, per in d7_["counts"].items():
            for y, bt in per.items():
                for tt, vv in bt.items():
                    N[f"c1.two.{opt}.{x}.{'UCBsched' if y == 'UCB-sched' else y}.{tt}"] = str(vv)
        N[f"status.C1.two.{opt}"] = d7_["word_T250"] or "not defined"
    # The Abstract and Section 6.2 say that for eps-RS the smaller advantage at T = 50 holds
    # only with WangFreitas included; the build stops if that stops being true.
    if "eps-RS" in A10["nsga"]["change_50_minus_250"]:
        assert A10["nsga"]["change_50_minus_250"]["eps-RS"]["ci95"][1] < 0
        nw = A10["nsga"]["change_50_minus_250_without_WangFreitas"]["eps-RS"]["ci95"]
        assert nw[0] < 0 < nw[1]
    for opt in ("nsga", "grad"):
        for a, c in A10[opt]["change_50_minus_250_without_WangFreitas"].items():
            N[f"chg.nowf.{opt}.{a}"] = pm(c["diff"])
            N[f"chg.nowf.{opt}.{a}.ci"] = f"[${c['ci95'][0]:+.2f}$, ${c['ci95'][1]:+.2f}$]"
    # scale-free forms on their runs: do they differ between T = 50 and T = 250?
    poi = b1["prob_improvement_over_EI"]
    flat = all(max(poi[x]["50"]["ci95"][0], poi[x]["250"]["ci95"][0])
               <= min(poi[x]["50"]["ci95"][1], poi[x]["250"]["ci95"][1]) for x in names)
    same_counts = all(b2["counts_of_10_by_budget"][x]["EI"]["50"]
                      == b2["counts_of_10_by_budget"][x]["EI"]["250"] for x in names)
    N["base.budget.scalefree"] = (
        ("neither the change in log regret nor the two scale-free forms separate the two "
         "budgets over all ten problems"
         + ("; without WangFreitas the change is consistent with the qualifier"
            if len(pos) == 2 else ""))
        if (not sep and flat and same_counts) else
        "the change in log regret and the two scale-free forms are in Table~\\ref{tab:r2-baseline}")
    mid = [b1["advantage_over_EI"]["all10"][x][t]["diff"] for x in names for t in ("100", "150")]
    N["base.adv.mid"] = ("none of their four values is above zero" if max(mid) <= 0 else
                         f"their four values lie between ${min(mid):+.2f}$ and ${max(mid):+.2f}$")
    d4 = BASE10["D4"]
    for m in BASE["methods"]:
        N[f"base.s3.51.{THEIR_NAME[m]}.nstall"] = str(
            d4["S3_all_51_runs"]["numbers"][m]["n_stalled_of_51"])
    N["base.word.S3.51"] = d4["S3_all_51_runs"]["status"]
    N["base.s3.half"] = ", exactly half," if d4["S3_runs_1_to_30_at_threshold"] else ""
    N["base.s3.threshold"] = (" at its threshold" if d4["S3_runs_1_to_30_at_threshold"] else "")
    N["base.s1.same"] = ("as on their runs" if words["S1"] == a3["S1"]["status"]
                         else f"against {words['S1']} on their runs")
    for opt in ("nsga", "grad"):
        blk = A10[opt]
        for a in blk["arms"]:
            c = blk["change_50_minus_250"][a]
            N[f"chg.{opt}.{a}"] = pm(c["diff"])
            N[f"chg.{opt}.{a}.ci"] = f"[${c['ci95'][0]:+.2f}$, ${c['ci95'][1]:+.2f}$]"
            for g in ("lowd", "highd", "d10"):
                N[f"poig.{opt}.{a}.{g}"] = (
                    f"{blk['prob_improvement_over_EI_by_group'][a][g]['prob']:.2f}")
    # wording rule 2 of the amendment: 'smaller at 50 than at 250' needs an interval of the
    # change that excludes zero, for every status arm the sentence covers
    st_arms = [a for a in A10["nsga"]["arms"] if a != "eps-PF"]
    smaller = [a for a in st_arms if A10["nsga"]["change_50_minus_250"][a]["ci95"][1] < 0]
    larger = [a for a in st_arms if A10["nsga"]["change_50_minus_250"][a]["ci95"][0] > 0]
    N["chg.nsga.n.smaller"] = str(len(smaller))
    N["chg.nsga.n.larger"] = str(len(larger))
    # Fixed words of the text that rest on these intervals: the Abstract and Section 2 say
    # that the exact-front arm's advantage is smaller at T = 50, and Section 6.3 that the
    # advantages of both eps-PF arms grow. The build stops if that stops being true.
    for a in ("eps-PF-exact", "eps-PF"):
        for key in ("change_50_minus_250", "change_50_minus_250_without_WangFreitas"):
            assert A10["nsga"][key][a]["ci95"][1] < 0, (a, key)


# =============================== PROSE NUMBERS ===============================
def numbers() -> dict[str, str]:
    a3, a4 = A["A3"], A["A4"]
    N: dict[str, str] = {}
    N["n.clips"] = str(META["n_negative_clips"])
    N["interim.figure"] = (" Interim: drawn for the arms complete at the time of this build."
                           if INTERIM else "")
    N["refopt.BraninForrester.fstar"] = f"{A['reference_optima']['BraninForrester']['f_star']:.7f}"
    N["boot.B"] = f"{META['bootstrap']['B']:,}".replace(",", "{,}")
    N["a1.code.changes"] = str(n_code_variant_changes())
    for opt in ("nsga", "grad"):
        c = a3["C1"]["numbers"][opt]
        for x, v in c["counts_of_10"].items():
            N[f"c1.{opt}.{x}.EI"] = str(v["EI"])
            if "UCB-sched" in v:
                N[f"c1.{opt}.{x}.UCBsched"] = str(v["UCB-sched"])
            N[f"c1.{opt}.{x}.UCBfixed"] = str(c["counts_of_10_vs_fixed_beta_UCB"][x])
            for t in ("50", "100", "150", "250"):
                d = c["advantage_over_EI_all10_by_budget"][x][t]
                N[f"adv.{opt}.{x}.{t}"] = pm(d["diff"])
                N[f"adv.{opt}.{x}.{t}.ci"] = f"[${d['ci95'][0]:+.2f}$, ${d['ci95'][1]:+.2f}$]"
        for x, v in a3["C2"]["numbers"][opt]["n_of_3_d10"].items():
            N[f"c2.{opt}.{x}"] = str(v)
            vs_fixed = a3["C2"]["numbers"][opt]["n_of_3_d10_vs_fixed_beta_UCB"]
            N[f"c2.{opt}.{x}.UCBfixed"] = str(vs_fixed[x])
        for x, v in a3["S1"]["numbers"][opt].items():
            N[f"s1.{opt}.{x}.a"] = str(v["n_a_of_10"])
            N[f"s1.{opt}.{x}.b"] = str(v["n_b_of_10"])
        for a, v in a3["S3"]["numbers"][opt].items():
            if a.startswith("_"):
                continue
            N[f"s3.{opt}.{a}.stall"] = pct(v["stall_fraction"])
        for g in ("all10", "highd", "lowd"):
            for a in META["arms"][opt]:
                for t in ("50", "100", "150", "250"):
                    N[f"m.{opt}.{g}.{a}.{t}"] = pm(a4[opt]["mean_log_regret"][g][a][t])
    for k in ("his_methods", "all_nsga_arms"):
        N[f"c3.{k}.n10"] = str(a3["C3"]["numbers"][k]["n_of_10"])
        N[f"c3.{k}.n4"] = str(a3["C3"]["numbers"][k]["n_of_4_highd"])
        N[f"c4.{k}.n3"] = str(a3["C4"]["numbers"][k]["n_of_3_d10"])
    N["status.C1.T250"] = a3["C1"]["status_T250"] or "split by comparator"
    N["status.C1.budget"] = a3["C1"]["status_budget"]
    N["status.C2"] = a3["C2"]["status"] or "split by comparator"
    N["status.C3"] = a3["C3"]["status"]
    N["status.C4"] = a3["C4"]["status_performance"]
    N["status.S1"] = a3["S1"]["status"]
    N["status.S2"] = a3["S2"]["status_schedule"]
    N["status.S3"] = a3["S3"]["status"]
    # A1: how often each arm is best, per optimiser (11 problems)
    for opt in ("nsga", "grad"):
        best = [A["A1"][opt]["problems"][p]["best"] for p in PROBLEMS]
        for a in META["arms"][opt]:
            N[f"a1.{opt}.{a}.nbest"] = str(best.count(a))
            lst = [p for p in PROBLEMS if A["A1"][opt]["problems"][p]["best"] == a]
            N[f"a1.{opt}.{a}.bestlist"] = ", ".join(lst) if lst else "no problem"
    N["h2a.his.EIlower"] = str(A["A2"]["his51_EI_vs_UCB"]["n_EI_lower"])
    for prob in ("BraninForrester", "SixHumpCamelLog", "Hartmann6Log"):
        N[f"refopt.{prob}"] = sci_tex(abs(A["reference_optima"][prob]["difference"]))
    N["refopt.n.differ"] = WORDS[sum(1 for v in A["reference_optima"].values()
                                     if abs(v["difference"]) > 1e-12)]
    c1n = a3["C1"]["numbers"]["nsga"]
    pre = c1n["preregistered_eps_PF"]
    N["c1.nsga.prereg.EI"] = str(pre["vs_EI_of_10"])
    for t in ("50", "100", "150", "250"):
        N[f"c1.nsga.prereg.EI.{t}"] = str(pre["vs_EI_of_10_by_budget"][t])
        N[f"c1.nsga.eps-PF-exact.EI.{t}"] = str(
            c1n["counts_of_10_by_budget"]["eps-PF-exact"]["EI"][t])
    for opt in ("nsga", "grad"):
        for g in ("all10", "lowd", "highd"):
            for a, per in a4[opt]["advantage_over_EI"][g].items():
                for t in ("50", "100", "150", "250"):
                    d = per[t]
                    N[f"advg.{opt}.{g}.{a}.{t}"] = pm(d["diff"])
                    N[f"advg.{opt}.{g}.{a}.{t}.ci"] = (
                        f"[${d['ci95'][0]:+.2f}$, ${d['ci95'][1]:+.2f}$]")
                    if "ci95_problems" in d:
                        N[f"advg.{opt}.{g}.{a}.{t}.cip"] = (
                            f"[${d['ci95_problems'][0]:+.2f}$, ${d['ci95_problems'][1]:+.2f}$]")
        for a, per in a4[opt]["prob_improvement_over_EI"].items():
            for t in ("50", "100", "150", "250"):
                N[f"poi.{opt}.{a}.{t}"] = f"{per[t]['prob']:.2f}"
        for a, v in a3["S3"]["numbers"][opt].items():
            if not a.startswith("_"):
                N[f"s3.{opt}.{a}.nstall"] = str(v["n_stalled_of_30"])
        N[f"s3.{opt}.lowest"] = prose_name(a3["S3"]["numbers"][opt]["_lowest_median_arm"])
    c3n = a3["C3"]["numbers"]
    N["c3.all.nlowest"] = str(c3n["all_nsga_arms"]["n_lowest_median_of_10"])
    N["c3.all.nnotsep"] = str(c3n["all_nsga_arms"]["n_not_separated_of_10"])
    N["c3.all.n9"] = str(c3n["all_nsga_arms"]["n_of_9_without_WangFreitas"])
    N["c3.either.n10"] = str(c3n["either_eps_PF_arm_among_every_arm"]["n_of_10"])
    N["c4.his_methods.n4"] = str(a3["C4"]["numbers"]["his_methods"]["n_of_4_highd"])
    N["c2.nsga.prereg.EI"] = str(
        a3["C2"]["numbers"]["nsga"]["n_of_3_d10_by_comparator"]["eps-PF"]["EI"])
    N["status.C1.EI"] = a3["C1"]["status_T250_by_comparator"]["EI"]
    N["status.C2.EI"] = a3["C2"]["status_by_comparator"]["EI"]
    e_ = a3["E_epsPF_vs_epsRS"]["numbers"]
    for opt in ("nsga", "grad"):
        if "all10" in e_[opt]:
            d = e_[opt]["all10"]["diff_mean_log_regret"]
            N[f"e.{opt}.diff"] = pm(d["diff"])
            N[f"e.{opt}.ci"] = f"[${d['ci95'][0]:+.2f}$, ${d['ci95'][1]:+.2f}$]"
    for p_, blk_ in A["A2"]["problems"].items():
        for m_, v_ in blk_["methods"].items():
            for col_ in ("his51", "his30", "ours30"):
                if col_ in v_:
                    N[f"a2.{p_}.{m_}.{col_}"] = sci_tex(v_[col_]["median"])
    f30 = [(v["ours30"]["median"] > v["his30"]["median"])
           for p in A["A2"]["problems"].values() for v in p["methods"].values()
           if v.get("factor_ten_apart_his30", False)]
    N["a2.n.farapart30"] = str(sum(f30))  # this study's median more than ten times theirs
    N["a2.farapart30.reverse"] = ("" if all(f30) else
                                  f", and the reverse on {len(f30) - sum(f30)}")
    # A2: agreement of the best-median method and factor-ten disagreements
    a2 = A["A2"]
    meths = a2["methods_available"]
    N["a2.n.methods"] = str(len(meths))
    same = far = cells = 0
    for p in DEATH10:
        row = a2["problems"][p]["methods"]
        hb = min(meths, key=lambda m: row[m]["his51"]["median"])
        ob = min(meths, key=lambda m: row[m]["ours30"]["median"])
        same += int(hb == ob)
        for m in meths:
            cells += 1
            far += int(row[m]["factor_ten_apart"])
    for opt in ("nsga", "grad"):
        s2 = a3["S2"]["numbers"].get(opt, {})
        if s2.get("status") == "complete":
            N[f"s2.{opt}.npoor"] = str(s2["n_poor_of_4"])
            N[f"s2.{opt}.nfixed"] = str(s2["n_fixed_beta_significantly_better_of_4"])
    for opt in ("nsga", "grad"):
        s2 = a3["S2"]["numbers"].get(opt, {})
        if s2.get("status") == "complete":
            for prob in s2["median_sched"]:
                N[f"s2.{opt}.med.{prob}.sched"] = sci_tex(s2["median_sched"][prob])
                N[f"s2.{opt}.med.{prob}.fixed"] = sci_tex(s2["median_fixed"][prob])
    if "UCB-sched" in META["arms"]["nsga"]:
        low = [pr for pr in DEATH10 if DIMS[pr] <= 2]
        far_low = [pr for pr in low
                   if A["A2"]["problems"][pr]["methods"]["UCB-sched"]["factor_ten_apart"]]
        N["a2.UCB-sched.lowd.nfar"] = WORDS[len(far_low)]
        N["a2.UCB-sched.lowd.n"] = WORDS[len(low)]
        from al_benchmark.problems import death as _death
        from al_benchmark.strategies.posthoc_exp13 import schedule_beta
        for prob in ("WangFreitas", "Hartmann6Log", "GSobolLog"):
            bnd = getattr(_death, prob)().bounds
            dd = int(bnd.shape[-1])
            N[f"beta.{prob}.first"] = f"{schedule_beta(bnd, 2 * dd):.0f}"
            N[f"beta.{prob}.last"] = f"{schedule_beta(bnd, 249):.0f}"
    for opt in ("nsga", "grad"):
        s2 = a3["S2"]["numbers"].get(opt, {})
        if s2.get("status") == "complete":
            N[f"s2.{opt}.poorvs"] = and_join([prose_name(o) for o in s2["poor_vs"]])
    for lab, c in A.get("compute", {}).items():
        N[f"compute.{lab}.cells"] = str(c["n_cells"])
        N[f"compute.{lab}.hours"] = f"{c['total_cell_hours']:.1f}"
        N[f"compute.{lab}.median_s"] = f"{c['median_s']:.0f}"
    N["a2.n.samebest"] = str(same)
    # direction and place of the factor-of-ten differences; agreement without WangFreitas
    ours_hi = theirs_hi = far_lowd = same_nowf = 0
    for p in DEATH10:
        row = a2["problems"][p]["methods"]
        if p != "WangFreitas":
            same_nowf += int(min(meths, key=lambda m: row[m]["his51"]["median"])
                             == min(meths, key=lambda m: row[m]["ours30"]["median"]))
        for m in meths:
            if row[m]["factor_ten_apart"]:
                up = row[m]["ours30"]["median"] > row[m]["his51"]["median"]
                ours_hi += int(up)
                theirs_hi += int(not up)
                far_lowd += int(DIMS[p] <= 2)
    assert ours_hi + theirs_hi == far
    N["a2.n.farapart.ours"] = str(ours_hi)
    N["a2.n.farapart.lowd"] = str(far_lowd)
    N["a2.farapart.reverse"] = (", and never the reverse" if theirs_hi == 0 else
                                f", and theirs more than ten times ours on {theirs_hi}")
    N["a2.n.samebest.nowf"] = str(same_nowf)
    baseline_numbers(N)
    # H1 quantities that the frozen analysis output holds and Version 1 did not print
    h1 = json.load(open(ROOT / "results" / "exp_11_analysis.json"))["H1"]["per_optimizer"]
    for opt in ("grad", "nsga"):
        b = h1[opt]["primary_ols_hc3"]
        N[f"h1.{opt}.slope.ci"] = f"[{b['ci95'][0]:+.2f}, {b['ci95'][1]:+.2f}]"
        N[f"h1.{opt}.spearman"] = f"{b['spearman_rho']:.2f}"
        N[f"h1.{opt}.spearman.p"] = f"{b['spearman_p']:.2f}"
    N["a2.n.cells"] = str(cells)
    assert isinstance(far, int) and isinstance(cells, int) and isinstance(same, int)
    N["a2.n.farapart"] = str(far)
    for opt in ("nsga", "grad"):
        blk = A["A6"][opt]
        if blk["status"] != "complete":
            continue
        for o, v in blk["pairs"].items():
            for g in ("all10", "highd", "lowd"):
                d, pr = v[g]["diff_mean_log_regret"], v[g]["prob_improvement"]
                N[f"a6.{opt}.{o}.{g}.diff"] = pm(d["diff"])
                N[f"a6.{opt}.{o}.{g}.abs"] = f"{abs(d['diff']):.2f}"
                N[f"a6.{opt}.{o}.{g}.ci"] = f"[${d['ci95'][0]:+.2f}$, ${d['ci95'][1]:+.2f}$]"
                if "ci95_problems" in d:
                    N[f"a6.{opt}.{o}.{g}.cip"] = (f"[${d['ci95_problems'][0]:+.2f}$, "
                                                  f"${d['ci95_problems'][1]:+.2f}$]")
                N[f"a6.{opt}.{o}.{g}.prob"] = f"{pr['prob']:.2f}"
                N[f"a6.{opt}.{o}.{g}.probci"] = f"[{pr['ci95'][0]:.2f}, {pr['ci95'][1]:.2f}]"
        blk = A["eps_RS_pairs"][opt]
        if blk["status"] == "complete":
            for o, v in blk["pairs"].items():
                for g in ("all10", "highd", "lowd"):
                    d, pr = v[g]["diff_mean_log_regret"], v[g]["prob_improvement"]
                    N[f"rs.{opt}.{o}.{g}.diff"] = pm(d["diff"])
                    N[f"rs.{opt}.{o}.{g}.ci"] = f"[${d['ci95'][0]:+.2f}$, ${d['ci95'][1]:+.2f}$]"
                    N[f"rs.{opt}.{o}.{g}.prob"] = f"{pr['prob']:.2f}"
                    N[f"rs.{opt}.{o}.{g}.probci"] = f"[{pr['ci95'][0]:.2f}, {pr['ci95'][1]:.2f}]"
    if all(HAS_SCHED.values()):
        # The text says that UCB (schedule) is worse than UCB (beta = 2) at d >= 6 under both
        # optimisers (framing rule U1 for each) and gives one count for both in the Abstract.
        for opt in ("nsga", "grad"):
            d_ = A["A6"][opt]["pairs"]["UCB"]["highd"]["diff_mean_log_regret"]
            assert d_["ci95"][0] > 0, f"U1 does not hold under {opt}"
        s2n, s2g = a3["S2"]["numbers"]["nsga"], a3["S2"]["numbers"]["grad"]
        assert s2n["n_poor_of_4"] == s2g["n_poor_of_4"], "Abstract gives one count for both"
        N["u.rule.grad"] = "U1"
        hn = A["A6"]["nsga"]["pairs"]["UCB"]["highd"]["diff_mean_log_regret"]["diff"]
        hg = A["A6"]["grad"]["pairs"]["UCB"]["highd"]["diff_mean_log_regret"]["diff"]
        N["a6.both.highd"] = (f"{abs(hn):.2f} in mean log regret under either optimiser"
                              if f"{abs(hn):.2f}" == f"{abs(hg):.2f}" else
                              f"{abs(hn):.2f} and {abs(hg):.2f} in mean log regret under the "
                              "two optimisers")
    if HAS_RS_NSGA:
        pr_ = A["eps_RS_pairs"]["nsga"]["pairs"]
        vs_pf = pr_["eps-PF-exact"]["all10"]["diff_mean_log_regret"]
        vs_ei = pr_["EI"]["all10"]["diff_mean_log_regret"]
        # Framing rule of the protocol for eps-RS under NSGA-II. The text is written for
        # R3 (behind the exact-front arm, not separated from EI); the build stops if the
        # numbers say otherwise.
        rule = ("R1" if vs_pf["ci95"][0] <= 0 else "R2" if vs_ei["ci95"][1] < 0 else "R3")
        N["rs.nsga.rule"] = rule
        assert rule == "R3", f"eps-RS framing rule is {rule}; the text is written for R3"
        assert vs_ei["ci95"][0] < 0  # the text says "not separated from EI", not "behind"
        # Section 6.1 says that EI, LogEI and UCB (schedule) have the lowest median on none
        best_n = [A["A1"]["nsga"]["problems"][p]["best"] for p in PROBLEMS]
        assert not any(b in ("EI", "LogEI", "UCB-sched") for b in best_n)
        assert a3["S3"]["numbers"]["nsga"]["_lowest_median_arm"] == "eps-RS"
        for t in ("50", "100", "150", "250"):
            N[f"c1.nsga.eps-RS.EI.{t}"] = str(
                a3["C1"]["numbers"]["nsga"]["counts_of_10_by_budget"]["eps-RS"]["EI"][t])
    blk = A["eps_RS_pairs"]["grad"]
    if blk["status"] == "complete" and "rs.grad.EI.all10.diff" not in N:
        for o, v in blk["pairs"].items():
            for g in ("all10", "highd", "lowd"):
                d, pr = v[g]["diff_mean_log_regret"], v[g]["prob_improvement"]
                N[f"rs.grad.{o}.{g}.diff"] = pm(d["diff"])
                N[f"rs.grad.{o}.{g}.ci"] = f"[${d['ci95'][0]:+.2f}$, ${d['ci95'][1]:+.2f}$]"
                N[f"rs.grad.{o}.{g}.prob"] = f"{pr['prob']:.2f}"
                N[f"rs.grad.{o}.{g}.probci"] = f"[{pr['ci95'][0]:.2f}, {pr['ci95'][1]:.2f}]"
    return N


def write_numbers(N: dict[str, str]) -> None:
    lines = ["% Generated by make_assets_r2.py from results/exp_13_analysis.json. Do not edit.",
             "\\makeatletter",
             "\\newcommand{\\rtwo}[1]{\\ifcsname rtwo@#1\\endcsname\\csname rtwo@#1\\endcsname"
             "\\else\\errmessage{undefined round-2 number: #1}\\fi}"]
    for k in sorted(N):
        lines.append(f"\\expandafter\\def\\csname rtwo@{k}\\endcsname{{{N[k]}}}")
    lines += ["\\makeatother", ""]
    (FIG / "r2_numbers.tex").write_text("\n".join(lines))
    (FIG / "r2_numbers.json").write_text(json.dumps(N, indent=1, sort_keys=True))


def main() -> None:
    fig_main()
    fig_appendix("nsga")
    fig_appendix("grad")
    out = {
        "r2_tab_claims.tex": tab_claims(),
        "r2_tab_table2_nsga.tex": tab_table2("nsga", "tab:r2-table2-nsga"),
        "r2_tab_table2_grad.tex": tab_table2("grad", "tab:r2-table2-grad"),
        "r2_tab_code_variant.tex": tab_code_variant(),
        "r2_tab_sidebyside_full.tex": tab_sidebyside_app(),
        "r2_tab_budget.tex": tab_budget_main(),
        "r2_tab_budget_full_nsga.tex": tab_budget_full("nsga"),
        "r2_tab_budget_full_grad.tex": tab_budget_full("grad"),
        "r2_tab_budget_counts.tex": tab_budget_counts(),
        "r2_tab_s1.tex": tab_s1(),
        "r2_tab_c1.tex": tab_c1(),
        "r2_tab_impl.tex": tab_impl(),
        "r2_tab_rules.tex": tab_rules(),
        "r2_tab_timeline.tex": tab_timeline(),
        "r2_tab_baseline.tex": tab_baseline(),
    }
    ucb = tab_ucb()
    if ucb is not None:
        out["r2_tab_ucb.tex"] = ucb
    for name, text in out.items():
        (FIG / name).write_text(text)
    e12 = (FIG / "appd_exp12_table.tex").read_text()
    assert e12.count("(Section~4.7)") == 1
    (FIG / "r2_appd_exp12_table.tex").write_text(
        e12.replace("(Section~4.7)", "(Section~\\ref{sec:posthoc})"))
    src = (FIG / "app_problems_table.tex").read_text()
    bf = A["reference_optima"]["BraninForrester"]["f_star"]
    for old, new in (("& --- &", "& none &"),
                     ("are his log-transformed variants", "are their log-transformed variants"),
                     ("& BraninForrester & $+16.644$", f"& BraninForrester & ${bf:+.7f}$")):
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    (FIG / "r2_app_problems_table.tex").write_text(src)
    N = numbers()
    write_numbers(N)
    print(f"round-2 assets written: 3 figures, {len(out)} tables, {len(N)} prose numbers; "
          f"interim={INTERIM}")


if __name__ == "__main__":
    main()
