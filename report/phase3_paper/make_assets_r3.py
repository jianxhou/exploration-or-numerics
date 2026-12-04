"""Round-3 assets for the paper: numbers, sentences fixed by the protocol, tables, one figure.

Everything is generated from results/exp_15_analysis.json, results/exp_15_curves.json and
results/exp_15_provenance.json (docs/posthoc_protocol_r3.md). No round-2 asset is touched.

  python report/phase3_paper/make_assets_r3.py

Outputs in report/phase3_paper/figures: r3_numbers.tex (macro \\rthree{key}),
r3_numbers.json, r3_tab_*.tex, r3_fig_curves.pdf; and report/hilo_note/figures/
r3_note_sentence.tex (the one sentence the note takes from this round).
"""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent.parent
# The three environment variables point a dry run at scratch folders; unset in every real run.
RES = Path(os.environ.get("EXP15_RESULTS_DIR", ROOT / "results"))
FIG = Path(os.environ.get("EXP15_FIG_DIR", HERE / "figures"))
NOTE_FIG = Path(os.environ.get("EXP15_NOTE_FIG_DIR", ROOT / "report" / "hilo_note" / "figures"))
sys.path.insert(0, str(HERE))
import make_assets_r2 as m2  # noqa: E402  (formatting helpers and the figure style of round 2)

A = json.load(open(RES / "exp_15_analysis.json"))
CV = json.load(open(RES / "exp_15_curves.json"))
META = A["meta"]
TEN = META["groups"]["all10"]
LOWD = META["groups"]["lowd"]
HIGHD = META["groups"]["highd"]
DIMS = META["dims"]
ARMS = META["arms"]["S1"]
HAS_S2 = bool(META["arms"]["S2"])
HAS_J1B = "J1b" in META["jobs_included"]
HAS_J3 = "J3" in META["jobs_included"]
INTERIM = bool(META["interim"])
FR = A["framing"]
ARM_TEX = {"Exploit": "Exploit", "EI": "EI", "eps-RS": "eps-RS", "eps-PF": "eps-PF",
           "LogEI": "LogEI", "UCB": "UCB ($\\beta=2$)"}
GROUP_TEX = {"all10": "All 10", "lowd": "$d\\leq2$", "highd": "$d\\geq6$"}
EPS_ARMS = ["eps-RS", "eps-PF"]
FLOOR = META["receipts"]["J1a"]["noise_floor"]
FIXED = ("fixed at $10^{-6}$" if FLOOR == "lowered"
         else "fixed at GPyTorch's floor of $10^{-6}$ in standardised units")

sci_tex, pm, ci = m2.sci_tex, m2.pm, m2.ci


def cip(v: dict) -> str:
    lo, hi = v["ci95_problems"]
    return f"[${lo:+.2f}$, ${hi:+.2f}$]"


def med(p: str, arm: str, variant: str) -> str:
    row = A["R1"][p][arm]
    return sci_tex(row[variant]["median"]) if variant in row else "--"


JOB_KIND = {"J0": "the unchanged surrogate", "J1a": "fixed noise", "J1b": "fixed noise",
            "J2": "their settings", "J3": "the default restart rule"}
FIXED_JOBS = ("J1a", "J1b")
WITH_S2_JOBS = FIXED_JOBS + (("J2",) if HAS_S2 else ())
ARM_NAME = dict(ARM_TEX, EIdefault="EI")
FOUR_ARMS = ("Exploit", "EI", "eps-RS", "eps-PF")


def failed_where(problems: list[str] | None = None, jobs: tuple[str, ...] = FIXED_JOBS,
                 arms: tuple[str, ...] | None = None) -> tuple[int, str, bool]:
    """Number of failed cells of the given jobs (optionally on the given problems), where
    they are, and whether all of them are fixed-noise cells."""
    by: dict[tuple[str, str, str], int] = {}
    for job, att in META["failed_attempts"].items():
        if job not in jobs:
            continue
        for prob, arm, _seed, _n in att["failed_cells"]:
            if (problems is None or prob in problems) and (arms is None or arm in arms):
                k = (arm, prob, JOB_KIND[job])
                by[k] = by.get(k, 0) + 1
    if not by:
        return 0, "", True
    only_fixed = all(k[2] == "fixed noise" for k in by)
    where = "; ".join(f"{ARM_NAME[a]} on {q}" + ("" if only_fixed else f" with {kind}")
                      + f", {n} of 30 seeds" for (a, q, kind), n in by.items())
    return sum(by.values()), where, only_fixed


def note_columns(problems: list[str] | None = None, jobs: tuple[str, ...] = FIXED_JOBS,
                 arms: tuple[str, ...] | None = None) -> str:
    """For tables of medians and means: each column uses its complete cells."""
    n, where, only_fixed = failed_where(problems, jobs, arms)
    if n == 0:
        return "No cell of these problems failed." if problems else "No cell failed."
    cells = ("fixed-noise " if only_fixed else "") + ("cell" if n == 1 else "cells")
    return (f"Under the failure rule {n} {cells} failed ({where}); each entry "
            "uses the complete cells of its column.")


def note_paired(jobs: tuple[str, ...] = FIXED_JOBS,
                arms: tuple[str, ...] | None = None) -> str:
    """For paired quantities: pairs with a failed cell are dropped."""
    n, where, only_fixed = failed_where(None, jobs, arms)
    if n == 0:
        return "No cell failed, so every difference uses 30 pairs per problem."
    kind = "fixed-noise cell" if only_fixed else "cell"
    return f"A seed whose {kind} failed is dropped from the pair ({where})."


# ----------------------------------------------------------------------------
# Sentences fixed by the protocol (Part 2, framing rules)
# ----------------------------------------------------------------------------
def gap_sentences() -> list[str]:
    g = FR["gap"]
    n0, n1, k = g["N0"], g["N1"], g["K"]
    pairs = "the number of method-problem pairs whose median regret is more than ten times theirs"
    exploit = (f"Exploit's median regret falls by a factor of ten or more on {k} of the six "
               "problems with $d\\leq2$.")
    if g["word"] == "most":
        return ["Under the gradient-based optimiser the noise treatment of the surrogate "
                "accounts for most of the low-dimensional gap to their runs.",
                f"With the noise fixed at their value, {pairs} falls from {n0} to {n1} of 40.",
                exploit]
    if g["word"] == "not":
        return ["Fixing the surrogate's noise at their value does not account for the "
                "low-dimensional gap to their runs.",
                f"{pairs[0].upper()}{pairs[1:]} is {n0} of 40 with inferred noise and {n1} "
                "with fixed noise.", exploit]
    if g["word"] == "part":
        return ["The noise treatment of the surrogate accounts for part of the "
                "low-dimensional gap to their runs.",
                f"With the noise fixed at their value, {pairs} goes from {n0} to {n1} of 40.",
                exploit]
    return [f"Under inferred noise the gradient-based arms show no gap of that size to their "
            f"runs: {pairs} is {n0} of 40, and {n1} with fixed noise.", exploit]


def gap_s2_sentence() -> str:
    v = A["R3"]["shared18"]["variants"]
    return ("With the remaining surrogate settings of their code as well, the count on the 18 "
            f"pairs that were run is {v['S2']['their30']['ours_higher']}, against "
            f"{v['S1']['their30']['ours_higher']} with fixed noise alone and "
            f"{v['S0']['their30']['ours_higher']} with inferred noise.")


def _includes_zero(v: dict) -> bool:
    return v["ci95"][0] <= 0 <= v["ci95"][1]


def ordering_sentences() -> list[str]:
    """Wording of Amendment R3-A1. The two questions and the scope condition are those of
    Part 2; the sentences state no order that the intervals do not separate."""
    o = FR["ordering"]
    ms = A["R5"]["measures"]
    arms = ("four arms rerun so far" if o["interim"] else "five planned arms")
    if o["exploit_worst_S0"] and o["exploit_worst_S1"]:
        first = (f"In point estimate Exploit has the highest mean log regret of the {arms} "
                 "under fixed noise as under inferred noise.")
    elif o["exploit_worst_S0"]:
        first = (f"Under fixed noise Exploit no longer has the highest mean log regret of the "
                 f"{arms}; in point estimate {ARM_TEX[o['worst_S1']]} has.")
    else:
        first = (f"In point estimate {ARM_TEX[o['worst_S1']]} has the highest mean log regret "
                 f"of the {arms} under fixed noise.")
    a1, l1 = ms["S1"]["M5_exploit_vs_EI"]["all10"], ms["S1"]["M5_exploit_vs_EI"]["lowd"]
    a0, l0 = ms["S0"]["M5_exploit_vs_EI"]["all10"], ms["S0"]["M5_exploit_vs_EI"]["lowd"]
    second = ("EI minus Exploit in mean log regret, negative when Exploit is worse, is "
              f"{ci(a1)} over the ten problems and {ci(l1)} at $d\\leq2$ with fixed noise, "
              f"against {ci(a0)} and {ci(l0)} with inferred noise.")
    za, zl = _includes_zero(a1), _includes_zero(l1)
    if za and zl:
        third = "Both fixed-noise intervals include zero."
    elif zl:
        third = "The fixed-noise interval at $d\\leq2$ includes zero."
    elif za:
        third = "The fixed-noise interval over the ten problems includes zero."
    else:
        third = "Neither fixed-noise interval includes zero."
    return [first, second, third]


def exploit_sentence() -> str:
    """EI minus Exploit at d <= 2, one form for Sections 2, 7 and 8."""
    ms = A["R5"]["measures"]
    l1, l0 = ms["S1"]["M5_exploit_vs_EI"]["lowd"], ms["S0"]["M5_exploit_vs_EI"]["lowd"]
    zero = ", an interval that includes zero," if _includes_zero(l1) else ""
    return ("Under the gradient-based optimiser, EI minus Exploit in mean log regret at "
            f"$d\\leq2$ (negative when Exploit is worse) is {ci(l1)} with fixed noise{zero} "
            f"against {ci(l0)} with inferred noise.")


def exploit_medians_sentence() -> str:
    d = A["R5"]["exploit_detail"]["median_below_EI"]
    return (f"By median regret Exploit is below EI on {d['S1']['n_all10']} of the 10 problems "
            f"with fixed noise, against {d['S0']['n_all10']} with inferred noise.")


def gap_rule_sentence() -> str:
    g = FR["gap"]
    if g["word"] == "not_applicable":
        return ""
    half = ("the count at most halves" if g["condition_A"] else "the count does not halve")
    falls = ("Exploit's median falls tenfold on at least four of the six problems"
             if g["condition_B"] else "fewer than four of the six tenfold falls occur")
    word = {"most": "most", "part": "part", "not": "none"}[g["word"]]
    link = "and" if g["condition_A"] == g["condition_B"] else "while"
    return f"The rule fixed in advance gives {word} because {half}, {link} {falls}."


def gap_counts_sentences() -> list[str]:
    v = A["R3"]["shared40"]["variants"]
    n = A["R3"]["shared40"]["n_pairs_lowd"]
    s1 = ("The count is for the four gradient-based arms against their runs 1 to 30, which "
          "share our initial designs.")
    s2 = (f"In the other direction, their median more than ten times ours, it goes from "
          f"{v['S0']['their30']['theirs_higher']} to {v['S1']['their30']['theirs_higher']}.")
    s3 = (f"Against their 51 runs the counts are {v['S0']['their51']['ours_higher']} and "
          f"{v['S1']['their51']['ours_higher']}, and at $d\\leq2$ against runs 1 to 30 they are "
          f"{v['S0']['their30']['ours_higher_lowd']} and {v['S1']['their30']['ours_higher_lowd']} "
          f"of {n}.")
    return [s1, s2, s3]


def gap_reverse_pairs() -> str:
    flags = A["R3"]["shared40"]["variants"]["S1"]["flags"]
    pairs = [k.split("|") for k, f in flags.items() if f["their30_reverse"]]
    if not pairs:
        return "With fixed noise no pair lies below theirs by that factor."
    txt = m2.and_join([f"{ARM_TEX[a]} on {q}" for q, a in pairs])
    return f"With fixed noise the pairs below theirs by that factor are {txt}."


def gapdist_sentence() -> str:
    """Amendment R3-A2, item 1: the mean absolute per-problem difference to their runs."""
    d = A["R5"]["distance_to_their30"]
    parts = [f"from ${d['S0'][arm]['mean_abs']:.2f}$ to ${d['S1'][arm]['mean_abs']:.2f}$ for "
             f"{ARM_TEX[arm]}" for arm in ("Exploit", "EI", "eps-RS", "eps-PF")]
    return ("At $d\\leq2$ the mean absolute per-problem difference in mean log regret to "
            "their runs 1 to 30 goes " + m2.and_join(parts) + ".")


def gapnet_sentences() -> list[str]:
    """The difference of the group means, which nets pairs below their runs against pairs
    above them."""
    d = A["R5"]["distance_to_their30"]
    arms = ("Exploit", "EI", "eps-RS", "eps-PF")
    parts = [f"from ${d['S0'][arm]['net']:.2f}$ to ${d['S1'][arm]['net']:.2f}$ for "
             f"{ARM_TEX[arm]}" for arm in arms]
    s1 = ("The difference of the group means at $d\\leq2$, ours minus theirs, goes "
          + m2.and_join(parts) + ".")
    n_below = sum(d["S1"][arm]["n_below_their_runs"] for arm in arms)
    n_pairs = len(arms) * len(LOWD)
    if n_below:
        s2 = (f"It is smaller than the absolute difference because with fixed noise {n_below} "
              f"of the {n_pairs} pairs have a mean log regret below their runs and offset "
              "pairs that remain above them.")
    else:
        s2 = "It equals the absolute difference because no pair lies below their runs."
    return [s1, s2]


PENDING = {"J1b": "LogEI and UCB ($\\beta=2$) with fixed noise",
           "J2": "three arms with the surrogate settings of their code",
           "J3": "EI with BoTorch's default restart rule"}


def interim_sentence() -> str:
    if not INTERIM:
        return ""
    n = sum(r["n_complete"] + r["n_failed"] for r in META["receipts"].values())
    pend = m2.and_join([PENDING[j] for j in META["jobs_pending"]])
    return (f"This build is interim: it reports {n} of the 2760 cells of the round. The cells "
            f"of {pend} were not complete, and nothing from them is reported.")


def claims_note() -> str:
    n = FR["claims"]["n_items"]
    return (f"The {n} entries share cells and are not independent, and toward means only that "
            "the point value lies closer to the one on their runs.")


def change_sentence() -> str:
    """M3 under fixed noise, for the sentences on the limited-budget qualifier."""
    ms = A["R5"]["measures"]["S1"]["M3_change_50_minus_250"]
    zero = [x for x in EPS_ARMS if _includes_zero(ms[x])]
    if len(zero) == len(EPS_ARMS):
        return ("With the noise fixed, the gradient-based eps-greedy arms no longer separate "
                "the two budgets.")
    if not zero:
        return ("With the noise fixed, the gradient-based eps-greedy arms still separate the "
                "two budgets.")
    return (f"With the noise fixed, the gradient-based {zero[0]} arm no longer separates the "
            "two budgets.")


def change_note() -> str:
    ms = A["R5"]["measures"]["S1"]["M3_change_50_minus_250"]
    zero = [x for x in EPS_ARMS if _includes_zero(ms[x])]
    if len(zero) == len(EPS_ARMS):
        return "Both fixed-noise intervals include zero."
    if not zero:
        return "Neither fixed-noise interval includes zero."
    return f"The fixed-noise interval for {zero[0]} includes zero."


def stall_sentences() -> list[str]:
    r4 = A["R4"]
    falls = [q for q in LOWD if r4["S1"]["Exploit"][q]["dist_last50_from_best"]
             < r4["S0"]["Exploit"][q]["dist_last50_from_best"]]
    rises = [q for q in LOWD if q not in falls]
    s1 = f"For Exploit the distance falls on {len(falls)} of the six problems"
    s1 += (f" and rises on {m2.and_join(rises)}." if rises else ".")
    pct = (10 ** r4["comparison_with_reviewer_rows"]["max_abs_log10_ratio"] - 1) * 100
    s2 = ("For the six rows of the review's table our inferred-noise values agree with it to "
          f"within {max(1, int(pct + 0.999))}\\%.")
    return [s1, s2]


def cells_failure_sentences() -> list[str]:
    att = META["failed_attempts"]
    fixed = [j for j in ("J1a", "J1b") if j in att]
    rc = META["receipts"]
    n_cells = sum(rc[j]["n_complete"] + rc[j]["n_failed"] for j in fixed)
    n_failed = sum(META["receipts"][j]["n_failed"] for j in fixed)
    n_retry = sum(META["receipts"][j]["n_cells_with_one_retry"] for j in fixed)
    types = sorted({t for j in fixed for t in att[j]["by_error_type"]})
    _n, where, _only = failed_where()
    s1 = f"Of the {n_cells} fixed-noise cells {n_failed} failed"
    s1 += f" ({where})" if n_failed else ""
    s1 += f", and {n_retry} others completed with one or more steps repeated once."
    if types == ["ModelFittingError"]:
        s2 = ("In every failed attempt BoTorch reported that all its attempts to fit the model "
              "had failed.")
    else:
        s2 = "The errors of the failed attempts were " + m2.and_join(types) + "."
    c = META["receipts"]["J0"]
    s3 = ("No control cell failed or needed a repetition." if c["n_failed"] == 0
          and c["n_cells_with_one_retry"] == 0 else
          f"Of the control cells {c['n_failed']} failed and {c['n_cells_with_one_retry']} "
          "needed a repetition.")
    nj = sum(r["n_cells_with_jitter"] for j, r in META["receipts"].items()
             if j in ("J0",) + FIXED_JOBS)
    s4 = ("GPyTorch added jitter in none of these cells." if nj == 0
          else f"GPyTorch added jitter in {nj} of these cells.")
    return [s1, s2, s3 + " " + s4]


def cells_other_sentences() -> str:
    """Failure and jitter record of the jobs that are not fixed-noise or control cells."""
    rc, att = META["receipts"], META["failed_attempts"]
    name = {"J2": "cells with their surrogate settings",
            "J3": "cells of EI with the default restart rule"}
    out = []
    for j in ("J2", "J3"):
        if j not in rc:
            continue
        r = rc[j]
        n = r["n_complete"] + r["n_failed"]
        t = f"Of the {n} {name[j]} {r['n_failed']} failed"
        _n, where, _only = failed_where(None, (j,))
        t += f" ({where})" if r["n_failed"] else ""
        t += f", and {r['n_cells_with_one_retry']} others completed with one or more steps repeated once."
        out.append(t)
        types = sorted(att.get(j, {}).get("by_error_type", {}))
        if types:
            out.append("The errors of their failed attempts were of the "
                       + ("kind " if len(types) == 1 else "kinds ")
                       + m2.and_join([f"\\texttt{{{x}}}" for x in types]) + ".")
        if r["n_cells_with_jitter"]:
            jq = META["jitter"][j]
            by = jq["n_cells_with_jitter_by_arm"]
            arms = m2.and_join([f"{by[a]} of {ARM_NAME[a]}" for a in by if by[a]])
            t = (f"GPyTorch added jitter to a factorisation in {r['n_cells_with_jitter']} of them "
                 f"({arms}), at most {sci_tex(r['largest_jitter'])} against a fixed noise of "
                 "$10^{-6}$.")
            out.append(t)
            if jq["n_cells_with_jitter_in_proposal"] == 0:
                out.append("In every such cell this happened while the likelihood was evaluated "
                           "during a model fit. At the proposal step, where the fitted model is "
                           "used, no jitter was added in any cell.")
            else:
                out.append(f"This happened during a model fit in {jq['n_cells_with_jitter_in_fit']} "
                           f"cells and at the proposal step in "
                           f"{jq['n_cells_with_jitter_in_proposal']} (at most "
                           f"{sci_tex(jq['largest_in_proposal'])} there).")
        else:
            out.append("GPyTorch added jitter in none of them.")
    return " ".join(out)


def variants_settings() -> str:
    """Description of the third variant for the appendix; empty before job J2 passes."""
    if not HAS_S2:
        return ""
    return ("Their settings is the surrogate of their released code, written again in GPyTorch "
            "from their source. It has a zero mean, a Mat\\'ern-5/2 kernel with one lengthscale "
            "and a signal variance, both bounded and without a prior, and raw inputs and outputs. "
            "Its noise variance is fixed at $10^{-6}$ plus the constant $10^{-8}$ that their "
            "library adds to the diagonal. The hyperparameters are the best of ten L-BFGS-B fits of the "
            "summed log likelihood, started as their library starts them. It was run for Exploit, "
            "EI and eps-RS on the six problems with $d\\leq2$. It still differs from their "
            "surrogate in the library, in the rule that adds jitter to a factorisation, in "
            "automatic against analytic gradients and in what happens when one of the ten fits "
            "fails. The acquisition functions and their optimiser are ours in every variant.")


def settings_detail() -> str:
    """Their surrogate settings against fixed noise alone (R2), and the distance to their
    runs with those settings (Amendment R3-A2); empty before job J2 passes."""
    if not HAS_S2:
        return ""
    g = A["R2"]["S2_minus_S1"]["groups"]
    d = A["R5"]["distance_to_their30"]["S2"]
    arms = [a for a in ("Exploit", "EI", "eps-RS") if a in g]
    s1 = ("With the remaining surrogate settings of their code as well, mean log regret at "
          "$d\\leq2$ changes by " + m2.and_join([f"{ci(g[a]['lowd'])} for {ARM_TEX[a]}" for a in arms])
          + " against fixed noise alone.")
    s2 = ("The mean absolute per-problem difference to their runs 1 to 30 is then "
          + m2.and_join([f"${d[a]['mean_abs']:.2f}$ for {ARM_TEX[a]}" for a in arms]) + ".")
    return s1 + " " + s2


def arms_rerun() -> str:
    return m2.and_join([ARM_TEX[a] for a in ARMS])


def shift_range() -> str:
    """Smallest and largest change in mean log regret over the ten problems among the arms
    rerun, with their seed intervals."""
    g = A["R2"]["S1_minus_S0"]["groups"]
    lo = min(ARMS, key=lambda a: g[a]["all10"]["diff"])
    hi = max(ARMS, key=lambda a: g[a]["all10"]["diff"])
    return (f"Over the ten problems the change lies between {ci(g[lo]['all10'])} for "
            f"{ARM_TEX[lo]} and {ci(g[hi]['all10'])} for {ARM_TEX[hi]} (intervals over seeds; "
            "Table~\\ref{tab:r3-diff}).")


def seeding_limitation() -> str:
    base = ("The restart points of the gradient-based EI arm were not picked by BoTorch's "
            "default rule for EI (Appendix~\\ref{app:methods})")
    if HAS_J3:
        return (base + "; Section~\\ref{sec:r3} reports EI with the default rule, which was "
                "run with inferred noise only.")
    return base + "; the effect on EI and on its contrast with LogEI is not yet reported."


def control_sentence() -> str:
    """Agreement of the control re-run with the earlier cells, beyond what its gate asks."""
    pairs = META["control_gate"]["pairs"]
    rel = max(abs(q["rerun_median_final_regret"] / q["june_median_final_regret"] - 1)
              for q in pairs)
    assert len(pairs) == 4
    return ("The four re-run medians differ from the earlier medians by at most "
            f"{rel * 100:.2f}\\%.")


def exploit_pattern_sentence() -> str:
    """Where Exploit's deficit to EI is largest, per column of the per-problem table."""
    pp = A["R5"]["exploit_detail"]["per_problem"]
    worst = {k: min(pp[k], key=lambda q: pp[k][q]["diff"]) for k in ("S0", "S1", "their30")}
    return (f"Exploit's largest deficit to EI is on {worst['S0']} with inferred noise, on "
            f"{worst['S1']} with fixed noise and on {worst['their30']} in their runs.")


def logei_limitation() -> str:
    if HAS_J1B:
        return logei_sentences()[0]
    return ("LogEI was not rerun with fixed noise in this build, so its contrast with EI is "
            "known for the inferred-noise surrogate only.")


def settings_block() -> str:
    """Sentences on the surrogate settings of their code (job J2); empty before it passes."""
    if not HAS_S2:
        return ""
    return gap_s2_sentence()


def logei_block() -> str:
    """Sentences of the LogEI rule (job J1b); empty before it passes."""
    if not HAS_J1B:
        return ""
    return " ".join(logei_sentences()) + " " + logei_note()


def seeding_short() -> str:
    """Sentences for Section 6.5 on the outcome of the Seeding rule (job J3); the sentences
    of the rule stand in the appendix on methods. Empty before the job passes."""
    if not HAS_J3:
        return ""
    j = A["J3"]
    a, b = j["EIdefault_minus_EI"]["all10"], j["LogEI_minus_EIdefault"]["all10"]
    lo, hi = sorted(abs(v) for v in a["ci95"])
    first = {"includes_zero": f"EI's mean log regret differs from EI as run by {ci(a)}, an "
                              "interval that includes zero",
             "excludes_zero_lower": f"EI's mean log regret is lower by ${abs(a['diff']):.2f}$ "
                                    f"[${lo:.2f}$, ${hi:.2f}$]",
             "excludes_zero_higher": f"EI's mean log regret is higher by ${abs(a['diff']):.2f}$ "
                                     f"[${lo:.2f}$, ${hi:.2f}$]"}[j["outcome_EI"]]
    if j["outcome_LogEI"] == "logei_lower":
        second = "LogEI has the lower mean log regret against that arm"
    elif b["ci95"][0] > 0:
        second = "LogEI has the higher mean log regret against that arm"
    else:
        second = "LogEI shows no advantage over that arm"
    s1 = (f"With BoTorch's default restart rule and inferred noise, {first}, and {second} "
          "(Appendix~\\ref{app:methods}, Table~\\ref{tab:r3-seeding}).")
    s2 = ("It was not run with fixed noise, so the fixed-noise results for EI are for the "
          "rule that was run.")
    return s1 + " " + s2


def added_list() -> str:
    """What the round adds, for the list of changes; follows the jobs in the build."""
    arms = "Exploit, EI, eps-RS and eps-PF"
    if HAS_J1B:
        arms = "Exploit, EI, eps-RS, eps-PF, LogEI and UCB ($\\beta=2$)"
    out = [f"the gradient-based arms {arms} with the surrogate's noise fixed at the value "
           "of their released code"]
    if HAS_S2:
        out.append("three arms with the remaining surrogate settings of their code")
    if HAS_J3:
        out.append("EI with BoTorch's default restart rule")
    return m2.and_join(out)


def stall_main() -> str:
    """One sentence for the main text on the stall diagnostic of the appendix."""
    r4 = A["R4"]
    falls = [q for q in LOWD if r4["S1"]["Exploit"][q]["dist_last50_from_best"]
             < r4["S0"]["Exploit"][q]["dist_last50_from_best"]]
    rises = [q for q in LOWD if q not in falls]
    s1 = ("A stall diagnostic moves as the explanation predicts for Exploit on "
          f"{len(falls)} of the six problems")
    s1 += f" and not on {m2.and_join(rises)}" if rises else ""
    return s1 + " (Appendix~\\ref{app:r3}, with the fitted noise)."


def seeding_appendix() -> str:
    if not HAS_J3:
        return ""
    return ("Round 3 reran EI with the default rule, with that redraw active. "
            + " ".join(seeding_sentences())
            + " Table~\\ref{tab:r3-seeding} gives the problems and the groups.")


def claims_summary() -> str:
    c = FR["claims"]
    s = (f"Fixed noise moves {c['n_toward']} of the {c['n_items']} measures toward their "
         f"values on the published runs and {c['n_away']} away from them")
    if c["n_same"]:
        s += f"; {c['n_same']} stay at the same distance"
    return s + "."


def logei_sentences() -> list[str]:
    lg = FR["logei"]
    s1, s0 = ci(lg["S1"]), ci(lg["S0"])
    if lg["outcome"] == "logei_lower":
        return [f"With the noise fixed, LogEI has the lower mean log regret (LogEI minus EI "
                f"{s1}, against {s0} with inferred noise).",
                "The absence of a LogEI advantage is specific to the inferred-noise surrogate."]
    tail = " and EI has the lower regret with fixed noise" if lg["outcome"] == "ei_lower" else ""
    return [f"LogEI shows no advantage over EI under either noise treatment (LogEI minus EI "
            f"{s1} with fixed noise, {s0} with inferred noise){tail}."]


def logei_note() -> str:
    """The interval over problems beside the seed interval that the LogEI rule uses."""
    if not HAS_J1B:
        return ""
    v = FR["logei"]["S1"]
    lo, hi = v["ci95_problems"]
    word = "includes zero" if lo <= 0 <= hi else "excludes zero"
    return (f"The rule uses the interval over seeds; over problems the fixed-noise interval is "
            f"{cip(v)} and {word}.")


def logei_detail() -> str:
    """For the appendix: the groups and the mean log regret of LogEI beside the other arms."""
    if not HAS_J1B:
        return ""
    r6, ml = A["R6"], A["R5"]["mean_log_regret"]["S1"]
    s1 = (f"With fixed noise LogEI minus EI is {ci(r6['S1']['lowd'])} at $d\\leq2$ and "
          f"{ci(r6['S1']['highd'])} at $d\\geq6$, against {ci(r6['S0']['lowd'])} and "
          f"{ci(r6['S0']['highd'])} with inferred noise (Table~\\ref{{tab:r3-logei}}).")
    others = [a for a in ("EI", "eps-PF", "eps-RS", "UCB") if a in ml]
    s2 = (f"The mean log regret of LogEI over the ten problems with fixed noise is "
          f"{pm(ml['LogEI']['all10'])}, against "
          + m2.and_join([f"{pm(ml[a]['all10'])} for {ARM_TEX[a]}" for a in others])
          + " (Table~\\ref{tab:r3-meanlog}).")
    return s1 + " " + s2


def logei_scope_sentence() -> str:
    """One sentence for Discussion and Conclusion that says which surrogate the statements on
    LogEI belong to; follows the outcome of the LogEI rule."""
    if not HAS_J1B:
        return ""
    lg = FR["logei"]
    if lg["outcome"] == "logei_lower":
        return (f"With the surrogate's noise fixed, LogEI has the lower mean log regret under "
                f"the gradient-based optimiser (LogEI minus EI {ci(lg['S1'])}), so the absence "
                "of a LogEI advantage is specific to the inferred-noise surrogate "
                "(Section~\\ref{sec:r3}).")
    return ("With the surrogate's noise fixed, LogEI shows no advantage over EI under the "
            "gradient-based optimiser either (Section~\\ref{sec:r3}).")


def logei_discussion() -> str:
    """For the paragraph on what would change the conclusion."""
    if not HAS_J1B or FR["logei"]["outcome"] != "logei_lower":
        return ""
    return ("That null belongs to the inferred-noise surrogate: with the noise fixed, the "
            "gradient-based arms show a LogEI advantage on ten of these problems "
            "(Section~\\ref{sec:r3}).")


def seeding_sentences() -> list[str]:
    j = A["J3"]
    a, b = j["EIdefault_minus_EI"]["all10"], j["LogEI_minus_EIdefault"]["all10"]
    out = []
    if j["outcome_EI"] == "includes_zero":
        out.append(f"With BoTorch's default restart rule EI's mean log regret differs by "
                   f"{ci(a)} from EI as run, an interval that includes zero.")
    else:
        word = "is lower" if j["outcome_EI"] == "excludes_zero_lower" else "is higher"
        x = dict(a)
        x["diff"] = abs(a["diff"])
        lo, hi = sorted(abs(v) for v in a["ci95"])
        x["ci95"] = [lo, hi]
        out.append(f"With BoTorch's default restart rule EI's mean log regret {word} by "
                   f"${x['diff']:.2f}$ [${lo:.2f}$, ${hi:.2f}$].")
        out.append("Results for EI under the gradient-based optimiser belong to the restart "
                   "rule that was run.")
    if j["outcome_LogEI"] == "logei_lower":
        out.append(f"Against EI with the default rule, LogEI has the lower mean log regret "
                   f"({ci(b)}), so the absence of a LogEI advantage under the gradient-based "
                   "optimiser depends on the restart rule.")
    elif b["ci95"][0] > 0:
        # Amendment R3-A3: LogEI is behind EI with the default rule
        out.append(f"Against EI with the default rule, LogEI has the higher mean log regret "
                   f"({ci(b)}), so the absence of a LogEI advantage with inferred noise does "
                   "not depend on the restart rule.")
    else:
        out.append(f"Against EI with the default rule, LogEI minus EI is {ci(b)}, so the "
                   "comparison with LogEI does not depend on the restart rule.")
    return out


def gap_remaining() -> str:
    """Which shared pairs are still more than ten times their median under fixed noise."""
    flags = A["R3"]["shared40"]["variants"]["S1"]["flags"]
    arms4 = ["Exploit", "EI", "eps-RS", "eps-PF"]
    parts = []
    full = [p for p in TEN if all(flags[f"{p}|{a}"]["their30"] for a in arms4)]
    if full:
        parts.append("the four arms on " + " and on ".join(full))
    for p in TEN:
        if p in full:
            continue
        some = [a for a in arms4 if flags[f"{p}|{a}"]["their30"]]
        if some:
            parts.append(m2.and_join([ARM_TEX[a] for a in some]) + f" on {p}")
    if not parts:
        return "none"
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + ", and " + parts[-1]


def shift_sentence() -> str:
    """Whether fixed noise lowers mean log regret over the ten problems, arm by arm."""
    g = A["R2"]["S1_minus_S0"]["groups"]
    below = [a for a in ARMS if g[a]["all10"]["ci95"][1] < 0]
    above = [a for a in ARMS if g[a]["all10"]["ci95"][0] > 0]
    if len(below) == len(ARMS):
        return "Fixed noise lowers the mean log regret of every arm that was rerun."
    if not below and not above:
        return "Fixed noise changes the mean log regret of no rerun arm beyond its interval."
    s = f"Fixed noise lowers the mean log regret of {m2.and_join([ARM_TEX[a] for a in below])}"
    if above:
        s += f" and raises that of {m2.and_join([ARM_TEX[a] for a in above])}"
    return s + "; for the other arms the interval includes zero."


def interval_note() -> str:
    lo, hi = FR["ordering"]["M5_lowd_S1"]["ci95"]
    if hi < 0:
        return "The fixed-noise interval lies below zero."
    if lo > 0:
        return "The fixed-noise interval lies above zero."
    return "The fixed-noise interval includes zero."


MEASURE_NAME = {"M1": "the count for {x} against EI at $T=250$",
                "M2": "the count for {x} against EI at $T=50$",
                "M3": "the change of the {x} advantage between the two budgets",
                "M4": "the S1 counts of {x}", "M5": "EI minus Exploit at {x}"}


def claims_away() -> str:
    items = [k for k, v in FR["claims"]["items"].items() if v["direction"] == "away"]
    names = []
    for k in items:
        parts = k.split(".")
        x = GROUP_TEX[parts[1]] if parts[0] == "M5" else parts[1]
        name = MEASURE_NAME[parts[0]].format(x=x)
        if parts[0] == "M4":
            name = name.replace("the S1 counts", "the first S1 count" if parts[2] == "a"
                                else "the second S1 count")
        names.append(name)
    if not names:
        return "None moves away."
    verb = "The one that moves away is " if len(names) == 1 else "Those that move away are "
    return verb + m2.and_join(names) + "."


SCOPE_SENTENCES = [
    "All arms of the earlier sections, the three pre-registered verdicts and every status of "
    "Table~\\ref{tab:r2-claims} were obtained with the inferred-noise surrogate.",
    "The ablation covers the gradient-based optimiser only.",
    "No NSGA-II arm was run with fixed noise.",
]
GAP_PHRASE = {"most": "accounts for most of", "part": "accounts for part of",
              "not": "does not account for", "not_applicable": "does not account for"}


def abstract_sentence() -> str:
    """Sentence of Part 2 without its clause on Exploit (Amendment R3-A1, item 2: the clause
    may be left out for length)."""
    g = FR["gap"]
    return ("A post-hoc ablation under the gradient-based optimiser shows that the surrogate's "
            f"noise treatment {GAP_PHRASE[g['word']]} our low-dimensional gap to their runs "
            f"({g['N1']} of 40 pairs more than ten times theirs with the noise fixed at their "
            f"value, {g['N0']} with inferred noise).")


def abstract_gap_short() -> str:
    """The abstract sentence of Part 2 without its parenthesis (a sentence may lose a clause
    for length)."""
    g = FR["gap"]
    return ("A post-hoc ablation under the gradient-based optimiser shows that the surrogate's "
            f"noise treatment {GAP_PHRASE[g['word']]} our low-dimensional gap to their runs.")


def abstract_logei() -> str:
    """Abstract sentence on the outcome of the LogEI rule; empty before job J1b passes."""
    if not HAS_J1B:
        return ""
    lg = FR["logei"]
    if lg["outcome"] == "logei_lower":
        # the abstract states LogEI against EI as an advantage (EI minus LogEI), as its
        # first number does, so the sign of the difference is turned
        adv = {"diff": -lg["S1"]["diff"], "ci95": [-lg["S1"]["ci95"][1], -lg["S1"]["ci95"][0]]}
        return (f"With the noise fixed, LogEI has the lower mean log regret there (advantage "
                f"{ci(adv)}, seed interval; {pm(-lg['S0']['diff'])} with inferred noise), so "
                "the absence of a LogEI advantage is specific to the inferred-noise surrogate.")
    return "With the noise fixed, LogEI shows no advantage over EI there either."


def note_sentence() -> str:
    """The one sentence the companion note takes from this round. It is the sentence of
    the protocol without its last clause and in fewer words, because the note has no free
    line on its fourth page. The outcome words are those of the gap rule."""
    return ("In Part~1 the surrogate infers its noise on noise-free functions; in the main "
            f"paper, fixing it {GAP_PHRASE[FR['gap']['word']]} the low-dimensional regret gap "
            "to De~Ath et al.")


# ----------------------------------------------------------------------------
# Numbers
# ----------------------------------------------------------------------------
def numbers() -> dict[str, str]:
    N: dict[str, str] = {}
    g = FR["gap"]
    r3 = A["R3"]["shared40"]
    for vn in ("S0", "S1"):
        v = r3["variants"][vn]
        N[f"gap.n.{vn}"] = str(v["their30"]["ours_higher"])
        N[f"gap.n.{vn}.lowd"] = str(v["their30"]["ours_higher_lowd"])
        N[f"gap.rev.{vn}"] = str(v["their30"]["theirs_higher"])
        N[f"gap.n.{vn}.all"] = str(v["their51"]["ours_higher"])
        N[f"gap.rev.{vn}.all"] = str(v["their51"]["theirs_higher"])
    N["gap.K"] = str(g["K"])
    N["gap.word"] = {"most": "most", "part": "part", "not": "none",
                     "not_applicable": "not applicable"}[g["word"]]
    for i, s in enumerate(gap_sentences()):
        N[f"gap.sentence.{'abcd'[i]}"] = s
    N["gap.phrase"] = GAP_PHRASE[g["word"]]
    if HAS_S2:
        N["gap.sentence.settings"] = gap_s2_sentence()
        for vn in ("S0", "S1", "S2"):
            N[f"gapx.n.{vn}"] = str(A["R3"]["shared18"]["variants"][vn]["their30"]["ours_higher"])
    for p, row in A["R3"]["exploit_fall"]["per_problem"].items():
        N[f"fall.{p}"] = (f"{row['factor']:.0f}" if row["factor"] >= 10
                          else f"{row['factor']:.1f}")
    for i, t in enumerate(ordering_sentences()):
        N[f"ordering.sentence.{'abc'[i]}"] = t
    N["exploit.sentence"] = exploit_sentence()
    N["exploit.medians"] = exploit_medians_sentence()
    N["gap.rule"] = gap_rule_sentence()
    for i, t in enumerate(gap_counts_sentences()):
        N[f"gap.counts.{'abc'[i]}"] = t
    N["gap.reverse"] = gap_reverse_pairs()
    N["gap.distance"] = gapdist_sentence()
    for i, t in enumerate(gapnet_sentences()):
        N[f"gap.net.{'ab'[i]}"] = t
    N["interim.sentence"] = interim_sentence()
    N["claims.note"] = claims_note()
    N["change.sentence"] = change_sentence()
    N["change.note"] = change_note()
    for i, t in enumerate(stall_sentences()):
        N[f"stall.sentence.{'ab'[i]}"] = t
    for i, t in enumerate(cells_failure_sentences()):
        N[f"cells.sentence.{'abc'[i]}"] = t
    N["seeding.limitation"] = seeding_limitation()
    N["logei.limitation"] = logei_limitation()
    N["control.sentence"] = control_sentence()
    N["stall.sentence.main"] = stall_main()
    N["seeding.appendix"] = seeding_appendix()
    N["added.list"] = added_list()
    N["exploit.pattern"] = exploit_pattern_sentence()
    N["settings.block"] = settings_block()
    N["variants.settings"] = variants_settings()
    N["logei.detail"] = logei_detail()
    N["logei.scope"] = logei_scope_sentence()
    N["logei.discussion"] = logei_discussion()
    N["arms.rerun"] = arms_rerun()
    N["shift.range"] = shift_range()
    N["settings.detail"] = settings_detail()
    N["cells.sentence.d"] = cells_other_sentences()
    N["logei.block"] = logei_block()
    N["seeding.short"] = seeding_short()
    N["fig.dotted"] = "Dotted: the surrogate settings of their code. " if HAS_S2 else ""
    N["shift.sentence"] = shift_sentence()
    N["gap.remaining"] = gap_remaining()
    N["claims.awaylist"] = claims_away()
    o = FR["ordering"]
    N["ordering.scope"] = "yes" if o["scope_phrase_applies"] else "no"
    N["ordering.worst.S0"] = ARM_TEX[o["worst_S0"]]
    N["ordering.worst.S1"] = ARM_TEX[o["worst_S1"]]
    N["claims.summary"] = claims_summary()
    c = FR["claims"]
    N["claims.n"], N["claims.toward"], N["claims.away"], N["claims.same"] = (
        str(c["n_items"]), str(c["n_toward"]), str(c["n_away"]), str(c["n_same"]))
    for i, s in enumerate(SCOPE_SENTENCES):
        N[f"scope.sentence.{'abc'[i]}"] = s
    N["abstract.sentence"] = abstract_sentence()
    N["abstract.gap"] = abstract_gap_short()
    N["abstract.logei"] = abstract_logei()
    N["fixed.phrase"] = FIXED
    # medians (R1), differences (R2), measures (R5)
    for p in TEN:
        for arm in ARMS:
            for vn, key in (("S0", "S0"), ("S1", "S1"), ("S2", "S2"), ("their30", "their"),
                            ("their51", "theirall")):
                if vn in A["R1"][p][arm]:
                    N[f"med.{p}.{arm}.{key}"] = sci_tex(A["R1"][p][arm][vn]["median"])
    r2 = A["R2"]["S1_minus_S0"]
    for arm in ARMS:
        for grp, v in r2["groups"][arm].items():
            N[f"shift.{arm}.{grp}"] = ci(v)
            N[f"shift.{arm}.{grp}.cip"] = cip(v)
        cnt = r2["counts"][arm]
        N[f"shift.{arm}.nlower"] = str(cnt["n_median_lower"])
        N[f"shift.{arm}.nbelow"] = str(cnt["n_interval_below_zero"])
        N[f"shift.{arm}.nabove"] = str(cnt["n_interval_above_zero"])
    ms = A["R5"]["measures"]
    for vn, key in (("S0", "S0"), ("S1", "S1"), ("their30", "their")):
        for grp in ("lowd", "highd", "all10"):
            v = ms[vn]["M5_exploit_vs_EI"][grp]
            N[f"exploit.{key}.{grp}"] = ci(v)
            N[f"exploit.{key}.{grp}.pt"] = pm(v["diff"])
        for x in ("eps-RS", "eps-PF"):
            N[f"cone.{x}.{key}.full"] = str(ms[vn]["M1_ale_250"]["counts_of_10"][x])
            N[f"cone.{x}.{key}.early"] = str(ms[vn]["M2_ale_50"]["counts_of_10"][x])
            N[f"change.{x}.{key}"] = ci(ms[vn]["M3_change_50_minus_250"][x])
            for t, name in (("T50", "early"), ("T250", "full")):
                N[f"adv.{x}.{key}.{name}"] = ci(ms[vn]["M3_terms"][x][t])
                N[f"adv.{x}.{key}.{name}.cip"] = cip(ms[vn]["M3_terms"][x][t])
            N[f"sone.{x}.{key}.a"] = str(ms[vn]["M4_s1_counts"][x]["n_a_of_10"])
            N[f"sone.{x}.{key}.b"] = str(ms[vn]["M4_s1_counts"][x]["n_b_of_10"])
    for vn in ("S0", "S1"):
        for arm, by_g in A["R5"]["mean_log_regret"][vn].items():
            for grp, val in by_g.items():
                N[f"meanlog.{vn}.{arm}.{grp}"] = pm(val)
    # stall diagnostic (R4): Exploit and EI
    for vn in ("S0", "S1", "S2"):
        for arm in A["R4"].get(vn, {}):
            for p, d in A["R4"][vn][arm].items():
                N[f"stall.{p}.{arm}.{vn}.index"] = f"{d['index_best']:.0f}"
                N[f"stall.{p}.{arm}.{vn}.near"] = sci_tex(d["nn_last50"])
                N[f"stall.{p}.{arm}.{vn}.away"] = sci_tex(d["dist_last50_from_best"])
                N[f"stall.{p}.{arm}.{vn}.gap"] = sci_tex(max(d["best_minus_median_last50"], 0.0))
    # hyperparameters (R7)
    r7 = A["R7"]
    for arm, by_p in r7.get("S0_noise_standardised", {}).items():
        for p, by_t in by_p.items():
            for t, q in by_t.items():
                if q:
                    N[f"noise.{p}.{arm}.n{t}.std"] = sci_tex(q["median"])
                    raw = r7["S0_noise_raw"][arm][p][t]
                    N[f"noise.{p}.{arm}.n{t}.raw"] = sci_tex(raw["median"])
                    N[f"noise.{p}.{arm}.n{t}.rawsd"] = sci_tex(raw["median"] ** 0.5)
                    share = r7["S0_noise_at_lower_bound_share"][arm][p][t]
                    n_at = round(share["n"] * share["mean"])
                    N[f"noise.{p}.{arm}.n{t}.atbound"] = f"{n_at} of {share['n']}"
    for arm, by_p in r7.get("S1_noise_standardised", {}).items():
        for p, by_t in by_p.items():
            if by_t.get("250"):
                N[f"fixednoise.{p}.{arm}"] = sci_tex(by_t["250"]["median"])
    # receipts
    rc = META["receipts"]
    N["cells.failed"] = str(sum(r["n_failed"] for r in rc.values()))
    N["cells.jitter"] = str(sum(r["n_cells_with_jitter"] for r in rc.values()))
    N["cells.retry"] = str(sum(r["n_cells_with_one_retry"] for r in rc.values()))
    N["cells.total"] = str(sum(r["n_complete"] + r["n_failed"] for r in rc.values()))
    for j, r in rc.items():
        N[f"cells.{j}.failed"] = str(r["n_failed"])
        N[f"cells.{j}.jitter"] = str(r["n_cells_with_jitter"])
        N[f"cells.{j}.maxjitter"] = sci_tex(r["largest_jitter"]) if r["largest_jitter"] else "0"
    N["control.identical"] = str(META["control_gate"]["n_bit_identical_of_120"])
    N["jobs.done"] = ", ".join(META["jobs_included"])
    if HAS_J1B:
        for i, s in enumerate(logei_sentences()):
            N[f"logei.sentence.{'ab'[i]}"] = s
        for vn in ("S0", "S1"):
            for grp, v in A["R6"][vn].items():
                N[f"logei.{vn}.{grp}"] = ci(v)
                N[f"logei.{vn}.{grp}.cip"] = cip(v)
        N["logei.outcome"] = FR["logei"]["outcome"].replace("_", " ")
    if HAS_J3:
        for i, s in enumerate(seeding_sentences()):
            N[f"seeding.sentence.{'abc'[i]}"] = s
        for grp in ("all10", "lowd", "highd"):
            N[f"seeding.ei.{grp}"] = ci(A["J3"]["EIdefault_minus_EI"][grp])
            N[f"seeding.logei.{grp}"] = ci(A["J3"]["LogEI_minus_EIdefault"][grp])
    return N


def write_numbers(N: dict[str, str]) -> None:
    lines = ["% Generated by make_assets_r3.py from results/exp_15_analysis.json. Do not edit.",
             "\\makeatletter",
             "\\newcommand{\\rthree}[1]{\\ifcsname rthree@#1\\endcsname\\csname rthree@#1"
             "\\endcsname\\else\\errmessage{undefined round-3 number: #1}\\fi}"]
    for k in sorted(N):
        lines.append(f"\\expandafter\\def\\csname rthree@{k}\\endcsname{{{N[k]}}}")
    lines += ["\\makeatother", ""]
    (FIG / "r3_numbers.tex").write_text("\n".join(lines))
    (FIG / "r3_numbers.json").write_text(json.dumps(N, indent=1, sort_keys=True))


# ----------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------
def tab_main() -> str:
    variants = ["S0", "S1"] + (["S2"] if HAS_S2 else []) + ["their30"]
    head = {"S0": "inferred", "S1": "fixed", "S2": "their settings", "their30": "their runs"}
    k = len(variants)
    s2 = (" Their settings: the surrogate settings of their released code "
          "(Appendix~\\ref{app:r3})." if HAS_S2 else "")
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Median regret at $T=250$ on the six problems with $d\\leq2$, "
             "gradient-based optimiser. Inferred: the surrogate of the earlier sections, which "
             f"infers the noise. Fixed: the same surrogate with the noise variance {FIXED} in "
             f"raw units.{s2} Their runs: the published runs 1 to 30 of De~Ath et al., which "
             "share the initial designs of our 30 seeds. Regret definition and reference "
             f"optimum are ours. {note_columns(LOWD, WITH_S2_JOBS, ('Exploit', 'EI'))} Post hoc, round 3.}}",
             "\\label{tab:r3-main}", "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}",
             "\\begin{tabular}{l" + "r" * k + "@{\\hskip 12pt}" + "r" * k + "}", "\\toprule",
             f" & \\multicolumn{{{k}}}{{c}}{{Exploit}} & \\multicolumn{{{k}}}{{c}}{{EI}} \\\\",
             "Problem & " + " & ".join(head[v] for v in variants) + " & "
             + " & ".join(head[v] for v in variants) + " \\\\", "\\midrule"]
    for p in LOWD:
        cells = [med(p, "Exploit", v) for v in variants] + [med(p, "EI", v) for v in variants]
        lines.append(f"{p} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def tab_medians(problems: list[str], label: str, with_s2: bool, what: str) -> str:
    variants = ["S0", "S1"] + (["S2"] if with_s2 else []) + ["their30", "their51"]
    head = {"S0": "inferred noise", "S1": "fixed noise", "S2": "their settings",
            "their30": "their runs 1--30", "their51": "their 51 runs"}
    lines = ["\\begin{table}[p]", "\\centering",
             f"\\caption{{Round 3, {what}: median regret (unscaled MAD) at $T=250$ under the "
             "gradient-based optimiser for the surrogate variants of Section~\\ref{sec:r3}. The "
             "last two columns are the published runs of De~Ath et al., recomputed with this "
             "study's reference optimum. The arm eps-RS is set beside their eRandom, and the "
             "gradient-side eps-PF (front over the candidate pool) beside their eFront. "
             + ("LogEI and UCB ($\\beta=2$) have no counterpart in their runs. "
                if "LogEI" in ARMS else "")
             + f"{note_columns(problems, WITH_S2_JOBS if with_s2 else FIXED_JOBS)} Post hoc.}}",
             f"\\label{{{label}}}", "\\scriptsize", "\\setlength{\\tabcolsep}{4pt}",
             "\\begin{tabular}{ll" + "r" * len(variants) + "}", "\\toprule",
             "Problem & Arm & " + " & ".join(head[v] for v in variants) + " \\\\", "\\midrule"]
    for p in problems:
        for i, arm in enumerate(ARMS):
            cells = []
            for v in variants:
                row = A["R1"][p][arm]
                cells.append(f"{sci_tex(row[v]['median'])} ({sci_tex(row[v]['mad'])})"
                             if v in row else "--")
            lines.append(f"{p if i == 0 else ''} & {ARM_TEX[arm]} & " + " & ".join(cells) + " \\\\")
        lines.append("\\addlinespace[2pt]")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def tab_diff() -> str:
    r2 = A["R2"]["S1_minus_S0"]
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Round 3: fixed noise minus inferred noise in mean log regret at "
             "$T=250$, paired by seed, gradient-based optimiser. Negative values favour fixed "
             "noise. Each arm has two lines: the difference with the interval that resamples "
             "seeds within problems, and below it the interval that resamples problems. The "
             "counts are over the ten problems: fixed-noise median lower, and per-problem "
             f"interval below and above zero. {note_paired(WITH_S2_JOBS)} Post hoc.}}",
             "\\label{tab:r3-diff}", "\\footnotesize",
             "\\begin{tabular}{llllccc}", "\\toprule",
             "Arm & All 10 & $d\\leq2$ & $d\\geq6$ & lower & below & above \\\\", "\\midrule"]
    for arm in ARMS:
        g, c = r2["groups"][arm], r2["counts"][arm]
        keys = ("all10", "lowd", "highd")
        lines.append(f"{ARM_TEX[arm]} & " + " & ".join(ci(g[k]) for k in keys)
                     + f" & {c['n_median_lower']} & {c['n_interval_below_zero']} & "
                     f"{c['n_interval_above_zero']} \\\\")
        lines.append(" & " + " & ".join("\\phantom{$+0.00$} " + cip(g[k]) for k in keys)
                     + " & & & \\\\")
    if HAS_S2:
        lines.append("\\midrule")
        lines.append("\\multicolumn{7}{l}{Their settings minus fixed noise, six problems with "
                     "$d\\leq2$ (counts over six)} \\\\")
        s2 = A["R2"]["S2_minus_S1"]
        for arm in META["arms"]["S2"]:
            g, c = s2["groups"][arm]["lowd"], s2["counts"][arm]
            lines.append(f"{ARM_TEX[arm]} & -- & {ci(g)} & -- & {c['n_median_lower']} "
                         f"& {c['n_interval_below_zero']} & {c['n_interval_above_zero']} \\\\")
            lines.append(f" & & \\phantom{{$+0.00$}} {cip(g)} & & & & \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def tab_stall(which: str) -> str:
    variants = ["S0", "S1"] + (["S2"] if HAS_S2 else [])
    head = {"S0": "inferred", "S1": "fixed", "S2": "their settings"}
    cols = {"a": [("index_best", "Index of the best observation", lambda x: f"{x:.0f}"),
                  ("dist_last50_from_best", "Distance of the last 50 from the best point",
                   sci_tex)],
            "b": [("nn_last50", "Nearest-neighbour distance within the last 50", sci_tex),
                  ("best_minus_median_last50", "Best $y$ minus median $y$ of the last 50",
                   lambda x: sci_tex(max(x, 0.0)))]}[which]
    k = len(variants)
    lines = ["\\begin{table}[p]", "\\centering",
             "\\caption{Round 3, stall diagnostic (" + ("first" if which == "a" else "second")
             + " half) on the six problems with $d\\leq2$, gradient-based optimiser, medians "
             "over seeds. " + (
                 "Index: the position (1 to 250, initial design included) of the first best "
                 "observation of a run. Distance: the median distance of the last 50 evaluated "
                 "points from that point. " if which == "a" else
                 "Nearest neighbour: the median distance of each of the last 50 evaluated points "
                 "to the nearest of the other 49. Shortfall: the best observed value minus the "
                 "median of the last 50 values. ")
             + "Distances are in the input units of each problem. "
             + note_columns(LOWD, WITH_S2_JOBS)
             + " Post hoc.}",
             f"\\label{{tab:r3-stall-{which}}}", "\\scriptsize",
             "\\begin{tabular}{ll" + "r" * k + "@{\\hskip 12pt}" + "r" * k + "}", "\\toprule",
             " & & " + " & ".join(f"\\multicolumn{{{k}}}{{c}}{{{c[1]}}}" for c in cols) + " \\\\",
             "Problem & Arm & " + " & ".join(head[v] for v in variants) + " & "
             + " & ".join(head[v] for v in variants) + " \\\\", "\\midrule"]
    for p in LOWD:
        for i, arm in enumerate(ARMS):
            cells = []
            for key, _title, fmt in cols:
                for v in variants:
                    d = A["R4"].get(v, {}).get(arm, {}).get(p)
                    cells.append(fmt(d[key]) if d else "--")
            lines.append(f"{p if i == 0 else ''} & {ARM_TEX[arm]} & " + " & ".join(cells) + " \\\\")
        lines.append("\\addlinespace[2pt]")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


DIRECTION = {"toward": "toward", "away": "away", "same": "same"}


def tab_measures() -> str:
    ms, items = A["R5"]["measures"], FR["claims"]["items"]
    cols = ("S0", "S1", "their30")

    def row(label, key, fmt):
        it = items[key]
        return (f"{label} & " + " & ".join(fmt(v) for v in cols)
                + f" & {DIRECTION[it['direction']]} \\\\")

    def second(get):
        return (" & " + " & ".join("\\phantom{$+0.00$} " + cip(get(v)) for v in cols)
                + " & \\\\")

    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Round 3: the measures of round 2 in their gradient-based form, with "
             "inferred and with fixed noise, beside the same quantity on their published runs 1 "
             "to 30. Counts are problems of 10. The relation at least as effective uses the "
             "test of round 2 with one Holm family in all three columns, the two eps-greedy arms "
             "against EI. The counts on their runs can therefore differ from "
             "Table~\\ref{tab:r2-baseline}, whose family includes their UCB. Differences carry "
             "the interval that resamples seeds and, on the line below, the interval that "
             "resamples problems. The intervals on their runs are drawn anew here and can "
             "differ in the second decimal from Table~\\ref{tab:r2-baseline}. The last column "
             "says whether the fixed-noise point value lies closer to the one on their runs "
             "(toward), further from it (away) or at the same distance. The arm eps-PF is the "
             f"gradient-side arm here and eFront in their runs. {note_paired(arms=FOUR_ARMS)} No status is "
             "assigned. Post hoc.}",
             "\\label{tab:r3-measures}", "\\scriptsize", "\\setlength{\\tabcolsep}{4pt}",
             "\\begin{tabular}{p{5.3cm}llll}", "\\toprule",
             "Measure & Inferred noise & Fixed noise & Their runs & Moves \\\\",
             "\\midrule"]
    for x in ("eps-RS", "eps-PF"):
        lines.append(row(f"{x} at least as effective as EI, $T=250$", f"M1.{x}",
                         lambda v, x=x: str(ms[v]["M1_ale_250"]["counts_of_10"][x])))
        lines.append(row(f"{x} at least as effective as EI, $T=50$", f"M2.{x}",
                         lambda v, x=x: str(ms[v]["M2_ale_50"]["counts_of_10"][x])))
        lines.append(row(f"{x}: advantage over EI at $T=50$ minus at $T=250$", f"M3.{x}",
                         lambda v, x=x: ci(ms[v]["M3_change_50_minus_250"][x])))
        lines.append(second(lambda v, x=x: ms[v]["M3_change_50_minus_250"][x]))
        lines.append(row(f"{x}: EI has the higher median at $T=50$", f"M4.{x}.a",
                         lambda v, x=x: str(ms[v]["M4_s1_counts"][x]["n_a_of_10"])))
        lines.append(row(f"{x}: EI's ratio to the arm shrinks by $T=250$", f"M4.{x}.b",
                         lambda v, x=x: str(ms[v]["M4_s1_counts"][x]["n_b_of_10"])))
    for grp in ("lowd", "highd"):
        lines.append(row(f"EI minus Exploit, {GROUP_TEX[grp]} (negative: Exploit worse)",
                         f"M5.{grp}", lambda v, grp=grp: ci(ms[v]["M5_exploit_vs_EI"][grp])))
        lines.append(second(lambda v, grp=grp: ms[v]["M5_exploit_vs_EI"][grp]))
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def tab_meanlog() -> str:
    ml = A["R5"]["mean_log_regret"]
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Round 3: mean log regret at $T=250$ by arm and dimension group under "
             "the gradient-based optimiser, with inferred noise (the cells of the earlier "
             "sections) and with fixed noise, beside their published runs 1 to 30 for the "
             "methods they share. Lower is better. Means are unpaired and use the complete "
             "cells of each column, so differences between columns can deviate slightly from "
             "the paired differences of Tables~\\ref{tab:r3-diff} and~\\ref{tab:r3-measures}. "
             f"{note_columns()} Post hoc.}}",
             "\\label{tab:r3-meanlog}", "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}",
             "\\begin{tabular}{lrrrrrrrrr}", "\\toprule",
             " & \\multicolumn{3}{c}{Inferred noise} & \\multicolumn{3}{c}{Fixed noise} & "
             "\\multicolumn{3}{c}{Their runs 1--30} \\\\",
             "Arm & All 10 & $d\\leq2$ & $d\\geq6$ & All 10 & $d\\leq2$ & $d\\geq6$ & All 10 & "
             "$d\\leq2$ & $d\\geq6$ \\\\", "\\midrule"]
    for arm in ARMS:
        cells = [pm(ml[v][arm][g]) for v in ("S0", "S1") for g in ("all10", "lowd", "highd")]
        cells += [pm(ml["their30"][arm][g]) if arm in ml["their30"] else "--"
                  for g in ("all10", "lowd", "highd")]
        lines.append(f"{ARM_TEX[arm]} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def tab_exploit() -> str:
    """Amendment R3-A1, item 4c: EI minus Exploit per problem, three sets of runs."""
    d = A["R5"]["exploit_detail"]
    ms = A["R5"]["measures"]
    cols = (("S0", "Inferred noise"), ("S1", "Fixed noise"), ("their30", "Their runs 1--30"))
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Round 3: EI minus Exploit in mean log regret at $T=250$, per problem, "
             "under the gradient-based optimiser with inferred and with fixed noise, and in "
             "their published runs 1 to 30. Negative values mean that Exploit is worse. Problem "
             "rows give the interval that resamples seeds. Group rows give that interval and, "
             "on the line below, the interval that resamples problems. The last row counts the "
             "problems on which Exploit has the lower median regret. Added after a first "
             f"reading of the results (Appendix~\\ref{{app:prereg}}). {note_paired(arms=('Exploit', 'EI'))} "
             "Post hoc.}",
             "\\label{tab:r3-exploit}", "\\footnotesize",
             "\\begin{tabular}{llll}", "\\toprule",
             "Problem or group & " + " & ".join(c[1] for c in cols) + " \\\\", "\\midrule"]
    for q in TEN:
        lines.append(f"{q} & " + " & ".join(ci(d["per_problem"][v][q]) for v, _ in cols)
                     + " \\\\")
    lines.append("\\midrule")
    for g in ("lowd", "highd", "all10"):
        lines.append(f"{GROUP_TEX[g]} & "
                     + " & ".join(ci(ms[v]["M5_exploit_vs_EI"][g]) for v, _ in cols) + " \\\\")
        lines.append(" & " + " & ".join("\\phantom{$+0.00$} " + cip(ms[v]["M5_exploit_vs_EI"][g])
                                        for v, _ in cols) + " \\\\")
    lines.append("\\midrule")
    lines.append("Exploit's median lower, of 10 & "
                 + " & ".join(str(d["median_below_EI"][v]["n_all10"]) for v, _ in cols)
                 + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def tab_logei() -> str:
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Round 3: LogEI minus EI in mean log regret at $T=250$ under the "
             "gradient-based optimiser, with inferred and with fixed noise, paired by seed. "
             "Negative values favour LogEI. Each row has two lines: the difference with the "
             "interval that resamples seeds within problems, and below it the interval that "
             f"resamples problems. {note_paired(arms=('LogEI', 'EI'))} Post hoc.}}",
             "\\label{tab:r3-logei}", "\\footnotesize",
             "\\begin{tabular}{llll}", "\\toprule",
             "Surrogate & All 10 & $d\\leq2$ & $d\\geq6$ \\\\", "\\midrule"]
    for vn, name in (("S0", "Inferred noise"), ("S1", "Fixed noise")):
        keys = ("all10", "lowd", "highd")
        lines.append(f"{name} & " + " & ".join(ci(A["R6"][vn][k]) for k in keys) + " \\\\")
        lines.append(" & " + " & ".join("\\phantom{$+0.00$} " + cip(A["R6"][vn][k]) for k in keys)
                     + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def tab_hyper() -> str:
    r7 = A["R7"]

    def q(d):
        return f"{sci_tex(d['median'])} [{sci_tex(d['q25'])}, {sci_tex(d['q75'])}]" if d else "--"

    def big(x: float) -> str:
        """Scientific notation also for large values (signal variances up to 1e6)."""
        if abs(x) < 1000:
            return sci_tex(x)
        mant, exp = f"{x:.1e}".split("e")
        return f"${mant}\\mathrm{{e}}{{{int(exp)}}}$"

    def qb(d):
        return f"{big(d['median'])} [{big(d['q25'])}, {big(d['q75'])}]" if d else "--"

    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Round 3: fitted hyperparameters, median [interquartile range] over 30 "
             "seeds, for models fitted to 50, 100 and 250 observations. Top: the inferred "
             "noise variance of the default surrogate in the control re-run, in standardised "
             "units (std., lower bound $10^{-4}$) and in raw units of the objective. Bottom: "
             "the effective noise variance of the fixed-noise surrogate in standardised units, "
             "for one problem of each dimension and the second control problem. Last block: the "
             "geometric mean over inputs of the fitted lengthscales, in unit-cube units, for the "
             "control problems with inferred noise (control re-run) and with fixed noise. "
             + ("With their settings the one lengthscale is divided by the geometric mean of the "
                "side lengths of the box, and the signal variance (signal var.) is in squared "
                "raw units. "
                if HAS_S2 else "")
             + "Post hoc.}",
             "\\label{tab:r3-hyper}", "\\scriptsize", "\\setlength{\\tabcolsep}{2pt}",
             "\\begin{tabular}{llllll}", "\\toprule",
             "Problem & Arm & Quantity & 50 & 100 & 250 \\\\", "\\midrule"]
    for arm, by_p in r7.get("S0_noise_standardised", {}).items():
        for p, by_t in by_p.items():
            lines.append(f"{p} & {ARM_TEX[arm]} & inferred, std. & "
                         + " & ".join(q(by_t[t]) for t in ("50", "100", "250")) + " \\\\")
            raw = r7["S0_noise_raw"][arm][p]
            lines.append(" & & inferred, raw & "
                         + " & ".join(q(raw[t]) for t in ("50", "100", "250")) + " \\\\")
    lines.append("\\midrule")
    for p in ("WangFreitas", "Branin", "GoldsteinPriceLog", "Hartmann6Log", "GSobolLog"):
        by_t = r7["S1_noise_standardised"]["Exploit"][p]
        lines.append(f"{p} & Exploit & fixed, std. & "
                     + " & ".join(q(by_t[t]) for t in ("50", "100", "250")) + " \\\\")
    lines.append("\\midrule")
    for arm, by_p in r7.get("S0_lengthscale_geomean", {}).items():
        for p, by_t in by_p.items():
            lines.append(f"{p} & {ARM_TEX[arm]} & lengthscale, inferred noise & "
                         + " & ".join(q(by_t[t]) for t in ("50", "100", "250")) + " \\\\")
            f1 = r7["S1_lengthscale_geomean"][arm][p]
            lines.append(" & & lengthscale, fixed noise & "
                         + " & ".join(q(f1[t]) for t in ("50", "100", "250")) + " \\\\")
            if HAS_S2 and p in r7.get("S2_lengthscale_normalised", {}).get(arm, {}):
                f2 = r7["S2_lengthscale_normalised"][arm][p]
                lines.append(" & & lengthscale, their settings & "
                             + " & ".join(q(f2[t]) for t in ("50", "100", "250")) + " \\\\")
                f3 = r7["S2_outputscale"][arm][p]
                lines.append(" & & signal var., their settings & "
                             + " & ".join(qb(f3[t]) for t in ("50", "100", "250")) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def tab_seeding() -> str:
    j = A["J3"]
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Round 3: EI with BoTorch's default restart rule "
             "(\\texttt{initialize\\_q\\_batch\\_nonneg}) against EI as run in the earlier "
             "sections (\\texttt{initialize\\_q\\_batch}), and LogEI as run against EI with "
             "the default rule, in mean log regret at $T=250$, gradient-based optimiser, "
             "default surrogate, paired by seed. Negative values favour the first-named arm. "
             "Group rows give the seed interval and the interval over problems. "
             f"{note_paired(('J3',))} Post hoc.}}",
             "\\label{tab:r3-seeding}", "\\scriptsize",
             "\\begin{tabular}{lll}", "\\toprule",
             "Problem or group & EI (default rule) minus EI (as run) & LogEI minus EI "
             "(default rule) \\\\", "\\midrule"]
    for p in TEN:
        r = j["per_problem"][p]
        lines.append(f"{p} & {ci(r['EIdefault_minus_EI'])} & {ci(r['LogEI_minus_EIdefault'])} \\\\")
    lines.append("\\midrule")
    for grp in ("all10", "lowd", "highd"):
        a, b = j["EIdefault_minus_EI"][grp], j["LogEI_minus_EIdefault"][grp]
        lines.append(f"{GROUP_TEX[grp]} & {ci(a)} {cip(a)} & {ci(b)} {cip(b)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def tab_timeline() -> str:
    prov = json.load(open(RES / "exp_15_provenance.json"))
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Event order of round 3, from the git history of the author's working "
             "repository, in days relative to the Phase-3 freeze $F$ as in "
             "Table~\\ref{tab:timeline}. Rows are in commit order. The receipts of a job and "
             "the analysis output that first includes it can share one commit; a job enters "
             "the analysis only with a passed receipt.}",
             "\\label{tab:r3-timeline}", "\\footnotesize",
             "\\begin{tabular}{p{5.6cm}llp{5.4cm}}", "\\toprule",
             "Event & Commit & Day & Data in existence / analyses visible \\\\", "\\midrule"]
    for r in prov["events"]:
        lines.append(f"{r['event']} & \\texttt{{{r['commit']}}} & $F{{+}}{r['day']}$ & "
                     f"{r['state']} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


# ----------------------------------------------------------------------------
# Figure
# ----------------------------------------------------------------------------
def fig_curves() -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.3), sharex=True)
    col = m2.COL.get("Exploit", "#D55E00")
    styles = [("S0", "inferred noise", "--", col), ("S1", "fixed noise", "-", col)]
    if HAS_S2:
        styles.append(("S2", "their settings", ":", col))
    styles.append(("their30", "their runs 1 to 30", "-", "#000000"))
    t = np.arange(1, 251)
    for ax, p in zip(axes.ravel(), LOWD, strict=True):
        for vn, lab, ls, c in styles:
            cur = CV.get(vn, {}).get("Exploit", {}).get(p)
            if cur is None:
                continue
            ax.plot(t, cur["median"], ls=ls, color=c, lw=1.2, label=lab)
            if vn in ("S0", "S1"):
                ax.fill_between(t, cur["q25"], cur["q75"], color=c, alpha=0.12, lw=0)
        ax.set_yscale("log")
        ax.set_title(f"{p} ($d={DIMS[p]}$)", fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("Evaluations", fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("Median regret", fontsize=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(styles), fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(FIG / "r3_fig_curves.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def main() -> None:
    N = numbers()
    write_numbers(N)
    out = {"r3_tab_main.tex": tab_main(),
           "r3_tab_medians_lowd.tex": tab_medians(LOWD, "tab:r3-medians-lowd", HAS_S2,
                                                  "problems with $d\\leq2$"),
           "r3_tab_medians_highd.tex": tab_medians(HIGHD, "tab:r3-medians-highd", False,
                                                   "problems with $d\\geq6$"),
           "r3_tab_diff.tex": tab_diff(), "r3_tab_stall_a.tex": tab_stall("a"),
           "r3_tab_stall_b.tex": tab_stall("b"), "r3_tab_measures.tex": tab_measures(),
           "r3_tab_meanlog.tex": tab_meanlog(), "r3_tab_hyper.tex": tab_hyper(),
           "r3_tab_exploit.tex": tab_exploit(),
           "r3_tab_logei.tex": tab_logei() if HAS_J1B else
           "% LogEI under fixed noise: job J1b not complete in this build.\n",
           "r3_tab_timeline.tex": tab_timeline(),
           "r3_tab_seeding.tex": tab_seeding() if HAS_J3 else
           "% EI with BoTorch's default restart rule: job J3 not complete in this build.\n"}
    for name, text in out.items():
        (FIG / name).write_text(text)
    fig_curves()
    NOTE_FIG.mkdir(parents=True, exist_ok=True)
    (NOTE_FIG / "r3_note_sentence.tex").write_text(
        "% Generated by report/phase3_paper/make_assets_r3.py. Do not edit.\n"
        + note_sentence() + "\n")
    print(f"round-3 assets: {len(out)} tables, 1 figure, {len(N)} numbers; jobs "
          f"{META['jobs_included']}; interim={INTERIM}")


if __name__ == "__main__":
    main()
