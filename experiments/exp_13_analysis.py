"""Round-2 post-hoc analyses A1-A8 (docs/posthoc_protocol_r2.md, Part 2 committed 249b2ce
before anything here was computed; Amendment R2-A2, committed d19f8e8 after the first
output on the arms of the earlier sections had been read and before any exp_13 result;
Amendment R2-A3, committed b08adf1 before block A9 was computed; Amendment R2-A4,
committed 9dfe2a7 before block A10 was computed; Amendment R2-A5, committed 7783eaf
before D5 and D6 were computed; Amendment R2-A6, committed 2bc051c before D7 was
computed).

Post hoc and descriptive. Enters no pre-registered criterion. Reads the frozen regret
helpers (exp_09) read-only and modifies no frozen file. Writes
results/exp_13_analysis.json and results/exp_13_curves.json.

An exp_13 arm is included only if its gate receipt results/exp_13_gates_<ARM>.json
exists and reports all gates passed for 330 cells. Without a receipt the arm's cells
are not opened, whatever is on disk (protocol: no peeking). Tables computed without
all three exp_13 arms are marked interim.

Usage:
  python experiments/exp_13_analysis.py            # all analyses with the arms available
  python experiments/exp_13_analysis.py --print    # also print a counts-level summary
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests

PROJECT_ROOT = Path(__file__).parent.parent
RESULTS = PROJECT_ROOT / "results"
OUT_JSON = RESULTS / "exp_13_analysis.json"
OUT_CURVES = RESULTS / "exp_13_curves.json"
DEATH_RUNS = Path(os.path.expanduser("~/projects/egreedy/results_paper"))
PROTOCOL = ("docs/posthoc_protocol_r2.md@249b2ce + Amendment R2-A2@d19f8e8 "
            "+ Amendment R2-A3@b08adf1 + Amendment R2-A4@9dfe2a7 "
            "+ Amendment R2-A5@7783eaf + Amendment R2-A6@2bc051c")

T_FULL = 250
N_SEEDS = 30
EPS_LOG = 1e-12
ALPHA = 0.05
BUDGETS = [50, 100, 150, 250]
B = 10_000
BOOT_SEED = 20261128
MAD_SCALE_CODE = 1.4826  # SciPy's "normal" scale; finding F2
STALL_REGRET = 1.0  # S3: a WangFreitas run stalls if its final regret is at least 1

# problem key -> (De Ath stem or None, dimension, gradient-based matrix)
PROBLEMS = {
    "WangFreitas": ("WangFreitas", 1, "exp_08_matrix"),
    "BraninForrester": ("BraninForrester", 2, "exp_08_matrix"),
    "Branin": ("Branin", 2, "exp_08_matrix"),
    "Cosines": ("Cosines", 2, "exp_08_matrix"),
    "GoldsteinPriceLog": ("logGoldsteinPrice", 2, "exp_08_matrix"),
    "SixHumpCamelLog": ("logSixHumpCamel", 2, "exp_08_matrix"),
    "Hartmann6Log": ("logHartmann6", 6, "exp_08_matrix"),
    "Ackley8": (None, 8, "exp_10_matrix"),
    "GSobolLog": ("logGSobol", 10, "exp_08_matrix"),
    "RosenbrockLog": ("logRosenbrock", 10, "exp_08_matrix"),
    "StyblinskiTangLog": ("logStyblinskiTang", 10, "exp_08_matrix"),
}
DEATH10 = [p for p in PROBLEMS if PROBLEMS[p][0] is not None]
LOWD = [p for p in DEATH10 if PROBLEMS[p][1] <= 2]
HIGHD = [p for p in DEATH10 if PROBLEMS[p][1] >= 6]
D10 = [p for p in DEATH10 if PROBLEMS[p][1] == 10]
GROUPS = {"all10": DEATH10, "lowd": LOWD, "highd": HIGHD, "ackley8": ["Ackley8"],
          "all11": list(PROBLEMS)}

# arm key -> (matrix directory or None for "gradient matrix of the problem", file label)
GRAD_ARMS = {a: (None, a) for a in
             ["EI", "LogEI", "UCB", "eps-RS", "eps-PF", "Exploit", "Explore", "Random"]}
NSGA_ARMS = {
    "EI": ("exp_11_matrix", "EINSGA2"),
    "LogEI": ("exp_11_matrix", "LogEINSGA2"),
    "UCB": ("exp_11_matrix", "UCBNSGA2"),
    "Exploit": ("exp_11_matrix", "ExploitNSGA2"),
    "eps-PF": ("exp_11_matrix", "EpsPFNSGA2"),
    "eps-PF-exact": ("exp_12_matrix", "EpsPFExactNSGA2"),
}
# exp_13 arms: (optimizer, arm key, file label)
EXP13_ARMS = [("nsga", "UCB-sched", "UCBschedNSGA2"),
              ("nsga", "eps-RS", "epsRSNSGA2"),
              ("grad", "UCB-sched", "UCBsched")]
# Representation of De Ath's methods (protocol Part 2, shared definitions).
HIS_METHODS_NSGA = ["EI", "UCB-sched", "Exploit", "eps-RS", "eps-PF-exact"]
HIS_FILE_LABEL = {"EI": "EI", "UCB-sched": "UCB", "Exploit": "Exploit",
                  "eps-RS": "eRandom_eps0.1", "eps-PF-exact": "eFront_eps0.1"}
EPS_GREEDY = {"nsga": ["eps-PF-exact", "eps-RS"], "grad": ["eps-PF", "eps-RS"]}
MAIN_CURVE_PROBLEMS = ["WangFreitas", "Branin", "Hartmann6Log", "GSobolLog"]


def _e9():
    sys.path.insert(0, str(PROJECT_ROOT / "experiments"))
    import exp_09_prereg_analysis as e9
    return e9


def _receipt_ok(file_label: str) -> bool:
    path = RESULTS / f"exp_13_gates_{file_label}.json"
    if not path.exists():
        return False
    with open(path) as f:
        g = json.load(f)
    return (bool(g.get("all_passed")) and g.get("a_file_count", {}).get("n_files") == 330
            and g.get("arms") == [file_label])


def _load_cells(directory: Path, problem: str, file_label: str, opt_value: float):
    """(30, 250) regret array for one (problem, arm), plus the number of clipped runs."""
    out = np.empty((N_SEEDS, T_FULL), dtype=np.float64)
    n_clip = 0
    for s in range(N_SEEDS):
        with open(directory / f"{problem}__{file_label}__s{s:02d}.json") as f:
            y = np.asarray(json.load(f)["y"], dtype=np.float64)
        assert y.shape == (T_FULL,), f"{problem} {file_label} s{s}: length {y.shape}"
        raw = opt_value - np.maximum.accumulate(y)
        n_clip += int(raw[-1] < 0)
        out[s] = np.maximum(raw, 0.0)
    return out, n_clip


def load_all():
    """R[optimizer][arm][problem] = (30, 250) regret trajectories; arms included; clips."""
    e9 = _e9()
    merged = {**e9._problem_optimal_values(), **e9._ext_optimal_values()}
    R = {"grad": {}, "nsga": {}}
    n_clip = 0
    for arm, (_, label) in GRAD_ARMS.items():
        R["grad"][arm] = {}
        for p, (_stem, _d, gdir) in PROBLEMS.items():
            R["grad"][arm][p], c = _load_cells(RESULTS / gdir, p, label, merged[p])
            n_clip += c
    for arm, (mdir, label) in NSGA_ARMS.items():
        R["nsga"][arm] = {}
        for p in PROBLEMS:
            R["nsga"][arm][p], c = _load_cells(RESULTS / mdir, p, label, merged[p])
            n_clip += c
    included, pending = [], []
    for opt, arm, label in EXP13_ARMS:
        if _receipt_ok(label):
            R[opt][arm] = {}
            for p in PROBLEMS:
                R[opt][arm][p], c = _load_cells(RESULTS / "exp_13_matrix", p, label, merged[p])
                n_clip += c
            included.append(label)
        else:
            pending.append(label)
    return R, merged, included, pending, n_clip


def load_death_runs(merged: dict):
    """His published runs, same regret definition: H[method][problem] = (51,) final regret
    and (51, 250) trajectories. His objective is minimised; ours is its negative."""
    H = {}
    n_clip = 0
    for method, label in HIS_FILE_LABEL.items():
        H[method] = {}
        for p in DEATH10:
            stem = PROBLEMS[p][0]
            traj = np.empty((51, T_FULL), dtype=np.float64)
            for run in range(1, 52):
                with np.load(DEATH_RUNS / f"{stem}_{run}_250_{label}.npz") as data:
                    ytr = np.asarray(data["Ytr"], dtype=np.float64).ravel()
                assert ytr.shape == (T_FULL,), f"{stem} {label} run {run}: {ytr.shape}"
                raw = merged[p] - np.maximum.accumulate(-ytr)
                n_clip += int(raw[-1] < 0)
                traj[run - 1] = np.maximum(raw, 0.0)
            H[method][p] = traj
    return H, n_clip


def compute_stats(included: list[str]) -> dict:
    """Wall time of the exp_13 arms that have entered the analysis (from the cell records)."""
    out = {}
    for label in included:
        w = []
        for p in PROBLEMS:
            for s in range(N_SEEDS):
                with open(RESULTS / "exp_13_matrix" / f"{p}__{label}__s{s:02d}.json") as f:
                    w.append(float(json.load(f)["wall_time_s"]))
        out[label] = {"n_cells": len(w), "total_cell_hours": float(np.sum(w) / 3600),
                      "mean_s": float(np.mean(w)), "median_s": float(np.median(w))}
    return out


def _mad(x: np.ndarray) -> float:
    return float(np.median(np.abs(x - np.median(x))))


def _wilcoxon(a: np.ndarray, b: np.ndarray, alternative: str, all_zero_p: float) -> float:
    """Paired Wilcoxon signed-rank p-value (SciPy defaults). a, b paired by seed."""
    if np.all(a - b == 0):
        return all_zero_p
    p = float(stats.wilcoxon(a, b, alternative=alternative).pvalue)
    assert np.isfinite(p), "non-finite Wilcoxon p-value"
    return p


def _holm(pvals: list[float]) -> list[float]:
    if not pvals:
        return []
    return [float(v) for v in multipletests(pvals, alpha=ALPHA, method="holm")[1]]


def table2_block(final: dict[str, np.ndarray], arms: list[str]) -> dict:
    """De Ath Table-2 construction for one problem. final[arm] = (n,) final regrets.

    primary: unscaled MAD; one-sided paired Wilcoxon (alternative: best arm lower),
             Holm over all other arms; all-zero differences -> equivalent (p = 1).
    code:    MAD x 1.4826; two-sided test; all-zero differences -> p = 0 (his handling).
    """
    med = {a: float(np.median(final[a])) for a in arms}
    best = min(arms, key=lambda a: (med[a], arms.index(a)))
    others = [a for a in arms if a != best]
    out = {"median": med,
           "mad_unscaled": {a: _mad(final[a]) for a in arms},
           "mad_scaled": {a: MAD_SCALE_CODE * _mad(final[a]) for a in arms},
           "best": best}
    for variant, alt, zero_p in (("primary", "less", 1.0), ("code", "two-sided", 0.0)):
        raw = [_wilcoxon(final[best], final[a], alt, zero_p) for a in others]
        adj = _holm(raw)
        out[variant] = {
            "p_raw": dict(zip(others, raw, strict=True)),
            "p_holm": dict(zip(others, adj, strict=True)),
            "equivalent": [a for a, p in zip(others, adj, strict=True) if p >= ALPHA],
        }
    return out


def analyze_a1(R: dict) -> dict:
    out = {}
    for opt in ("grad", "nsga"):
        arms = list(R[opt])
        out[opt] = {"arms": arms, "problems": {}}
        for p in PROBLEMS:
            final = {a: R[opt][a][p][:, -1] for a in arms}
            out[opt]["problems"][p] = table2_block(final, arms)
    return out


def analyze_a2(R: dict, H: dict) -> dict:
    methods = [m for m in HIS_METHODS_NSGA if m in R["nsga"]]
    out = {"methods_available": methods, "methods_pending":
           [m for m in HIS_METHODS_NSGA if m not in R["nsga"]], "problems": {}}
    for p in DEATH10:
        row = {}
        for m in HIS_METHODS_NSGA:
            h = H[m][p][:, -1]
            row[m] = {"his51": {"median": float(np.median(h)), "mad": _mad(h)},
                      "his30": {"median": float(np.median(h[:30])), "mad": _mad(h[:30])}}
            if m in R["nsga"]:
                o = R["nsga"][m][p][:, -1]
                row[m]["ours30"] = {"median": float(np.median(o)), "mad": _mad(o)}
                for col in ("his51", "his30"):
                    hm, om = row[m][col]["median"], row[m]["ours30"]["median"]
                    lo, hi = min(hm, om), max(hm, om)
                    key = "factor_ten_apart" if col == "his51" else "factor_ten_apart_his30"
                    row[m][key] = bool(hi > 10 * max(lo, EPS_LOG))
        best = {"his51": min(HIS_METHODS_NSGA, key=lambda m: row[m]["his51"]["median"]),
                "his30": min(HIS_METHODS_NSGA, key=lambda m: row[m]["his30"]["median"])}
        if methods:
            best["ours30_among_available"] = min(methods, key=lambda m: row[m]["ours30"]["median"])
        out["problems"][p] = {"methods": row, "best_median": best}
    # In his 51 runs: on how many problems does EI have the lower median than UCB?
    cmp_ = [(out["problems"][p]["methods"]["EI"]["his51"]["median"],
             out["problems"][p]["methods"]["UCB-sched"]["his51"]["median"]) for p in DEATH10]
    out["his51_EI_vs_UCB"] = {"n_EI_lower": sum(a < b for a, b in cmp_),
                              "n_UCB_lower": sum(b < a for a, b in cmp_),
                              "n_tied": sum(a == b for a, b in cmp_)}
    return out


def reference_optima(merged: dict) -> dict:
    """This study's reference optimum against the optimum stored in De Ath et al.'s code
    (sign-flipped), per problem. A non-zero difference shifts every regret recomputed
    here against the published one."""
    e9 = _e9()
    his = e9._death_yopt()
    return {p: {"f_star": float(merged[p]), "their_stored_yopt": float(his[p]),
                "difference": float(merged[p] + his[p])} for p in DEATH10}


def _log_mean(traj: np.ndarray, t: int) -> np.ndarray:
    """Per-seed log regret at evaluation t (1-based)."""
    return np.log(traj[:, t - 1] + EPS_LOG)


def _group_mean(R_opt: dict, arm: str, group: list[str], t: int) -> float:
    return float(np.mean([_log_mean(R_opt[arm][p], t).mean() for p in group]))


def _boot_indices(rng: np.random.Generator) -> np.ndarray:
    return rng.integers(0, N_SEEDS, size=(B, N_SEEDS))


def diff_with_ci(R_opt: dict, x: str, y: str, group: list[str], t: int, seed_tag: int) -> dict:
    """M(x) - M(y) in mean log regret over the group, stratified bootstrap 95% CI.
    Seeds resampled within each problem, the same resampled seeds for both arms."""
    rng = np.random.default_rng([BOOT_SEED, seed_tag, t])
    point = _group_mean(R_opt, x, group, t) - _group_mean(R_opt, y, group, t)
    acc = np.zeros(B)
    for p in group:
        d = _log_mean(R_opt[x][p], t) - _log_mean(R_opt[y][p], t)
        acc += d[_boot_indices(rng)].mean(axis=1)
    acc /= len(group)
    lo, hi = np.percentile(acc, [2.5, 97.5])
    out = {"diff": float(point), "ci95": [float(lo), float(hi)],
           "excludes_zero": bool(lo > 0 or hi < 0)}
    if len(group) > 1:
        # Amendment R2-A2: the round-1 problem-level interval next to the seed-level one
        # (problems resampled with replacement, per-problem mean differences held fixed).
        dp = np.array([(_log_mean(R_opt[x][p], t) - _log_mean(R_opt[y][p], t)).mean()
                       for p in group])
        rng2 = np.random.default_rng([BOOT_SEED, seed_tag, t, 99])
        bp = dp[rng2.integers(0, len(dp), size=(B, len(dp)))].mean(axis=1)
        plo, phi = np.percentile(bp, [2.5, 97.5])
        out["ci95_problems"] = [float(plo), float(phi)]
        out["problems_excludes_zero"] = bool(plo > 0 or phi < 0)
    return out


def prob_improvement(R_opt: dict, x: str, y: str, group: list[str], seed_tag: int,
                     t: int = T_FULL) -> dict:
    """Average over problems of P(regret_x < regret_y) at budget t over the 30 x 30 pairs,
    ties one half; stratified bootstrap 95% CI (seeds resampled within problem)."""
    rng = np.random.default_rng([BOOT_SEED, seed_tag, 7, t])
    point, acc = 0.0, np.zeros(B)
    for p in group:
        fx, fy = R_opt[x][p][:, t - 1], R_opt[y][p][:, t - 1]
        C = (fx[:, None] < fy[None, :]).astype(float) + 0.5 * (fx[:, None] == fy[None, :])
        point += C.mean()
        idx = _boot_indices(rng)
        counts = np.zeros((B, N_SEEDS))
        np.add.at(counts, (np.arange(B)[:, None], idx), 1.0)
        acc += np.einsum("bi,ij,bj->b", counts, C, counts) / (N_SEEDS * N_SEEDS)
    point /= len(group)
    acc /= len(group)
    lo, hi = np.percentile(acc, [2.5, 97.5])
    return {"prob": float(point), "ci95": [float(lo), float(hi)],
            "excludes_half": bool(lo > 0.5 or hi < 0.5)}


def change_with_ci(R_opt: dict, x: str, group: list[str], seed_tag: int,
                   t0: int = 50, t1: int = T_FULL) -> dict:
    """Advantage of x over EI at t0 minus its advantage at t1, in mean log regret over the
    group (Amendment R2-A4, D1). Seeds resampled within each problem, the same resampled
    seeds at both budgets and for both arms; also the problem-level interval."""
    per_problem = []
    rng = np.random.default_rng([BOOT_SEED, seed_tag, t0, t1])
    acc = np.zeros(B)
    for p in group:
        c = ((_log_mean(R_opt["EI"][p], t0) - _log_mean(R_opt[x][p], t0))
             - (_log_mean(R_opt["EI"][p], t1) - _log_mean(R_opt[x][p], t1)))
        per_problem.append(float(c.mean()))
        acc += c[_boot_indices(rng)].mean(axis=1)
    acc /= len(group)
    lo, hi = np.percentile(acc, [2.5, 97.5])
    dp = np.array(per_problem)
    rng2 = np.random.default_rng([BOOT_SEED, seed_tag, t0, t1, 99])
    bp = dp[rng2.integers(0, len(dp), size=(B, len(dp)))].mean(axis=1)
    plo, phi = np.percentile(bp, [2.5, 97.5])
    return {"diff": float(dp.mean()), "ci95": [float(lo), float(hi)],
            "excludes_zero": bool(lo > 0 or hi < 0),
            "ci95_problems": [float(plo), float(phi)],
            "problems_excludes_zero": bool(plo > 0 or phi < 0)}


def a10_block(R_opt: dict, arms: list[str], tag: str) -> dict:
    """Amendment R2-A4, D1 to D3, for the arms named, each against EI."""
    lowd_no_wf = [p for p in LOWD if p != "WangFreitas"]
    nine = [p for p in DEATH10 if p != "WangFreitas"]
    dim_groups = {"lowd": LOWD, "highd": HIGHD, "d10": D10}
    return {
        "change_50_minus_250": {a: change_with_ci(R_opt, a, DEATH10, _tag(tag, a, "d1"))
                                for a in arms},
        # Amendment R2-A5, D5: the same over the nine problems other than WangFreitas
        "change_50_minus_250_without_WangFreitas": {
            a: change_with_ci(R_opt, a, nine, _tag(tag, a, "d5")) for a in arms},
        "prob_improvement_over_EI_by_group": {
            a: {g: prob_improvement(R_opt, a, "EI", probs, _tag(tag, a, g, "d2"))
                for g, probs in dim_groups.items()} for a in arms},
        "lead_over_EI_lowd_without_WangFreitas": {
            a: diff_with_ci(R_opt, "EI", a, lowd_no_wf, T_FULL, _tag(tag, a, "d3"))
            for a in arms},
        "lowd_without_WangFreitas": lowd_no_wf}


def analyze_a10(R: dict) -> dict:
    """D1 to D3 for this study's eps-greedy arms (status arms and the pre-registered
    eps-PF) under both optimisers."""
    out = {}
    for opt in ("nsga", "grad"):
        arms = [a for a in ("eps-PF-exact", "eps-RS", "eps-PF") if a in R[opt]]
        out[opt] = {"arms": arms, **a10_block(R[opt], arms, f"a10-{opt}")}
        # Amendment R2-A6, D7: C1 counts with the Holm family of one arm (two comparisons)
        st_arms = [a for a in EPS_GREEDY[opt] if a in R[opt]]
        comps = ["EI"] + (["UCB-sched"] if "UCB-sched" in R[opt] else [])
        d7 = {x: {y: {} for y in comps} for x in st_arms}
        for t in (50, T_FULL):
            for x in st_arms:
                for y in comps:
                    d7[x][y][str(t)] = sum(
                        int(_at_least_as_effective(R[opt], p, [x], comps, t)[f"{x}|{y}"]
                            ["at_least_as_effective"]) for p in DEATH10)
        cn = {x: {y: d7[x][y][str(T_FULL)] for y in comps} for x in st_arms}
        out[opt]["D7_C1_counts_family_of_two"] = {
            "comparators": comps, "counts": d7,
            "word_T250": _rule_c1_t250(cn, comps) if len(comps) == 2 else None}
    return out


def _tag(*names: str) -> int:
    import hashlib
    return int.from_bytes(hashlib.blake2b("|".join(names).encode(), digest_size=4).digest(), "big")


def analyze_a4(R: dict) -> dict:
    out = {}
    for opt in ("grad", "nsga"):
        arms = list(R[opt])
        block = {"mean_log_regret": {}, "advantage_over_EI": {}}
        for g, probs in GROUPS.items():
            block["mean_log_regret"][g] = {
                a: {str(t): _group_mean(R[opt], a, probs, t) for t in BUDGETS} for a in arms}
        # advantage over EI = M(EI) - M(arm): positive means the arm is better than EI
        for g in ("all10", "lowd", "highd"):
            block["advantage_over_EI"][g] = {}
            for a in arms:
                if a == "EI":
                    continue
                block["advantage_over_EI"][g][a] = {
                    str(t): diff_with_ci(R[opt], "EI", a, GROUPS[g], t, _tag(opt, g, a, "EI"))
                    for t in BUDGETS}
        # Amendment R2-A2: probability that a run of the arm ends below a run of EI, by budget
        block["prob_improvement_over_EI"] = {
            a: {str(t): prob_improvement(R[opt], a, "EI", GROUPS["all10"],
                                         _tag(opt, a, "poiEI"), t) for t in BUDGETS}
            for a in arms if a != "EI"}
        out[opt] = block
    return out


def analyze_a6(R: dict) -> dict:
    out = {}
    for opt in ("grad", "nsga"):
        if "UCB-sched" not in R[opt]:
            out[opt] = {"status": "pending"}
            continue
        others = ["UCB", "EI"] + [a for a in EPS_GREEDY[opt] if a in R[opt]]
        block = {"status": "complete", "pairs": {}}
        for o in others:
            block["pairs"][o] = {}
            for g in ("all10", "highd", "lowd"):
                block["pairs"][o][g] = {
                    # negative diff: UCB-sched has the lower (better) mean log regret
                    "diff_mean_log_regret": diff_with_ci(
                        R[opt], "UCB-sched", o, GROUPS[g], T_FULL, _tag(opt, g, o, "a6")),
                    "prob_improvement": prob_improvement(
                        R[opt], "UCB-sched", o, GROUPS[g], _tag(opt, g, o, "a6p")),
                }
        out[opt] = block
    return out


def analyze_pairs_eps(R: dict) -> dict:
    """Bootstrap comparisons used by the framing rules for eps-RS (R1-R3) and reported
    for both optimisers: eps-RS against the regime's eps-PF arm and against EI."""
    out = {}
    for opt in ("grad", "nsga"):
        if "eps-RS" not in R[opt]:
            out[opt] = {"status": "pending"}
            continue
        epf = "eps-PF-exact" if opt == "nsga" else "eps-PF"
        block = {"status": "complete", "pairs": {}}
        for o in (epf, "EI", "Exploit"):
            block["pairs"][o] = {}
            for g in ("all10", "highd", "lowd"):
                block["pairs"][o][g] = {
                    "diff_mean_log_regret": diff_with_ci(
                        R[opt], "eps-RS", o, GROUPS[g], T_FULL, _tag(opt, g, o, "eps")),
                    "prob_improvement": prob_improvement(
                        R[opt], "eps-RS", o, GROUPS[g], _tag(opt, g, o, "epsp")),
                }
        out[opt] = block
    return out


def _at_least_as_effective(R_opt: dict, p: str, xs: list[str], ys: list[str],
                           t: int = T_FULL) -> dict:
    """C1 relation on one problem at budget t for every (x in xs, y in ys):
    x has the lower median, or the one-sided paired Wilcoxon of y against x
    (alternative: y lower) does not reject at ALPHA after Holm over these comparisons."""
    pairs = [(x, y) for x in xs for y in ys]
    i = t - 1
    raw = [_wilcoxon(R_opt[y][p][:, i], R_opt[x][p][:, i], "less", 1.0) for x, y in pairs]
    adj = _holm(raw)
    res = {}
    for (x, y), pa in zip(pairs, adj, strict=True):
        mx, my = float(np.median(R_opt[x][p][:, i])), float(np.median(R_opt[y][p][:, i]))
        res[f"{x}|{y}"] = {"x_lower_median": bool(mx < my), "median_x": mx, "median_y": my,
                           "p_holm_y_better": pa,
                           "at_least_as_effective": bool(mx < my or pa >= ALPHA)}
    return res


def _status_counts(n: int, hi: int, mid: int) -> str:
    return "consistent" if n >= hi else ("partly consistent" if n >= mid else "not consistent")


# Status rules of protocol Part 2. One definition each, applied to this study's arms in
# analyze_a3 and to their published runs in analyze_a9 (Amendment R2-A3).
def _rule_c1_part(counts_for_y: list[int]) -> str:
    if all(v >= 8 for v in counts_for_y):
        return "consistent"
    return "partly consistent" if all(v >= 5 for v in counts_for_y) else "not consistent"


def _rule_c1_t250(cn: dict, comps: list[str]) -> str:
    vs_all = [min(cn[x][y] for y in comps) for x in cn]
    vs_one = [max(cn[x][y] for y in comps) for x in cn]
    if all(v >= 8 for v in vs_all):
        return "consistent"
    if all(v >= 5 for v in vs_all) or all(v >= 8 for v in vs_one):
        return "partly consistent"
    return "not consistent"


def _rule_c1_budget(adv: dict) -> str:
    larger = [adv[x]["50"]["diff"] > adv[x]["250"]["diff"] for x in adv]
    return ("consistent" if all(larger) else
            "not consistent" if not any(larger) else "partly consistent")


def _rule_c2(vals: list[int]) -> str:
    if all(v == 3 for v in vals):
        return "consistent"
    return "partly consistent" if any(v >= 2 for v in vals) else "not consistent"


def _rule_c4(n3: int) -> str:
    return "consistent" if n3 >= 2 else ("partly consistent" if n3 == 1 else "not consistent")


def _rule_s1(v: dict) -> str:
    if all(v[x]["n_both_of_10"] >= 6 for x in v):
        return "consistent"
    if all(max(v[x]["n_a_of_10"], v[x]["n_b_of_10"]) >= 6 or v[x]["n_both_of_10"] >= 4
           for x in v):
        return "partly consistent"
    return "not consistent"


def _rule_s3(exploit_fraction: float, eps_rs_fraction: float) -> str:
    ex, rs = exploit_fraction > 0.5, eps_rs_fraction < 0.5
    return "consistent" if (ex and rs) else ("partly consistent" if ex else "not consistent")


def _best_or_equiv(R_opt: dict, arm_list: list[str], candidates: list[str],
                   probs: list[str]):
    """Number of problems on which a candidate has the lowest median or is not separated
    from the arm that has it (A1, primary variant), among arm_list."""
    n, n_best, detail = 0, 0, {}
    for p in probs:
        blk = table2_block({a: R_opt[a][p][:, -1] for a in arm_list}, arm_list)
        top = [blk["best"]] + blk["primary"]["equivalent"]
        hit = [c for c in candidates if c in top]
        detail[p] = {"best": blk["best"], "equivalent": blk["primary"]["equivalent"],
                     "hit": hit}
        n += int(bool(hit))
        n_best += int(blk["best"] in candidates)
    return n, n_best, detail


def _s1_rows(med: dict, x: str, probs: list[str]) -> dict:
    """S1 counts for arm x against EI. med[arm][problem][budget] = median regret."""
    a_cnt = b_cnt = both = 0
    rows = {}
    for p in probs:
        e50, e250 = med["EI"][p][50], med["EI"][p][250]
        x50, x250 = med[x][p][50], med[x][p][250]
        a = e50 > x50
        r50 = np.log((e50 + EPS_LOG) / (x50 + EPS_LOG))
        r250 = np.log((e250 + EPS_LOG) / (x250 + EPS_LOG))
        b = r250 < r50
        rows[p] = {"EI_median_50": e50, "arm_median_50": x50, "EI_median_250": e250,
                   "arm_median_250": x250, "EI_slower_at_50": bool(a),
                   "log_ratio_50": float(r50), "log_ratio_250": float(r250),
                   "ratio_shrinks": bool(b)}
        a_cnt += int(a)
        b_cnt += int(b)
        both += int(a and b)
    return {"n_a_of_10": a_cnt, "n_b_of_10": b_cnt, "n_both_of_10": both, "per_problem": rows}


def analyze_a3(R: dict, a1: dict, a4: dict) -> dict:
    """Claims table. Statuses rest on the NSGA-II arms that represent De Ath et al.'s
    methods (EI, UCB-sched, Exploit, eps-RS, eps-PF-exact). A part of a claim that needs
    an arm without a gate receipt is "not tested" (protocol Part 2; Amendment R2-A2 makes
    the split by comparator explicit). The pre-registered eps-PF arm sets no status; its
    counts are reported next to the exact-front arm's because it shares the direct
    single-objective search of the EI and Exploit arms. Gradient-based numbers carry no
    status."""
    out = {}
    med = {opt: {a: {p: {t: float(np.median(R[opt][a][p][:, t - 1])) for t in BUDGETS}
                     for p in PROBLEMS} for a in R[opt]} for opt in R}

    def eg(opt):
        return [a for a in EPS_GREEDY[opt] if a in R[opt]]

    ucb_pending = "UCB-sched" not in R["nsga"]
    rs_pending = "eps-RS" not in R["nsga"]
    pending = ((["UCB under their schedule"] if ucb_pending else [])
               + (["eps-RS under NSGA-II"] if rs_pending else []))

    def count_ale(opt, x, y, t=T_FULL):
        return sum(int(_at_least_as_effective(R[opt], p, [x], [y], t)[f"{x}|{y}"]
                       ["at_least_as_effective"]) for p in DEATH10)

    # ---- C1
    c1 = {}
    for opt in ("nsga", "grad"):
        comps = ["EI"] + (["UCB-sched"] if "UCB-sched" in R[opt] else [])
        counts = {x: {y: 0 for y in comps} for x in eg(opt)}
        per_problem = {}
        for p in DEATH10:
            rel = _at_least_as_effective(R[opt], p, eg(opt), comps)
            per_problem[p] = rel
            for x in eg(opt):
                for y in comps:
                    counts[x][y] += int(rel[f"{x}|{y}"]["at_least_as_effective"])
        # counts at each budget use the same Holm family as the T = 250 status counts
        # ("the same count at T = 50 and T = 100", Part 2, C1)
        by_budget = {x: {y: {str(t): 0 for t in BUDGETS} for y in comps} for x in eg(opt)}
        for t in BUDGETS:
            for p in DEATH10:
                rel_t = _at_least_as_effective(R[opt], p, eg(opt), comps, t)
                for x in eg(opt):
                    for y in comps:
                        by_budget[x][y][str(t)] += int(rel_t[f"{x}|{y}"]["at_least_as_effective"])
        fixed = {x: count_ale(opt, x, "UCB") for x in eg(opt)}
        budget = {x: {str(t): a4[opt]["advantage_over_EI"]["all10"][x][str(t)] for t in BUDGETS}
                  for x in eg(opt)}
        c1[opt] = {"comparators": comps, "counts_of_10": counts,
                   "counts_of_10_by_budget": by_budget,
                   "counts_of_10_vs_fixed_beta_UCB": fixed, "per_problem": per_problem,
                   "advantage_over_EI_all10_by_budget": budget}
    # the pre-registered eps-PF arm (same direct search as its comparators); no status
    c1["nsga"]["preregistered_eps_PF"] = {
        "vs_EI_of_10": count_ale("nsga", "eps-PF", "EI"),
        "vs_EI_of_10_by_budget": {str(t): count_ale("nsga", "eps-PF", "EI", t) for t in BUDGETS},
        "per_problem": {p: _at_least_as_effective(R["nsga"], p, ["eps-PF"], ["EI"])["eps-PF|EI"]
                        for p in DEATH10},
        "advantage_over_EI_all10_by_budget":
            {str(t): a4["nsga"]["advantage_over_EI"]["all10"]["eps-PF"][str(t)] for t in BUDGETS}}
    cn = c1["nsga"]["counts_of_10"]

    part = {"EI": _rule_c1_part([cn[x]["EI"] for x in cn]),
            "UCB-sched": ("not tested" if ucb_pending
                          else _rule_c1_part([cn[x]["UCB-sched"] for x in cn]))}
    # no overall status while a comparator is untested
    s250 = None if ucb_pending else _rule_c1_t250(cn, c1["nsga"]["comparators"])
    sbud = _rule_c1_budget(c1["nsga"]["advantage_over_EI_all10_by_budget"])
    out["C1"] = {"numbers": c1, "status_T250": s250, "status_T250_by_comparator": part,
                 "status_budget": sbud, "not_tested_parts": pending}

    # ---- C2
    c2 = {}
    for opt in ("nsga", "grad"):
        comps = ["EI"] + (["UCB-sched"] if "UCB-sched" in R[opt] else [])
        rows = {}
        for p in HIGHD + ["Ackley8"]:
            rows[p] = {x: {**{f"beats_{y}": bool(med[opt][x][p][250] < med[opt][y][p][250])
                              for y in comps},
                           "beats_all_comparators":
                           bool(all(med[opt][x][p][250] < med[opt][y][p][250] for y in comps)),
                           "beats_fixed_beta_UCB":
                           bool(med[opt][x][p][250] < med[opt]["UCB"][p][250])}
                       for x in eg(opt) + (["eps-PF"] if opt == "nsga" else [])}
        arms_ = list(rows[D10[0]])
        c2[opt] = {"comparators": comps, "per_problem": rows,
                   "n_of_3_d10": {x: sum(int(rows[p][x]["beats_all_comparators"]) for p in D10)
                                  for x in eg(opt)},
                   "n_of_3_d10_by_comparator": {
                       x: {y: sum(int(rows[p][x][f"beats_{y}"]) for p in D10) for y in comps}
                       for x in arms_},
                   "n_of_3_d10_vs_fixed_beta_UCB": {
                       x: sum(int(rows[p][x]["beats_fixed_beta_UCB"]) for p in D10)
                       for x in arms_}}
    nb = c2["nsga"]["n_of_3_d10_by_comparator"]

    def c2_part(y):
        return _rule_c2([nb[x][y] for x in eg("nsga")])

    c2_parts = {"EI": c2_part("EI"), "UCB-sched": "not tested" if ucb_pending
                else c2_part("UCB-sched")}
    s = None if ucb_pending else _rule_c2(list(c2["nsga"]["n_of_3_d10"].values()))
    out["C2"] = {"numbers": c2, "status": s, "status_by_comparator": c2_parts,
                 "not_tested_parts": pending}

    # ---- C3 and C4 (A1 primary variant on subsets of NSGA-II arms)
    def best_or_equiv(arm_list, candidates, probs):
        return _best_or_equiv(R["nsga"], arm_list, candidates, probs)

    his = [m for m in HIS_METHODS_NSGA if m in R["nsga"]]
    all_nsga = [a for a in R["nsga"] if a != "eps-PF"]  # pre-registered variant left out
    every = list(R["nsga"])  # every NSGA-II arm, pre-registered eps-PF included
    c3 = {}
    for label, arm_list in (("his_methods", his), ("all_nsga_arms", all_nsga)):
        n10, nb10, d10 = best_or_equiv(arm_list, eg("nsga"), DEATH10)
        nh, _, _ = best_or_equiv(arm_list, eg("nsga"), HIGHD)
        nwf, _, _ = best_or_equiv(arm_list, eg("nsga"), [p for p in DEATH10 if p != "WangFreitas"])
        by_arm = {}
        for c in eg("nsga"):  # the same counts for each status-setting arm on its own
            a10, ab10, ad10 = best_or_equiv(arm_list, [c], DEATH10)
            ah, _, _ = best_or_equiv(arm_list, [c], HIGHD)
            awf, _, _ = best_or_equiv(arm_list, [c], [p for p in DEATH10 if p != "WangFreitas"])
            by_arm[c] = {"n_of_10": a10, "n_lowest_median_of_10": ab10,
                         "n_not_separated_of_10": a10 - ab10, "n_of_4_highd": ah,
                         "n_of_9_without_WangFreitas": awf,
                         "WangFreitas_hit": bool(ad10["WangFreitas"]["hit"])}
        c3[label] = {"arms": arm_list, "candidates": eg("nsga"), "n_of_10": n10,
                     "n_lowest_median_of_10": nb10,
                     "n_not_separated_of_10": n10 - nb10, "n_of_4_highd": nh,
                     "n_of_9_without_WangFreitas": nwf,
                     "WangFreitas_hit": bool(d10["WangFreitas"]["hit"]), "by_arm": by_arm,
                     "per_problem": d10,
                     "status": _status_counts(n10, 8, 5)}
    ne, _, _ = best_or_equiv(every, eg("nsga") + ["eps-PF"], DEATH10)
    neh, _, _ = best_or_equiv(every, eg("nsga") + ["eps-PF"], HIGHD)
    c3["either_eps_PF_arm_among_every_arm"] = {"arms": every, "n_of_10": ne, "n_of_4_highd": neh}
    order = ["consistent", "partly consistent", "not consistent"]
    out["C3"] = {"numbers": c3,
                 "status": max((c3[k]["status"] for k in ("his_methods", "all_nsga_arms")),
                               key=order.index),
                 "at_threshold": bool(min(c3[k]["n_of_10"] for k in
                                          ("his_methods", "all_nsga_arms")) == 8),
                 "not_tested_parts": pending}
    n3, _, d3 = best_or_equiv(his, ["Exploit"], D10)
    n3_all, _, d3_all = best_or_equiv(all_nsga, ["Exploit"], D10)
    n4, _, _ = best_or_equiv(his, ["Exploit"], HIGHD)
    n4_all, _, _ = best_or_equiv(all_nsga, ["Exploit"], HIGHD)
    out["C4"] = {"numbers": {"his_methods": {"arms": his, "n_of_3_d10": n3, "n_of_4_highd": n4,
                                             "per_problem": d3},
                             "all_nsga_arms": {"arms": all_nsga, "n_of_3_d10": n3_all,
                                               "n_of_4_highd": n4_all, "per_problem": d3_all}},
                 "status_performance": _rule_c4(n3),
                 "status_mechanism": "not tested", "not_tested_parts": pending}

    # ---- C5
    out["C5"] = {"status": "not tested",
                 "reason": "only epsilon = 0.1 was run; the untransformed problems that exist "
                           "under the gradient-based optimiser are outside the analysed scope"}

    # ---- S1
    s1 = {}
    for opt in ("nsga", "grad"):
        s1[opt] = {}
        for x in eg(opt) + (["eps-PF"] if opt == "nsga" else []):
            s1[opt][x] = _s1_rows(med[opt], x, DEATH10)
    s = _rule_s1({x: s1["nsga"][x] for x in eg("nsga")})
    out["S1"] = {"numbers": s1, "status": s, "not_tested_parts":
                 ["eps-RS under NSGA-II"] if rs_pending else []}

    # ---- S2
    s2 = {}
    for opt in ("nsga", "grad"):
        if "UCB-sched" not in R[opt]:
            s2[opt] = {"status": "pending"}
            continue
        others = ["EI", "Exploit"] + eg(opt)
        poor = {p: bool(all(med[opt]["UCB-sched"][p][250] > med[opt][o][p][250] for o in others))
                for p in HIGHD}
        raw = [_wilcoxon(R[opt]["UCB"][p][:, -1], R[opt]["UCB-sched"][p][:, -1], "less", 1.0)
               for p in HIGHD]
        adj = _holm(raw)
        s2[opt] = {"status": "complete", "poor_vs": others, "poor_per_problem": poor,
                   "n_poor_of_4": int(sum(poor.values())),
                   "fixed_beta_better_p_holm": dict(zip(HIGHD, adj, strict=True)),
                   "n_fixed_beta_significantly_better_of_4": int(sum(a < ALPHA for a in adj)),
                   "median_sched": {p: med[opt]["UCB-sched"][p][250] for p in HIGHD},
                   "median_fixed": {p: med[opt]["UCB"][p][250] for p in HIGHD}}
    if s2["nsga"]["status"] == "pending":
        s = "not tested"
    else:
        k = s2["nsga"]["n_fixed_beta_significantly_better_of_4"]
        s = "consistent" if k >= 3 else ("partly consistent" if k == 2 else "not consistent")
    out["S2"] = {"numbers": s2, "status_schedule": s}

    # ---- S3
    s3 = {}
    for opt in ("nsga", "grad"):
        s3[opt] = {a: {"n_stalled_of_30": int(np.sum(R[opt][a]["WangFreitas"][:, -1]
                                                    >= STALL_REGRET)),
                       "stall_fraction": float(np.mean(R[opt][a]["WangFreitas"][:, -1]
                                                         >= STALL_REGRET)),
                       "median": med[opt][a]["WangFreitas"][250]} for a in R[opt]}
        s3[opt]["_lowest_median_arm"] = min(R[opt], key=lambda a: med[opt][a]["WangFreitas"][250])
    if rs_pending:
        s = "not tested"
    else:
        s = _rule_s3(s3["nsga"]["Exploit"]["stall_fraction"],
                     s3["nsga"]["eps-RS"]["stall_fraction"])
    out["S3"] = {"numbers": s3, "status": s}

    # ---- two statements of their abstract and conclusion that have no status rule
    # (Amendment R2-A2): the real-world problems, and eps-PF against eps-RS.
    pf_rs = {}
    for opt in ("nsga", "grad"):
        epf = "eps-PF-exact" if opt == "nsga" else "eps-PF"
        if "eps-RS" in R[opt]:
            pf_rs[opt] = {"arms": [epf, "eps-RS"], **{
                g: {"diff_mean_log_regret": diff_with_ci(R[opt], epf, "eps-RS", GROUPS[g], T_FULL,
                                                         _tag(opt, g, "pfrs")),
                    "prob_improvement": prob_improvement(R[opt], epf, "eps-RS", GROUPS[g],
                                                         _tag(opt, g, "pfrsp"))}
                for g in ("all10", "highd", "lowd")}}
        else:
            pf_rs[opt] = {"status": "pending"}
    out["E_epsPF_vs_epsRS"] = {"numbers": pf_rs, "status": "reported without a status rule"}
    out["R_real_world"] = {"status": "not tested"}
    return out


def analyze_a9(H: dict, available: list[str]) -> dict:
    """Amendment R2-A3: this study's measures and status rules applied to their published
    runs 1 to 30 (same initial designs as this study's 30 seeds, paired by run number).
    A baseline: it sets no status of the claims table."""
    Hb = {m: {p: H[m][p][:N_SEEDS] for p in DEATH10} for m in HIS_METHODS_NSGA}
    egs = EPS_GREEDY["nsga"]
    comps = ["EI", "UCB-sched"]
    groups = ("all10", "lowd", "highd")
    med = {m: {p: {t: float(np.median(Hb[m][p][:, t - 1])) for t in BUDGETS} for p in DEATH10}
           for m in Hb}
    out = {"runs": "1 to 30", "n_runs": N_SEEDS, "methods": list(Hb), "status_arms": egs}

    # B1: mean log regret, advantage over EI, probability of improvement over EI
    out["B1"] = {
        "mean_log_regret": {g: {m: {str(t): _group_mean(Hb, m, GROUPS[g], t) for t in BUDGETS}
                                for m in Hb} for g in groups},
        # advantage over EI = M(EI) - M(method): positive means the method is better than EI
        "advantage_over_EI": {g: {m: {str(t): diff_with_ci(Hb, "EI", m, GROUPS[g], t,
                                                           _tag("their", g, m, "EI"))
                                      for t in BUDGETS} for m in Hb if m != "EI"}
                              for g in groups},
        "prob_improvement_over_EI": {m: {str(t): prob_improvement(
            Hb, m, "EI", GROUPS["all10"], _tag("their", m, "poiEI"), t) for t in BUDGETS}
            for m in egs}}

    # B2: C1 counts, same test and Holm family (status arms x comparators per problem)
    counts = {x: {y: {str(t): 0 for t in BUDGETS} for y in comps} for x in egs}
    per_problem = {}
    for t in BUDGETS:
        for p in DEATH10:
            rel = _at_least_as_effective(Hb, p, egs, comps, t)
            if t == T_FULL:
                per_problem[p] = rel
            for x in egs:
                for y in comps:
                    counts[x][y][str(t)] += int(rel[f"{x}|{y}"]["at_least_as_effective"])
    cn = {x: {y: counts[x][y][str(T_FULL)] for y in comps} for x in egs}
    adv = {x: out["B1"]["advantage_over_EI"]["all10"][x] for x in egs}
    out["B2"] = {"comparators": comps, "counts_of_10": cn, "counts_of_10_by_budget": counts,
                 "per_problem": per_problem,
                 "status_T250": _rule_c1_t250(cn, comps),
                 "status_T250_by_comparator": {y: _rule_c1_part([cn[x][y] for x in cn])
                                               for y in comps},
                 "status_budget": _rule_c1_budget(adv)}

    # B3: C2 on the three d = 10 problems; the lead over EI by dimension group is in B1
    rows = {p: {x: {**{f"beats_{y}": bool(med[x][p][250] < med[y][p][250]) for y in comps},
                    "beats_all_comparators":
                    bool(all(med[x][p][250] < med[y][p][250] for y in comps))}
                for x in egs} for p in HIGHD}
    n3 = {x: sum(int(rows[p][x]["beats_all_comparators"]) for p in D10) for x in egs}
    n3y = {x: {y: sum(int(rows[p][x][f"beats_{y}"]) for p in D10) for y in comps} for x in egs}
    out["B3"] = {"per_problem": rows, "n_of_3_d10": n3, "n_of_3_d10_by_comparator": n3y,
                 "lead_over_EI": {g: {x: out["B1"]["advantage_over_EI"][g][x][str(T_FULL)]
                                      for x in egs} for g in ("lowd", "highd")},
                 "status": _rule_c2(list(n3.values())),
                 "status_by_comparator": {y: _rule_c2([n3y[x][y] for x in egs])
                                          for y in comps}}

    # B4: C3 and C4 among their five methods
    arm_list = list(Hb)
    n10, nb10, d10 = _best_or_equiv(Hb, arm_list, egs, DEATH10)
    nh, _, _ = _best_or_equiv(Hb, arm_list, egs, HIGHD)
    nwf, _, _ = _best_or_equiv(Hb, arm_list, egs, [p for p in DEATH10 if p != "WangFreitas"])
    by_arm = {}
    for c in egs:
        a10, ab10, ad10 = _best_or_equiv(Hb, arm_list, [c], DEATH10)
        ah, _, _ = _best_or_equiv(Hb, arm_list, [c], HIGHD)
        by_arm[c] = {"n_of_10": a10, "n_lowest_median_of_10": ab10,
                     "n_not_separated_of_10": a10 - ab10, "n_of_4_highd": ah,
                     "WangFreitas_hit": bool(ad10["WangFreitas"]["hit"])}
    c4n3, _, c4d = _best_or_equiv(Hb, arm_list, ["Exploit"], D10)
    c4n4, _, _ = _best_or_equiv(Hb, arm_list, ["Exploit"], HIGHD)
    out["B4"] = {"C3": {"arms": arm_list, "candidates": egs, "n_of_10": n10,
                        "n_lowest_median_of_10": nb10, "n_not_separated_of_10": n10 - nb10,
                        "n_of_4_highd": nh, "n_of_9_without_WangFreitas": nwf,
                        "WangFreitas_hit": bool(d10["WangFreitas"]["hit"]), "by_arm": by_arm,
                        "per_problem": d10, "status": _status_counts(n10, 8, 5),
                        "at_threshold": bool(n10 == 8)},
                 "C4": {"n_of_3_d10": c4n3, "n_of_4_highd": c4n4, "per_problem": c4d,
                        "status_performance": _rule_c4(c4n3)}}

    # B5: S1 counts and S3 stalls
    s1 = {x: _s1_rows(med, x, DEATH10) for x in egs}
    s3 = {m: {"n_stalled_of_30": int(np.sum(Hb[m]["WangFreitas"][:, -1] >= STALL_REGRET)),
              "stall_fraction": float(np.mean(Hb[m]["WangFreitas"][:, -1] >= STALL_REGRET)),
              "median": med[m]["WangFreitas"][250]} for m in Hb}
    s3["_lowest_median_method"] = min(Hb, key=lambda m: med[m]["WangFreitas"][250])
    out["B5"] = {"S1": {"numbers": s1, "status": _rule_s1(s1)},
                 "S3": {"numbers": s3,
                        "status": _rule_s3(s3["Exploit"]["stall_fraction"],
                                           s3["eps-RS"]["stall_fraction"])}}

    # B6: order of EI, UCB and Exploit by mean log regret over the ten problems (description)
    three = ["EI", "UCB-sched", "Exploit"]
    m10 = {m: out["B1"]["mean_log_regret"]["all10"][m][str(T_FULL)] for m in three}
    out["B6"] = {"mean_log_regret_all10": m10, "order_best_first": sorted(three, key=m10.get)}

    # Amendment R2-A4: D1 to D3 on their runs 1 to 30, and the two sensitivities D4
    out["A10"] = a10_block(Hb, egs, "a10-their")
    wf51 = {m: H[m]["WangFreitas"][:, -1] for m in HIS_METHODS_NSGA}
    s3_51 = {m: {"n_stalled_of_51": int(np.sum(wf51[m] >= STALL_REGRET)),
                 "stall_fraction": float(np.mean(wf51[m] >= STALL_REGRET)),
                 "median": float(np.median(wf51[m]))} for m in wf51}
    like = [m for m in HIS_METHODS_NSGA if m in available]
    l3, _, _ = _best_or_equiv(Hb, like, ["Exploit"], D10)
    l4, _, _ = _best_or_equiv(Hb, like, ["Exploit"], HIGHD)
    # Amendment R2-A5, D6: C1 counts with the Holm family of one method (two comparisons)
    d6 = {x: {y: {} for y in comps} for x in egs}
    for t in (50, T_FULL):
        for x in egs:
            for y in comps:
                d6[x][y][str(t)] = sum(
                    int(_at_least_as_effective(Hb, p, [x], comps, t)[f"{x}|{y}"]
                        ["at_least_as_effective"]) for p in DEATH10)
    out["A10"]["D6_C1_counts_family_of_two"] = d6
    out["A10"]["D4"] = {
        "S3_all_51_runs": {"numbers": s3_51,
                           "status": _rule_s3(s3_51["Exploit"]["stall_fraction"],
                                              s3_51["eps-RS"]["stall_fraction"])},
        "S3_runs_1_to_30_at_threshold":
            bool(s3["eps-RS"]["n_stalled_of_30"] * 2 == N_SEEDS),
        "C4_among_methods_with_an_arm_here": {"methods": like, "n_of_3_d10": l3,
                                              "n_of_4_highd": l4,
                                              "status_performance": _rule_c4(l3)}}

    out["status_words"] = {
        "C1_T250": out["B2"]["status_T250"],
        "C1_T250_by_comparator": out["B2"]["status_T250_by_comparator"],
        "C1_budget": out["B2"]["status_budget"],
        "C2": out["B3"]["status"], "C2_by_comparator": out["B3"]["status_by_comparator"],
        "C3": out["B4"]["C3"]["status"], "C4_performance": out["B4"]["C4"]["status_performance"],
        "S1": out["B5"]["S1"]["status"], "S3": out["B5"]["S3"]["status"]}
    return out


def curves(R: dict) -> dict:
    out = {}
    for opt in ("grad", "nsga"):
        out[opt] = {}
        for p in PROBLEMS:
            out[opt][p] = {}
            for a in R[opt]:
                t = np.maximum(R[opt][a][p], EPS_LOG)
                q25, q50, q75 = np.percentile(t, [25, 50, 75], axis=0)
                out[opt][p][a] = {k: [float(f"{v:.5g}") for v in arr]
                                  for k, arr in (("q25", q25), ("median", q50), ("q75", q75))}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print", action="store_true", dest="do_print")
    args = parser.parse_args()

    R, merged, included, pending, n_clip = load_all()
    H, n_clip_his = load_death_runs(merged)
    a1 = analyze_a1(R)
    a4 = analyze_a4(R)
    result = {
        "meta": {"protocol": PROTOCOL, "status": "post hoc, descriptive",
                 "interim": bool(pending), "exp13_arms_included": included,
                 "exp13_arms_pending": pending,
                 "arms": {opt: list(R[opt]) for opt in R},
                 "n_seeds": N_SEEDS, "T": T_FULL, "budgets": BUDGETS, "alpha": ALPHA,
                 "eps_log": EPS_LOG, "bootstrap": {"B": B, "seed": BOOT_SEED, "level": 95,
                                                   "scheme": "seeds within problem, paired"},
                 "mad_scale_code_variant": MAD_SCALE_CODE, "stall_regret": STALL_REGRET,
                 "groups": GROUPS, "dims": {p: PROBLEMS[p][1] for p in PROBLEMS},
                 "n_negative_clips": n_clip, "n_negative_clips_his_runs": n_clip_his,
                 "main_curve_problems": MAIN_CURVE_PROBLEMS,
                 "his_methods_nsga": HIS_METHODS_NSGA},
        "compute": compute_stats(included),
        "A1": a1,
        "A2": analyze_a2(R, H),
        "reference_optima": reference_optima(merged),
        "A3": analyze_a3(R, a1, a4),
        "A4": a4,
        "A6": analyze_a6(R),
        "eps_RS_pairs": analyze_pairs_eps(R),
        "A9_their_runs": analyze_a9(H, list(R["nsga"])),
        "A10": analyze_a10(R),
    }
    with open(OUT_JSON, "w") as f:
        json.dump(result, f, indent=1)
    cv = curves(R)
    cv["his_runs"] = {}
    for m in HIS_METHODS_NSGA:
        for p in DEATH10:
            t = np.maximum(H[m][p], EPS_LOG)
            q25, q50, q75 = np.percentile(t, [25, 50, 75], axis=0)
            cv["his_runs"].setdefault(p, {})[m] = {
                k: [float(f"{v:.5g}") for v in arr]
                for k, arr in (("q25", q25), ("median", q50), ("q75", q75))}
    cv["meta"] = {"n_init": {p: 2 * PROBLEMS[p][1] for p in PROBLEMS}, "floor": EPS_LOG,
                  "interim": bool(pending), "exp13_arms_included": included}
    with open(OUT_CURVES, "w") as f:
        json.dump(cv, f)
    print(f"Wrote {OUT_JSON.name} and {OUT_CURVES.name}; exp_13 arms included: "
          f"{included or 'none'}; pending: {pending or 'none'}; interim={bool(pending)}")
    if args.do_print:
        a3 = result["A3"]
        for c in ("C1", "C2", "C3", "C4", "C5", "S1", "S2", "S3", "E_epsPF_vs_epsRS"):
            st = {k: v for k, v in a3[c].items() if k.startswith("status")}
            print(f"  {c}: {st}")


if __name__ == "__main__":
    main()
