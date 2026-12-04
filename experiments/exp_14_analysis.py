"""Exploratory HILO analysis (docs/hilo_exploratory_protocol.md, committed ea9b47e, with
Amendment H1, before anything here was computed; the design facts follow Amendment H2,
recorded after the truncation analysis).

Descriptive only: means with bootstrap intervals over seeds, arm ranks, no hypothesis
test. Part 1 truncates existing noise-free gradient-based cells (exp_08). Part 2 analyses
the exp_14 simulation and runs only if the gate receipt results/exp_14_gates.json exists
and reports all gates passed for 1680 cells; without it no exp_14 cell is opened.

Writes results/exp_14_analysis.json.

Usage:  python experiments/exp_14_analysis.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

PROJECT_ROOT = Path(__file__).parent.parent
RESULTS = PROJECT_ROOT / "results"
OUT = RESULTS / "exp_14_analysis.json"
PROTOCOL = "docs/hilo_exploratory_protocol.md@ea9b47e + Amendments H1 and H2"

N_SEEDS = 30
B = 10_000
BOOT_SEED = 20261128
EPS_LOG = 1e-12

P1_PROBLEMS = {"WangFreitas": 1, "Branin": 2, "BraninForrester": 2, "Cosines": 2,
               "GoldsteinPriceLog": 2, "SixHumpCamelLog": 2, "Hartmann6Log": 6}
P1_ARMS = ["EI", "LogEI", "UCB", "eps-RS", "eps-PF", "Exploit", "Explore", "Random"]
P1_T = [20, 30, 40, 50]

P2_PROBLEMS = {"Branin": 2, "SixHumpCamel": 2, "Ackley4": 4, "Hartmann6": 6}
P2_ARMS = ["EI", "LogEI", "LogNEI", "UCB", "Exploit", "eps-RS", "eps-PF"]
P2_NOISE = [0.05, 0.20]
P2_T = [10, 20, 40]
NEAR_GREEDY = ["Exploit", "eps-RS", "eps-PF"]
REFERENCES = ["EI", "LogNEI"]
METRICS = ["recommendation", "best_evaluated", "experienced"]


def _rng(*tags) -> np.random.Generator:
    import hashlib
    h = hashlib.blake2b("|".join(map(str, tags)).encode(), digest_size=4).digest()
    return np.random.default_rng([BOOT_SEED, int.from_bytes(h, "big")])


def mean_ci(x: np.ndarray, *tags) -> dict:
    """Mean over seeds with a 95% percentile bootstrap interval (seeds resampled)."""
    idx = _rng(*tags).integers(0, len(x), size=(B, len(x)))
    lo, hi = np.percentile(x[idx].mean(axis=1), [2.5, 97.5])
    return {"mean": float(x.mean()), "ci95": [float(lo), float(hi)]}


def ranks(values: dict[str, float]) -> dict[str, float]:
    """Rank 1 = lowest (best) value; ties share the average rank."""
    arms = list(values)
    r = rankdata([values[a] for a in arms], method="average")
    return {a: float(v) for a, v in zip(arms, r, strict=True)}


# ------------------------------------------------------------------ Part 1
def part1() -> dict:
    sys.path.insert(0, str(PROJECT_ROOT / "experiments"))
    import exp_09_prereg_analysis as e9

    opt = e9._problem_optimal_values()
    L = {}  # (problem, arm) -> (30, len(P1_T)) log regret
    n_clip = 0
    for p in P1_PROBLEMS:
        for a in P1_ARMS:
            arr = np.empty((N_SEEDS, len(P1_T)))
            for s in range(N_SEEDS):
                with open(RESULTS / "exp_08_matrix" / f"{p}__{a}__s{s:02d}.json") as f:
                    y = np.asarray(json.load(f)["y"], dtype=np.float64)
                for j, t in enumerate(P1_T):
                    raw = opt[p] - y[:t].max()
                    n_clip += int(raw < 0)
                    arr[s, j] = np.log(max(raw, 0.0) + EPS_LOG)
            L[(p, a)] = arr
    out = {"problems": P1_PROBLEMS, "arms": P1_ARMS, "budgets": P1_T, "n_negative_clips": n_clip,
           "per_problem": {}, "mean_rank": {}, "mean_log_regret": {}, "diff_vs_EI": {}}
    for p in P1_PROBLEMS:
        out["per_problem"][p] = {}
        for j, t in enumerate(P1_T):
            cell = {a: mean_ci(L[(p, a)][:, j], "p1", p, a, t) for a in P1_ARMS}
            rk = ranks({a: cell[a]["mean"] for a in P1_ARMS})
            out["per_problem"][p][str(t)] = {a: {**cell[a], "rank": rk[a]} for a in P1_ARMS}
    for j, t in enumerate(P1_T):
        out["mean_rank"][str(t)] = {
            a: float(np.mean([out["per_problem"][p][str(t)][a]["rank"] for p in P1_PROBLEMS]))
            for a in P1_ARMS}
        out["mean_log_regret"][str(t)] = {
            a: float(np.mean([L[(p, a)][:, j].mean() for p in P1_PROBLEMS])) for a in P1_ARMS}
        # arm minus EI in mean log regret over the seven problems (negative: arm better);
        # seeds resampled within problem, the same seeds for both arms (shared designs)
        out["diff_vs_EI"][str(t)] = {}
        for a in P1_ARMS:
            if a == "EI":
                continue
            rng = _rng("p1diff", a, t)
            acc = np.zeros(B)
            point = 0.0
            for p in P1_PROBLEMS:
                d = L[(p, a)][:, j] - L[(p, "EI")][:, j]
                point += d.mean()
                acc += d[rng.integers(0, N_SEEDS, size=(B, N_SEEDS))].mean(axis=1)
            acc /= len(P1_PROBLEMS)
            lo, hi = np.percentile(acc, [2.5, 97.5])
            out["diff_vs_EI"][str(t)][a] = {"diff": float(point / len(P1_PROBLEMS)),
                                            "ci95": [float(lo), float(hi)],
                                            "excludes_zero": bool(lo > 0 or hi < 0)}
    return out


# ------------------------------------------------------------------ design facts
def design_info() -> dict:
    """Scale of each Part-2 objective, from the function definitions alone (Amendment H2):
    range and median over the fixed Sobol sample, and the two noise levels expressed as a
    multiple of the gap between the optimum and that median. Opens no cell."""
    sys.path.insert(0, str(PROJECT_ROOT / "experiments"))
    import run_exp14_hilo as R
    from botorch.utils.sampling import draw_sobol_samples

    from al_benchmark.core.noisy_loop import RANGE_SAMPLE, RANGE_SEED, objective_range

    out = {}
    for p in P2_PROBLEMS:
        prob = R._make_problem(p)
        x = draw_sobol_samples(bounds=prob.bounds, n=RANGE_SAMPLE, q=1, seed=RANGE_SEED).squeeze(1)
        f = prob(x)
        rng = objective_range(prob)
        gap = float(prob.optimal_value) - float(f.median())
        out[p] = {"dim": prob.dim, "f_range": rng, "f_opt": float(prob.optimal_value),
                  "f_median": float(f.median()), "gap_opt_median": gap,
                  "noise_sd_over_gap": {str(nf): nf * rng / gap for nf in P2_NOISE},
                  "n_init": 2 * prob.dim, "n_model_guided_at_40": 40 - 2 * prob.dim}
    return out


# ------------------------------------------------------------------ Part 2
def _receipt_ok() -> bool:
    path = RESULTS / "exp_14_gates.json"
    if not path.exists():
        return False
    with open(path) as f:
        g = json.load(f)
    return bool(g.get("all_passed")) and g.get("a_file_count", {}).get("n_files") == 1680


def _metric_arrays(recs: list[dict]) -> tuple[dict, int]:
    """Per-seed regrets (objective units) for each metric and budget; clip count."""
    n_clip = 0
    out = {m: {t: np.full(N_SEEDS, np.nan) for t in P2_T} for m in METRICS}
    for s, r in enumerate(recs):
        f = np.asarray(r["f"], dtype=np.float64)
        reg = r["f_opt"] - f
        n_clip += int((reg < 0).sum())
        reg = np.maximum(reg, 0.0)
        m0 = r["n_init"]
        for t in P2_T:
            if t <= m0:
                continue  # no acquisition step has been taken yet
            out["recommendation"][t][s] = reg[r["rec_index"][t - m0]]
            out["best_evaluated"][t][s] = reg[:t].min()
            out["experienced"][t][s] = reg[m0:t].mean()
    return out, n_clip


def part2() -> dict:
    if not _receipt_ok():
        return {"status": "pending"}
    M, info, n_clip = {}, {}, 0
    for p in P2_PROBLEMS:
        for nf in P2_NOISE:
            for a in P2_ARMS:
                recs = []
                for s in range(N_SEEDS):
                    name = f"{p}__{a}__n{round(100 * nf):02d}__s{s:02d}.json"
                    with open(RESULTS / "exp_14_matrix" / name) as f:
                        recs.append(json.load(f))
                M[(p, nf, a)], c = _metric_arrays(recs)
                n_clip += c
                info[p] = {"f_range": recs[0]["f_range"], "n_init": recs[0]["n_init"],
                           "f_opt": recs[0]["f_opt"], "dim": recs[0]["dim"]}
    out = {"status": "complete", "problems": P2_PROBLEMS, "arms": P2_ARMS, "noise": P2_NOISE,
           "budgets": P2_T, "metrics": METRICS, "problem_info": info,
           "n_negative_clips": n_clip, "cells": {}, "mean_rank": {}, "diff": {},
           "within_interval_counts": {}}
    combos = [(p, nf) for p in P2_PROBLEMS for nf in P2_NOISE]
    for m in METRICS:
        out["cells"][m] = {}
        out["mean_rank"][m] = {}
        for t in P2_T:
            valid = [(p, nf) for p, nf in combos if t > info[p]["n_init"]]
            block, rank_acc = {}, {a: [] for a in P2_ARMS}
            for p, nf in valid:
                key = f"{p}|{nf}"
                cell = {a: mean_ci(M[(p, nf, a)][m][t], "p2", m, t, p, nf, a) for a in P2_ARMS}
                rk = ranks({a: cell[a]["mean"] for a in P2_ARMS})
                rng_ = info[p]["f_range"]
                block[key] = {a: {**cell[a], "rank": rk[a],
                                  "mean_over_range": cell[a]["mean"] / rng_,
                                  "ci95_over_range": [v / rng_ for v in cell[a]["ci95"]]}
                              for a in P2_ARMS}
                for a in P2_ARMS:
                    rank_acc[a].append(rk[a])
            out["cells"][m][str(t)] = block
            out["mean_rank"][m][str(t)] = {
                "n_combinations": len(valid),
                "ranks": {a: float(np.mean(rank_acc[a])) for a in P2_ARMS}}
    # paired differences against the references at T = 40 (arm minus reference; seeds paired)
    for m in METRICS:
        out["diff"][m] = {}
        for ref in REFERENCES:
            out["diff"][m][ref] = {}
            for a in P2_ARMS:
                if a == ref:
                    continue
                per = {}
                for p, nf in combos:
                    d = M[(p, nf, a)][m][40] - M[(p, nf, ref)][m][40]
                    ci = mean_ci(d, "p2diff", m, ref, a, p, nf)
                    rng_ = info[p]["f_range"]
                    per[f"{p}|{nf}"] = {"diff_over_range": ci["mean"] / rng_,
                                        "ci95_over_range": [v / rng_ for v in ci["ci95"]],
                                        "contains_zero": bool(ci["ci95"][0] <= 0 <= ci["ci95"][1]),
                                        "arm_worse": bool(ci["ci95"][0] > 0),
                                        "arm_better": bool(ci["ci95"][1] < 0)}
                out["diff"][m][ref][a] = per
    # wording rule: near-greedy arms against EI and LogNEI on recommendation regret, T = 40
    for a in NEAR_GREEDY:
        out["within_interval_counts"][a] = {}
        for ref in REFERENCES:
            per = out["diff"]["recommendation"][ref][a]
            out["within_interval_counts"][a][ref] = {
                "n_combinations": len(per),
                "n_contains_zero": sum(v["contains_zero"] for v in per.values()),
                "n_arm_worse": sum(v["arm_worse"] for v in per.values()),
                "n_arm_better": sum(v["arm_better"] for v in per.values()),
                "n_arm_worse_high_noise": sum(v["arm_worse"] for k, v in per.items()
                                              if k.endswith("|0.2")),
                "n_arm_worse_low_noise": sum(v["arm_worse"] for k, v in per.items()
                                             if k.endswith("|0.05"))}
    return out


def main() -> None:
    result = {"meta": {"protocol": PROTOCOL, "status": "exploratory, descriptive",
                       "bootstrap": {"B": B, "seed": BOOT_SEED, "level": 95}},
              "design": design_info(), "part1": part1(), "part2": part2()}
    with open(OUT, "w") as f:
        json.dump(result, f, indent=1)
    print(f"Wrote {OUT.name}; part 2: {result['part2']['status']}")


if __name__ == "__main__":
    main()
