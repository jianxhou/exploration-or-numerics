"""exp_16 round-4 analysis (docs/posthoc_protocol_r4.md, tag exp16-protocol).

Post hoc, descriptive, labelled round 4, gradient-based only. Assigns no status and changes
no number, verdict or outcome word of rounds 1 to 3.

Cells:
  inferred noise  the frozen cells of results/exp_08_matrix (June) and J3 of round 3
  fixed noise     results/exp_15_matrix/J1a (Exploit, EI, eps-RS, eps-PF), J1b (LogEI, UCB)
                  and results/exp_16_matrix/J4 (EI with BoTorch's default restart rule)
"EI (as run)" is the J1a EI arm. "EI (default rule)" is J4 (label EIdef below).

A4, A8 (round-3 cells) and the cross-check against the numbers that the protocol lists as
already seen need no J4 cell. Everything else needs a passed J4 gate receipt in
results/exp_16_gates_J4.json; without it no J4 cell is opened.

The primitives (regret, log regret, pairing, bootstrap intervals) are those of the frozen
round-3 script, imported and not changed. A quantity that the round-3 output already holds
is carried from results/exp_15_analysis.json unchanged.

Outputs: results/exp_16_analysis.json, results/exp_16_curves.json, results/exp_16_summary.json.
Usage:  python experiments/exp_16_analysis.py [--print]     (prints counts and outcome words only)
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))
import exp_15_analysis as e15  # noqa: E402  (frozen round-3 analysis; imported, not changed)

RESULTS = e15.RESULTS
# EXP16_MATRIX_DIR and EXP16_OUT_DIR point a dry run at synthetic J4 cells in a scratch
# directory; both are unset in every real run.
MATRIX = Path(os.environ.get("EXP16_MATRIX_DIR", RESULTS / "exp_16_matrix"))
OUT_DIR = Path(os.environ.get("EXP16_OUT_DIR", RESULTS))
RECEIPT = OUT_DIR / "exp_16_gates_J4.json"
OUT_JSON = OUT_DIR / "exp_16_analysis.json"
OUT_CURVES = OUT_DIR / "exp_16_curves.json"
OUT_SUMMARY = OUT_DIR / "exp_16_summary.json"
R3_JSON = RESULTS / "exp_15_analysis.json"
PROTOCOL = "docs/posthoc_protocol_r4.md (tag exp16-protocol)"

T_FULL = e15.T_FULL
N_SEEDS = e15.N_SEEDS
TEN, LOWD, HIGHD, GROUPS = e15.TEN, e15.LOWD, e15.HIGHD, e15.GROUPS
BUDGETS = (250, 50)
EPS_ARMS = ["eps-PF", "eps-RS"]
OTHER_ARMS = ["eps-PF", "eps-RS", "UCB", "Exploit"]
TABLE_ARMS = ["eps-PF", "eps-RS", "UCB", "LogEI", "EIdef", "EI", "Exploit"]
PROBE_FIRST, PROBE_LAST = 50, 100
POINT_TOL, END_TOL = 0.02, 0.06

# The numbers that the protocol lists as already seen (disclosure item 2). Used only for
# the cross-check. Entries: point, seed interval, and for the ten problems the interval
# over problems.
SEEN = {
    "LogEI_minus_EI": {"all10": (-1.07, -1.42, -0.73, -2.44, 0.29), "lowd": (-1.31, -1.88, -0.74),
                       "highd": (-0.71, -0.85, -0.57)},
    "eps-PF_minus_LogEI": {"all10": (-0.73, -1.06, -0.40, -2.28, 0.50),
                           "lowd": (-1.27, -1.80, -0.75), "highd": (0.10, -0.09, 0.30)},
    "eps-RS_minus_LogEI": {"all10": (-0.59, -0.99, -0.18, -1.78, 0.55),
                           "lowd": (-1.04, -1.71, -0.38), "highd": (0.10, -0.11, 0.32)},
    "eps-PF_minus_EI": {"all10": (-1.78, -2.13, -1.44, -3.67, -0.00),
                        "lowd": (-2.55, -3.12, -2.01), "highd": (-0.62, -0.82, -0.39)},
    "eps-RS_minus_EI": {"all10": (-1.64, -2.13, -1.17, -2.76, -0.71)},
    "UCB_minus_LogEI": {"all10": (-0.16, -0.48, 0.17, -2.01, 1.55)},
}
SEEN_PER_PROBLEM = {
    "LogEI_minus_EI": {"WangFreitas": 3.67, "BraninForrester": -5.29, "Branin": -3.35,
                       "Cosines": -1.32, "GoldsteinPriceLog": -1.52, "SixHumpCamelLog": -0.05,
                       "Hartmann6Log": -2.43, "GSobolLog": -0.07, "RosenbrockLog": -0.11,
                       "StyblinskiTangLog": -0.24},
    "eps-PF_minus_LogEI": {"WangFreitas": 0.55, "BraninForrester": 2.36, "Branin": 0.16,
                           "Cosines": -6.49, "GoldsteinPriceLog": -3.06, "SixHumpCamelLog": -1.15,
                           "Hartmann6Log": 0.24, "GSobolLog": -0.06, "RosenbrockLog": -0.04,
                           "StyblinskiTangLog": 0.25},
}
# Share of iterations with EI exactly zero at all 64 raw samples, EI as run: inferred,
# fixed, fixed first 50 iterations, fixed last 100 iterations.
SEEN_PROBE = {"WangFreitas": (0.010, 0.346, 0.000, 0.587),
              "BraninForrester": (0.006, 0.861, 0.361, 0.990),
              "Branin": (0.000, 0.815, 0.205, 0.976)}
SEEN_PROBE_OTHERS = (0.001, 0.000, 0.000, 0.000)  # "at most" for each of the other seven


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def receipt_ok() -> bool:
    if not RECEIPT.exists():
        return False
    with open(RECEIPT) as f:
        g = json.load(f)
    return bool(g.get("passed")) and g.get("job") == "J4"


def load_j4(optvals: dict) -> dict:
    """Cells of J4 in the layout of e15.load_job. Failed cells: NaN rows, ok = False."""
    out = {}
    for p in TEN:
        reg = np.full((N_SEEDS, T_FULL), np.nan)
        ok = np.zeros(N_SEEDS, dtype=bool)
        hyper, jit, n_eval, retries, errs, fb, n_init = [], [], [], [], [], [], []
        n_clip = 0
        for s in range(N_SEEDS):
            with open(MATRIX / "J4" / f"{p}__EIdefault__s{s:02d}.json") as f:
                r = json.load(f)
            y = np.asarray(r["y"], dtype=np.float64)
            hyper.append(r["hyper"])
            jit.append(r["jitter"])
            n_eval.append(int(r["n_evaluated"]))
            n_init.append(int(r["n_init"]))
            retries.append(len(r["failures"]))
            errs.append([f_["error_type"] for f_ in r["failures"]])
            fb.append(r.get("fallback", {"recorded": False}))
            if r["status"] == "complete":
                raw = optvals[p] - np.maximum.accumulate(y)
                n_clip += int(raw[-1] < 0)
                reg[s] = np.maximum(raw, 0.0)
                ok[s] = True
        out[p] = e15._cell(reg, ok, n_clip=n_clip, hyper=hyper, jitter=jit, n_evaluated=n_eval,
                           n_failed_attempts=retries, errors=errs, fallback=fb, n_init=n_init)
    return out


def load_probe(path: Path) -> list | None:
    """Probe record of one cell, or None if the cell is not complete."""
    with open(path) as f:
        r = json.load(f)
    if r.get("status", "complete") != "complete":
        return None
    return r["probe"]


# ----------------------------------------------------------------------------
# Primitives
# ----------------------------------------------------------------------------
def contrast(vx: dict, x: str, vy: dict, y: str, name: str, t: int) -> dict:
    """Arm x of vx minus arm y of vy in log regret at budget t, paired by seed (a seed failed
    in either arm is dropped): by group with both intervals, and per problem."""
    out = {"groups": {}, "per_problem": {}, "T": t}
    for g, probs in GROUPS.items():
        out["groups"][g] = e15.summarize([e15.d_arms(vx, x, y, p, t, vy) for p in probs],
                                         e15._tag("r4", name, g), (t,))
    for p in TEN:
        out["per_problem"][p] = e15.summarize([e15.d_arms(vx, x, y, p, t, vy)],
                                              e15._tag("r4", name, p), (t,))
    return out


def contrast_budgets(vx: dict, x: str, vy: dict, y: str, name: str) -> dict:
    return {f"T{t}": contrast(vx, x, vy, y, name, t) for t in BUDGETS}


def word3(s: dict, below: str, includes: str, above: str) -> str:
    """Rule case from an interval over seeds. An interval includes zero when its lower end
    is at most zero and its upper end is at least zero."""
    lo, hi = s["ci95"]
    return below if hi < 0 else above if lo > 0 else includes


def turned(s: dict) -> dict:
    """The same summary with the sign of the difference turned."""
    out = {"diff": -s["diff"], "ci95": [-s["ci95"][1], -s["ci95"][0]], "n_pairs": s["n_pairs"]}
    if "ci95_problems" in s:
        out["ci95_problems"] = [-s["ci95_problems"][1], -s["ci95_problems"][0]]
    return out


def rule_t(v: dict, arm: str, ei: str, name: str) -> dict:
    """The three quantities of rule T for one eps-greedy arm, on the seeds complete in the
    EI arm ``ei``, LogEI and ``arm``: lead = EI minus arm, recovered = EI minus LogEI,
    remaining = LogEI minus arm, so that lead = recovered + remaining."""
    out = {}
    for g, probs in GROUPS.items():
        lead, rec, rem, n = [], [], [], []
        for p in probs:
            m = v[ei][p]["ok"] & v["LogEI"][p]["ok"] & v[arm][p]["ok"]
            le, ll, la = (e15.lr(v[k][p], T_FULL)[m] for k in (ei, "LogEI", arm))
            lead.append(le - la)
            rec.append(le - ll)
            rem.append(ll - la)
            n.append(int(m.sum()))
        tag = e15._tag("r4", "ruleT", name, arm, g)
        res = {"lead": e15.summarize(lead, tag, (1,)), "recovered": e15.summarize(rec, tag, (2,)),
               "remaining": e15.summarize(rem, tag, (3,)), "n_common_seeds": n}
        res["additive_gap"] = float(res["lead"]["diff"] - res["recovered"]["diff"]
                                    - res["remaining"]["diff"])
        out[g] = res
    return out


def word_t(word_g: str, word_l: str, remaining: dict) -> str:
    if word_g != "ahead":
        return "no lead"
    if word_l != "both":
        return "none"
    return "part" if remaining["ci95"][0] > 0 else "all"


def mc_study(dp: np.ndarray, n_rep: int = 200, big: int = 2_000_000) -> dict:
    """Monte Carlo error of a 95% percentile interval over problems with 10,000 resamples:
    the interval from a much larger number of resamples, and the spread of its two ends over
    independent generators. Diagnostic for the cross-check only."""
    rng = np.random.default_rng([e15.BOOT_SEED, 4, len(dp)])
    k = len(dp)
    acc = []
    for _ in range(big // 100_000):
        acc.append(dp[rng.integers(0, k, size=(100_000, k))].mean(axis=1))
    lo, hi = np.percentile(np.concatenate(acc), [2.5, 97.5])
    ends = np.array([np.percentile(dp[rng.integers(0, k, size=(e15.B, k))].mean(axis=1),
                                   [2.5, 97.5]) for _ in range(n_rep)])
    return {"interval_large_B": [float(lo), float(hi)], "large_B": big,
            "ends_sd_at_B10000": [float(ends[:, 0].std()), float(ends[:, 1].std())],
            "ends_range_at_B10000": [[float(ends[:, 0].min()), float(ends[:, 0].max())],
                                     [float(ends[:, 1].min()), float(ends[:, 1].max())]],
            "n_repetitions": n_rep}


# ----------------------------------------------------------------------------
# A8: the probe record
# ----------------------------------------------------------------------------
def probe_shares(cell_paths: list[Path]) -> dict:
    """Pooled over the complete cells: share of iterations at which the acquisition value is
    exactly zero at all raw samples (frac_acqf_zero == 1) and the share at which no raw
    sample has a non-zero gradient (frac_nonzero_grad == 0); whole run, first 50 iterations,
    last 100 iterations."""
    z = {"all": [0, 0], "first": [0, 0], "last": [0, 0]}
    g = {"all": [0, 0], "first": [0, 0], "last": [0, 0]}
    n_cells = 0
    for path in cell_paths:
        probe = load_probe(path)
        if probe is None:
            continue
        n_cells += 1
        zz = np.array([e["candidate_pool"]["frac_acqf_zero"] == 1 for e in probe])
        gg = np.array([e["candidate_pool"]["frac_nonzero_grad"] == 0 for e in probe])
        for key, sl in (("all", slice(None)), ("first", slice(0, PROBE_FIRST)),
                        ("last", slice(-PROBE_LAST, None))):
            z[key][0] += int(zz[sl].sum())
            z[key][1] += int(zz[sl].size)
            g[key][0] += int(gg[sl].sum())
            g[key][1] += int(gg[sl].size)
    share = lambda d: {k: (v[0] / v[1] if v[1] else None) for k, v in d.items()}  # noqa: E731
    return {"n_cells": n_cells, "n_iterations": z["all"][1], "all_zero": share(z),
            "no_gradient": share(g),
            "counts_all_zero": {k: v[0] for k, v in z.items()},
            "counts_no_gradient": {k: v[0] for k, v in g.items()}}


def a8_probe() -> dict:
    src = {"EI": {"inferred": RESULTS / "exp_08_matrix", "fixed": e15.MATRIX / "J1a"},
           "LogEI": {"inferred": RESULTS / "exp_08_matrix", "fixed": e15.MATRIX / "J1b"}}
    out = {}
    for arm, by_noise in src.items():
        out[arm] = {}
        for noise, d in by_noise.items():
            out[arm][noise] = {
                p: probe_shares([d / f"{p}__{arm}__s{s:02d}.json" for s in range(N_SEEDS)])
                for p in TEN}
    return out


def a8_fallback(j4: dict) -> dict:
    out = {"recorded": all(fb.get("recorded") for p in TEN for fb in j4[p]["fallback"]),
           "per_problem": {}}
    if not out["recorded"]:
        return out
    for p in TEN:
        c = j4[p]
        cnt = {"all": [0, 0], "first": [0, 0], "last": [0, 0]}
        n_cells = n_with = 0
        for s in range(N_SEEDS):
            if not c["ok"][s]:
                continue
            n_cells += 1
            n0 = c["n_init"][s]
            its = np.array(sorted(set(c["fallback"][s]["n_obs"])), dtype=int) - n0
            n_iter = T_FULL - n0
            n_with += int(len(its) > 0)
            cnt["all"][0] += int(len(its))
            cnt["all"][1] += n_iter
            cnt["first"][0] += int((its < PROBE_FIRST).sum())
            cnt["first"][1] += min(PROBE_FIRST, n_iter)
            cnt["last"][0] += int((its >= n_iter - PROBE_LAST).sum())
            cnt["last"][1] += min(PROBE_LAST, n_iter)
        out["per_problem"][p] = {"n_cells": n_cells, "n_cells_with_fallback": n_with,
                                 "n_iterations": cnt["all"][1],
                                 "share": {k: v[0] / v[1] for k, v in cnt.items()},
                                 "counts": {k: v[0] for k, v in cnt.items()}}
    return out


# ----------------------------------------------------------------------------
# Cross-check against the numbers listed as already seen
# ----------------------------------------------------------------------------
def crosscheck(reported: dict, probe: dict) -> dict:
    """Compare the numbers the protocol lists as already seen with the values this analysis
    reports. ``reported[name]`` holds ``groups`` and ``per_problem`` of one contrast."""
    rows, worst_point, worst_end = [], 0.0, 0.0
    studies = {}
    for name, c in reported.items():
        for g, seen in SEEN[name].items():
            s = c["groups"][g]
            mine = [s["diff"], *s["ci95"]] + (list(s["ci95_problems"]) if len(seen) == 5 else [])
            dev = [abs(a - b) for a, b in zip(mine, seen, strict=True)]
            ok = dev[0] <= POINT_TOL and all(d <= END_TOL for d in dev[1:])
            worst_point = max(worst_point, dev[0])
            worst_end = max(worst_end, *dev[1:])
            kinds = ["point", "seed_lower", "seed_upper", "problems_lower", "problems_upper"]
            outside = [k for k, d, tol in zip(kinds, dev, [POINT_TOL] + [END_TOL] * 4, strict=False)
                       if d > tol]
            rows.append({"quantity": name, "group": g, "seen": list(seen), "recomputed": mine,
                         "abs_deviation": dev, "within_tolerance": bool(ok), "outside": outside})
            if len(seen) == 5:
                dp = np.array([c["per_problem"][p]["diff"] for p in TEN])
                st = mc_study(dp)
                # Distance of the listed ends and of the reported ends from the interval with
                # many resamples, in units of the Monte Carlo SD of an end at 10,000 resamples.
                st["seen_minus_large_B"] = [seen[3 + i] - st["interval_large_B"][i] for i in (0, 1)]
                st["reported_minus_large_B"] = [mine[3 + i] - st["interval_large_B"][i]
                                                for i in (0, 1)]
                studies[name] = st
        if name in SEEN_PER_PROBLEM:
            for p, seen_v in SEEN_PER_PROBLEM[name].items():
                mine_v = c["per_problem"][p]["diff"]
                dev = abs(mine_v - seen_v)
                worst_point = max(worst_point, dev)
                rows.append({"quantity": name, "group": p, "seen": [seen_v], "recomputed": [mine_v],
                             "abs_deviation": [dev], "within_tolerance": bool(dev <= POINT_TOL)})
    probe_rows = []
    for p in TEN:
        mine = (probe["EI"]["inferred"][p]["all_zero"]["all"],
                probe["EI"]["fixed"][p]["all_zero"]["all"],
                probe["EI"]["fixed"][p]["all_zero"]["first"],
                probe["EI"]["fixed"][p]["all_zero"]["last"])
        if p in SEEN_PROBE:
            dev = [abs(a - b) for a, b in zip(mine, SEEN_PROBE[p], strict=True)]
            ok = all(d <= POINT_TOL for d in dev)
            seen = list(SEEN_PROBE[p])
        else:
            dev = [max(0.0, a - b) for a, b in zip(mine, SEEN_PROBE_OTHERS, strict=True)]
            ok = all(a <= b + 5e-4 for a, b in zip(mine, SEEN_PROBE_OTHERS, strict=True))
            seen = ["at most", *SEEN_PROBE_OTHERS]
        probe_rows.append({"problem": p, "seen": seen, "recomputed": list(mine),
                           "abs_deviation": dev, "within_tolerance": bool(ok)})
    bad = [r for r in rows if not r["within_tolerance"]] + \
          [r for r in probe_rows if not r["within_tolerance"]]
    only_problem_ends = all(set(r.get("outside", ["other"])) <= {"problems_lower", "problems_upper"}
                            for r in bad)
    return {"tolerance": {"point": POINT_TOL, "interval_end": END_TOL},
            "rows": rows, "probe_rows": probe_rows, "n_checked": len(rows) + len(probe_rows),
            "n_outside_tolerance": len(bad), "outside_tolerance": bad,
            "largest_point_deviation": worst_point, "largest_interval_end_deviation": worst_end,
            "monte_carlo_study_of_problem_intervals": studies,
            "outside_only_in_ends_of_the_interval_over_problems": bool(bad and only_problem_ends),
            "all_within_tolerance": not bad}


def selfcheck_r3(F: dict, S0: dict, R3: dict) -> dict:
    """The loaders and the bootstrap reproduce round-3 values bit for bit when called with
    the round-3 tags: LogEI minus EI with fixed and with inferred noise (R6)."""
    out = {}
    for vn, v in (("S1", F), ("S0", S0)):
        for g, probs in GROUPS.items():
            s = e15.summarize([e15.d_arms(v, "LogEI", "EI", p, T_FULL) for p in probs],
                              e15._tag("r6", vn, g))
            ref = R3["R6"][vn][g]
            out[f"R6|{vn}|{g}"] = bool(s["diff"] == ref["diff"] and s["ci95"] == ref["ci95"]
                                       and s.get("ci95_problems") == ref.get("ci95_problems"))
    out["all_equal"] = all(out.values())
    return out


# ----------------------------------------------------------------------------
# Analyses that need J4
# ----------------------------------------------------------------------------
def a6_their_runs(F: dict, S0: dict, J3: dict, their30: dict, their51: dict, R3: dict) -> dict:
    out = {"medians": {}, "ei_pairs": {}, "count40": {}}
    for p in TEN:
        out["medians"][p] = {"EIdef_fixed": e15.med_mad(F["EIdef"][p]),
                             "EIdef_inferred": e15.med_mad(J3["EIdefault"][p]),
                             "EI_fixed": R3["R1"][p]["EI"]["S1"], "EI_inferred": R3["R1"][p]["EI"]["S0"],
                             "their30": R3["R1"][p]["EI"]["their30"],
                             "their51": R3["R1"][p]["EI"]["their51"]}
    for ref_name, ref in (("their30", their30), ("their51", their51)):
        hi_list, lo_list = [], []
        for p in TEN:
            hi, lo = e15._far(e15.med_mad(F["EIdef"][p])["median"],
                              e15.med_mad(ref["EI"][p])["median"])
            if hi:
                hi_list.append(p)
            if lo:
                lo_list.append(p)
        fl = R3["R3"]["shared40"]["variants"]
        out["ei_pairs"][ref_name] = {
            "EIdef_fixed": {"ours_higher": len(hi_list), "theirs_higher": len(lo_list),
                            "ours_higher_problems": hi_list, "theirs_higher_problems": lo_list},
            "EI_fixed": {"ours_higher": sum(fl["S1"]["flags"][f"{p}|EI"][ref_name] for p in TEN),
                         "theirs_higher": sum(fl["S1"]["flags"][f"{p}|EI"][ref_name + "_reverse"]
                                              for p in TEN)},
            "EI_inferred": {"ours_higher": sum(fl["S0"]["flags"][f"{p}|EI"][ref_name] for p in TEN),
                            "theirs_higher": sum(fl["S0"]["flags"][f"{p}|EI"][ref_name + "_reverse"]
                                                 for p in TEN)}}
    per = {}
    for p in LOWD:
        a, b = F["EIdef"][p], their30["EI"][p]
        per[p] = float(e15.lr(a, T_FULL)[a["ok"]].mean() - e15.lr(b, T_FULL)[b["ok"]].mean())
    vals = np.array(list(per.values()))
    out["distance_lowd"] = {
        "EIdef_fixed": {"per_problem": per, "net": float(vals.mean()),
                        "mean_abs": float(np.abs(vals).mean()),
                        "n_below_their_runs": int((vals < 0).sum())},
        "EI_fixed": R3["R5"]["distance_to_their30"]["S1"]["EI"],
        "EI_inferred": R3["R5"]["distance_to_their30"]["S0"]["EI"]}
    # The round-3 count over the 40 shared pairs with EI (default rule) in place of EI (as run).
    vv = {"S0": {a: S0[a] for a in e15.ARMS_J1A}, "S1": {a: F[a] for a in e15.ARMS_J1A},
          "their30": their30, "their51": their51}
    vv["S0"]["EI"] = J3["EIdefault"]
    vv["S1"]["EI"] = F["EIdef"]
    c = e15.r3_counts(vv, ["S0", "S1"], e15.ARMS_J1A, TEN)
    r3c = R3["R3"]["shared40"]["variants"]
    out["count40"] = {
        "with_EIdef": {vn: {ref: {k: c["variants"][vn][ref][k] for k in ("ours_higher", "theirs_higher")}
                            for ref in ("their30", "their51")} for vn in ("S0", "S1")},
        "round3": {vn: {ref: {k: r3c[vn][ref][k] for k in ("ours_higher", "theirs_higher")}
                        for ref in ("their30", "their51")} for vn in ("S0", "S1")},
        "n_pairs": c["n_pairs"]}
    return out


def a7_measures(F: dict, R3: dict) -> dict:
    """The round-3 measures in which the fixed-noise EI arm enters, with EI (default rule) in
    its place, beside the round-3 values."""
    v = {a: F[a] for a in ("Exploit", "eps-RS", "eps-PF")}
    v["EI"] = F["EIdef"]
    eps = e15.EPS_ARMS
    m = {"M1_ale_250": e15.ale_counts(v, eps, "EI", 250),
         "M2_ale_50": e15.ale_counts(v, eps, "EI", 50),
         "M3_change_50_minus_250": {x: e15.change_adv(v, x, TEN, e15._tag("r4", "m3", x))
                                    for x in eps},
         "M3_terms": {x: e15.adv_terms(v, x, TEN, e15._tag("r4", "m3t", x)) for x in eps},
         "M4_s1_counts": {x: e15.s1_counts(v, x) for x in eps},
         "M5_exploit_vs_EI": {g: e15.summarize(
             [e15.d_arms(v, "EI", "Exploit", p, T_FULL) for p in probs], e15._tag("r4", "m5", g))
             for g, probs in GROUPS.items()}}
    r3m = R3["R5"]["measures"]
    return {"with_EIdef_fixed": m,
            "round3": {vn: r3m[vn] for vn in ("S0", "S1", "their30")}}


def rules(A: dict) -> dict:
    out = {"L": {}, "G": {}, "T": {}, "T_as_run": {}}
    for g in GROUPS:
        out["L"][g] = word3(A["A2"]["T250"]["groups"][g], "both", "as-run only", "reversed")
    out["L_T50"] = word3(A["A2"]["T50"]["groups"]["all10"], "both", "as-run only", "reversed")
    for arm in EPS_ARMS:
        out["G"][arm] = {
            "T250": {g: word3(A["A3"][arm]["T250"]["groups"][g], "ahead", "not separated", "behind")
                     for g in GROUPS},
            "T50": {g: word3(A["A3"][arm]["T50"]["groups"][g], "ahead", "not separated", "behind")
                    for g in GROUPS}}
        out["T"][arm] = {g: word_t(out["G"][arm]["T250"][g], out["L"][g],
                                   A["A5"][arm][g]["remaining"]) for g in GROUPS}
        # The as-run form: the same three cases with EI (as run) in place of EI (default rule).
        wl = {g: word3(A["as_run"]["LogEI_minus_EI"]["groups"][g], "both", "as-run only", "reversed")
              for g in GROUPS}
        wg = {g: word3(A["as_run"][f"{arm}_minus_EI"]["T250"]["groups"][g],
                       "ahead", "not separated", "behind") for g in GROUPS}
        out["T_as_run"][arm] = {g: word_t(wg[g], wl[g], A["A5_as_run"][arm][g]["remaining"])
                                for g in GROUPS}
    return out


def curves(cells: dict) -> dict:
    out = {}
    for p, c in cells.items():
        reg = np.maximum(c["reg"][c["ok"]], e15.EPS_LOG)
        out[p] = {k: [float(f"{x:.5g}") for x in np.percentile(reg, q, axis=0)]
                  for k, q in (("median", 50), ("q25", 25), ("q75", 75))}
    return out


def cell_summary(j4: dict) -> list:
    rows = []
    for p, c in j4.items():
        for s in range(N_SEEDS):
            h250 = c["hyper"][s].get("250", {})
            fb = c["fallback"][s]
            rows.append({
                "job": "J4", "problem": p, "arm": "EIdefault", "seed": s,
                "status": "complete" if c["ok"][s] else "failed",
                "n_evaluated": c["n_evaluated"][s], "n_failed_attempts": c["n_failed_attempts"][s],
                "jitter_max": c["jitter"][s]["max"], "jitter_n": c["jitter"][s]["n_warnings"],
                "regret": ({str(t): float(c["reg"][s, t - 1]) for t in e15.BUDGETS}
                           if c["ok"][s] else None),
                "noise_std_units_250": h250.get("noise_std_units"), "y_std_250": h250.get("y_std"),
                "n_fallback_iterations": (len(set(fb["n_obs"])) if fb.get("recorded") else None)})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--print", dest="do_print", action="store_true")
    args = ap.parse_args()

    e13 = e15._e13()
    optvals = e13._e9()._problem_optimal_values()
    with open(R3_JSON) as f:
        R3 = json.load(f)
    for j in ("J1a", "J1b", "J3"):
        if not e15.receipt_ok(j):
            sys.exit(f"round-3 receipt of {j} missing")
    have_j4 = receipt_ok()

    arms6 = ["Exploit", "EI", "eps-RS", "eps-PF", "LogEI", "UCB"]
    S0 = {a: e15.load_frozen(a, TEN, optvals) for a in arms6}
    F = {}
    F.update(e15.load_job("J1a", optvals))
    F.update(e15.load_job("J1b", optvals))
    J3 = e15.load_job("J3", optvals)
    their30, their51 = e15.load_their(optvals)

    A = {"meta": {
        "protocol": PROTOCOL, "J4_included": have_j4, "boot": {"B": e15.B, "seed": e15.BOOT_SEED},
        "eps_log": e15.EPS_LOG, "groups": GROUPS, "dims": e15.PROBLEMS,
        "labels": {"EI": "EI (as run), J1a", "EIdef": "EI (default rule), J4 with fixed noise, "
                   "J3 with inferred noise"},
        "note": "post hoc, descriptive, round 4, gradient-based; assigns no status"}}
    A["selfcheck_round3_values"] = selfcheck_r3(F, S0, R3)

    # A4: the other arms minus LogEI with fixed noise (round-3 cells only).
    A["A4"] = {arm: contrast_budgets(F, arm, F, "LogEI", f"a4:{arm}") for arm in OTHER_ARMS}
    # A8: the probe record (round-3 cells only).
    A["A8"] = {"probe": a8_probe()}
    # Round-3 quantities carried unchanged, and the as-run contrasts that round 3 did not hold.
    r3m = R3["R5"]["measures"]["S1"]["M3_terms"]
    A["carried_round3"] = {
        "LogEI_minus_EI_fixed": R3["R6"]["S1"], "LogEI_minus_EI_inferred": R3["R6"]["S0"],
        "EIdef_minus_EI_inferred": R3["J3"]["EIdefault_minus_EI"],
        "LogEI_minus_EIdef_inferred": R3["J3"]["LogEI_minus_EIdefault"],
        "arm_minus_EI_fixed_all10": {x: {t: turned(r3m[x][t]) for t in ("T250", "T50")}
                                     for x in e15.EPS_ARMS},
        "mean_log_regret": {"inferred": R3["R5"]["mean_log_regret"]["S0"],
                            "fixed": R3["R5"]["mean_log_regret"]["S1"]}}
    A["as_run"] = {"LogEI_minus_EI": {"groups": R3["R6"]["S1"],
                                      "per_problem": contrast(F, "LogEI", F, "EI", "asrun:logei",
                                                              T_FULL)["per_problem"]}}
    for arm in OTHER_ARMS:
        A["as_run"][f"{arm}_minus_EI"] = contrast_budgets(F, arm, F, "EI", f"asrun:{arm}")
    # Where round 3 holds an as-run contrast, its value is the one reported (sign turned so
    # that negative means the arm is better): EI minus the eps-greedy arms over the ten
    # problems at both budgets (M3 terms) and EI minus Exploit by group at T = 250 (M5).
    for x in e15.EPS_ARMS:
        for t in ("T250", "T50"):
            A["as_run"][f"{x}_minus_EI"][t]["groups"]["all10"] = {
                **turned(r3m[x][t]), "source": "round 3, M3 terms, sign turned"}
    r3m5 = R3["R5"]["measures"]["S1"]["M5_exploit_vs_EI"]
    for g in GROUPS:
        A["as_run"]["Exploit_minus_EI"]["T250"]["groups"][g] = {
            **turned(r3m5[g]), "source": "round 3, M5, sign turned"}
    A["A5_as_run"] = {arm: rule_t(F, arm, "EI", "asrun") for arm in EPS_ARMS}
    A["crosscheck"] = crosscheck({
        "LogEI_minus_EI": A["as_run"]["LogEI_minus_EI"],
        "eps-PF_minus_LogEI": A["A4"]["eps-PF"]["T250"],
        "eps-RS_minus_LogEI": A["A4"]["eps-RS"]["T250"],
        "eps-PF_minus_EI": A["as_run"]["eps-PF_minus_EI"]["T250"],
        "eps-RS_minus_EI": A["as_run"]["eps-RS_minus_EI"]["T250"],
        "UCB_minus_LogEI": A["A4"]["UCB"]["T250"]}, A["A8"]["probe"])

    if have_j4:
        j4 = load_j4(optvals)
        F["EIdef"] = j4
        Idef = {"EIdef": J3["EIdefault"]}
        with open(RECEIPT) as f:
            g = json.load(f)
        n_failed = int(g["a_file_count"]["n_failed"])
        A["meta"]["J4"] = {
            "n_complete": g["a_file_count"]["n_complete"], "n_failed": n_failed,
            "failed_by_problem": g["f_failures_and_jitter"]["failed_by_problem"],
            "more_than_15_failed": bool(n_failed > 15),
            "n_cells_with_one_retry": g["f_failures_and_jitter"]["n_cells_with_one_retry"],
            "n_cells_with_jitter": g["f_failures_and_jitter"]["n_cells_with_jitter"],
            "largest_jitter": g["f_failures_and_jitter"]["largest_jitter"],
            "n_negative_clips": g["e_negative_clips"]["n_negative_clips"],
            "fallback_recording": g["d_versions_and_records"]["fallback_recording"],
            "failed_attempts_by_error_type": {},
            "pairs_dropped_note": "a seed failed in either arm is dropped from that pair"}
        for p in TEN:
            for errs in j4[p]["errors"]:
                for e in errs:
                    d = A["meta"]["J4"]["failed_attempts_by_error_type"]
                    d[e] = d.get(e, 0) + 1
        # A1
        A["A1"] = {"EIdef_minus_EI_fixed": contrast_budgets(F, "EIdef", F, "EI", "a1:fixed"),
                   "EIdef_minus_EI_inferred_T50": contrast(Idef, "EIdef", S0, "EI", "a1:inferred", 50),
                   "EIdef_minus_EI_inferred_T250_round3": R3["J3"]["EIdefault_minus_EI"],
                   "EIdef_minus_EI_inferred_T250_per_problem": {
                       p: R3["J3"]["per_problem"][p]["EIdefault_minus_EI"] for p in TEN},
                   "J4_minus_J3": contrast_budgets(F, "EIdef", Idef, "EIdef", "a1:j4j3")}
        # A2
        A["A2"] = contrast_budgets(F, "LogEI", F, "EIdef", "a2")
        # A3
        A["A3"] = {arm: contrast_budgets(F, arm, F, "EIdef", f"a3:{arm}") for arm in OTHER_ARMS}
        # A5
        A["A5"] = {arm: rule_t(F, arm, "EIdef", "default") for arm in EPS_ARMS}
        # A6, A7
        A["A6"] = a6_their_runs(F, S0, J3, their30, their51, R3)
        A["A7"] = a7_measures(F, R3)
        # A8, EI (default rule)
        A["A8"]["fallback"] = a8_fallback(j4)
        # Mean log regret by arm (complete cells of each column), for the table of Section 6.5.
        ml = {"inferred": dict(R3["R5"]["mean_log_regret"]["S0"]),
              "fixed": dict(R3["R5"]["mean_log_regret"]["S1"])}
        ml["inferred"]["EIdef"] = {gk: e15.mean_log(J3, "EIdefault", probs)
                                   for gk, probs in GROUPS.items()}
        ml["fixed"]["EIdef"] = {gk: e15.mean_log(F, "EIdef", probs) for gk, probs in GROUPS.items()}
        A["mean_log_regret"] = ml
        A["mean_log_regret_per_problem"] = {
            "EIdef_fixed": {p: e15.mean_log(F, "EIdef", [p]) for p in TEN},
            "EIdef_inferred": {p: e15.mean_log(J3, "EIdefault", [p]) for p in TEN}}
        A["rules"] = rules(A)
        with open(OUT_CURVES, "w") as f:
            json.dump({"meta": {"job": "J4", "arm": "EIdefault", "surrogate": "S1"},
                       "J4": {"EIdefault": curves(j4)}}, f)
        with open(OUT_SUMMARY, "w") as f:
            json.dump({"meta": {"protocol": PROTOCOL,
                                "regret": "reference optimum minus best value so far, clipped at 0"},
                       "cells": cell_summary(j4)}, f)

    with open(OUT_JSON, "w") as f:
        json.dump(A, f, indent=1)
    cc = A["crosscheck"]
    print(f"wrote {OUT_JSON.name}; J4 included: {have_j4}; round-3 values reproduced: "
          f"{A['selfcheck_round3_values']['all_equal']}; cross-check: {cc['n_checked']} numbers, "
          f"{cc['n_outside_tolerance']} outside tolerance")
    if args.do_print and have_j4:
        r = A["rules"]
        print("  rule L:", r["L"], "| rule G (T=250):", {a: r["G"][a]["T250"] for a in EPS_ARMS},
              "| rule G (T=50, ten problems):", {a: r["G"][a]["T50"]["all10"] for a in EPS_ARMS},
              "| rule T:", r["T"], "| failed cells:", A["meta"]["J4"]["n_failed"])


if __name__ == "__main__":
    main()
