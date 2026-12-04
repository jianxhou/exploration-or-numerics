"""exp_15 round-3 analysis (docs/posthoc_protocol_r3.md, Part 2).

Post hoc, descriptive, labelled round 3. Assigns no status and changes no number of
rounds 1 and 2. The protocol (Part 1 tag exp15-protocol-part1, Part 2 tag
exp15-protocol-part2) was committed before any exp_15 result was read.

Variants on the gradient-based code path:
  S0  inferred noise  -> the frozen cells of results/exp_08_matrix
  S1  fixed noise     -> results/exp_15_matrix/J1a (Exploit, EI, eps-RS, eps-PF), J1b (LogEI, UCB)
  S2  their settings  -> results/exp_15_matrix/J2 (Exploit, EI, eps-RS; six problems, d <= 2)
  J3  EI with BoTorch's default restart seeding on S0
  J0  S0 control re-run; used for the hyperparameter record only (R7)

A job enters only with a passed gate receipt in results/exp_15_gates_<job>.json
(J0 also needs results/exp_15_gates_J0_control.json). Failed cells are excluded pairwise.

Outputs: results/exp_15_analysis.json, results/exp_15_curves.json, results/exp_15_summary.json.
Usage:  python experiments/exp_15_analysis.py [--print]     (prints counts and outcome words only)
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).parent.parent
# EXP15_RESULTS_DIR points a dry run at a scratch copy of results/; unset in every real run.
RESULTS = Path(os.environ.get("EXP15_RESULTS_DIR", PROJECT_ROOT / "results"))
MATRIX = RESULTS / "exp_15_matrix"
OUT_JSON = RESULTS / "exp_15_analysis.json"
OUT_CURVES = RESULTS / "exp_15_curves.json"
OUT_SUMMARY = RESULTS / "exp_15_summary.json"
PILOT_SUMMARY = RESULTS / "exp_15_pilot_summary.json"
PROTOCOL = "docs/posthoc_protocol_r3.md (tags exp15-protocol-part1, exp15-protocol-part2)"

T_FULL = 250
N_SEEDS = 30
EPS_LOG = 1e-12
ALPHA = 0.05
B = 10_000
BOOT_SEED = 20261129
BUDGETS = [50, 100, 150, 250]
SNAPSHOTS = ["50", "100", "250"]

PROBLEMS = {"WangFreitas": 1, "BraninForrester": 2, "Branin": 2, "Cosines": 2,
            "GoldsteinPriceLog": 2, "SixHumpCamelLog": 2, "Hartmann6Log": 6,
            "GSobolLog": 10, "RosenbrockLog": 10, "StyblinskiTangLog": 10}
TEN = list(PROBLEMS)
LOWD = [p for p in TEN if PROBLEMS[p] <= 2]
HIGHD = [p for p in TEN if PROBLEMS[p] >= 6]
GROUPS = {"all10": TEN, "lowd": LOWD, "highd": HIGHD}

ARMS_J1A = ["Exploit", "EI", "eps-RS", "eps-PF"]
ARMS_J1B = ["LogEI", "UCB"]
ARMS_J2 = ["Exploit", "EI", "eps-RS"]
PLANNED5 = ["EI", "LogEI", "UCB", "Exploit", "eps-PF"]
EPS_ARMS = ["eps-RS", "eps-PF"]
# This study's gradient-based arm -> key of their published method in e13.load_death_runs.
THEIR_KEY = {"Exploit": "Exploit", "EI": "EI", "eps-RS": "eps-RS", "eps-PF": "eps-PF-exact"}
JOB_ARMS = {"J0": ["Exploit", "EI"], "J1a": ARMS_J1A, "J1b": ARMS_J1B, "J2": ARMS_J2,
            "J3": ["EIdefault"]}
JOB_PROBLEMS = {"J0": ["Branin", "GoldsteinPriceLog"], "J1a": TEN, "J1b": TEN, "J2": LOWD,
                "J3": TEN}

# The reviewer's stall table (protocol Part 1, disclosure item 3). Columns: index of best
# observation, NN distance within last 50, distance of last 50 from best, best y minus
# median y of last 50. Used only to compare definitions, never printed in the paper.
REVIEWER_ROWS = {
    ("Branin", "Exploit"): (95, 3.25e-05, 9.44e-03, 1.10e-03),
    ("Branin", "EI"): (162, 1.65e-01, 6.31e+00, 5.08e-01),
    ("Branin", "eps-RS"): (137, 2.55e-04, 5.37e-02, 2.61e-03),
    ("BraninForrester", "Exploit"): (102, 7.51e-05, 2.57e-02, 4.75e-03),
    ("BraninForrester", "EI"): (192, 1.82e-01, 1.06e+00, 1.25e+00),
    ("BraninForrester", "eps-RS"): (176, 2.52e-04, 5.85e-02, 6.31e-03),
}


def _e13():
    sys.path.insert(0, str(PROJECT_ROOT / "experiments"))
    import exp_13_analysis as e13
    return e13


def _tag(*names: str) -> int:
    import hashlib
    return int.from_bytes(hashlib.blake2b("|".join(names).encode(), digest_size=4).digest(), "big")


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def receipt_ok(job: str) -> bool:
    path = RESULTS / f"exp_15_gates_{job}.json"
    if not path.exists():
        return False
    with open(path) as f:
        g = json.load(f)
    ok = bool(g.get("passed")) and g.get("job") == job
    if job == "J0":
        cpath = RESULTS / "exp_15_gates_J0_control.json"
        if not cpath.exists():
            return False
        with open(cpath) as f:
            ok = ok and bool(json.load(f).get("passed"))
    return ok


def _cell(reg: np.ndarray, ok: np.ndarray, **extra) -> dict:
    return {"reg": reg, "ok": ok, **extra}


def load_frozen(arm: str, problems: list[str], optvals: dict, with_xy: bool = False) -> dict:
    """S0: frozen gradient-based cells of exp_08 (all complete)."""
    out = {}
    for p in problems:
        reg = np.empty((N_SEEDS, T_FULL))
        xs, ys, n_clip = [], [], 0
        for s in range(N_SEEDS):
            with open(RESULTS / "exp_08_matrix" / f"{p}__{arm}__s{s:02d}.json") as f:
                r = json.load(f)
            y = np.asarray(r["y"], dtype=np.float64)
            raw = optvals[p] - np.maximum.accumulate(y)
            n_clip += int(raw[-1] < 0)
            reg[s] = np.maximum(raw, 0.0)
            if with_xy:
                xs.append(np.asarray(r["x"], dtype=np.float64))
                ys.append(y)
        out[p] = _cell(reg, np.ones(N_SEEDS, dtype=bool), n_clip=n_clip,
                       x=xs if with_xy else None, y=ys if with_xy else None)
    return out


def load_job(job: str, optvals: dict, with_xy_for: list[str] | None = None) -> dict:
    """V[arm][problem] for one exp_15 job. Failed cells: NaN rows, ok = False."""
    with_xy_for = with_xy_for or []
    out = {}
    for arm in JOB_ARMS[job]:
        out[arm] = {}
        for p in JOB_PROBLEMS[job]:
            reg = np.full((N_SEEDS, T_FULL), np.nan)
            ok = np.zeros(N_SEEDS, dtype=bool)
            xs, ys, hyper, jit, n_eval, retries, errs = [], [], [], [], [], [], []
            n_clip = 0
            keep_xy = p in with_xy_for
            for s in range(N_SEEDS):
                with open(MATRIX / job / f"{p}__{arm}__s{s:02d}.json") as f:
                    r = json.load(f)
                y = np.asarray(r["y"], dtype=np.float64)
                hyper.append(r["hyper"])
                jit.append(r["jitter"])
                n_eval.append(int(r["n_evaluated"]))
                retries.append(len(r["failures"]))
                errs.append([f["error_type"] for f in r["failures"]])
                if r["status"] == "complete":
                    raw = optvals[p] - np.maximum.accumulate(y)
                    n_clip += int(raw[-1] < 0)
                    reg[s] = np.maximum(raw, 0.0)
                    ok[s] = True
                xs.append(np.asarray(r["x"], dtype=np.float64) if keep_xy else None)
                ys.append(y if keep_xy else None)
            out[arm][p] = _cell(reg, ok, n_clip=n_clip, x=xs, y=ys, hyper=hyper, jitter=jit,
                                n_evaluated=n_eval, n_failed_attempts=retries, errors=errs)
    return out


def load_their(optvals: dict) -> tuple[dict, dict]:
    """Their published runs under this study's regret definition: runs 1-30 and all 51."""
    e13 = _e13()
    merged = dict(optvals)
    H, _ = e13.load_death_runs(merged)
    v30, v51 = {}, {}
    for arm, key in THEIR_KEY.items():
        v30[arm] = {p: _cell(H[key][p][:N_SEEDS], np.ones(N_SEEDS, dtype=bool)) for p in TEN}
        v51[arm] = {p: _cell(H[key][p], np.ones(51, dtype=bool)) for p in TEN}
    return v30, v51


# ----------------------------------------------------------------------------
# Primitives (generic in the number of pairs per problem)
# ----------------------------------------------------------------------------
def lr(cell: dict, t: int) -> np.ndarray:
    return np.log(cell["reg"][:, t - 1] + EPS_LOG)


def d_variants(va: dict, vb: dict, arm: str, p: str, t: int) -> np.ndarray:
    """Per-seed log regret of variant a minus variant b, same arm, pairs with both complete."""
    m = va[arm][p]["ok"] & vb[arm][p]["ok"]
    return lr(va[arm][p], t)[m] - lr(vb[arm][p], t)[m]


def d_arms(v: dict, x: str, y: str, p: str, t: int, vy: dict | None = None) -> np.ndarray:
    """Per-seed log regret of arm x minus arm y (y may come from another variant)."""
    vy = v if vy is None else vy
    m = v[x][p]["ok"] & vy[y][p]["ok"]
    return lr(v[x][p], t)[m] - lr(vy[y][p], t)[m]


def summarize(dlist: list[np.ndarray], tag: int, extra: tuple = ()) -> dict:
    """Mean over problems of the per-problem mean difference, with the seed-level and the
    problem-level 95% percentile bootstrap interval (10,000 resamples each)."""
    point = float(np.mean([d.mean() for d in dlist]))
    rng = np.random.default_rng([BOOT_SEED, tag, *extra])
    acc = np.zeros(B)
    for d in dlist:
        n = len(d)
        acc += d[rng.integers(0, n, size=(B, n))].mean(axis=1)
    acc /= len(dlist)
    lo, hi = np.percentile(acc, [2.5, 97.5])
    out = {"diff": point, "ci95": [float(lo), float(hi)],
           "excludes_zero": bool(lo > 0 or hi < 0), "n_pairs": [int(len(d)) for d in dlist]}
    if len(dlist) > 1:
        dp = np.array([d.mean() for d in dlist])
        rng2 = np.random.default_rng([BOOT_SEED, tag, *extra, 99])
        bp = dp[rng2.integers(0, len(dp), size=(B, len(dp)))].mean(axis=1)
        plo, phi = np.percentile(bp, [2.5, 97.5])
        out["ci95_problems"] = [float(plo), float(phi)]
        out["problems_excludes_zero"] = bool(plo > 0 or phi < 0)
    return out


def med_mad(cell: dict, t: int = T_FULL) -> dict:
    x = cell["reg"][cell["ok"], t - 1]
    med = float(np.median(x))
    return {"median": med, "mad": float(np.median(np.abs(x - med))), "n": int(len(x))}


def mean_log(v: dict, arm: str, group: list[str], t: int = T_FULL) -> float:
    return float(np.mean([lr(v[arm][p], t)[v[arm][p]["ok"]].mean() for p in group]))


def ale_counts(v: dict, xs: list[str], y: str, t: int) -> dict:
    """Round-2 relation 'x at least as effective as y' per problem; Holm over xs."""
    e13 = _e13()
    counts = {x: 0 for x in xs}
    per_problem = {}
    for p in TEN:
        raw, meds = [], []
        for x in xs:
            m = v[x][p]["ok"] & v[y][p]["ok"]
            a = v[x][p]["reg"][m, t - 1]
            b = v[y][p]["reg"][m, t - 1]
            raw.append(e13._wilcoxon(b, a, "less", 1.0))
            meds.append((float(np.median(a)), float(np.median(b)), int(m.sum())))
        adj = e13._holm(raw)
        per_problem[p] = {}
        for x, pa, (mx, my, n) in zip(xs, adj, meds, strict=True):
            ale = bool(mx < my or pa >= ALPHA)
            counts[x] += int(ale)
            per_problem[p][x] = {"median_x": mx, "median_y": my, "p_holm_y_better": pa,
                                 "at_least_as_effective": ale, "n_pairs": n}
    return {"counts_of_10": counts, "per_problem": per_problem, "family": f"{xs} against {y}"}


def change_adv(v: dict, x: str, group: list[str], tag: int, t0: int = 50, t1: int = T_FULL) -> dict:
    """Advantage of x over EI at t0 minus its advantage at t1 (round 2, D1)."""
    dlist = []
    for p in group:
        m = v[x][p]["ok"] & v["EI"][p]["ok"]
        c = ((lr(v["EI"][p], t0) - lr(v[x][p], t0)) - (lr(v["EI"][p], t1) - lr(v[x][p], t1)))[m]
        dlist.append(c)
    return summarize(dlist, tag, (t0, t1))


def adv_terms(v: dict, x: str, group: list[str], tag: int) -> dict:
    """Amendment R3-A2, item 2: the two terms of M3, EI minus arm x in mean log regret at
    T = 50 and at T = 250, with both intervals."""
    out = {}
    for t in (50, T_FULL):
        dlist = []
        for p in group:
            m = v[x][p]["ok"] & v["EI"][p]["ok"]
            dlist.append((lr(v["EI"][p], t) - lr(v[x][p], t))[m])
        out[f"T{t}"] = summarize(dlist, tag, (t,))
    return out


def distance_to_their_runs(V: dict, variants: list[str]) -> dict:
    """Amendment R3-A2, item 1: mean log regret of this study minus that of their runs 1 to
    30 on the six problems with d <= 2, per problem (complete cells of each column), with the
    difference of the group means (net) and the mean absolute per-problem difference."""
    out = {}
    for vn in variants:
        out[vn] = {}
        for arm in V[vn]:
            if arm not in V["their30"] or not all(p in V[vn][arm] for p in LOWD):
                continue
            per = {}
            for p in LOWD:
                a, b = V[vn][arm][p], V["their30"][arm][p]
                per[p] = float(lr(a, T_FULL)[a["ok"]].mean() - lr(b, T_FULL)[b["ok"]].mean())
            vals = np.array(list(per.values()))
            out[vn][arm] = {"per_problem": per, "net": float(vals.mean()),
                            "mean_abs": float(np.abs(vals).mean()),
                            "n_below_their_runs": int((vals < 0).sum())}
    return out


def s1_counts(v: dict, x: str) -> dict:
    """Round-2 S1 counts of arm x against EI: (a) EI higher median at 50; (b) log ratio of
    EI's median to the arm's smaller at 250 than at 50."""
    a_cnt = b_cnt = both = 0
    for p in TEN:
        m = v[x][p]["ok"] & v["EI"][p]["ok"]
        e50, e250 = (float(np.median(v["EI"][p]["reg"][m, t - 1])) for t in (50, 250))
        x50, x250 = (float(np.median(v[x][p]["reg"][m, t - 1])) for t in (50, 250))
        a = e50 > x50
        b = np.log((e250 + EPS_LOG) / (x250 + EPS_LOG)) < np.log((e50 + EPS_LOG) / (x50 + EPS_LOG))
        a_cnt += int(a)
        b_cnt += int(b)
        both += int(a and b)
    return {"n_a_of_10": a_cnt, "n_b_of_10": b_cnt, "n_both_of_10": both}


def stall_diag(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float]:
    """R4 for one run (x in raw input units, y maximised). Returns (i) the 1-based index of
    the first best observation, (ii) the median nearest-neighbour distance among the last
    50 points, (iii) the median distance of the last 50 points from the best point, (iv)
    best y minus the median y of the last 50 points."""
    t_star = int(np.argmax(y))
    last = x[-50:]
    dist = np.sqrt(((last[:, None, :] - last[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(dist, np.inf)
    nn = float(np.median(dist.min(axis=1)))
    from_best = float(np.median(np.sqrt(((last - x[t_star]) ** 2).sum(-1))))
    gap = float(y[t_star] - np.median(y[-50:]))
    return float(t_star + 1), nn, from_best, gap


# ----------------------------------------------------------------------------
# Analyses
# ----------------------------------------------------------------------------
def r1_medians(V: dict, avail: dict) -> dict:
    out = {}
    for p in TEN:
        out[p] = {}
        for arm in avail["S0"]:
            row = {"S0": med_mad(V["S0"][arm][p])}
            if arm in avail["S1"]:
                row["S1"] = med_mad(V["S1"][arm][p])
            if arm in avail["S2"] and p in LOWD:
                row["S2"] = med_mad(V["S2"][arm][p])
            if arm in THEIR_KEY:
                row["their51"] = med_mad(V["their51"][arm][p])
                row["their30"] = med_mad(V["their30"][arm][p])
            out[p][arm] = row
    return out


def r2_differences(va: dict, vb: dict, arms: list[str], problems: list[str], name: str) -> dict:
    """va minus vb (e.g. S1 minus S0) in log regret at T = 250."""
    out = {"per_problem": {}, "groups": {}, "counts": {}}
    for arm in arms:
        n_lower = n_below = n_above = 0
        out["per_problem"][arm] = {}
        for p in problems:
            d = d_variants(va, vb, arm, p, T_FULL)
            s = summarize([d], _tag(name, arm, p))
            m = va[arm][p]["ok"] & vb[arm][p]["ok"]
            med_a = float(np.median(va[arm][p]["reg"][m, -1]))
            med_b = float(np.median(vb[arm][p]["reg"][m, -1]))
            s.update({"median_a": med_a, "median_b": med_b, "a_median_lower": bool(med_a < med_b)})
            out["per_problem"][arm][p] = s
            n_lower += int(med_a < med_b)
            n_below += int(s["ci95"][1] < 0)
            n_above += int(s["ci95"][0] > 0)
        out["counts"][arm] = {"n_problems": len(problems), "n_median_lower": n_lower,
                              "n_interval_below_zero": n_below, "n_interval_above_zero": n_above}
        out["groups"][arm] = {}
        for g, probs in GROUPS.items():
            gp = [p for p in probs if p in problems]
            if gp:
                out["groups"][arm][g] = summarize(
                    [d_variants(va, vb, arm, p, T_FULL) for p in gp], _tag(name, arm, g))
    return out


def _far(ours: float, theirs: float) -> tuple[bool, bool]:
    return (ours > 10 * max(theirs, EPS_LOG), theirs > 10 * max(ours, EPS_LOG))


def r3_counts(V: dict, variants: list[str], arms: list[str], problems: list[str]) -> dict:
    out = {"n_pairs": len(arms) * len(problems),
           "n_pairs_lowd": len(arms) * len([p for p in problems if p in LOWD]), "variants": {}}
    for vn in variants:
        res = {"their30": {"ours_higher": 0, "theirs_higher": 0, "ours_higher_lowd": 0},
               "their51": {"ours_higher": 0, "theirs_higher": 0, "ours_higher_lowd": 0},
               "flags": {}}
        for arm in arms:
            for p in problems:
                ours = med_mad(V[vn][arm][p])["median"]
                fl = {}
                for ref in ("their30", "their51"):
                    hi, lo = _far(ours, med_mad(V[ref][arm][p])["median"])
                    res[ref]["ours_higher"] += int(hi)
                    res[ref]["theirs_higher"] += int(lo)
                    res[ref]["ours_higher_lowd"] += int(hi and p in LOWD)
                    fl[ref] = bool(hi)
                    fl[ref + "_reverse"] = bool(lo)
                res["flags"][f"{p}|{arm}"] = fl
        out["variants"][vn] = res
    return out


def exploit_fall(V: dict) -> dict:
    """K of the Gap rule: low-d problems on which Exploit's median falls tenfold or more."""
    rows, k = {}, 0
    for p in LOWD:
        m0 = med_mad(V["S0"]["Exploit"][p])["median"]
        m1 = med_mad(V["S1"]["Exploit"][p])["median"]
        fac = m0 / max(m1, EPS_LOG)
        rows[p] = {"median_S0": m0, "median_S1": m1, "factor": float(fac),
                   "falls_tenfold": bool(fac >= 10)}
        k += int(fac >= 10)
    return {"K": k, "per_problem": rows}


def r4_stall(V: dict, avail: dict) -> dict:
    out = {}
    for vn in ("S0", "S1", "S2"):
        out[vn] = {}
        for arm in avail[vn]:
            out[vn][arm] = {}
            for p in LOWD:
                c = V[vn][arm][p]
                vals = [stall_diag(c["x"][s], c["y"][s]) for s in range(N_SEEDS) if c["ok"][s]]
                a = np.asarray(vals)
                out[vn][arm][p] = {"n": int(len(vals)),
                                   "index_best": float(np.median(a[:, 0])),
                                   "nn_last50": float(np.median(a[:, 1])),
                                   "dist_last50_from_best": float(np.median(a[:, 2])),
                                   "best_minus_median_last50": float(np.median(a[:, 3]))}
    cmp_rows = {}
    for (p, arm), ref in REVIEWER_ROWS.items():
        mine = out["S0"][arm][p]
        got = (mine["index_best"], mine["nn_last50"], mine["dist_last50_from_best"],
               mine["best_minus_median_last50"])
        cmp_rows[f"{p}|{arm}"] = {"reviewer": list(ref), "here": list(got),
                                  "ratio_here_over_reviewer": [float(g / r) for g, r in
                                                               zip(got, ref, strict=True)]}
    ratios = np.array([r["ratio_here_over_reviewer"] for r in cmp_rows.values()])
    out["comparison_with_reviewer_rows"] = {
        "rows": cmp_rows, "max_abs_log10_ratio": float(np.abs(np.log10(ratios)).max()),
        "note": "the reviewer's definitions were not given; the protocol fixes those used here"}
    return out


def r5_measures(V: dict, variants: list[str]) -> dict:
    out = {"mean_log_regret": {}, "measures": {}}
    for vn in variants:
        out["mean_log_regret"][vn] = {
            arm: {g: mean_log(V[vn], arm, probs) for g, probs in GROUPS.items()}
            for arm in V[vn] if all(p in V[vn][arm] for p in TEN)}
        m = {"M1_ale_250": ale_counts(V[vn], EPS_ARMS, "EI", 250),
             "M2_ale_50": ale_counts(V[vn], EPS_ARMS, "EI", 50),
             "M3_change_50_minus_250": {x: change_adv(V[vn], x, TEN, _tag("m3", vn, x))
                                        for x in EPS_ARMS},
             "M3_terms": {x: adv_terms(V[vn], x, TEN, _tag("m3t", vn, x)) for x in EPS_ARMS},
             "M4_s1_counts": {x: s1_counts(V[vn], x) for x in EPS_ARMS},
             "M5_exploit_vs_EI": {g: summarize(
                 [d_arms(V[vn], "EI", "Exploit", p, T_FULL) for p in probs], _tag("m5", vn, g))
                 for g, probs in GROUPS.items()}}
        out["measures"][vn] = m
    return out


def exploit_detail(V: dict) -> dict:
    """Amendment R3-A1, item 4c: EI minus Exploit per problem with the seed interval, and
    the number of problems on which Exploit's median regret is below EI's."""
    out = {"per_problem": {}, "median_below_EI": {}}
    for vn in ("S0", "S1", "their30"):
        out["per_problem"][vn] = {
            p: summarize([d_arms(V[vn], "EI", "Exploit", p, T_FULL)], _tag("m5p", vn, p))
            for p in TEN}
        below = [p for p in TEN if med_mad(V[vn]["Exploit"][p])["median"]
                 < med_mad(V[vn]["EI"][p])["median"]]
        out["median_below_EI"][vn] = {
            "problems": below, "n_all10": len(below),
            "n_lowd": sum(p in LOWD for p in below), "n_highd": sum(p in HIGHD for p in below)}
    return out


def _direction(v0: float, v1: float, vt: float) -> str:
    a, b = abs(v1 - vt), abs(v0 - vt)
    if np.isclose(a, b, rtol=0, atol=1e-12):
        return "same"
    return "toward" if a < b else "away"


def claims_directions(r5: dict) -> dict:
    m0, m1, mt = (r5["measures"][k] for k in ("S0", "S1", "their30"))
    items = {}

    def add(key, f):
        v0, v1, vt = f(m0), f(m1), f(mt)
        items[key] = {"S0": v0, "S1": v1, "their30": vt, "direction": _direction(v0, v1, vt)}

    for x in EPS_ARMS:
        add(f"M1.{x}", lambda m, x=x: m["M1_ale_250"]["counts_of_10"][x])
        add(f"M2.{x}", lambda m, x=x: m["M2_ale_50"]["counts_of_10"][x])
        add(f"M3.{x}", lambda m, x=x: m["M3_change_50_minus_250"][x]["diff"])
        add(f"M4.{x}.a", lambda m, x=x: m["M4_s1_counts"][x]["n_a_of_10"])
        add(f"M4.{x}.b", lambda m, x=x: m["M4_s1_counts"][x]["n_b_of_10"])
    for g in ("lowd", "highd"):
        add(f"M5.{g}", lambda m, g=g: m["M5_exploit_vs_EI"][g]["diff"])
    n = {d: sum(1 for i in items.values() if i["direction"] == d)
         for d in ("toward", "away", "same")}
    return {"items": items, "n_items": len(items), "n_toward": n["toward"], "n_away": n["away"],
            "n_same": n["same"]}


def r7_hyper(V: dict, jobs: dict, bounds: dict) -> dict:
    def q(vals):
        a = np.asarray([v for v in vals if v is not None and np.isfinite(v)], dtype=np.float64)
        if a.size == 0:
            return None
        return {"median": float(np.median(a)), "q25": float(np.percentile(a, 25)),
                "q75": float(np.percentile(a, 75)), "mean": float(a.mean()), "n": int(a.size)}

    def collect(cells: dict, field):
        res = {}
        for arm, by_p in cells.items():
            res[arm] = {}
            for p, c in by_p.items():
                res[arm][p] = {}
                for t in SNAPSHOTS:
                    vals = []
                    for s in range(N_SEEDS):
                        h = c["hyper"][s].get(t)
                        if h is None or "error" in h:
                            continue
                        vals.append(field(h, p))
                    res[arm][p][t] = q(vals)
        return res

    def gm(h, _p):
        return float(np.exp(np.mean(np.log(h["lengthscale"]))))

    def s2_norm(h, p):
        side = bounds[p][1] - bounds[p][0]
        return float(h["lengthscale"][0] / np.exp(np.mean(np.log(side))))

    out = {}
    if "J0" in jobs:
        j0 = jobs["J0"]
        out["S0_noise_standardised"] = collect(j0, lambda h, _p: h["noise_std_units"])
        out["S0_noise_raw"] = collect(j0, lambda h, _p: h["noise_raw_units"])
        out["S0_noise_at_lower_bound_share"] = collect(
            j0, lambda h, _p: float(h["noise_std_units"] <= 1.01e-4))
        out["S0_lengthscale_geomean"] = collect(j0, gm)
        out["S0_y_std"] = collect(j0, lambda h, _p: h["y_std"])
    s1 = {a: c for j in ("J1a", "J1b") if j in jobs for a, c in jobs[j].items()}
    if s1:
        out["S1_noise_standardised"] = collect(s1, lambda h, _p: h["noise_std_units"])
        out["S1_lengthscale_geomean"] = collect(s1, gm)
        out["S1_y_std"] = collect(s1, lambda h, _p: h["y_std"])
    if "J2" in jobs:
        out["S2_lengthscale_normalised"] = collect(jobs["J2"], s2_norm)
        out["S2_lengthscale_raw"] = collect(jobs["J2"], lambda h, _p: h["lengthscale"][0])
        out["S2_outputscale"] = collect(jobs["J2"], lambda h, _p: h["outputscale"])
        out["S2_n_restarts_ok"] = collect(jobs["J2"], lambda h, _p: h["n_restarts_ok"])
    return out


def j3_seeding(V: dict) -> dict:
    vd = {"EIdefault": V["J3"]["EIdefault"], "EI": V["S0"]["EI"], "LogEI": V["S0"]["LogEI"]}
    out = {"EIdefault_minus_EI": {}, "LogEI_minus_EIdefault": {}, "per_problem": {}}
    for g, probs in GROUPS.items():
        out["EIdefault_minus_EI"][g] = summarize(
            [d_arms(vd, "EIdefault", "EI", p, T_FULL) for p in probs], _tag("j3", "ei", g))
        out["LogEI_minus_EIdefault"][g] = summarize(
            [d_arms(vd, "LogEI", "EIdefault", p, T_FULL) for p in probs], _tag("j3", "logei", g))
    for p in TEN:
        out["per_problem"][p] = {
            "EIdefault_minus_EI": summarize([d_arms(vd, "EIdefault", "EI", p, T_FULL)],
                                            _tag("j3", "ei", p)),
            "LogEI_minus_EIdefault": summarize([d_arms(vd, "LogEI", "EIdefault", p, T_FULL)],
                                               _tag("j3", "logei", p)),
            "median_EIdefault": med_mad(vd["EIdefault"][p]),
            "median_EI": med_mad(vd["EI"][p])}
    a = out["EIdefault_minus_EI"]["all10"]
    out["outcome_EI"] = ("excludes_zero_lower" if a["ci95"][1] < 0 else
                         "excludes_zero_higher" if a["ci95"][0] > 0 else "includes_zero")
    b = out["LogEI_minus_EIdefault"]["all10"]
    out["outcome_LogEI"] = "logei_lower" if b["ci95"][1] < 0 else "no_logei_advantage"
    return out


def framing(A: dict, V: dict, avail: dict) -> dict:
    out = {}
    r3 = A["R3"]["shared40"]["variants"]
    n0 = r3["S0"]["their30"]["ours_higher"]
    n1 = r3["S1"]["their30"]["ours_higher"]
    k = A["R3"]["exploit_fall"]["K"]
    if n0 < 4:
        word, cond_a = "not_applicable", None
    else:
        cond_a = bool(n1 <= n0 / 2)
        cond_b = bool(k >= 4)
        word = "most" if (cond_a and cond_b) else "not" if (not cond_a and not cond_b) else "part"
    out["gap"] = {"N0": n0, "N1": n1, "K": k, "condition_A": cond_a,
                  "condition_B": bool(k >= 4), "word": word}

    arms_o1 = [a for a in PLANNED5 if a in avail["S1"]]
    interim = len(arms_o1) < len(PLANNED5)
    if interim:
        arms_o1 = [a for a in ARMS_J1A if a in avail["S1"]]
    ml0 = {a: mean_log(V["S0"], a, TEN) for a in arms_o1}
    ml1 = {a: mean_log(V["S1"], a, TEN) for a in arms_o1}
    worst0, worst1 = max(ml0, key=ml0.get), max(ml1, key=ml1.get)
    m5_0 = A["R5"]["measures"]["S0"]["M5_exploit_vs_EI"]["lowd"]
    m5_1 = A["R5"]["measures"]["S1"]["M5_exploit_vs_EI"]["lowd"]
    o1_changed = bool((worst0 == "Exploit") != (worst1 == "Exploit"))
    o2_changed = bool(np.sign(m5_0["diff"]) != np.sign(m5_1["diff"]))
    out["ordering"] = {"arms_compared": arms_o1, "interim": interim,
                       "mean_log_regret_S0": ml0, "mean_log_regret_S1": ml1,
                       "worst_S0": worst0, "worst_S1": worst1,
                       "exploit_worst_S0": bool(worst0 == "Exploit"),
                       "exploit_worst_S1": bool(worst1 == "Exploit"),
                       "O1_changed": o1_changed, "O2_sign_changed": o2_changed,
                       "M5_lowd_S0": m5_0, "M5_lowd_S1": m5_1,
                       "scope_phrase_applies": bool(o1_changed or o2_changed)}
    out["claims"] = A["R5"]["directions"]
    if "R6" in A:
        s1 = A["R6"]["S1"]["all10"]
        out["logei"] = {"outcome": ("logei_lower" if s1["ci95"][1] < 0 else
                                    "ei_lower" if s1["ci95"][0] > 0 else "no_advantage"),
                        "S1": s1, "S0": A["R6"]["S0"]["all10"]}
    if "J3" in A:
        out["seeding"] = {"outcome_EI": A["J3"]["outcome_EI"],
                          "outcome_LogEI": A["J3"]["outcome_LogEI"]}
    return out


def curves(V: dict, avail: dict) -> dict:
    out = {}
    for vn in ("S0", "S1", "S2", "their30", "J3"):
        if vn not in V:
            continue
        out[vn] = {}
        arms = avail.get(vn, list(V[vn]) if vn in ("their30", "J3") else [])
        for arm in arms:
            if arm not in V[vn]:
                continue
            out[vn][arm] = {}
            for p in V[vn][arm]:
                c = V[vn][arm][p]
                reg = np.maximum(c["reg"][c["ok"]], EPS_LOG)
                out[vn][arm][p] = {k: [float(f"{x:.5g}") for x in np.percentile(reg, q, axis=0)]
                                   for k, q in (("median", 50), ("q25", 25), ("q75", 75))}
    return out


def cell_summary(jobs: dict) -> list:
    rows = []
    for job, cells in jobs.items():
        for arm, by_p in cells.items():
            for p, c in by_p.items():
                for s in range(N_SEEDS):
                    h250 = c["hyper"][s].get("250", {})
                    rows.append({
                        "job": job, "problem": p, "arm": arm, "seed": s,
                        "status": "complete" if c["ok"][s] else "failed",
                        "n_evaluated": c["n_evaluated"][s],
                        "n_failed_attempts": c["n_failed_attempts"][s],
                        "jitter_max": c["jitter"][s]["max"],
                        "jitter_n": c["jitter"][s]["n_warnings"],
                        "regret": ({str(t): float(c["reg"][s, t - 1]) for t in BUDGETS}
                                   if c["ok"][s] else None),
                        "noise_std_units_250": h250.get("noise_std_units"),
                        "y_std_250": h250.get("y_std")})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--print", dest="do_print", action="store_true")
    args = ap.parse_args()

    e13 = _e13()
    optvals = e13._e9()._problem_optimal_values()
    included = [j for j in ("J0", "J1a", "J1b", "J2", "J3") if receipt_ok(j)]
    if "J1a" not in included or "J0" not in included:
        sys.exit("J0 and J1a need passed receipts before any analysis (interim rule).")

    jobs = {j: load_job(j, optvals, with_xy_for=LOWD if j in ("J1a", "J1b", "J2") else [])
            for j in included}
    avail = {"S0": ARMS_J1A + (ARMS_J1B if "J1b" in included else []),
             "S1": ARMS_J1A + (ARMS_J1B if "J1b" in included else []),
             "S2": ARMS_J2 if "J2" in included else []}
    V = {"S0": {}, "S1": {}, "S2": {}}
    frozen_arms = sorted(set(avail["S0"]) | ({"LogEI"} if "J3" in included else set()))
    for arm in frozen_arms:
        V["S0"][arm] = load_frozen(arm, TEN, optvals, with_xy=True)
    for j in ("J1a", "J1b"):
        if j in included:
            V["S1"].update(jobs[j])
    if "J2" in included:
        V["S2"].update(jobs["J2"])
    if "J3" in included:
        V["J3"] = jobs["J3"]
    V["their30"], V["their51"] = load_their(optvals)

    A = {"meta": {
        "protocol": PROTOCOL, "jobs_included": included,
        "jobs_pending": [j for j in ("J0", "J1a", "J1b", "J2", "J3") if j not in included],
        "interim": bool(len(included) < 5), "boot": {"B": B, "seed": BOOT_SEED},
        "eps_log": EPS_LOG, "groups": GROUPS, "dims": PROBLEMS,
        "arms": {"S0": avail["S0"], "S1": avail["S1"], "S2": avail["S2"]},
        "their_method_for_arm": THEIR_KEY,
        "note": "post hoc, descriptive, round 3; assigns no status"}}
    if PILOT_SUMMARY.exists():
        with open(PILOT_SUMMARY) as f:
            A["meta"]["pilot"] = json.load(f)
    receipts = {}
    for j in included:
        with open(RESULTS / f"exp_15_gates_{j}.json") as f:
            g = json.load(f)
        gf = g["f_failures_and_jitter"]
        receipts[j] = {"n_complete": g["a_file_count"]["n_complete"],
                       "n_failed": g["a_file_count"]["n_failed"],
                       "failed_by_problem_arm": gf["failed_by_problem_arm"],
                       "n_cells_with_one_retry": gf["n_cells_with_one_retry"],
                       "n_cells_with_jitter": gf["n_cells_with_jitter"],
                       "largest_jitter": gf["largest_jitter"],
                       "n_negative_clips": g["e_negative_clips"]["n_negative_clips"],
                       "noise_floor": g["d_versions_and_records"]["noise_floor"]}
    with open(RESULTS / "exp_15_gates_J0_control.json") as f:
        ctrl = json.load(f)
    A["meta"]["receipts"] = receipts
    attempts = {}
    for j, cells in jobs.items():
        by_type, by_cell, n_cells, failed = {}, {}, 0, []
        for arm, by_p in cells.items():
            for p, c in by_p.items():
                for s_, errs in enumerate(c["errors"]):
                    if errs:
                        n_cells += 1
                        by_cell[f"{p}|{arm}"] = by_cell.get(f"{p}|{arm}", 0) + 1
                    for e in errs:
                        by_type[e] = by_type.get(e, 0) + 1
                    if not c["ok"][s_]:
                        failed.append([p, arm, s_, c["n_evaluated"][s_]])
        attempts[j] = {"n_failed_attempts": sum(by_type.values()), "by_error_type": by_type,
                       "n_cells_with_a_failed_attempt": n_cells,
                       "cells_with_a_failed_attempt_by_problem_arm": by_cell,
                       "failed_cells": failed}
    A["meta"]["failed_attempts"] = attempts
    # Jitter record of each job by phase (failure rule of Part 1: the cell records the jitter
    # that GPyTorch added). Counts of cells and the largest value; no objective value.
    jit = {}
    for j, cells in jobs.items():
        n_fit = n_prop = n_any = 0
        max_fit = max_prop = 0.0
        by_arm = {}
        for arm, by_p in cells.items():
            for _p, c in by_p.items():
                for rec in c["jitter"]:
                    any_ = rec.get("max", 0.0) > 0
                    n_any += int(any_)
                    n_fit += int(rec.get("n_in_fit", 0) > 0)
                    n_prop += int(rec.get("n_in_proposal", 0) > 0)
                    max_fit = max(max_fit, rec.get("max_in_fit", 0.0))
                    max_prop = max(max_prop, rec.get("max_in_proposal", 0.0))
                    by_arm[arm] = by_arm.get(arm, 0) + int(any_)
        jit[j] = {"n_cells_with_jitter": n_any, "n_cells_with_jitter_in_fit": n_fit,
                  "n_cells_with_jitter_in_proposal": n_prop, "largest_in_fit": max_fit,
                  "largest_in_proposal": max_prop, "n_cells_with_jitter_by_arm": by_arm}
    A["meta"]["jitter"] = jit
    A["meta"]["control_gate"] = {
        "passed": ctrl["passed"],
        "n_bit_identical_of_120": sum(q["n_trajectories_bit_identical_to_june"]
                                      for q in ctrl["pairs"]),
        "pairs": ctrl["pairs"]}

    A["R1"] = r1_medians(V, avail)
    A["R2"] = {"S1_minus_S0": r2_differences(V["S1"], V["S0"], avail["S1"], TEN, "s1s0")}
    if avail["S2"]:
        A["R2"]["S2_minus_S1"] = r2_differences(V["S2"], V["S1"], ARMS_J2, LOWD, "s2s1")
        A["R2"]["S2_minus_S0"] = r2_differences(V["S2"], V["S0"], ARMS_J2, LOWD, "s2s0")
    A["R3"] = {"shared40": r3_counts(V, ["S0", "S1"], ARMS_J1A, TEN),
               "exploit_fall": exploit_fall(V)}
    if avail["S2"]:
        A["R3"]["shared18"] = r3_counts(V, ["S0", "S1", "S2"], ARMS_J2, LOWD)
    A["R4"] = r4_stall(V, avail)
    eps_v = {"their30": V["their30"]}
    A["R5"] = r5_measures({"S0": V["S0"], "S1": V["S1"], **eps_v}, ["S0", "S1", "their30"])
    A["R5"]["directions"] = claims_directions(A["R5"])
    A["R5"]["exploit_detail"] = exploit_detail({"S0": V["S0"], "S1": V["S1"], **eps_v})
    A["R5"]["distance_to_their30"] = distance_to_their_runs(
        V, ["S0", "S1"] + (["S2"] if avail["S2"] else []))
    if "J1b" in included:
        A["R6"] = {vn: {g: summarize([d_arms(V[vn], "LogEI", "EI", p, T_FULL) for p in probs],
                                     _tag("r6", vn, g)) for g, probs in GROUPS.items()}
                   for vn in ("S0", "S1")}
    sys.path.insert(0, str(PROJECT_ROOT / "experiments"))
    import run_exp15_noise as r15

    bounds = {p: r15._make_problem(p).bounds.numpy() for p in TEN}
    A["R7"] = r7_hyper(V, jobs, bounds)
    if "J3" in included:
        A["J3"] = j3_seeding(V)
    A["framing"] = framing(A, V, avail)

    with open(OUT_JSON, "w") as f:
        json.dump(A, f, indent=1)
    with open(OUT_CURVES, "w") as f:
        json.dump({"meta": {"jobs_included": included}, **curves(V, avail)}, f)
    with open(OUT_SUMMARY, "w") as f:
        json.dump({"meta": {"protocol": PROTOCOL, "jobs_included": included,
                            "regret": "reference optimum minus best value so far, clipped at 0"},
                   "cells": cell_summary(jobs)}, f)
    print(f"wrote {OUT_JSON.name}, {OUT_CURVES.name}, {OUT_SUMMARY.name}; jobs included "
          f"{included}; interim={A['meta']['interim']}")
    if args.do_print:
        fr = A["framing"]
        print("  gap word:", fr["gap"]["word"], "| ordering scope phrase applies:",
              fr["ordering"]["scope_phrase_applies"], "| claims toward/away/same:",
              fr["claims"]["n_toward"], fr["claims"]["n_away"], fr["claims"]["n_same"],
              "| logei:", fr.get("logei", {}).get("outcome"), "| seeding:", fr.get("seeding"))


if __name__ == "__main__":
    main()
