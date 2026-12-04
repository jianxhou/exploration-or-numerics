"""exp_16 round-4 sensitivity (docs/posthoc_protocol_r4.md, Amendment R4-A1, item B).

Descriptive, post hoc, added after the results of J4 and the one cold read. Changes no rule,
threshold, outcome word or number of the round-4 analysis. The analysis script
(exp_16_analysis.py) and its output are not changed; their functions are imported.

B1  Leave one problem out: the quantities of rules L, G and T over the other nine problems,
    with the case each rule would give there.
B2  Failed cells: the regret when a failed fixed-noise cell stopped is carried forward (an
    upper bound on its regret), and the quantities of rules L, G and T are recomputed on all
    30 seeds. Records per problem: cells of EI (default rule) with a repeated step, regret of
    the failed cells at their stop, median final regret of the complete cells.
B3  Counts: problems on which Exploit's median regret is below that of EI (default rule) with
    fixed noise; the measures of the round-3 Claims rule toward and away with EI (default
    rule) as the fixed-noise EI arm, and the direction of the four rows of the budget terms.

Output: results/exp_16_sensitivity.json
Usage:  python experiments/exp_16_sensitivity.py
"""
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))
import exp_15_analysis as e15  # noqa: E402
import exp_16_analysis as e16  # noqa: E402

RESULTS = e15.RESULTS
OUT = RESULTS / "exp_16_sensitivity.json"
TEN, GROUPS = e15.TEN, e15.GROUPS
T_FULL, N_SEEDS = e15.T_FULL, e15.N_SEEDS
EPS_ARMS = ["eps-PF", "eps-RS"]
PROTOCOL = "docs/posthoc_protocol_r4.md, Amendment R4-A1 (tag exp16-protocol-amendment-A1)"


def rule_quantities(F: dict, probs: list, tag: str, t: int = T_FULL) -> dict:
    """LogEI and the eps-greedy arms minus EI (default rule), and lead, recovered and
    remaining on common seeds, over the given problems; with the case of each rule."""
    out = {"problems": list(probs)}
    s_l = e15.summarize([e15.d_arms(F, "LogEI", "EIdef", p, t) for p in probs],
                        e15._tag("r4a1", tag, "L"), (t,))
    out["L"] = {**s_l, "word": e16.word3(s_l, "both", "as-run only", "reversed")}
    out["G"], out["T"] = {}, {}
    for arm in EPS_ARMS:
        s_g = e15.summarize([e15.d_arms(F, arm, "EIdef", p, t) for p in probs],
                            e15._tag("r4a1", tag, "G", arm), (t,))
        wg = e16.word3(s_g, "ahead", "not separated", "behind")
        out["G"][arm] = {**s_g, "word": wg}
        if t != T_FULL:
            continue
        lead, rec, rem = [], [], []
        for p in probs:
            m = F["EIdef"][p]["ok"] & F["LogEI"][p]["ok"] & F[arm][p]["ok"]
            le, ll, la = (e15.lr(F[k][p], t)[m] for k in ("EIdef", "LogEI", arm))
            lead.append(le - la)
            rec.append(le - ll)
            rem.append(ll - la)
        tg = e15._tag("r4a1", tag, "T", arm)
        q = {"lead": e15.summarize(lead, tg, (1,)), "recovered": e15.summarize(rec, tg, (2,)),
             "remaining": e15.summarize(rem, tg, (3,))}
        q["word"] = e16.word_t(wg, out["L"]["word"], q["remaining"])
        out["T"][arm] = q
    return out


def carried_cells(directory: Path, arm_file: str, optvals: dict) -> dict:
    """Cells of one arm with the regret of a failed cell at its stop carried forward to every
    later evaluation. All 30 seeds are ok."""
    out = {}
    for p in TEN:
        reg = np.empty((N_SEEDS, T_FULL))
        n_carried, stops = 0, []
        for s in range(N_SEEDS):
            with open(directory / f"{p}__{arm_file}__s{s:02d}.json") as f:
                r = json.load(f)
            y = np.asarray(r["y"], dtype=np.float64)
            raw = np.maximum(optvals[p] - np.maximum.accumulate(y), 0.0)
            if r["status"] == "complete":
                reg[s] = raw
            else:
                n = len(raw)
                reg[s, :n] = raw
                reg[s, n:] = raw[-1]
                n_carried += 1
                stops.append({"seed": s, "n_evaluated": n, "regret_at_stop": float(raw[-1])})
        out[p] = e15._cell(reg, np.ones(N_SEEDS, dtype=bool), n_carried=n_carried, stops=stops)
    return out


def main() -> None:
    e13 = e15._e13()
    optvals = e13._e9()._problem_optimal_values()
    with open(RESULTS / "exp_16_analysis.json") as f:
        A = json.load(f)
    with open(e16.R3_JSON) as f:
        R3 = json.load(f)
    assert e16.receipt_ok(), "J4 receipt missing"
    F = {}
    F.update(e15.load_job("J1a", optvals))
    F.update(e15.load_job("J1b", optvals))
    F["EIdef"] = e16.load_j4(optvals)

    S = {"meta": {"protocol": PROTOCOL, "boot": {"B": e15.B, "seed": e15.BOOT_SEED},
                  "note": "descriptive, post hoc, added after the results and the cold read; "
                          "the words of rules L, G and T are those of exp_16_analysis.json"}}

    # Self-check: the full set of ten problems reproduces the points of the analysis output.
    full = rule_quantities(F, TEN, "full")
    S["selfcheck"] = {
        "L": bool(np.isclose(full["L"]["diff"], A["A2"]["T250"]["groups"]["all10"]["diff"])),
        "G": all(bool(np.isclose(full["G"][a]["diff"], A["A3"][a]["T250"]["groups"]["all10"]["diff"]))
                 for a in EPS_ARMS),
        "T": all(bool(np.isclose(full["T"][a][k]["diff"], A["A5"][a]["all10"][k]["diff"]))
                 for a in EPS_ARMS for k in ("lead", "recovered", "remaining")),
        "words": bool(full["L"]["word"] == A["rules"]["L"]["all10"]
                      and all(full["G"][a]["word"] == A["rules"]["G"][a]["T250"]["all10"]
                              and full["T"][a]["word"] == A["rules"]["T"][a]["all10"]
                              for a in EPS_ARMS))}
    assert all(S["selfcheck"].values()), S["selfcheck"]

    # B1: leave one problem out
    loo = {p: rule_quantities(F, [q for q in TEN if q != p], f"loo:{p}") for p in TEN}
    ten_words = {"L": A["rules"]["L"]["all10"],
                 "G": {a: A["rules"]["G"][a]["T250"]["all10"] for a in EPS_ARMS},
                 "T": {a: A["rules"]["T"][a]["all10"] for a in EPS_ARMS}}

    def rng(vals):
        return [float(min(vals)), float(max(vals))]

    S["B1_leave_one_out"] = {
        "per_left_out_problem": loo,
        "ten_problem_words": ten_words,
        "changes_word": {
            "L": [p for p in TEN if loo[p]["L"]["word"] != ten_words["L"]],
            "G": {a: [p for p in TEN if loo[p]["G"][a]["word"] != ten_words["G"][a]]
                  for a in EPS_ARMS},
            "T": {a: [p for p in TEN if loo[p]["T"][a]["word"] != ten_words["T"][a]]
                  for a in EPS_ARMS}},
        "range_of_points": {
            "L": rng([loo[p]["L"]["diff"] for p in TEN]),
            "G": {a: rng([loo[p]["G"][a]["diff"] for p in TEN]) for a in EPS_ARMS},
            "T": {a: {k: rng([loo[p]["T"][a][k]["diff"] for p in TEN])
                      for k in ("lead", "recovered", "remaining")} for a in EPS_ARMS}}}

    # B2: failed cells carried forward
    C = {a: F[a] for a in EPS_ARMS}        # no failed cell in these two arms
    assert all(F[a][p]["ok"].all() for a in EPS_ARMS for p in TEN)
    C["EIdef"] = carried_cells(e16.MATRIX / "J4", "EIdefault", optvals)
    C["LogEI"] = carried_cells(e15.MATRIX / "J1b", "LogEI", optvals)
    C["EI"] = carried_cells(e15.MATRIX / "J1a", "EI", optvals)
    cf = {"T250": rule_quantities(C, TEN, "carried"),
          "T50": rule_quantities(C, TEN, "carried", 50),
          "groups_T250": {g: rule_quantities(C, probs, f"carried:{g}")
                          for g, probs in GROUPS.items() if g != "all10"},
          "n_carried": {a: {p: C[a][p]["n_carried"] for p in TEN if C[a][p]["n_carried"]}
                        for a in ("EIdef", "LogEI", "EI")}}
    w250, w50 = cf["T250"], cf["T50"]
    cf["words_unchanged"] = bool(
        w250["L"]["word"] == ten_words["L"]
        and all(w250["G"][a]["word"] == ten_words["G"][a] and w250["T"][a]["word"] == ten_words["T"][a]
                and w50["G"][a]["word"] == A["rules"]["G"][a]["T50"]["all10"] for a in EPS_ARMS)
        and all(cf["groups_T250"][g]["L"]["word"] == A["rules"]["L"][g]
                and all(cf["groups_T250"][g]["G"][a]["word"] == A["rules"]["G"][a]["T250"][g]
                        and cf["groups_T250"][g]["T"][a]["word"] == A["rules"]["T"][a][g]
                        for a in EPS_ARMS) for g in cf["groups_T250"]))
    S["B2_failed_cells_carried_forward"] = cf

    with open(RESULTS / "exp_16_summary.json") as f:
        cells = json.load(f)["cells"]
    rec = {}
    for p in TEN:
        mine = [c for c in cells if c["problem"] == p]
        comp = [c for c in mine if c["status"] == "complete"]
        stops = C["EIdef"][p]["stops"]
        med = float(np.median([c["regret"]["250"] for c in comp]))
        if stops or any(c["n_failed_attempts"] for c in comp):
            rec[p] = {"n_failed": len(stops),
                      "n_complete_with_a_repeated_step": sum(c["n_failed_attempts"] > 0 for c in comp),
                      "n_complete": len(comp), "failed_cells": stops,
                      "median_final_regret_of_complete_cells": med,
                      "n_failed_below_that_median": sum(s["regret_at_stop"] < med for s in stops)}
    S["B2_records"] = {
        "per_problem": rec,
        "n_failed": sum(r["n_failed"] for r in rec.values()),
        "n_failed_below_median_of_complete": sum(r["n_failed_below_that_median"] for r in rec.values()),
        "stop_range": [min(s["n_evaluated"] for r in rec.values() for s in r["failed_cells"]),
                       max(s["n_evaluated"] for r in rec.values() for s in r["failed_cells"])],
        "n_failed_with_a_value_at_T50": sum(s["n_evaluated"] >= 50 for r in rec.values()
                                            for s in r["failed_cells"])}

    # B3: counts
    below = [p for p in TEN if R3["R1"][p]["Exploit"]["S1"]["median"]
             < A["A6"]["medians"][p]["EIdef_fixed"]["median"]]
    S["B3_exploit_median_below_EIdef"] = {"n_of_10": len(below), "problems": below,
                                          "round3_against_EI_as_run_fixed":
                                              R3["R5"]["exploit_detail"].get("S1", {})}
    # Claims rule of round 3 with EI (default rule): direction of each of the twelve measures
    # (closer to or further from the value on their runs than the inferred-noise value), and of
    # the four rows of the budget terms, with EI as run and with EI (default rule).
    ms, new = R3["R5"]["measures"], A["A7"]["with_EIdef_fixed"]

    def val(m, key):
        kind, x = key.split(".", 1)
        if kind == "M1":
            return m["M1_ale_250"]["counts_of_10"][x]
        if kind == "M2":
            return m["M2_ale_50"]["counts_of_10"][x]
        if kind == "M3":
            return m["M3_change_50_minus_250"][x]["diff"]
        if kind == "M4":
            arm, ab = x.rsplit(".", 1)
            return m["M4_s1_counts"][arm]["n_a_of_10" if ab == "a" else "n_b_of_10"]
        if kind == "M5":
            return m["M5_exploit_vs_EI"][x]["diff"]
        if kind == "TERM":
            arm, t = x.rsplit(".", 1)
            return m["M3_terms"][arm][t]["diff"]
        raise KeyError(key)

    def direction(v0, v1, vt):
        d0, d1 = abs(v0 - vt), abs(v1 - vt)
        return "same" if np.isclose(d0, d1) else ("toward" if d1 < d0 else "away")

    keys12 = [k for k in R3["framing"]["claims"]["items"]]
    terms = [f"TERM.{x}.{t}" for x in ("eps-RS", "eps-PF") for t in ("T50", "T250")]
    d_new = {k: direction(val(ms["S0"], k), val(new, k), val(ms["their30"], k)) for k in keys12}
    d_r3 = {k: R3["framing"]["claims"]["items"][k]["direction"] for k in keys12}
    recheck = {k: direction(val(ms["S0"], k), val(ms["S1"], k), val(ms["their30"], k)) for k in keys12}
    S["B3_claims_direction"] = {
        "with_EIdef": d_new,
        "counts_with_EIdef": {w: sum(v == w for v in d_new.values()) for w in ("toward", "away", "same")},
        "round3": d_r3,
        "counts_round3": {w: sum(v == w for v in d_r3.values()) for w in ("toward", "away", "same")},
        "round3_reproduced": bool(recheck == d_r3),
        "terms_as_run": {k: direction(val(ms["S0"], k), val(ms["S1"], k), val(ms["their30"], k))
                         for k in terms},
        "terms_with_EIdef": {k: direction(val(ms["S0"], k), val(new, k), val(ms["their30"], k))
                             for k in terms}}

    with open(OUT, "w") as f:
        json.dump(S, f, indent=1)
    ch = S["B1_leave_one_out"]["changes_word"]
    print(f"wrote {OUT.name}; leave-one-out changes a word: L {ch['L']}, G {ch['G']}, T {ch['T']}; "
          f"carried forward: words unchanged = {cf['words_unchanged']}; Exploit below EI (default) "
          f"on {len(below)} of 10; claims with EI (default): {S['B3_claims_direction']['counts_with_EIdef']}")


if __name__ == "__main__":
    main()
