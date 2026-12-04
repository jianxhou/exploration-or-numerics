"""Status rules of the round-2 claims table (docs/posthoc_protocol_r2.md, Part 2), which
experiments/exp_13_analysis.py applies to this study's arms and, as a baseline, to the
published runs of De Ath et al. Boundary cases of each rule."""
import importlib.util
from pathlib import Path

import numpy as np

_SPEC = importlib.util.spec_from_file_location(
    "exp_13_analysis", Path(__file__).parent.parent / "experiments" / "exp_13_analysis.py")
e13 = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(e13)


def test_c1_part_thresholds():
    assert e13._rule_c1_part([8, 10]) == "consistent"
    assert e13._rule_c1_part([7, 10]) == "partly consistent"
    assert e13._rule_c1_part([5, 5]) == "partly consistent"
    assert e13._rule_c1_part([4, 10]) == "not consistent"


def test_c1_t250_needs_both_comparators():
    comps = ["EI", "UCB-sched"]
    assert e13._rule_c1_t250({"a": {"EI": 8, "UCB-sched": 9}}, comps) == "consistent"
    # 8 against one comparator only, 5 against both
    assert e13._rule_c1_t250({"a": {"EI": 8, "UCB-sched": 5}}, comps) == "partly consistent"
    # 8 against one comparator and fewer than 5 against the other still counts as partly
    assert e13._rule_c1_t250({"a": {"EI": 9, "UCB-sched": 3}}, comps) == "partly consistent"
    assert e13._rule_c1_t250({"a": {"EI": 7, "UCB-sched": 4}}, comps) == "not consistent"
    # every arm has to pass
    two = {"a": {"EI": 10, "UCB-sched": 10}, "b": {"EI": 4, "UCB-sched": 4}}
    assert e13._rule_c1_t250(two, comps) == "not consistent"


def test_c1_budget_compares_t50_with_t250():
    def adv(a50, a250):
        return {"50": {"diff": a50}, "250": {"diff": a250}}
    assert e13._rule_c1_budget({"a": adv(1.0, 0.5)}) == "consistent"
    assert e13._rule_c1_budget({"a": adv(0.5, 1.0)}) == "not consistent"
    assert e13._rule_c1_budget({"a": adv(0.5, 1.0), "b": adv(1.0, 0.5)}) == "partly consistent"
    assert e13._rule_c1_budget({"a": adv(0.5, 0.5)}) == "not consistent"  # equal is not larger


def test_c2_c4_s3_rules():
    assert e13._rule_c2([3, 3]) == "consistent"
    assert e13._rule_c2([3, 2]) == "partly consistent"
    assert e13._rule_c2([1, 1]) == "not consistent"
    assert [e13._rule_c4(n) for n in (3, 2, 1, 0)] == [
        "consistent", "consistent", "partly consistent", "not consistent"]
    assert e13._rule_s3(28 / 30, 14 / 30) == "consistent"
    assert e13._rule_s3(28 / 30, 15 / 30) == "partly consistent"  # exactly half is not fewer
    assert e13._rule_s3(15 / 30, 0.0) == "not consistent"  # exactly half is not more


def test_s1_rule_and_rows():
    def v(a, b, both):
        return {"n_a_of_10": a, "n_b_of_10": b, "n_both_of_10": both}
    assert e13._rule_s1({"x": v(8, 6, 6)}) == "consistent"
    assert e13._rule_s1({"x": v(6, 2, 2)}) == "partly consistent"
    assert e13._rule_s1({"x": v(5, 5, 4)}) == "partly consistent"
    assert e13._rule_s1({"x": v(5, 5, 3)}) == "not consistent"
    assert e13._rule_s1({"x": v(8, 6, 5)}) == "partly consistent"  # both hold on 5 only
    # every arm has to reach the level: one arm at "both on 6" does not carry the other
    assert e13._rule_s1({"x": v(9, 5, 5), "y": v(8, 6, 6)}) == "partly consistent"
    med = {"EI": {"p": {50: 1.0, 250: 0.1}, "q": {50: 0.1, 250: 0.1}, "r": {50: 1.0, 250: 1.0}},
           "x": {"p": {50: 0.1, 250: 0.05}, "q": {50: 1.0, 250: 0.01}, "r": {50: 0.5, 250: 0.1}}}
    rows = e13._s1_rows(med, "x", ["p", "q", "r"])
    # p: EI behind at 50 and the ratio shrinks (10 -> 2); q: EI ahead at 50, ratio grows;
    # r: EI behind at 50 and the ratio grows (2 -> 10), so only (a) holds
    assert (rows["n_a_of_10"], rows["n_b_of_10"], rows["n_both_of_10"]) == (2, 1, 1)
    assert rows["per_problem"]["q"]["EI_slower_at_50"] is False
    assert rows["per_problem"]["q"]["ratio_shrinks"] is False


def test_best_or_equiv_counts_lowest_and_not_separated():
    rng = np.random.default_rng(0)
    base = rng.uniform(1.0, 2.0, size=(30, 5))
    R_opt = {"A": {"p": base * 0.01}, "B": {"p": base}, "C": {"p": base * 0.0101}}
    n, n_best, detail = e13._best_or_equiv(R_opt, ["A", "B", "C"], ["B"], ["p"])
    assert (n, n_best) == (0, 0) and detail["p"]["best"] == "A"
    n, n_best, _ = e13._best_or_equiv(R_opt, ["A", "B", "C"], ["A"], ["p"])
    assert (n, n_best) == (1, 1)
    # an arm that is not the lowest and not separated from it counts, without being "best"
    signs = np.where(np.arange(30) % 2 == 0, 1.0, -1.0)[:, None]
    R2 = {"A": {"p": base * 0.01}, "B": {"p": base}, "C": {"p": base * 0.01 + 0.002 * signs}}
    n, n_best, detail = e13._best_or_equiv(R2, ["A", "B", "C"], ["C"], ["p"])
    assert detail["p"]["best"] == "A" and "C" in detail["p"]["equivalent"]
    assert (n, n_best) == (1, 0)


def test_change_between_budgets_sign_and_pairing():
    # arm x is 1 log unit ahead of EI at t = 50 and 3 log units ahead at t = 250 on every
    # run, so the advantage at 50 minus the advantage at 250 is -2 with no spread
    rng = np.random.default_rng(1)
    probs = e13.DEATH10
    R_opt = {"EI": {}, "x": {}}
    for p in probs:
        ei = np.exp(rng.normal(0.0, 1.0, size=(e13.N_SEEDS, e13.T_FULL)))
        u = rng.normal(size=e13.N_SEEDS)  # a seed effect shared by both budgets
        x = ei.copy()
        x[:, 49] = ei[:, 49] * np.exp(-1.0 - u)
        x[:, -1] = ei[:, -1] * np.exp(-3.0 - u)
        R_opt["EI"][p], R_opt["x"][p] = ei, x
    c = e13.change_with_ci(R_opt, "x", probs, seed_tag=7)
    assert abs(c["diff"] + 2.0) < 1e-6
    # the seed effect cancels only if the same seeds are resampled at both budgets
    assert c["ci95"][0] > -2.001 and c["ci95"][1] < -1.999 and c["excludes_zero"]
