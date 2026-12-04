"""Tests of the round-3 analysis primitives (experiments/exp_15_analysis.py)."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parent.parent


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "experiments" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


e15 = _load("exp_15_analysis")
e13 = _load("exp_13_analysis")


def _variant(rng, arms, shift=None, n=30):
    """Synthetic V[arm][problem] with monotone regret trajectories."""
    shift = shift or {}
    v = {}
    for a in arms:
        v[a] = {}
        for p in e15.TEN:
            start = np.exp(rng.normal(0.0, 1.0, size=(n, 1)) + shift.get(a, 0.0))
            decay = np.exp(-np.cumsum(rng.uniform(0, 0.05, size=(n, e15.T_FULL)), axis=1))
            v[a][p] = {"reg": start * decay, "ok": np.ones(n, dtype=bool)}
    return v


def _as_r_opt(v):
    return {a: {p: v[a][p]["reg"] for p in v[a]} for a in v}


def test_stall_diag_on_a_constructed_run():
    x = np.zeros((250, 2))
    x[:200] = np.linspace(0, 1, 200)[:, None]
    x[200:] = np.array([3.0, 4.0]) + 1e-3 * np.arange(50)[:, None]  # last 50: a tight line
    y = -np.ones(250)
    y[99] = 5.0  # best observation at evaluation 100
    y[200:] = 2.0
    idx, nn, from_best, gap = e15.stall_diag(x, y)
    assert idx == 100.0
    assert nn == pytest.approx(1e-3 * np.sqrt(2))
    assert gap == pytest.approx(3.0)
    best = x[99]
    want = np.median(np.sqrt(((x[200:] - best) ** 2).sum(-1)))
    assert from_best == pytest.approx(want)


def test_summarize_point_and_intervals():
    rng = np.random.default_rng(0)
    dlist = [rng.normal(1.0, 0.2, size=30) for _ in range(4)]
    s = e15.summarize(dlist, 7)
    assert s["diff"] == pytest.approx(np.mean([d.mean() for d in dlist]))
    assert s["ci95"][0] < s["diff"] < s["ci95"][1] and s["excludes_zero"]
    assert s["ci95_problems"][0] <= s["diff"] <= s["ci95_problems"][1]
    assert s["n_pairs"] == [30] * 4
    assert e15.summarize(dlist, 7) == s  # deterministic
    one = e15.summarize([dlist[0]], 7)
    assert "ci95_problems" not in one


def test_point_estimates_equal_the_round2_functions():
    rng = np.random.default_rng(1)
    v = _variant(rng, ["EI", "eps-RS", "eps-PF", "Exploit"], {"eps-RS": -0.3, "Exploit": 0.4})
    r = _as_r_opt(v)
    for t in (50, 250):
        mine = e15.ale_counts(v, e15.EPS_ARMS, "EI", t)
        ref = {x: sum(e13._at_least_as_effective(r, p, e15.EPS_ARMS, ["EI"], t)[f"{x}|EI"]
                      ["at_least_as_effective"] for p in e15.TEN) for x in e15.EPS_ARMS}
        assert mine["counts_of_10"] == ref
    for x in e15.EPS_ARMS:
        a = e15.change_adv(v, x, e15.TEN, 3)
        b = e13.change_with_ci(r, x, e15.TEN, seed_tag=3)
        assert a["diff"] == pytest.approx(b["diff"])
        med = {arm: {p: {t: float(np.median(r[arm][p][:, t - 1])) for t in (50, 250)}
                     for p in e15.TEN} for arm in ("EI", x)}
        ref = e13._s1_rows(med, x, e15.TEN)
        got = e15.s1_counts(v, x)
        assert got == {k: ref[k] for k in ("n_a_of_10", "n_b_of_10", "n_both_of_10")}
    d = e15.summarize([e15.d_arms(v, "EI", "Exploit", p, 250) for p in e15.LOWD], 5)
    ref = e13.diff_with_ci(r, "EI", "Exploit", e15.LOWD, 250, 5)
    assert d["diff"] == pytest.approx(ref["diff"])
    assert e15.mean_log(v, "EI", e15.TEN) == pytest.approx(e13._group_mean(r, "EI", e15.TEN, 250))


def test_failed_cells_are_excluded_pairwise():
    rng = np.random.default_rng(2)
    va = _variant(rng, ["EI"])
    vb = _variant(rng, ["EI"])
    p = e15.TEN[0]
    va["EI"][p]["ok"][3] = False
    va["EI"][p]["reg"][3] = np.nan
    d = e15.d_variants(va, vb, "EI", p, 250)
    assert len(d) == 29 and np.isfinite(d).all()
    assert e15.med_mad(va["EI"][p])["n"] == 29


def test_direction_words():
    assert e15._direction(2.0, 5.0, 9.0) == "toward"
    assert e15._direction(5.0, 2.0, 9.0) == "away"
    assert e15._direction(4.0, 4.0, 9.0) == "same"
    assert e15._direction(7.0, 11.0, 9.0) == "same"  # equal distance on the other side


def test_factor_of_ten_flag_is_directional_and_floored():
    assert e15._far(1.0, 0.05) == (True, False)
    assert e15._far(0.05, 1.0) == (False, True)
    assert e15._far(1.0, 0.5) == (False, False)
    assert e15._far(1e-10, 0.0) == (True, False)  # their median floored at 1e-12


def test_gap_word_follows_the_two_conditions():
    def run(n0, n1, k):
        A = {"R3": {"shared40": {"variants": {
            "S0": {"their30": {"ours_higher": n0}}, "S1": {"their30": {"ours_higher": n1}}}},
            "exploit_fall": {"K": k}},
            "R5": {"measures": {"S0": {"M5_exploit_vs_EI": {"lowd": {"diff": -2.0}}},
                                "S1": {"M5_exploit_vs_EI": {"lowd": {"diff": 0.5}}}},
                   "directions": {}}}
        rng = np.random.default_rng(3)
        v = {"S0": _variant(rng, e15.ARMS_J1A, {"Exploit": 1.0}),
             "S1": _variant(rng, e15.ARMS_J1A, {"Exploit": -1.0})}
        avail = {"S0": e15.ARMS_J1A, "S1": e15.ARMS_J1A, "S2": []}
        return e15.framing(A, v, avail)

    assert run(20, 10, 4)["gap"]["word"] == "most"
    assert run(20, 11, 4)["gap"]["word"] == "part"
    assert run(20, 10, 3)["gap"]["word"] == "part"
    assert run(20, 11, 3)["gap"]["word"] == "not"
    assert run(3, 0, 6)["gap"]["word"] == "not_applicable"
    f = run(20, 10, 4)
    assert f["ordering"]["interim"] and f["ordering"]["O2_sign_changed"]
    assert f["ordering"]["exploit_worst_S0"] and not f["ordering"]["exploit_worst_S1"]
    assert f["ordering"]["scope_phrase_applies"]
