"""Round 4 (exp_16): unit tests of the analysis helpers on synthetic cells. No real cell is read."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
import exp_15_analysis as e15  # noqa: E402
import exp_16_analysis as e16  # noqa: E402


def _cells(rng, shift=0.0, failed=()):
    out = {}
    for p in e16.TEN:
        reg = np.exp(rng.normal(-3.0 + shift, 1.0, size=(e16.N_SEEDS, e16.T_FULL)))
        reg = np.minimum.accumulate(reg, axis=1)
        ok = np.ones(e16.N_SEEDS, dtype=bool)
        for (pp, s) in failed:
            if pp == p:
                ok[s] = False
                reg[s] = np.nan
        out[p] = e15._cell(reg, ok)
    return out


def test_word3_cases_and_zero_convention():
    assert e16.word3({"ci95": [-2.0, -0.1]}, "below", "includes", "above") == "below"
    assert e16.word3({"ci95": [0.1, 2.0]}, "below", "includes", "above") == "above"
    assert e16.word3({"ci95": [-0.1, 0.2]}, "below", "includes", "above") == "includes"
    # an end exactly at zero counts as including zero
    assert e16.word3({"ci95": [-0.5, 0.0]}, "below", "includes", "above") == "includes"
    assert e16.word3({"ci95": [0.0, 0.5]}, "below", "includes", "above") == "includes"


def test_word_t_cases():
    above, incl, below = {"ci95": [0.2, 0.9]}, {"ci95": [-0.2, 0.9]}, {"ci95": [-0.9, -0.2]}
    assert e16.word_t("not separated", "both", above) == "no lead"
    assert e16.word_t("behind", "as-run only", above) == "no lead"
    assert e16.word_t("ahead", "as-run only", above) == "none"
    assert e16.word_t("ahead", "reversed", above) == "none"
    assert e16.word_t("ahead", "both", above) == "part"
    assert e16.word_t("ahead", "both", incl) == "all"
    assert e16.word_t("ahead", "both", below) == "all"


def test_turned_reverses_sign_and_ends():
    s = {"diff": 1.5, "ci95": [1.0, 2.0], "ci95_problems": [-0.5, 3.0], "n_pairs": [30]}
    t = e16.turned(s)
    assert t["diff"] == -1.5 and t["ci95"] == [-2.0, -1.0] and t["ci95_problems"] == [-3.0, 0.5]


def test_rule_t_is_additive_on_common_seeds_and_drops_failed_seeds():
    rng = np.random.default_rng(3)
    v = {"EIdef": _cells(rng, 0.5, failed=[("Branin", 4)]), "LogEI": _cells(rng, 0.2, failed=[("Cosines", 7)]),
         "eps-PF": _cells(rng, 0.0, failed=[("Branin", 9)])}
    out = e16.rule_t(v, "eps-PF", "EIdef", "test")
    for g in e16.GROUPS:
        assert abs(out[g]["additive_gap"]) < 1e-12
        assert out[g]["lead"]["n_pairs"] == out[g]["recovered"]["n_pairs"] == out[g]["remaining"]["n_pairs"]
    n = dict(zip(e16.TEN, out["all10"]["n_common_seeds"], strict=True))
    assert n["Branin"] == 28 and n["Cosines"] == 29 and n["WangFreitas"] == 30


def test_contrast_pairs_by_seed_and_matches_direct_computation():
    rng = np.random.default_rng(5)
    v = {"a": _cells(rng, 0.0, failed=[("Hartmann6Log", 2)]), "b": _cells(rng, 0.4)}
    c = e16.contrast(v, "a", v, "b", "test", 250)
    p = "Hartmann6Log"
    m = v["a"][p]["ok"] & v["b"][p]["ok"]
    direct = (np.log(v["a"][p]["reg"][m, -1] + 1e-12) - np.log(v["b"][p]["reg"][m, -1] + 1e-12)).mean()
    assert abs(c["per_problem"][p]["diff"] - direct) < 1e-12
    assert c["per_problem"][p]["n_pairs"] == [29]
    assert abs(c["groups"]["all10"]["diff"]
               - np.mean([c["per_problem"][q]["diff"] for q in e16.TEN])) < 1e-12
    assert "ci95_problems" in c["groups"]["highd"]


def test_probe_shares_whole_first_and_last(tmp_path):
    def cell(flags_zero, flags_grad, status="complete"):
        return {"status": status, "probe": [
            {"candidate_pool": {"frac_acqf_zero": 1.0 if z else 0.5, "frac_nonzero_grad": 0.0 if g else 0.3}}
            for z, g in zip(flags_zero, flags_grad, strict=True)]}
    n = 240
    z = [i >= 200 for i in range(n)]           # all-zero pools in the last 40 iterations
    g = [i >= 220 for i in range(n)]           # no gradient in the last 20
    paths = []
    for k, c in enumerate([cell(z, g), cell([False] * n, [False] * n), cell(z, g, status="failed")]):
        path = tmp_path / f"c{k}.json"
        path.write_text(json.dumps(c))
        paths.append(path)
    out = e16.probe_shares(paths)
    assert out["n_cells"] == 2 and out["n_iterations"] == 2 * n
    assert abs(out["all_zero"]["all"] - 40 / (2 * n)) < 1e-12
    assert out["all_zero"]["first"] == 0.0
    assert abs(out["all_zero"]["last"] - 40 / 200) < 1e-12
    assert abs(out["no_gradient"]["last"] - 20 / 200) < 1e-12


def test_a8_fallback_counts_by_iteration_window():
    rng = np.random.default_rng(7)
    j4 = _cells(rng, 0.0, failed=[("Branin", 0)])
    for p in e16.TEN:
        j4[p]["n_init"] = [4] * e16.N_SEEDS
        j4[p]["fallback"] = [{"recorded": True, "n_obs": [], "n_calls": 246} for _ in range(e16.N_SEEDS)]
    # seed 1 on Branin: fallback at iterations 0, 10 (first 50) and at n_obs 249 (last 100), one repeated
    j4["Branin"]["fallback"][1] = {"recorded": True, "n_obs": [4, 14, 249, 249], "n_calls": 247}
    j4["Branin"]["fallback"][0] = {"recorded": True, "n_obs": [5, 6, 7], "n_calls": 100}  # failed cell: ignored
    out = e16.a8_fallback(j4)
    b = out["per_problem"]["Branin"]
    assert out["recorded"] and b["n_cells"] == 29 and b["n_cells_with_fallback"] == 1
    assert b["counts"] == {"all": 3, "first": 2, "last": 1}
    assert abs(b["share"]["all"] - 3 / (29 * 246)) < 1e-15
    assert abs(b["share"]["first"] - 2 / (29 * 50)) < 1e-15
    assert abs(b["share"]["last"] - 1 / (29 * 100)) < 1e-15
