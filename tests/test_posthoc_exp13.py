"""exp_13 arms (docs/posthoc_protocol_r2.md): De Ath's UCB beta schedule and eps-RS
under NSGA-II.

Schedule: beta_t at t in {2d, 2d + 1, 50, 250} for d in {1, 2, 10} against two
independent evaluations of his formula -- (i) his released function, loaded from the
egreedy checkout by file path when it is present, (ii) a separately written
log-expanded closed form. Time index and sign convention at the call site. eps-RS:
branch frequency, identity with the Exploit arm on the exploit branch under the same
seed, bounds and determinism of the explore branch. Gradient arm: identity with the
frozen UCB class at the same beta under the same global seed.
"""
import importlib.util
import math
import os
import warnings

import numpy as np
import pytest
import torch
from botorch.acquisition import UpperConfidenceBound
from botorch.utils.sampling import draw_sobol_samples

from al_benchmark.problems.synthetic import Branin
from al_benchmark.strategies.nsga2 import ExploitNSGA2, _stable_seed, nsga2_argmax_acqf
from al_benchmark.strategies.posthoc_exp13 import (
    DEATH_A,
    DEATH_B,
    DEATH_DELTA,
    EpsRSNSGA2,
    UCBSched,
    UCBSchedNSGA2,
    death_theorem2_beta,
    schedule_beta,
)
from al_benchmark.strategies.ucb import UCB
from al_benchmark.surrogates.gp import GPSurrogate

EGREEDY_UCB_FILE = os.path.expanduser(
    "~/projects/egreedy/egreedy/acquisition_functions/standard_acq_funcs_minimize.py"
)
# (d, r): box side lengths of problems in the matrix (WangFreitas, Branin, GSobolLog).
CASES = [(1, 1.0), (2, 15.0), (10, 10.0)]


def _t_values(d: int) -> list[int]:
    return [2 * d, 2 * d + 1, 50, 250]


def _closed_form(t: int, d: int, r: float, a: float = 1.0, b: float = 1.0, delta: float = 0.01):
    """Independent evaluation: the same expression with every logarithm expanded."""
    first = 2.0 * (2.0 * math.log(t) + math.log(2.0) + 2.0 * math.log(math.pi)
                   - math.log(3.0) - math.log(delta))
    inner = math.log(4.0 * d * a / delta)
    second = 2.0 * d * (2.0 * math.log(t) + math.log(d) + math.log(b) + math.log(r)
                        + 0.5 * math.log(inner))
    return first + second


def _small_model(n: int = 8, seed: int = 0):
    torch.manual_seed(seed)
    problem = Branin()
    x = draw_sobol_samples(bounds=problem.bounds, n=n, q=1, seed=seed).squeeze(1)
    y = problem(x).unsqueeze(-1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = GPSurrogate().fit(x, y, problem.bounds)
    return problem, model, x, y


def test_constants_are_his_defaults():
    assert (DEATH_DELTA, DEATH_A, DEATH_B) == (0.01, 1.0, 1.0)


@pytest.mark.parametrize("d,r", CASES)
def test_beta_matches_closed_form(d, r):
    for t in _t_values(d):
        ours = death_theorem2_beta(t=t, d=d, r=r)
        assert ours == pytest.approx(_closed_form(t, d, r), rel=1e-12, abs=1e-12)
        assert ours > 0.0


@pytest.mark.skipif(not os.path.exists(EGREEDY_UCB_FILE), reason="egreedy checkout not present")
@pytest.mark.parametrize("d,r", CASES)
def test_beta_matches_his_released_function(d, r):
    spec = importlib.util.spec_from_file_location("death_std_acq", EGREEDY_UCB_FILE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    lb, ub = np.zeros(d), np.full(d, r)
    for t in _t_values(d):
        # His UCB returns -(mu - sqrt(beta) * sigma); at mu = 0, sigma = 1 that is sqrt(beta).
        ret = mod.UCB(np.zeros(1), np.ones(1), lb=lb, ub=ub, t=t, d=d)
        assert float(ret[0]) ** 2 == pytest.approx(death_theorem2_beta(t=t, d=d, r=r), rel=1e-12)


def test_beta_increases_with_t_and_d():
    assert death_theorem2_beta(250, 2, 15.0) > death_theorem2_beta(50, 2, 15.0)
    assert death_theorem2_beta(250, 10, 10.0) > death_theorem2_beta(250, 2, 10.0)


def test_time_index_is_n_plus_one_and_r_is_longest_side():
    problem, _model, x, _y = _small_model(n=8)
    r = float((problem.bounds[1] - problem.bounds[0]).max())
    assert r == 15.0
    assert schedule_beta(problem.bounds, n_evals=x.shape[0]) == death_theorem2_beta(9, 2, r)


def test_nsga_arm_uses_schedule_and_maximises_mu_plus_sqrt_beta_sigma():
    problem, model, x, y = _small_model(n=8)
    arm = UCBSchedNSGA2(seed=3, problem="Branin")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pick = arm.select_next(model, problem.bounds, x, y)
    beta = death_theorem2_beta(9, 2, 15.0)
    assert arm.beta_first == arm.beta_last == beta
    # Same search as the frozen GA on the same acquisition and seed.
    acq = UpperConfidenceBound(model=model, beta=beta)
    seed = _stable_seed("Branin", "UCB-theorem2", "nsga", 3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = nsga2_argmax_acqf(acq, problem.bounds, seed)
    assert torch.equal(pick, ref)
    # Sign convention: the acquisition is mean + sqrt(beta) * sigma (maximised).
    probe = draw_sobol_samples(bounds=problem.bounds, n=16, q=1, seed=7).squeeze(1)
    with torch.no_grad():
        post = model.posterior(probe)
        sigma = post.variance.clamp_min(0).sqrt().squeeze(-1)
        expect = post.mean.squeeze(-1) + math.sqrt(beta) * sigma
        got = acq(probe.unsqueeze(1))
    assert torch.allclose(got, expect, rtol=1e-6, atol=1e-6)
    # The GA result is at least as good as every probe point.
    with torch.no_grad():
        assert float(acq(pick.unsqueeze(1))) >= float(got.max()) - 1e-6


def test_gradient_arm_equals_frozen_ucb_at_the_same_beta():
    problem, model, x, y = _small_model(n=8)
    beta = death_theorem2_beta(9, 2, 15.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.manual_seed(11)
        a = UCBSched().select_next(model, problem.bounds, x, y)
        torch.manual_seed(11)
        b = UCB(beta=beta).select_next(model, problem.bounds, x, y)
    assert torch.equal(a, b)


def test_eps_rs_branch_frequency():
    class _Stub:
        def select_next(self, model, bounds, train_x, train_y):
            return torch.full((1, bounds.shape[-1]), float("nan"), dtype=bounds.dtype)

    problem = Branin()
    arm = EpsRSNSGA2(eps=0.1, seed=0, problem="Branin")
    arm._exploit = _Stub()
    n = 20000
    for _ in range(n):
        arm.select_next(None, problem.bounds, None, None)
    assert arm.n_explore + arm.n_exploit == n
    # Binomial(n, 0.1): standard deviation about 42; five sigma tolerance.
    assert abs(arm.n_explore - 0.1 * n) < 5 * math.sqrt(n * 0.1 * 0.9)


def test_eps_rs_exploit_branch_is_the_exploit_arm_choice():
    problem, model, x, y = _small_model(n=8)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = ExploitNSGA2(seed=4, problem="Branin").select_next(model, problem.bounds, x, y)
        arm = EpsRSNSGA2(eps=0.0, seed=4, problem="Branin")
        eps0 = arm.select_next(model, problem.bounds, x, y)
    assert torch.equal(ref, eps0)


def test_eps_rs_explore_branch_is_uniform_in_box_and_seeded():
    problem = Branin()
    lo, hi = problem.bounds[0], problem.bounds[1]
    a = EpsRSNSGA2(eps=1.0, seed=2, problem="Branin")
    b = EpsRSNSGA2(eps=1.0, seed=2, problem="Branin")
    c = EpsRSNSGA2(eps=1.0, seed=3, problem="Branin")
    pa = torch.cat([a.select_next(None, problem.bounds, None, None) for _ in range(500)])
    pb = torch.cat([b.select_next(None, problem.bounds, None, None) for _ in range(500)])
    pc = torch.cat([c.select_next(None, problem.bounds, None, None) for _ in range(500)])
    assert torch.equal(pa, pb) and not torch.equal(pa, pc)
    assert bool((pa >= lo).all()) and bool((pa <= hi).all())
    # Uniform on the box: mean near the centre in both coordinates.
    centre = (lo + hi) / 2
    assert torch.allclose(pa.mean(0), centre, atol=0.15 * float((hi - lo).max()))
    # The explore branch does not touch the global torch stream.
    torch.manual_seed(123)
    before = torch.rand(3)
    torch.manual_seed(123)
    EpsRSNSGA2(eps=1.0, seed=2, problem="Branin").select_next(None, problem.bounds, None, None)
    assert torch.equal(before, torch.rand(3))


def test_schedule_r_is_longest_side_of_an_unequal_box():
    bounds = torch.tensor([[0.0, -1.0, 2.0], [1.0, 6.0, 5.0]], dtype=torch.float64)  # sides 1, 7, 3
    beta = schedule_beta(bounds, n_evals=20)
    assert beta == death_theorem2_beta(21, 3, 7.0)
    assert beta != death_theorem2_beta(21, 3, 1.0)
    assert beta != death_theorem2_beta(21, 3, 3.0)


def test_gradient_schedule_arm_recomputes_beta_at_each_step():
    problem, model8, x8, y8 = _small_model(n=8)
    _, model9, x9, y9 = _small_model(n=9)
    arm = UCBSched()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        arm.select_next(model8, problem.bounds, x8, y8)
        arm.select_next(model9, problem.bounds, x9, y9)
    assert arm.beta_first == death_theorem2_beta(9, 2, 15.0)
    assert arm.beta_last == death_theorem2_beta(10, 2, 15.0)
    assert arm.beta_last > arm.beta_first


def test_eps_rs_explore_points_are_uniform_per_coordinate_and_uncorrelated():
    bounds = torch.tensor([[0.0, -1.0], [1.0, 6.0]], dtype=torch.float64)  # sides 1 and 7
    arm = EpsRSNSGA2(eps=1.0, seed=5, problem="Branin")
    n = 4000
    pts = torch.cat([arm.select_next(None, bounds, None, None) for _ in range(n)])
    lo, hi = bounds[0], bounds[1]
    side = hi - lo
    centre = (lo + hi) / 2
    se = side / math.sqrt(12 * n)
    assert bool(((pts.mean(0) - centre).abs() < 5 * se).all())
    assert torch.allclose(pts.std(0), side / math.sqrt(12), rtol=0.05)
    assert bool((pts.min(0).values < lo + 0.01 * side).all())
    assert bool((pts.max(0).values > hi - 0.01 * side).all())
    assert abs(float(torch.corrcoef(pts.T)[0, 1])) < 0.06
    assert arm.n_explore == n and arm.n_exploit == 0
