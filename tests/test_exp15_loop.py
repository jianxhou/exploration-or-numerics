"""Tests of the round-3 loop and surrogate variants (exp_15)."""
import warnings

import pytest
import torch

from al_benchmark.core.bo_loop import run_bo
from al_benchmark.core.bo_loop_exp15 import record_jitter, run_bo_exp15
from al_benchmark.problems.death import load_death_initial_design
from al_benchmark.problems.synthetic import Branin
from al_benchmark.strategies import EI, EpsRS, Exploit
from al_benchmark.surrogates.gp_exp15 import FixedNoiseGPSurrogate, S0Surrogate

warnings.filterwarnings("ignore")


def _design(run_no: int = 4):
    return load_death_initial_design("Branin", run_no)


@pytest.mark.parametrize(
    "make", [lambda: EI(probe=True), lambda: Exploit(), lambda: EpsRS(eps=0.1)]
)
def test_s0_loop_equals_frozen_loop_bit_for_bit(make):
    """With S0 the new loop must give the trajectory of the frozen ``run_bo``."""
    problem = Branin()
    design = _design()
    n_iter = 6
    ref = run_bo(problem=problem, strategy=make(), seed=3, n_iter=n_iter, initial_design=design)
    new = run_bo_exp15(
        problem=Branin(), strategy=make(), seed=3, n_iter=n_iter,
        initial_design=design, surrogate=S0Surrogate(), snapshot_at=(5, 7, 10),
    )
    assert new["status"] == "complete"
    assert torch.equal(ref.train_x, new["train_x"])
    assert torch.equal(ref.train_y, new["train_y"])
    assert set(new["hyper"]) == {"5", "7", "10"}
    h = new["hyper"]["7"]
    assert h["likelihood"] == "GaussianLikelihood" and h["kernel"] == "RBFKernel"
    assert h["noise_std_units"] >= 1e-4  # BoTorch's lower bound on inferred noise
    assert len(h["lengthscale"]) == 2


def test_s1_noise_is_fixed_in_raw_units():
    problem = Branin()
    x = _design()
    y = problem(x).unsqueeze(-1)
    for floor in ("lowered", "default"):
        s = FixedNoiseGPSurrogate(floor=floor)
        model = s.fit(x, y, problem.bounds)
        h = s.hyperparameters(model)
        assert h["likelihood"] == "FixedNoiseGaussianLikelihood"
        assert h["kernel"] == "RBFKernel"
        want = 1e-6 / float(y.std()) ** 2
        if floor == "lowered":
            assert h["noise_std_units"] == pytest.approx(want, rel=1e-9)
            assert h["noise_raw_units"] == pytest.approx(1e-6, rel=1e-9)
        else:
            assert h["noise_std_units"] == pytest.approx(max(want, 1e-6), rel=1e-9)
        assert h["noise_std_units_min"] == h["noise_std_units_max"]
        # no noise parameter is trained
        assert not any("noise" in n for n, p in model.named_parameters() if p.requires_grad)


def test_s1_differs_from_s0_only_in_the_likelihood():
    problem = Branin()
    x = _design()
    y = problem(x).unsqueeze(-1)
    m0 = S0Surrogate().fit(x, y, problem.bounds)
    m1 = FixedNoiseGPSurrogate().fit(x, y, problem.bounds)
    assert type(m0.covar_module) is type(m1.covar_module)
    assert type(m0.mean_module) is type(m1.mean_module)
    assert m0.covar_module.ard_num_dims == m1.covar_module.ard_num_dims
    assert repr(m0.covar_module.lengthscale_prior) == repr(m1.covar_module.lengthscale_prior)
    assert repr(m0.covar_module.raw_lengthscale_constraint) == repr(
        m1.covar_module.raw_lengthscale_constraint
    )
    assert type(m0.input_transform) is type(m1.input_transform)
    assert type(m0.outcome_transform) is type(m1.outcome_transform)


class _FailingSurrogate(S0Surrogate):
    def __init__(self, fail_at: int, times: int) -> None:
        super().__init__()
        self.fail_at = fail_at
        self.left = times

    def fit(self, train_x, train_y, bounds):
        if train_x.shape[0] == self.fail_at and self.left > 0:
            self.left -= 1
            raise RuntimeError("synthetic factorisation failure")
        return super().fit(train_x, train_y, bounds)


def test_failure_rule_one_retry_then_failed():
    design = _design()
    once = run_bo_exp15(Branin(), Exploit(), 1, 5, design, _FailingSurrogate(6, 1), (5,))
    assert once["status"] == "complete"
    assert once["train_x"].shape[0] == design.shape[0] + 5
    assert [f["attempt"] for f in once["failures"]] == [1]

    twice = run_bo_exp15(Branin(), Exploit(), 1, 5, design, _FailingSurrogate(6, 2), (5,))
    assert twice["status"] == "failed"
    assert twice["train_x"].shape[0] == 6  # trajectory so far is kept
    assert [f["attempt"] for f in twice["failures"]] == [1, 2]
    assert twice["failures"][0]["n_obs"] == 6


def test_jitter_is_recorded_where_the_warning_is_issued():
    """A singular matrix makes psd_safe_cholesky add jitter. The record must see it even
    when the caller swallows the warning, as optimize_acqf does."""
    import linear_operator.utils.cholesky as chol

    jit = {"max": 0.0, "n_warnings": 0, "n_obs_at_max": None}
    state = {"n_obs": 40, "phase": "proposal"}
    a = torch.ones(3, 3, dtype=torch.double)  # rank one, not positive definite
    before = chol.warnings
    with record_jitter(jit, state):
        with warnings.catch_warnings(record=True):  # swallowed by the caller
            warnings.simplefilter("always")
            chol.psd_safe_cholesky(a)
    assert chol.warnings is before  # restored
    assert jit["n_warnings"] >= 1 and jit["max"] >= 1e-8 and jit["n_obs_at_max"] == 40
    assert jit["n_in_proposal"] == jit["n_warnings"] and jit["max_in_proposal"] == jit["max"]
    assert "n_in_fit" not in jit


def _gpy_objective(x, y, variance, lengthscale, noise=1e-6 + 1e-8):
    """Negative log marginal likelihood of GPy's GPRegression with a zero mean and an
    isotropic Matern-5/2 kernel, written out with NumPy only."""
    import numpy as np

    r = np.sqrt(((x[:, None, :] - x[None, :, :]) ** 2).sum(-1)) / lengthscale
    k = variance * (1 + np.sqrt(5) * r + 5.0 / 3.0 * r**2) * np.exp(-np.sqrt(5) * r)
    k = k + noise * np.eye(len(x))
    chol = np.linalg.cholesky(k)
    alpha = np.linalg.solve(chol.T, np.linalg.solve(chol, y))
    return float(0.5 * y @ alpha + np.log(np.diag(chol)).sum() + 0.5 * len(x) * np.log(2 * np.pi))


def test_s2_matches_their_settings():
    from gpytorch.mlls import ExactMarginalLogLikelihood

    from al_benchmark.surrogates.gp_exp15 import DeAthGPSurrogate

    problem = Branin()
    x = torch.cat([_design(4), _design(5)])  # 8 points, raw units
    y = problem(x).unsqueeze(-1)
    s = DeAthGPSurrogate(seed=0)
    model = s.fit(x, y, problem.bounds)
    h = s.hyperparameters(model)
    assert h["likelihood"] == "FixedNoiseGaussianLikelihood"
    assert h["noise_std_units"] == pytest.approx(1e-6 + 1e-8, rel=1e-12)  # noise plus GPy's jitter
    assert h["noise_raw_units_requested"] == 1e-6 and h["gpy_jitter"] == 1e-8
    assert h["mean"] == "ZeroMean" and len(h["lengthscale"]) == 1
    assert getattr(model, "outcome_transform", None) is None
    assert getattr(model, "input_transform", None) is None
    assert 1e-6 <= h["lengthscale"][0] <= 1e6 and 1e-6 <= h["outputscale"] <= 1e6
    assert 1 <= h["n_restarts_ok"] <= 10
    # the objective minimised is GPy's: summed negative log marginal likelihood
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    model.train()
    ours = float(-mll(model(*model.train_inputs), model.train_targets) * x.shape[0])
    model.eval()
    ref = _gpy_objective(x.numpy(), y.squeeze(-1).numpy(), h["outputscale"], h["lengthscale"][0])
    assert ours == pytest.approx(ref, rel=1e-6, abs=1e-6)
    assert ours == pytest.approx(h["best_objective"], rel=1e-6, abs=1e-6)
    # the kept fit is at least as good as the first start (variance 1, lengthscale 1)
    assert h["best_objective"] <= _gpy_objective(x.numpy(), y.squeeze(-1).numpy(), 1.0, 1.0) + 1e-9
    # the posterior interpolates the data to within the fixed noise
    with torch.no_grad():
        mean = model.posterior(x).mean.squeeze(-1)
    assert float((mean - y.squeeze(-1)).abs().max()) < 1e-2 * float(y.abs().max())


def test_s2_restart_draws_do_not_touch_the_global_stream():
    from al_benchmark.surrogates.gp_exp15 import DeAthGPSurrogate

    problem = Branin()
    x = _design(4)
    y = problem(x).unsqueeze(-1)
    torch.manual_seed(11)
    a = torch.rand(3)
    torch.manual_seed(11)
    DeAthGPSurrogate(seed=5).fit(x, y, problem.bounds)
    b = torch.rand(3)
    assert torch.equal(a, b)
    # same seed, same fit
    h1 = DeAthGPSurrogate(seed=5)
    h2 = DeAthGPSurrogate(seed=5)
    m1, m2 = h1.fit(x, y, problem.bounds), h2.fit(x, y, problem.bounds)
    assert h1.hyperparameters(m1)["lengthscale"] == h2.hyperparameters(m2)["lengthscale"]


def test_j3_arm_is_the_stock_call_with_the_redraw_active():
    """EIDefaultSeeding must equal EI(probe=False) whenever no redraw is triggered, and
    must let BoTorch redraw the raw samples when every raw sample has zero EI."""
    from botorch.acquisition import ExpectedImprovement
    from botorch.optim import optimize_acqf

    from al_benchmark.strategies.exp15_seeding import EIDefaultSeeding
    from al_benchmark.surrogates.gp_exp15 import S0Surrogate

    problem = Branin()
    x = _design(4)
    y = problem(x).unsqueeze(-1)
    model = S0Surrogate().fit(x, y, problem.bounds)
    torch.manual_seed(7)
    a = EI(probe=False).select_next(model, problem.bounds, x, y)
    torch.manual_seed(7)
    b = EIDefaultSeeding().select_next(model, problem.bounds, x, y)
    assert torch.equal(a, b)

    class Counting(ExpectedImprovement):
        pools: list = []

        def forward(self, X):
            Counting.pools.append(int(X.shape[0]))
            return super().forward(X)

    def n_raw(make_visible: bool) -> int:
        from botorch.exceptions.warnings import BadInitialCandidatesWarning

        Counting.pools = []
        acq = Counting(model=model, best_f=torch.tensor(1e9, dtype=torch.double))  # EI = 0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if make_visible:
                warnings.simplefilter("always", category=BadInitialCandidatesWarning)
            optimize_acqf(acq, bounds=problem.bounds, q=1, num_restarts=10, raw_samples=64)
        return sum(n for n in Counting.pools if n >= 64)

    assert n_raw(False) == 64  # warnings suppressed: one pool, no redraw
    assert n_raw(True) == 64 + 128 + 192 + 256  # default behaviour: three redraws
