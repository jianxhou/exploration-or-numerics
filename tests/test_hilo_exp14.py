"""exp_14 (docs/hilo_exploratory_protocol.md): noisy BO loop, shared designs and noise,
recommendation bookkeeping, and the noise-aware reference arm."""
import sys
import warnings
from pathlib import Path

import torch

from al_benchmark.core.noisy_loop import objective_range, run_bo_noisy
from al_benchmark.problems.synthetic import Branin
from al_benchmark.strategies.exploit import Exploit
from al_benchmark.strategies.hilo_exp14 import LogNEI
from al_benchmark.strategies.ucb import UCB

sys.path.insert(0, str(Path(__file__).parent.parent / "experiments"))
import run_exp14_hilo as R  # noqa: E402

T = 10


def _run(strategy, noise_sd, seed=1):
    z = R.noise_draws("Branin", seed)[:T]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_bo_noisy(Branin(), strategy, seed=seed, n_total=T, noise_sd=noise_sd, noise_z=z)


def test_objective_range_is_fixed_and_positive():
    a, b = objective_range(Branin()), objective_range(Branin())
    assert a == b and a > 0


def test_noise_draws_depend_on_problem_and_seed_only():
    assert torch.equal(R.noise_draws("Branin", 3), R.noise_draws("Branin", 3))
    assert not torch.equal(R.noise_draws("Branin", 3), R.noise_draws("Branin", 4))
    assert not torch.equal(R.noise_draws("Branin", 3), R.noise_draws("Hartmann6", 3))
    assert R.noise_draws("Branin", 3).shape == (R.T_TOTAL,)


def test_arms_share_initial_design_and_noise_sequence():
    sd = 0.2 * objective_range(Branin())
    a, b = _run(Exploit(), sd), _run(UCB(beta=2.0), sd)
    assert a.n_init == b.n_init == 4
    assert torch.equal(a.train_x[:4], b.train_x[:4])
    assert torch.allclose((a.y - a.f) / sd, (b.y - b.f) / sd, atol=1e-9)
    assert torch.allclose((a.y - a.f) / sd, R.noise_draws("Branin", 1)[:T], atol=1e-9)


def test_lengths_and_recommendations():
    res = _run(Exploit(), 0.05 * objective_range(Branin()))
    assert res.train_x.shape == (T, 2) and res.f.shape == (T,) and res.y.shape == (T,)
    assert len(res.rec_index) == T - res.n_init + 1
    for k, idx in enumerate(res.rec_index):
        assert 0 <= idx < res.n_init + k
    assert torch.allclose(res.f, Branin()(res.train_x))


def test_zero_noise_gives_noise_free_observations():
    res = _run(Exploit(), 0.0)
    assert torch.equal(res.y, res.f)


def test_lognei_returns_a_point_in_the_box():
    res = _run(LogNEI(), 0.2 * objective_range(Branin()))
    lo, hi = Branin().bounds[0], Branin().bounds[1]
    assert bool((res.train_x >= lo).all()) and bool((res.train_x <= hi).all())
    assert bool(torch.isfinite(res.y).all())


def test_runner_declares_the_protocol_cell_count():
    assert R.N_EXPECTED == 1680 and len(R._tasks(R.ARMS)) == 1680
