"""BO loop with additive Gaussian observation noise (exp_14, docs/hilo_exploratory_protocol.md).

A separate loop: ``run_bo`` in ``bo_loop.py`` is frozen with the main matrices and is not
modified. Differences from ``run_bo``: each evaluation returns f(x) plus noise, the
noise-free value is recorded next to the noisy one, and at every model fit the
recommended design (the evaluated point with the highest posterior mean) is recorded.
The initial design is the same seeded Sobol draw as ``run_bo``'s fallback, so it is
identical across arms for a given problem and seed.
"""
from dataclasses import dataclass

import torch
from botorch.utils.sampling import draw_sobol_samples
from torch import Tensor

from al_benchmark.problems.base import BaseProblem
from al_benchmark.strategies.base import BaseStrategy
from al_benchmark.surrogates.gp import GPSurrogate

RANGE_SAMPLE = 65536  # 2**16 scrambled Sobol points
RANGE_SEED = 0


@dataclass
class NoisyBOResult:
    train_x: Tensor  # (T, d)
    f: Tensor  # (T,) noise-free values
    y: Tensor  # (T,) observed values
    rec_index: list[int]  # entry k: recommendation under the model of the first n_init + k points
    n_init: int


def objective_range(problem: BaseProblem) -> float:
    """max f - min f over a fixed scrambled Sobol sample of the domain."""
    x = draw_sobol_samples(bounds=problem.bounds, n=RANGE_SAMPLE, q=1, seed=RANGE_SEED).squeeze(1)
    f = problem(x)
    return float(f.max() - f.min())


def _recommend(model, train_x: Tensor) -> int:
    with torch.no_grad():
        mean = model.posterior(train_x).mean.squeeze(-1)
    return int(torch.argmax(mean))


def run_bo_noisy(
    problem: BaseProblem,
    strategy: BaseStrategy,
    seed: int,
    n_total: int,
    noise_sd: float,
    noise_z: Tensor,
) -> NoisyBOResult:
    """``noise_z``: (n_total,) standard normal draws indexed by evaluation number, shared
    across arms and noise levels (common random numbers)."""
    if noise_z.shape != (n_total,):
        raise ValueError(f"noise_z must have shape ({n_total},); got {tuple(noise_z.shape)}")
    torch.manual_seed(seed)
    n_init = 2 * problem.dim
    train_x = draw_sobol_samples(bounds=problem.bounds, n=n_init, q=1).squeeze(1)
    f = problem(train_x)
    y = f + noise_sd * noise_z[:n_init]
    rec: list[int] = []
    surrogate = GPSurrogate()
    for i in range(n_init, n_total):
        model = surrogate.fit(train_x, y.unsqueeze(-1), problem.bounds)
        rec.append(_recommend(model, train_x))
        cand = strategy.select_next(
            model=model, bounds=problem.bounds, train_x=train_x, train_y=y.unsqueeze(-1)
        )
        f_new = problem(cand)
        train_x = torch.cat([train_x, cand])
        f = torch.cat([f, f_new])
        y = torch.cat([y, f_new + noise_sd * noise_z[i : i + 1]])
    model = surrogate.fit(train_x, y.unsqueeze(-1), problem.bounds)
    rec.append(_recommend(model, train_x))
    return NoisyBOResult(train_x=train_x, f=f, y=y, rec_index=rec, n_init=n_init)
