"""Round-2 post-hoc (exp_13) arms per docs/posthoc_protocol_r2.md (Part 1 committed
cd3b9f7, before any exp_13 cell existed).

Three additive arms. Nothing frozen is modified: the frozen NSGA-II helpers and the
frozen Exploit arm are imported read-only. All three arms are post hoc and enter no
pre-registered criterion.

1. UCBSchedNSGA2 -- UCB with De Ath's beta schedule, NSGA-II regime. The acquisition
   is mu + sqrt(beta_t) sigma (this repository maximises). beta_t is transcribed from
   De Ath (2021)'s released routine, egreedy/acquisition_functions/
   standard_acq_funcs_minimize.py::UCB, branch beta == "theorem2" (the default, which
   run_all_experiments.py uses because it passes no arguments for UCB), with the time
   index of egreedy/acquisition_functions/acq_func_optimisers.py::UCB.__call__
   (t = model.X.shape[0] + 1). The acquisition is maximised by the frozen
   single-objective GA, exactly as the pre-registered UCBNSGA2 arm. Only beta differs.

2. EpsRSNSGA2 -- eps-RS, NSGA-II regime, following his eRandom routine
   (egreedy/acquisition_functions/egreedy_acq_funcs_minimize.py::eRandom). With
   probability 1 - eps the choice is the frozen ExploitNSGA2 selection, with
   probability eps a uniform random point in the box.

3. UCBSched -- UCB with the same schedule, gradient-based regime: optimize_acqf at
   the frozen gradient settings (ten restarts, 64 raw samples), exactly as the frozen
   UCB arm apart from beta.

Line-by-line mapping and residual divergences: docs/exp13_ucb_schedule_audit.md and
docs/exp13_epsrs_audit.md.

RNG discipline. NSGA-II arms: per-cell constant pymoo seed from the
(problem, acquisition, optimizer, run-seed) tuple via the frozen _stable_seed
(pre-registration 4.4a). UCBSchedNSGA2 uses its own acquisition label, so its GA
stream is decorrelated from the fixed-beta UCBNSGA2 arm, as every other pair of arms
is. EpsRSNSGA2 delegates its exploit branch to an ExploitNSGA2 instance built with
the same (seed, problem), so that branch is the Exploit arm's selection under the same
seed; its coin and its uniform draw use a dedicated torch.Generator seeded from the
tuple, never the global stream. UCBSched consumes the global torch stream exactly as
the frozen gradient-based UCB arm does.
"""
import numpy as np
import torch
from botorch.acquisition import UpperConfidenceBound
from botorch.models.model import Model
from botorch.optim import optimize_acqf
from torch import Tensor

from al_benchmark.strategies.base import BaseStrategy
from al_benchmark.strategies.nsga2 import (  # frozen helpers, read-only
    ExploitNSGA2,
    _NSGA2Base,
    _stable_seed,
    nsga2_argmax_acqf,
)

# Constants of De Ath's UCB as his experiments ran it (see module docstring).
DEATH_DELTA = 0.01  # "delta = 0.01  # as specified in section 6 of [2]." (his line 170)
DEATH_A = 1.0  # default argument a=1 (his line 113)
DEATH_B = 1.0  # default argument b=1 (his line 113)


def death_theorem2_beta(
    t: int, d: int, r: float, a: float = DEATH_A, b: float = DEATH_B, delta: float = DEATH_DELTA
) -> float:
    """beta_t of De Ath's UCB, branch ``beta == "theorem2"``.

    Transcription of his lines 176-182 (egreedy @ 4ab1a991)::

        r = np.max(ub - lb)
        beta = 2 * np.log(t ** 2 * 2 * np.pi ** 2 / (3 * delta)) + 2 * d * np.log(
            t ** 2 * d * b * r * np.sqrt(np.log(4 * d * a / delta))
        )

    ``t`` is his time index (number of evaluations so far plus one), ``d`` the
    dimension, ``r`` the largest side length of the box.
    """
    beta = 2 * np.log(t ** 2 * 2 * np.pi ** 2 / (3 * delta)) + 2 * d * np.log(
        t ** 2 * d * b * r * np.sqrt(np.log(4 * d * a / delta))
    )
    return float(beta)


def schedule_beta(bounds: Tensor, n_evals: int) -> float:
    """beta_t for the acquisition step taken after ``n_evals`` evaluations.

    Mirrors his call site: ``t = model.X.shape[0] + 1``, ``d = model.X.shape[1]``,
    ``r = np.max(ub - lb)`` on the problem's own (unscaled) bounds.
    """
    d = int(bounds.shape[-1])
    r = float((bounds[1] - bounds[0]).max())
    beta = death_theorem2_beta(t=int(n_evals) + 1, d=d, r=r)
    if not np.isfinite(beta) or beta <= 0.0:
        raise ValueError(
            f"non-positive or non-finite beta_t={beta} (t={n_evals + 1}, d={d}, r={r})"
        )
    return beta


class UCBSchedNSGA2(_NSGA2Base):
    """UCB with De Ath's Theorem-2 beta schedule, maximised by the frozen GA."""

    _acq_label = "UCB-theorem2"

    def __init__(self, seed: int | None = None, problem: str | None = None) -> None:
        super().__init__(seed, problem)
        self.name = "UCBschedNSGA2"
        self.beta_first: float | None = None
        self.beta_last: float | None = None

    def select_next(
        self, model: Model, bounds: Tensor, train_x: Tensor, train_y: Tensor
    ) -> Tensor:
        beta = schedule_beta(bounds, n_evals=train_x.shape[0])
        if self.beta_first is None:
            self.beta_first = beta
        self.beta_last = beta
        acq = UpperConfidenceBound(model=model, beta=beta)
        return nsga2_argmax_acqf(acq, bounds, self._pymoo_seed())


class UCBSched(BaseStrategy):
    """UCB with De Ath's Theorem-2 beta schedule, gradient-based (optimize_acqf)."""

    def __init__(self, num_restarts: int = 10, raw_samples: int = 64) -> None:
        self.name = "UCBsched"
        self.num_restarts = num_restarts
        self.raw_samples = raw_samples
        self.beta_first: float | None = None
        self.beta_last: float | None = None

    def select_next(
        self, model: Model, bounds: Tensor, train_x: Tensor, train_y: Tensor
    ) -> Tensor:
        beta = schedule_beta(bounds, n_evals=train_x.shape[0])
        if self.beta_first is None:
            self.beta_first = beta
        self.beta_last = beta
        acq = UpperConfidenceBound(model=model, beta=beta)
        candidate, _ = optimize_acqf(
            acq_function=acq,
            bounds=bounds,
            q=1,
            num_restarts=self.num_restarts,
            raw_samples=self.raw_samples,
        )
        return candidate


class EpsRSNSGA2(BaseStrategy):
    """eps-RS under NSGA-II: the frozen Exploit selection with probability 1 - eps,
    else a uniform random point in the box (De Ath's eRandom)."""

    _acq_label = "eps-RS"
    _optimizer = "nsga"

    def __init__(
        self, eps: float = 0.1, seed: int | None = None, problem: str | None = None
    ) -> None:
        if not 0.0 <= eps <= 1.0:
            raise ValueError(f"eps must be in [0, 1], got {eps}")
        self.eps = eps
        self._run_seed = seed
        self._problem = problem
        self._exploit = ExploitNSGA2(seed=seed, problem=problem)
        self._rng: torch.Generator | None = None
        self.name = "epsRSNSGA2"
        self.n_explore = 0
        self.n_exploit = 0

    def _generator(self) -> torch.Generator:
        if self._rng is None:
            if self._run_seed is None:
                self._run_seed = int(torch.initial_seed())
            self._rng = torch.Generator()
            label = self._acq_label + "/coin"
            self._rng.manual_seed(
                _stable_seed(self._problem, label, self._optimizer, self._run_seed)
            )
        return self._rng

    def select_next(
        self, model: Model, bounds: Tensor, train_x: Tensor, train_y: Tensor
    ) -> Tensor:
        gen = self._generator()
        coin = torch.rand(1, generator=gen).item()
        if coin < self.eps:
            # his: Xnew = np.random.uniform(lb, ub)  (no constraint function on these problems)
            self.n_explore += 1
            lower, upper = bounds[0], bounds[1]
            u = torch.rand(1, bounds.shape[-1], generator=gen, dtype=bounds.dtype)
            return lower + (upper - lower) * u
        # his: return X[np.argmin(mu.ravel()), :]  (best posterior mean; argmax here)
        self.n_exploit += 1
        return self._exploit.select_next(model, bounds, train_x, train_y)
