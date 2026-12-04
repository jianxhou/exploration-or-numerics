"""Noise-aware reference arm for exp_14 (docs/hilo_exploratory_protocol.md).

LogNEI: BoTorch's ``qLogNoisyExpectedImprovement`` with q = 1, which integrates over
the unknown value of the incumbent, optimised with ``optimize_acqf`` at the frozen
gradient-based settings (ten restarts, 64 raw samples). The other six arms of exp_14
are the gradient-based strategy classes of the main study. EI and LogEI are constructed
without the diagnostic probe, so BoTorch seeds EI's restarts with its rule for
non-negative acquisition functions (initialize_q_batch_nonneg), where the main study's
EI (probe on) and the other arms here use initialize_q_batch. Restart count and raw
samples are the same.
"""
from botorch.acquisition.logei import qLogNoisyExpectedImprovement
from botorch.models.model import Model
from botorch.optim import optimize_acqf
from torch import Tensor

from al_benchmark.strategies.base import BaseStrategy


class LogNEI(BaseStrategy):
    def __init__(self, num_restarts: int = 10, raw_samples: int = 64) -> None:
        self.name = "LogNEI"
        self.num_restarts = num_restarts
        self.raw_samples = raw_samples

    def select_next(
        self, model: Model, bounds: Tensor, train_x: Tensor, train_y: Tensor
    ) -> Tensor:
        acq = qLogNoisyExpectedImprovement(model=model, X_baseline=train_x)
        candidate, _ = optimize_acqf(
            acq_function=acq,
            bounds=bounds,
            q=1,
            num_restarts=self.num_restarts,
            raw_samples=self.raw_samples,
        )
        return candidate
