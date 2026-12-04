"""EI with BoTorch's default restart seeding (round 3, job J3, docs/posthoc_protocol_r3.md).

The frozen EI cells were produced with the probe on. The probe draws 64 Sobol points and
picks the ten restart points with ``initialize_q_batch``. A stock call
``optimize_acqf(num_restarts=10, raw_samples=64)`` on ``ExpectedImprovement`` instead uses
BoTorch's default for non-negative acquisition functions, ``initialize_q_batch_nonneg``.

This arm is ``EI(probe=False)``, i.e. the stock call of the frozen helper
``optimize_improvement_acqf``, with one addition. BoTorch draws a larger raw-sample pool
when the initialiser reports that no raw sample has a positive value. It learns this from
a warning that it records. The worker processes of this repository suppress all warnings,
and a suppressed warning is not recorded, so the redraw would never happen. The arm makes
that one warning class visible while it proposes, so that the default path behaves as it
does under Python's default warning filters. Nothing else differs from ``EI(probe=False)``.
"""
import warnings

from botorch.exceptions.warnings import BadInitialCandidatesWarning
from botorch.models.model import Model
from torch import Tensor

from al_benchmark.strategies.ei import EI


class EIDefaultSeeding(EI):
    """Expected Improvement through the stock ``optimize_acqf`` call."""

    def __init__(self, num_restarts: int = 10, raw_samples: int = 64) -> None:
        super().__init__(num_restarts=num_restarts, raw_samples=raw_samples, probe=False)
        self.name = "EI (BoTorch default restart seeding)"

    def select_next(self, model: Model, bounds: Tensor, train_x: Tensor, train_y: Tensor) -> Tensor:
        with warnings.catch_warnings():
            warnings.simplefilter("always", category=BadInitialCandidatesWarning)
            return super().select_next(model, bounds, train_x, train_y)
