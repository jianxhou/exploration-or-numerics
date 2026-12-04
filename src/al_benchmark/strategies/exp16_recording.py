"""EI with BoTorch's default restart rule, with a record of the initialiser's fallback
(round 4, job J4, docs/posthoc_protocol_r4.md).

The arm is the J3 class of round 3, ``EIDefaultSeeding``, used unchanged. This subclass
adds one record. When the rule for non-negative acquisition functions reports that no raw
sample is positive, BoTorch 0.17.2 draws 64, 128, 192 and 256 raw samples in turn. If the
fourth pool has no positive value either, ``gen_batch_initial_conditions`` issues the
warning "Unable to find non-zero acquisition function values - initial conditions are
being selected randomly." and returns ten randomly chosen points of the last pool.

``select_next`` calls the J3 class inside ``warnings.catch_warnings(record=True)`` with the
filter of the J3 class and notes the number of observations at which that message was
caught. Catching a warning draws no random number and changes no numerical step. A unit
test (tests/test_exp16_recording.py) checks that the proposal equals the one of the J3
class bit for bit from the same state of the random stream.
"""
import warnings

from botorch.exceptions.warnings import BadInitialCandidatesWarning
from botorch.models.model import Model
from torch import Tensor

from al_benchmark.strategies.exp15_seeding import EIDefaultSeeding

FALLBACK_MESSAGE = "Unable to find non-zero acquisition function values"


class EIDefaultSeedingRecorded(EIDefaultSeeding):
    """The J3 arm with a list of the iterations at which the initialiser fell back."""

    def __init__(self, num_restarts: int = 10, raw_samples: int = 64) -> None:
        super().__init__(num_restarts=num_restarts, raw_samples=raw_samples)
        self.n_calls = 0
        self.fallback_n_obs: list[int] = []

    def select_next(self, model: Model, bounds: Tensor, train_x: Tensor, train_y: Tensor) -> Tensor:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", category=BadInitialCandidatesWarning)
            candidate = super().select_next(model, bounds, train_x, train_y)
        self.n_calls += 1
        if any(issubclass(w.category, BadInitialCandidatesWarning)
               and FALLBACK_MESSAGE in str(w.message) for w in caught):
            self.fallback_n_obs.append(int(train_x.shape[0]))
        return candidate
