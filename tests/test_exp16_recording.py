"""Round 4 (exp_16): the recording class must not change any proposal of the J3 class.

On a fixed fitted fixed-noise model and from the same state of the random stream, the J3
class and the recording class return bit-identical proposals, once in a state where raw
samples have positive EI and once in a state where every raw sample has EI exactly zero, so
that BoTorch's initialiser ends with its fallback warning. The warnings of the calling
process are suppressed, as in the worker processes of the runners.
"""
import sys
import warnings
from pathlib import Path

import torch

from al_benchmark.strategies.exp15_seeding import EIDefaultSeeding
from al_benchmark.strategies.exp16_recording import EIDefaultSeedingRecorded
from al_benchmark.surrogates.gp_exp15 import FixedNoiseGPSurrogate

ROOT = Path(__file__).parent.parent


def _fit(train_x, train_y, bounds):
    surrogate = FixedNoiseGPSurrogate(floor="lowered")
    with surrogate.run_context():
        return surrogate, surrogate.fit(train_x, train_y, bounds)


def _propose(strategy, surrogate, model, bounds, train_x, train_y, seed):
    with surrogate.run_context(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.manual_seed(seed)
        return strategy.select_next(model, bounds, train_x, train_y)


def _positive_state():
    torch.manual_seed(0)
    bounds = torch.tensor([[0.0, 0.0], [1.0, 1.0]], dtype=torch.float64)
    x = torch.rand(8, 2, dtype=torch.float64)
    y = (-(x - 0.3).pow(2).sum(-1, keepdim=True))
    return bounds, x, y


def _zero_state():
    # A linear function on a dense grid with its maximum at the upper bound. The posterior
    # standard deviation is tiny everywhere, so EI underflows to exactly zero at every raw
    # sample that is not at the bound itself.
    bounds = torch.tensor([[0.0], [1.0]], dtype=torch.float64)
    x = torch.linspace(0.0, 1.0, 201, dtype=torch.float64).unsqueeze(-1)
    y = 1000.0 * x
    return bounds, x, y


def test_recording_class_equals_j3_class_with_positive_raw_samples():
    bounds, x, y = _positive_state()
    surrogate, model = _fit(x, y, bounds)
    for seed in (1, 2, 3):
        rec = EIDefaultSeedingRecorded()
        a = _propose(EIDefaultSeeding(), surrogate, model, bounds, x, y, seed)
        b = _propose(rec, surrogate, model, bounds, x, y, seed)
        assert torch.equal(a, b)
        assert rec.fallback_n_obs == [] and rec.n_calls == 1


def test_recording_class_equals_j3_class_when_the_initialiser_falls_back():
    bounds, x, y = _zero_state()
    surrogate, model = _fit(x, y, bounds)
    n_fallback = 0
    for seed in (1, 2, 3):
        rec = EIDefaultSeedingRecorded()
        a = _propose(EIDefaultSeeding(), surrogate, model, bounds, x, y, seed)
        b = _propose(rec, surrogate, model, bounds, x, y, seed)
        assert torch.equal(a, b)
        assert rec.n_calls == 1
        assert rec.fallback_n_obs in ([], [x.shape[0]])
        n_fallback += len(rec.fallback_n_obs)
    assert n_fallback >= 1, "the zero-EI state did not trigger the fallback in any of three calls"


def test_j4_runner_contract():
    sys.path.insert(0, str(ROOT / "experiments"))
    import run_exp15_noise as r15
    import run_exp16_default_fixed as r16

    assert r16.JOB_TOTAL == 300 and r16.TEN == r15.TEN
    assert r16.SEEDING == r15.SEEDING["EIdefault"]
    assert r16.PROTOCOL == "docs/posthoc_protocol_r4.md@exp16-protocol"
    assert type(r16._make_strategy(False)) is EIDefaultSeeding
    assert type(r16._make_strategy(True)) is EIDefaultSeedingRecorded
    a = r16._leading_agreement
    import numpy as np

    u = np.arange(12.0).reshape(6, 2)
    v = u.copy()
    assert a(u, v) == 6
    v[4, 1] += 1e-12
    assert a(u, v) == 4
