"""BO loop of the round-3 ablation (exp_15, docs/posthoc_protocol_r3.md).

``run_bo_exp15`` repeats ``al_benchmark.core.bo_loop.run_bo`` statement by statement
for the case used by the frozen gradient-based matrices (an injected initial design,
maximisation, one model fit per iteration, one call of ``strategy.select_next``). The
frozen loop is not edited. The additions are the ones the protocol declares:

* the surrogate is an argument (S0 is the frozen ``GPSurrogate``);
* fitted hyperparameters are stored for the models fitted to the first 50 and 100
  observations, and for one extra model fitted to all 250 observations after the last
  evaluation, which the run does not use;
* every jitter value that GPyTorch adds to a factorisation is recorded. BoTorch records
  and drops such warnings inside ``optimize_acqf``, so the record is taken where the
  warning is issued (``linear_operator.utils.cholesky``), through a pass-through object
  that notes the value and then issues the same warning. No numerical step changes;
* the failure rule: an iteration whose fit or proposal raises, or whose proposal or
  new observation is not finite, is repeated once with the same data; if it fails
  again the run stops and returns the trajectory so far with ``status = "failed"``.

A unit test (tests/test_exp15_loop.py) checks that with S0 the trajectory equals the
one of ``run_bo`` bit for bit.
"""
import re
from contextlib import contextmanager, nullcontext

import torch
from torch import Tensor

from al_benchmark.problems.base import BaseProblem
from al_benchmark.strategies.base import BaseStrategy

_JITTER_RE = re.compile(r"added jitter of ([0-9.eE+-]+)")


class _WarnProxy:
    """Stands in for the ``warnings`` module inside linear_operator's Cholesky helper.
    ``warn`` notes the message and forwards the call unchanged."""

    def __init__(self, real, sink) -> None:
        self._real = real
        self._sink = sink

    def warn(self, message, *args, **kwargs):
        self._sink(str(message))
        return self._real.warn(message, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._real, name)


def _note_jitter(message: str, jitter: dict, n_obs: int, phase: str = "fit") -> None:
    m = _JITTER_RE.search(message)
    if m is None:
        return
    try:
        val = float(m.group(1))
    except ValueError:
        return
    jitter["n_warnings"] += 1
    if val > jitter["max"]:
        jitter["max"] = val
        jitter["n_obs_at_max"] = int(n_obs)
    # the same record split by phase: model fit, or proposal step (posterior calls made by
    # the acquisition function and its optimiser)
    key = "fit" if phase == "fit" else "proposal"
    jitter[f"n_in_{key}"] = jitter.get(f"n_in_{key}", 0) + 1
    jitter[f"max_in_{key}"] = max(jitter.get(f"max_in_{key}", 0.0), val)


@contextmanager
def record_jitter(jitter: dict, state: dict):
    """Record every 'added jitter of ...' warning of psd_safe_cholesky while active."""
    import linear_operator.utils.cholesky as chol

    real = chol.warnings
    chol.warnings = _WarnProxy(
        real, lambda msg: _note_jitter(msg, jitter, state["n_obs"], state.get("phase", "fit")))
    try:
        yield
    finally:
        chol.warnings = real


def run_bo_exp15(
    problem: BaseProblem,
    strategy: BaseStrategy,
    seed: int,
    n_iter: int,
    initial_design: Tensor,
    surrogate,
    snapshot_at: tuple[int, ...] = (50, 100, 250),
) -> dict:
    """Run one cell. Returns a dict with the trajectory and the round-3 records.

    ``surrogate`` needs ``fit(train_x, train_y, bounds) -> model``,
    ``hyperparameters(model) -> dict`` and may define ``run_context()``, a context
    manager held for the whole run (used by S1 and S2 for the fixed-noise floor).
    """
    ctx = surrogate.run_context() if hasattr(surrogate, "run_context") else nullcontext()
    jitter = {"max": 0.0, "n_warnings": 0, "n_obs_at_max": None, "n_in_fit": 0,
              "max_in_fit": 0.0, "n_in_proposal": 0, "max_in_proposal": 0.0}
    state = {"n_obs": 0, "phase": "fit"}
    with ctx, record_jitter(jitter, state):
        torch.manual_seed(seed)

        train_x = torch.as_tensor(initial_design, dtype=problem.bounds.dtype)
        if train_x.ndim != 2 or train_x.shape[-1] != problem.dim:
            raise ValueError(
                f"initial_design must be (M, {problem.dim}); got {tuple(train_x.shape)}"
            )
        n_init = train_x.shape[0]
        train_y = problem(train_x).unsqueeze(-1)

        failures: list[dict] = []
        hyper: dict[str, dict] = {}
        status = "complete"

        for _ in range(n_iter):
            n_obs = int(train_x.shape[0])
            state["n_obs"] = n_obs
            attempt = 0
            while True:
                try:
                    state["phase"] = "fit"
                    model = surrogate.fit(train_x, train_y, problem.bounds)
                    if n_obs in snapshot_at and str(n_obs) not in hyper:
                        hyper[str(n_obs)] = surrogate.hyperparameters(model)
                    state["phase"] = "proposal"
                    candidate = strategy.select_next(
                        model=model,
                        bounds=problem.bounds,
                        train_x=train_x,
                        train_y=train_y,
                    )
                    if not bool(torch.isfinite(candidate).all()):
                        raise FloatingPointError("proposal is not finite")
                    new_y = problem(candidate).unsqueeze(-1)
                    if not bool(torch.isfinite(new_y).all()):
                        raise FloatingPointError("new observation is not finite")
                    break
                except Exception as exc:  # noqa: BLE001 -- the failure rule covers every error
                    attempt += 1
                    failures.append(
                        {
                            "n_obs": n_obs,
                            "attempt": attempt,
                            "error_type": type(exc).__name__,
                            "error": str(exc)[:300],
                        }
                    )
                    if attempt >= 2:
                        status = "failed"
                        break
            if status == "failed":
                break

            train_x = torch.cat([train_x, candidate])
            train_y = torch.cat([train_y, new_y])

        # Extra fit on all observations, for the hyperparameter record only. The run is
        # already complete, so an error here is recorded and does not fail the cell.
        n_obs = int(train_x.shape[0])
        state["n_obs"] = n_obs
        state["phase"] = "fit"
        if status == "complete" and n_obs in snapshot_at and str(n_obs) not in hyper:
            try:
                model = surrogate.fit(train_x, train_y, problem.bounds)
                hyper[str(n_obs)] = surrogate.hyperparameters(model)
            except Exception as exc:  # noqa: BLE001
                hyper[str(n_obs)] = {"error_type": type(exc).__name__, "error": str(exc)[:300]}

    return {
        "status": status,
        "n_init": int(n_init),
        "train_x": train_x,
        "train_y": train_y,
        "failures": failures,
        "jitter": jitter,
        "hyper": hyper,
        "probe": getattr(strategy, "probe_log", None),
    }
