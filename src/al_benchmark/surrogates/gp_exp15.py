"""Surrogate variants of the round-3 ablation (exp_15, docs/posthoc_protocol_r3.md).

S0  the frozen default, ``al_benchmark.surrogates.gp.GPSurrogate``, used unchanged.
    BoTorch 0.17.2 defaults: RBF kernel with ARD, inferred Gaussian noise.
S1  S0 with the observation-noise variance fixed at 1e-6 in raw objective units for
    every observation (``train_Yvar``). Kernel, lengthscale prior, mean, input
    normalisation, outcome standardisation and fitting routine are those of S0.
S2  the surrogate settings of the released code of De Ath et al., re-implemented
    here (docs/exp15_surrogate_audit.md gives their line against ours).

Every class has ``fit(train_x, train_y, bounds)`` with the contract of the frozen
surrogate (raw-scale inputs and outputs, transforms inside the model) and
``hyperparameters(model)``, which returns the fitted values the protocol stores.
"""
from contextlib import nullcontext

import gpytorch
import torch
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.models.transforms.input import Normalize
from botorch.models.transforms.outcome import Standardize
from gpytorch.mlls import ExactMarginalLogLikelihood
from torch import Tensor

from al_benchmark.surrogates.gp import GPSurrogate

RAW_NOISE = 1e-6  # the value fixed in the released code of De Ath et al.
# GPyTorch rounds fixed noise up to settings.min_fixed_noise (1e-6 in double precision,
# applied once, when the likelihood is built). Under ``floor="lowered"`` the floor is set
# to this value, far below any standardised noise that can occur, so that 1e-6 in raw
# units is honoured after standardisation.
LOWERED_FLOOR = 1e-30


def _floor_context(floor: str):
    if floor == "lowered":
        return gpytorch.settings.min_fixed_noise(
            float_value=LOWERED_FLOOR, double_value=LOWERED_FLOOR, half_value=LOWERED_FLOOR
        )
    if floor == "default":
        return nullcontext()
    raise ValueError(f"unknown floor setting {floor!r}")


def _f(t) -> float:
    return float(torch.as_tensor(t).detach().reshape(-1)[0])


def _common(model) -> dict:
    out = {
        "likelihood": type(model.likelihood).__name__,
        "kernel": type(model.covar_module).__name__,
        "mean": type(model.mean_module).__name__,
        "n_obs": int(model.train_targets.shape[-1]),
    }
    ot = getattr(model, "outcome_transform", None)
    if ot is not None:
        out["y_std"] = _f(ot.stdvs)
        out["y_mean"] = _f(ot.means)
    else:
        out["y_std"] = 1.0
        out["y_mean"] = 0.0
    if hasattr(model.mean_module, "constant"):
        out["mean_constant"] = _f(model.mean_module.constant)
    return out


class S0Surrogate(GPSurrogate):
    """The frozen default surrogate. ``fit`` is inherited and not overridden."""

    name = "S0"

    @staticmethod
    def hyperparameters(model) -> dict:
        out = _common(model)
        noise = _f(model.likelihood.noise)
        out["noise_std_units"] = noise
        out["noise_raw_units"] = noise * out["y_std"] ** 2
        out["lengthscale"] = [float(v) for v in model.covar_module.lengthscale.detach().reshape(-1)]
        out["outputscale"] = None  # the default kernel of BoTorch 0.17.2 has no outputscale
        return out


class FixedNoiseGPSurrogate:
    """S1: the default surrogate with the noise variance fixed in raw units."""

    name = "S1"

    def __init__(self, raw_noise: float = RAW_NOISE, floor: str = "lowered") -> None:
        self.raw_noise = float(raw_noise)
        self.floor = floor
        self.model: SingleTaskGP | None = None

    def run_context(self):
        return _floor_context(self.floor)

    def fit(self, train_x: Tensor, train_y: Tensor, bounds: Tensor) -> SingleTaskGP:
        dim = train_x.shape[-1]
        with _floor_context(self.floor):
            self.model = SingleTaskGP(
                train_x,
                train_y,
                train_Yvar=torch.full_like(train_y, self.raw_noise),
                input_transform=Normalize(d=dim, bounds=bounds),
                outcome_transform=Standardize(m=1),
            )
            mll = ExactMarginalLogLikelihood(self.model.likelihood, self.model)
            fit_gpytorch_mll(mll)
        return self.model

    def hyperparameters(self, model) -> dict:
        out = _common(model)
        noise = model.likelihood.noise.detach().reshape(-1)
        out["noise_std_units"] = float(noise[0])
        out["noise_std_units_min"] = float(noise.min())
        out["noise_std_units_max"] = float(noise.max())
        out["noise_raw_units"] = float(noise[0]) * out["y_std"] ** 2
        out["noise_raw_units_requested"] = self.raw_noise
        out["floor"] = self.floor
        out["lengthscale"] = [float(v) for v in model.covar_module.lengthscale.detach().reshape(-1)]
        out["outputscale"] = None
        return out


class DeAthGPSurrogate:
    """S2: the surrogate settings of the released code of De Ath et al.

    Their lines (egreedy/optimizer.py, ``perform_BO_iteration``)::

        kernel = gp.kern.Matern52(input_dim=Xtr.shape[1], ARD=False)
        model = gp.models.GPRegression(Xtr, Ytr, kernel, normalizer=False)
        model.constrain_positive("")
        model[kern_variance].constrain_bounded(1e-6, 1e6, warning=False)
        model[kern_lengthscale].constrain_bounded(1e-6, 1e6, warning=False)
        model[gaussian_noise].constrain_fixed(1e-6, warning=False)
        model.optimize_restarts(optimizer="lbfgs", num_restarts=10, num_processes=1, verbose=False)

    Re-implementation: zero mean, isotropic Matern-5/2 kernel with a signal variance, raw
    inputs and raw outputs (no input scaling, no output normaliser), Gaussian noise fixed at
    1e-6, signal variance and lengthscale bounded in [1e-6, 1e6] through the same logistic
    reparametrisation (paramz ``Logistic``, GPyTorch ``Interval``). GPy's exact inference
    adds a constant 1e-8 to the diagonal next to the noise (``diag.add(Ky, variance+1e-8)``),
    so the training covariance here is K + (1e-6 + 1e-8) I as well. The negative log
    marginal likelihood, summed over the data as in GPy, is minimised with SciPy's L-BFGS-B
    (``maxfun = maxiter = 1000``, SciPy's default tolerances, as paramz's ``opt_lbfgsb``
    calls it) from ten starting points: the first at variance 1 and lengthscale 1 (GPy's
    defaults), the other nine drawn from a standard normal on the unconstrained parameters
    (paramz ``randomize``). The fit with the lowest objective is kept. A new model is built
    at every iteration. docs/exp15_surrogate_audit.md lists what still differs.
    """

    name = "S2"
    N_RESTARTS = 10
    BOUND_LO, BOUND_HI = 1e-6, 1e6
    MAXITER = 1000
    GPY_JITTER = 1e-8  # constant added to the diagonal by GPy's exact inference
    ALLOWED_FAILURES = 10  # paramz: consecutive failed objective evaluations before it raises
    _SEED_OFFSET = 0x5332  # 'S2'

    def __init__(self, seed: int, raw_noise: float = RAW_NOISE) -> None:
        self.raw_noise = float(raw_noise)
        self.model: SingleTaskGP | None = None
        # Restart draws use their own generator, seeded from the run seed. The global
        # torch stream, which the acquisition optimiser consumes, is not touched.
        self._gen = torch.Generator()
        self._gen.manual_seed(int(seed) + self._SEED_OFFSET)
        self._last_fit: dict = {}

    def run_context(self):
        return nullcontext()

    def _build(self, train_x: Tensor, train_y: Tensor) -> SingleTaskGP:
        from gpytorch.constraints import Interval
        from gpytorch.kernels import MaternKernel, ScaleKernel
        from gpytorch.means import ZeroMean

        covar = ScaleKernel(
            MaternKernel(
                nu=2.5,
                ard_num_dims=None,
                lengthscale_constraint=Interval(self.BOUND_LO, self.BOUND_HI),
            ),
            outputscale_constraint=Interval(self.BOUND_LO, self.BOUND_HI),
        )
        return SingleTaskGP(
            train_x,
            train_y,
            train_Yvar=torch.full_like(train_y, self.raw_noise + self.GPY_JITTER),
            covar_module=covar,
            mean_module=ZeroMean(),
            outcome_transform=None,
            input_transform=None,
        )

    def fit(self, train_x: Tensor, train_y: Tensor, bounds: Tensor) -> SingleTaskGP:
        import numpy as np
        from scipy.optimize import fmin_l_bfgs_b

        model = self._build(train_x, train_y)
        mll = ExactMarginalLogLikelihood(model.likelihood, model)
        n = int(train_y.shape[0])
        covar = model.covar_module
        p_var, p_len = covar.raw_outputscale, covar.base_kernel.raw_lengthscale
        for p in model.parameters():
            p.requires_grad_(False)
        p_var.requires_grad_(True)
        p_len.requires_grad_(True)

        def set_raw(x) -> None:
            with torch.no_grad():
                p_var.copy_(torch.as_tensor(x[0], dtype=p_var.dtype).reshape(p_var.shape))
                p_len.copy_(torch.as_tensor(x[1], dtype=p_len.dtype).reshape(p_len.shape))

        state = {"fails": 0, "grad": np.zeros(2)}

        def f_df(x):
            set_raw(x)
            try:
                model.train()
                out = model(*model.train_inputs)
                loss = -mll(out, model.train_targets) * n  # summed, as GPy's objective
                g = torch.autograd.grad(loss, [p_var, p_len])
                val = float(loss)
                grad = np.array([float(g[0].reshape(-1)[0]), float(g[1].reshape(-1)[0])])
                if not (np.isfinite(val) and np.isfinite(grad).all()):
                    raise FloatingPointError("objective or gradient not finite")
                state["fails"] = 0
                state["grad"] = grad
                return val, grad
            except Exception:
                # paramz returns infinity and the last gradient, clipped, for up to ten
                # consecutive failed evaluations, then raises (Model._objective_grads).
                if state["fails"] >= self.ALLOWED_FAILURES:
                    raise
                state["fails"] += 1
                return float(np.inf), np.clip(state["grad"], -1e10, 1e10)

        with torch.no_grad():
            one = torch.tensor(1.0, dtype=train_x.dtype)
            x_first = np.array([
                float(covar.raw_outputscale_constraint.inverse_transform(one)),
                float(covar.base_kernel.raw_lengthscale_constraint.inverse_transform(one)),
            ])
        runs = []
        for i in range(self.N_RESTARTS):
            if i == 0:
                x0 = x_first
            else:
                x0 = torch.randn(2, generator=self._gen, dtype=torch.double).numpy()
            state["fails"] = 0
            state["grad"] = np.zeros(2)
            try:
                x_opt, f_opt, _info = fmin_l_bfgs_b(
                    f_df, x0, maxfun=self.MAXITER, maxiter=self.MAXITER
                )
                if np.isfinite(f_opt):
                    runs.append((float(f_opt), np.asarray(x_opt, dtype=np.float64), i))
            except Exception:  # noqa: BLE001 -- a restart that raises is discarded
                continue
        if not runs:
            raise RuntimeError("S2: none of the ten hyperparameter fits succeeded")
        f_best, x_best, i_best = min(runs, key=lambda r: r[0])
        set_raw(x_best)
        for p in model.parameters():
            p.requires_grad_(False)
        model.eval()
        self._last_fit = {
            "n_restarts_ok": len(runs),
            "best_restart": int(i_best),
            "best_objective": float(f_best),
        }
        self.model = model
        return model

    def hyperparameters(self, model) -> dict:
        out = _common(model)
        noise = model.likelihood.noise.detach().reshape(-1)
        out["noise_std_units"] = float(noise[0])  # no standardisation: equal to raw units
        out["noise_std_units_min"] = float(noise.min())
        out["noise_std_units_max"] = float(noise.max())
        out["noise_raw_units"] = float(noise[0])
        out["noise_raw_units_requested"] = self.raw_noise
        out["gpy_jitter"] = self.GPY_JITTER
        out["kernel"] = "ScaleKernel(MaternKernel nu=2.5, no ARD)"
        out["lengthscale"] = [_f(model.covar_module.base_kernel.lengthscale)]
        out["lengthscale_units"] = "raw input units"
        out["outputscale"] = float(model.covar_module.outputscale.detach())
        out.update(self._last_fit)
        return out
