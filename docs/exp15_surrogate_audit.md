# exp_15 surrogate audit: their surrogate against ours

Scope. Round 3 (`docs/posthoc_protocol_r3.md`) changes the surrogate of the gradient-based
code path and nothing else. This note records, line by line, the surrogate in the released
code of De Ath et al. (`~/projects/egreedy`, single commit `4ab1a991`, read-only), the
three variants used here, and what still differs. It was written before any exp_15 cell
existed. Everything below was read from source during this round. Nothing was executed in
their stack: GPy and paramz are not installed here.

Sources read.

- Their code: `egreedy/optimizer.py` (`perform_BO_iteration`, lines 252 to 303),
  `egreedy/test_problems/synthetic_problems.py` (bounds and transforms),
  `egreedy/acquisition_functions/nsga2_pareto_front.py` and `acq_func_optimisers.py`
  (prediction calls), `README.md` (installation).
- GPy at tag v1.9.9: `GPy/core/gp.py` (`predict`, `predict_noiseless`, normaliser
  handling), `GPy/inference/latent_function_inference/exact_gaussian_inference.py`
  (`inference`), `GPy/kern/src/stationary.py` (Matern52 defaults and formula),
  `GPy/util/linalg.py` (`jitchol`).
- paramz, branch master: `paramz/model.py` (`optimize`, `optimize_restarts`,
  `_objective_grads`), `paramz/core/parameter_core.py` (`randomize`),
  `paramz/core/constrainable.py` (`constrain_positive`, `constrain_bounded`,
  `constrain_fixed`), `paramz/transformations.py` (`Logexp`, `Logistic`),
  `paramz/optimization/optimization.py` (`opt_lbfgsb`, `get_optimizer`).
- This environment: BoTorch 0.17.2, GPyTorch 1.15.2, linear_operator 0.6.1 (installed
  sources).

Their repository pins no GPy version. The README installs GPy with pip without a version,
and the Dockerfile is not in the repository. The GPy and paramz versions behind their
published runs are therefore unknown. The tags read here are the ones named above.

## 1. Their surrogate

The model is built from scratch at every iteration (`egreedy/optimizer.py`, lines 262 to
274):

```python
kernel = gp.kern.Matern52(input_dim=Xtr.shape[1], ARD=False)
model = gp.models.GPRegression(Xtr, Ytr, kernel, normalizer=False)

model.constrain_positive("")
(kern_variance, kern_lengthscale, gaussian_noise) = model.parameter_names()
model[kern_variance].constrain_bounded(1e-6, 1e6, warning=False)
model[kern_lengthscale].constrain_bounded(1e-6, 1e6, warning=False)
model[gaussian_noise].constrain_fixed(1e-6, warning=False)

model.optimize_restarts(
    optimizer="lbfgs", num_restarts=10, num_processes=1, verbose=False
)
```

| Item | Their code | Where |
|---|---|---|
| Kernel | Matérn-5/2, one lengthscale for all inputs (`ARD=False`), signal variance | `optimizer.py:263` |
| Initial values | variance 1, lengthscale 1 (GPy defaults) | `stationary.py` (v1.9.9) |
| Bounds | variance and lengthscale in [1e-6, 1e6] through `Logistic(lower, upper)`, value = lower + (upper - lower) / (1 + exp(-x)) | `optimizer.py:268-269`, `constrainable.py`, `transformations.py` |
| Priors | none | no `set_prior` call in the package |
| Mean | zero (no mean function passed) | `optimizer.py:264`, `exact_gaussian_inference.py` |
| Output normaliser | none (`normalizer=False`). The GP sees the raw values of the problem class. The log problems take the log inside the problem class | `optimizer.py:264`, `gp.py` (v1.9.9) |
| Input scaling | none. The GP sees the native box of each problem | `optimizer.py:149, 264` |
| Noise | Gaussian noise variance fixed at 1e-6, in raw units of y | `optimizer.py:270` |
| Diagonal | GPy's exact inference adds 1e-8 next to the noise: `diag.add(Ky, variance+1e-8)`. Training covariance K + (1e-6 + 1e-8) I | `exact_gaussian_inference.py` (v1.9.9) |
| Objective | negative log marginal likelihood, summed over the data, no prior term | `model.py` (paramz), `exact_gaussian_inference.py` |
| Optimiser | SciPy `fmin_l_bfgs_b(f_fp, x_init, maxfun=1000, maxiter=1000)` on the unconstrained parameters, SciPy's default tolerances | `optimization.py` (`opt_lbfgsb`), `model.py` (`max_iters=1000`) |
| Restarts | ten optimisations. The first starts from the current values (1 and 1). Each of the other nine starts from a draw of N(0, 1) on the unconstrained parameters (`randomize`). The run with the lowest objective is kept | `model.py` (`optimize_restarts`), `parameter_core.py` (`randomize`) |
| Failed evaluations | on a linear-algebra error the objective returns infinity with the last gradient clipped, up to ten times in a row, then raises | `model.py` (`_objective_grads`) |
| Failed restart | `robust` is left at False, so an error in a restart is raised. The bare `except` of `perform_BO_iteration` then repeats the whole iteration, up to ten times | `optimizer.py:289-303` |
| Prediction | `model.predict(X, full_cov=False)`, which adds the noise variance to the predictive variance (`include_likelihood=True`) | `nsga2_pareto_front.py:92`, `gp.py` (v1.9.9) |
| Seeds | none set in the experiment code | whole package |

A consequence of the restart rule that their code does not state. Under the logistic
bounds a standard-normal draw x gives a value near 1e6 / (1 + exp(-x)). Nine of the ten
starts therefore place the variance and the lengthscale between roughly 1e5 and 1e6.

## 2. The three variants of this round

S0 is the frozen surrogate of this study (`src/al_benchmark/surrogates/gp.py`, unchanged):
BoTorch `SingleTaskGP` with inputs normalised to the unit cube by the problem bounds and
outputs standardised, and BoTorch 0.17.2 defaults for the rest. Those defaults are an RBF
kernel with one lengthscale per input (ARD) and no signal variance, a LogNormal
lengthscale prior with location sqrt(2) + log(d)/2 and scale sqrt(3), lengthscales
bounded below by 0.025, a constant mean, and a Gaussian likelihood whose noise variance
is inferred under a LogNormal(-4, 1) prior with the lower bound 1e-4. That bound is in
standardised units. In raw units the inferred noise variance is at least 1e-4 times the
variance of the observed values. The fit is `fit_gpytorch_mll` with defaults (L-BFGS-B,
up to five attempts).

S1 is S0 with one change (`FixedNoiseGPSurrogate` in
`src/al_benchmark/surrogates/gp_exp15.py`): `train_Yvar` is 1e-6 in raw units for every
observation, so BoTorch builds a `FixedNoiseGaussianLikelihood` and no noise parameter is
trained. `Standardize` divides the value by the variance of the observed values. GPyTorch
rounds fixed noise up to `settings.min_fixed_noise` (1e-6 in double precision), once,
when the likelihood is built. S1 lowers that floor to 1e-30 so that the stated value is
honoured after standardisation. The protocol fixes when the default floor is used
instead. Kernel, lengthscale prior and bound, mean, input normalisation, outcome
standardisation and fitting routine are those of S0 (tests in `tests/test_exp15_loop.py`).

S2 re-implements Section 1 (`DeAthGPSurrogate` in the same file).

| Item | Their line | S2 |
|---|---|---|
| Kernel | `gp.kern.Matern52(input_dim=..., ARD=False)` | `ScaleKernel(MaternKernel(nu=2.5, ard_num_dims=None))` |
| Bounds | `constrain_bounded(1e-6, 1e6)` on variance and lengthscale | `Interval(1e-6, 1e6)` on outputscale and lengthscale. GPyTorch's `Interval` uses the same logistic map |
| Priors | none | none |
| Mean | zero | `ZeroMean()` |
| Output normaliser | `normalizer=False` | `outcome_transform=None` |
| Input scaling | none | `input_transform=None`, raw inputs |
| Noise | `constrain_fixed(1e-6)` | `train_Yvar = 1e-6 + 1e-8`, fixed |
| Diagonal | `diag.add(Ky, variance+1e-8)` | the 1e-8 is part of the fixed value above, so the training covariance is the same |
| Objective | summed negative log marginal likelihood | `-ExactMarginalLogLikelihood * n` (GPyTorch divides by n; a test compares it with a NumPy version of GPy's formula) |
| Optimiser | `fmin_l_bfgs_b(..., maxfun=1000, maxiter=1000)` | the same call |
| Restarts | ten; first from (1, 1), nine from N(0, 1) on the unconstrained parameters; lowest objective kept | the same |
| Failed evaluations | infinity and the last gradient, clipped at 1e10, up to ten in a row | the same |
| New model each iteration | yes | yes |

## 3. What still differs between S2 and their surrogate

1. Library. GPy and paramz against GPyTorch and BoTorch. The kernel formula and the
   objective are the same. Rounding differs.
2. Factorisation. GPy's `jitchol` adds jitter starting at 1e-6 times the mean of the
   diagonal, times ten per attempt, up to five attempts. GPyTorch adds 1e-8 to 1e-3 in
   absolute terms, up to six attempts in this environment.
3. Gradients. GPy uses analytic gradients. S2 uses automatic differentiation of the same
   objective.
4. Failed restart. In their code an error in one restart repeats the whole iteration, up
   to ten times. In S2 a restart that raises is dropped and the best of the others is
   kept. If none succeeds the failure rule of the protocol applies.
5. Restart draws. Their draws come from NumPy's global generator with no seed. S2 draws
   from a generator seeded by the run seed, separate from the stream the acquisition
   optimiser uses.
6. Predictive variance. Their acquisition functions use the latent variance plus 1e-6.
   The acquisition functions of this study use the latent variance (BoTorch's posterior
   without observation noise). The arms of this study are not changed by this round.
7. Sign. This study maximises the negated objective. A zero-mean GP is symmetric under
   negation, so the model is the same.
8. Everything outside the surrogate. S2 cells use this study's gradient-based acquisition
   optimiser and this study's arms. Their optimiser (NSGA-II front, then the acquisition
   on the front) is not part of this round.
9. SciPy version. Their SciPy version is unknown. The L-BFGS-B defaults used here are
   those of SciPy 1.17.1.

## 4. Restart seeding of the gradient-based arms (for J3)

Read from `src/al_benchmark/probe.py`, the strategy modules and the installed BoTorch.

| Arm | Path | Rule that picks the ten restart points from the 64 Sobol points |
|---|---|---|
| EI, LogEI (exp_08, exp_10) | `AcqProbe.run` (`probe=True`) | `initialize_q_batch(cand, pool_vals, n=10)`, Boltzmann weights on standardised acquisition values, eta = 1 |
| UCB, Exploit, Explore, exploit branch of eps-RS and eps-PF (exp_08, exp_10), UCB (schedule) (exp_13) | `optimize_acqf(num_restarts=10, raw_samples=64)` | BoTorch's default. For these acquisition classes it is `initialize_q_batch`, eta = 1 |
| EI in J3 (label `EIdefault`) | `optimize_acqf(num_restarts=10, raw_samples=64)` through `EI(probe=False)` | BoTorch's default. For `ExpectedImprovement` it is `initialize_q_batch_nonneg` (eta = 1, alpha = 1e-4) |

BoTorch selects the rule by acquisition class (`botorch/optim/initializers.py`,
`is_nonnegative`). `ExpectedImprovement` is in the non-negative list.
`LogExpectedImprovement`, `UpperConfidenceBound` and `PosteriorMean` are not. So the
frozen cells used BoTorch's default rule for every arm except EI.

What differs between the J3 arm and the frozen EI arm, besides the rule itself.

1. Redraw. With the default path, if no raw sample has a positive value, BoTorch draws a
   larger pool (128, 192 and 256 points) before it falls back to a random choice. The
   probe path draws 64 points once. BoTorch triggers the redraw through a warning that it
   records. The worker processes of every matrix in this repository suppress warnings,
   and a suppressed warning is not recorded, so a stock call inside these workers never
   redraws (checked in `tests/test_exp15_loop.py`). The J3 arm makes that one warning
   class visible during its proposal step, so that the default path behaves as it does
   under Python's default warning filters
   (`src/al_benchmark/strategies/exp15_seeding.py`). The same suppression applied to the
   frozen cells of the arms on the default path (UCB, Exploit, Explore, the exploit
   branch of the eps-greedy arms). For their rule the warning is raised only when every
   raw sample has the same acquisition value.
2. Second try. With the default path, an optimisation warning from the restarts makes
   BoTorch generate new starting points and optimise once more. With explicit starting
   points, as in the probe path, it does not.
3. Diagnostics. The J3 arm stores no probe record.
4. Random stream. Both paths draw from the global torch stream, in a different order.

Surrogate, loop, restarts (ten), raw samples (64), L-BFGS-B settings, seeds and initial
designs are the same.
