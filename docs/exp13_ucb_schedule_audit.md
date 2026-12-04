# Code Audit: `UCBSchedNSGA2` and `UCBSched` vs De Ath's released UCB

Fidelity source: De Ath's released code at `~/projects/egreedy`
(github.com/georgedeath/egreedy, commit 4ab1a991), files
`egreedy/acquisition_functions/standard_acq_funcs_minimize.py`,
`egreedy/acquisition_functions/acq_func_optimisers.py`, `egreedy/optimizer.py`,
`run_all_experiments.py`, `egreedy/test_problems/synthetic_problems.py`.
Ours: `src/al_benchmark/strategies/posthoc_exp13.py::UCBSchedNSGA2` (NSGA-II regime)
and `::UCBSched` (gradient-based regime), both built on `death_theorem2_beta` and
`schedule_beta`. Protocol: `docs/posthoc_protocol_r2.md` (Part 1 @ `cd3b9f7`).

## Line-by-line mapping

| # | De Ath (released code) | Ours | Match |
|---|---|---|---|
| 1 | `run_all_experiments.py:82,106`: method `"UCB"` is run with `acquisition_args = {}`, so `UCB(...)` takes its defaults `beta="theorem2", a=1, b=1` (`standard_acq_funcs_minimize.py:113`) | rule fixed to the Theorem 2 branch; `DEATH_A = 1.0`, `DEATH_B = 1.0` | Yes |
| 2 | `standard_acq_funcs_minimize.py:170`: `delta = 0.01` | `DEATH_DELTA = 0.01` | Yes |
| 3 | `standard_acq_funcs_minimize.py:178`: `r = np.max(ub - lb)` on the problem's own bounds | `r = (bounds[1] - bounds[0]).max()` on the problem's own, unscaled bounds | Yes |
| 4 | `standard_acq_funcs_minimize.py:180-181`: `beta = 2 * np.log(t ** 2 * 2 * np.pi ** 2 / (3 * delta)) + 2 * d * np.log(t ** 2 * d * b * r * np.sqrt(np.log(4 * d * a / delta)))` | `death_theorem2_beta`: the same expression, same operation order, numpy | Yes |
| 5 | `acq_func_optimisers.py:114`: `t=model.X.shape[0] + 1` | `schedule_beta(bounds, n_evals=train_x.shape[0])` sets `t = n_evals + 1` | Yes |
| 6 | `acq_func_optimisers.py:115`: `d=model.X.shape[1]` | `d = bounds.shape[-1]` | Yes |
| 7 | `standard_acq_funcs_minimize.py:189`: returns `-(mu - np.sqrt(beta) * sigma)`, which the caller maximises (his problems are minimised) | BoTorch `UpperConfidenceBound(model, beta)`, i.e. `mean + sqrt(beta) * sigma`, maximised (this repository negates objectives and maximises) | Yes, under the sign flip |
| 8 | `optimizer.py:174`: `acq_budget = 5000 * f_dim` acquisition evaluations per step | NSGA-II regime: frozen GA, population 100d, 50 generations = 5000d evaluations. Gradient regime: frozen `optimize_acqf` settings, ten restarts, 64 raw samples | Yes for the NSGA-II regime (budget). The gradient regime is this study's second optimiser by design |
| 9 | `acq_func_optimisers.py:108,118`: candidates are the members of the NSGA-II (mu, sigma) front archive; the pick is `X[np.argmax(ucb), :]` over that front | the acquisition is maximised directly over the box by the frozen single-objective GA (NSGA-II regime) or by `optimize_acqf` (gradient regime) | No. See D1 |
| 10 | `optimizer.py:263-273`: GPy `GPRegression`, `Matern52(ARD=False)`, `normalizer=False`, Gaussian noise fixed at 1e-6, ten optimiser restarts | BoTorch `SingleTaskGP` at its 0.17.2 defaults with input normalisation and outcome standardisation (`src/al_benchmark/surrogates/gp.py`) | No. See D3 |

## Time indexing

His `t` is the number of evaluations already made plus one, so `t` is the index of the
evaluation being chosen. With an initial design of 2d points the first acquisition
step has t = 2d + 1 and the step that chooses the 250th evaluation has t = 250. Ours
uses the same index: `select_next` receives `train_x` with n rows and uses t = n + 1.
The unit tests evaluate the schedule at t in {2d, 2d + 1, 50, 250} for d in {1, 2, 10}
against (i) his function, loaded by file path from the checkout, called with mu = 0
and sigma = 1 so that its return value is sqrt(beta), and (ii) a separately written
form with every logarithm expanded.

## Sign convention

He minimises. His UCB value is `-(mu - sqrt(beta) sigma)`, the negated lower
confidence bound, and the next point maximises it. This repository maximises the
negated objective, so mu here is minus his mu and the same rule reads
`mu + sqrt(beta) sigma`, maximised. BoTorch multiplies sigma by sqrt(beta), as he does.

## Output standardisation

His GP is fitted to raw objective values (`normalizer=False`). Ours standardises the
outcome inside the model and returns the posterior in raw units. For a given
posterior and a given beta the maximiser of `mu + sqrt(beta) sigma` does not depend on
an affine rescaling of the outputs, because mu and sigma are both divided by the same
positive scale. Standardisation therefore changes the fitted posterior (D3) and
nothing in the acquisition rule itself. beta_t depends on the inputs only through r,
which both codes compute on the unscaled bounds, although our GP sees inputs
normalised to the unit cube.

## Bounds

r is computed from the bounds of each problem. For the ten De Ath problems the bounds
in `src/al_benchmark/problems/` equal `lb` and `ub` in his
`synthetic_problems.py` (checked class by class), so beta_t is the same number in
both codes at every step. Ackley8 is not in his suite. Its r is 10.

## Residual divergences (explicit)

- **D1, acquisition optimiser.** His released optimiser treats every acquisition
  function the same way: it builds the NSGA-II (mu, sigma) front, keeps the
  non-dominated subset of the evaluation archive, and returns the front member with
  the largest acquisition value. The pre-registered NSGA-II regime of this study
  maximises the scalar acquisition directly with a GA at the same 5000d budget. For
  UCB, any maximiser of a function that increases in both mu and sigma lies on the
  (mu, sigma) front, so the two procedures aim at the same point and differ in the
  search. This divergence is shared by the frozen EI, UCB and Exploit NSGA-II arms.
  The protocol keeps it so that `UCBSchedNSGA2` differs from the pre-registered
  `UCBNSGA2` in beta only.
- **D2, NSGA-II implementation.** His pygmo `pg.nsga2` against pymoo here, with the
  same population, generations, crossover and mutation settings. The same
  substitution is present in every NSGA-II arm of the study.
- **D3, surrogate stack.** His GP is GPy with an isotropic Matern-5/2 kernel, fixed
  noise 1e-6, no output normalisation and ten restarts. Ours is the stack shared by
  every arm of this study: BoTorch 0.17.2 `SingleTaskGP` at its defaults, which is an
  **RBF kernel with ARD** under the dimension-scaled LogNormal lengthscale prior, a
  Gaussian likelihood with inferred noise, and a constant mean, with inputs normalised
  to the unit cube and outputs standardised. Checked on a fitted model during this
  audit (`type(model.covar_module)` is `RBFKernel`).
  *Correction to earlier documents.* The pre-registration (Section 4.5), the round-1
  audit note (`docs/exp12_exactfront_audit.md`, D3) and the Version 1 paper (appendix,
  "Surrogate") describe this kernel as Matern-5/2 ARD. That description is wrong. The
  code has used the BoTorch default since before the first matrix and has not changed
  (`surrogates/gp.py`). Every cell of exp_08 to exp_13 uses the same surrogate, so no
  comparison within the study is affected. The frozen documents are left as they are
  and the correction is made in the Version 2 paper.
- **D4, random-number discipline.** His acquisition step uses the global numpy
  stream. Ours uses a per-cell pymoo seed derived from (problem, acquisition,
  optimiser, run seed), held constant over the 250 steps, with the acquisition label
  `UCB-theorem2`. The GA stream is therefore decorrelated from the fixed-beta
  `UCBNSGA2` arm, as for every other pair of arms. The gradient-based arm draws its
  restart points from the global torch stream exactly as the frozen `UCB` arm does.

## Fidelity verification performed

- `tests/test_posthoc_exp13.py`: schedule values against his function and against
  the expanded form; constants; monotonicity in t and d; time index and r at the call
  site; identity of the NSGA-II arm's pick with the frozen GA applied to
  `UpperConfidenceBound(model, beta_t)` under the same derived seed; the sign
  convention on probe points; identity of the gradient-based arm's pick with the
  frozen `UCB(beta=beta_t)` class under the same global seed.
- His GPy and pygmo stack is not installed in this environment, so no end-to-end
  cross-run against his code was made.

## Addendum (2026-11-28): paper text, Theorem 2, and the selection step

- **Theorem 2 as printed.** Srinivas et al. (arXiv:0912.3995v4, page 5) state, for a
  compact convex D in [0, r]^d and constants a, b:
  `beta_t = 2 log(t^2 2 pi^2 / (3 delta)) + 2 d log(t^2 d b r sqrt(log(4 d a / delta)))`.
  De Ath's code implements this expression term for term (mapping row 4), with r taken
  as the longest side of the box. His paper text gives a = b = 1 and delta = 0.01 and
  does not print the formula. The experiments of that arXiv version of Srinivas et al.
  use delta = 0.1; his code comment refers to their Section 6 for delta = 0.01. This
  does not affect the arm, which follows his code and his text.
- **Selection step, paper against code.** His paper says that all acquisition
  functions except PI were optimised with NSGA-II and gives the NSGA-II settings. It
  does not say whether the next point is the maximiser found by a single-objective
  search or the best member of the (mu, sigma) front. His released code does the
  latter (mapping row 9). The exemption of PI is explained in the paper by the remark
  that the PI maximiser may lie off the (mu, sigma) Pareto set, which fits the code's
  procedure. D1 above is therefore a divergence from his released code, and the paper
  text leaves the point open.
