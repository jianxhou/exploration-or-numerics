# Code Audit: `EpsRSNSGA2` vs De Ath's released eRandom

Fidelity source: De Ath's released code at `~/projects/egreedy`
(github.com/georgedeath/egreedy, commit 4ab1a991), files
`egreedy/acquisition_functions/egreedy_acq_funcs_minimize.py`,
`egreedy/acquisition_functions/acq_func_optimisers.py`, `egreedy/optimizer.py`,
`run_all_experiments.py`.
Ours: `src/al_benchmark/strategies/posthoc_exp13.py::EpsRSNSGA2`. Protocol:
`docs/posthoc_protocol_r2.md` (Part 1 @ `cd3b9f7`).

## Line-by-line mapping

| # | De Ath (released code) | Ours | Match |
|---|---|---|---|
| 1 | `run_all_experiments.py:87,108-111`: method `eRandom_eps0.1`, parsed to `acquisition_args = {"epsilon": 0.1}`. The paper's headline results use epsilon = 0.1 | `EpsRSNSGA2(eps=0.1, ...)` in `experiments/run_exp13_posthoc.py` | Yes |
| 2 | `egreedy_acq_funcs_minimize.py:85`: `if np.random.rand() < epsilon:` | `coin = torch.rand(1, generator=gen).item()`, `if coin < self.eps:` | Yes (uniform coin, same inequality) |
| 3 | `egreedy_acq_funcs_minimize.py:86`: `Xnew = np.random.uniform(lb, ub)` | `lower + (upper - lower) * torch.rand(1, d, generator=gen)` on the problem's bounds | Yes (uniform in the box) |
| 4 | `egreedy_acq_funcs_minimize.py:90-92`: resample while a constraint function rejects the point | not implemented | Not needed: the synthetic problems have no constraint function (`cf` is `None`) |
| 5 | `egreedy_acq_funcs_minimize.py:98`: otherwise `return X[np.argmin(mu.ravel()), :]`, the member of the NSGA-II (mu, sigma) front with the best posterior mean (his problems are minimised) | the selection of the frozen `ExploitNSGA2` arm: the GA maximiser of the posterior mean over the box (this repository maximises) | No. See D1 |
| 6 | `acq_func_optimisers.py:144`: the front is built on every iteration, before the coin is drawn | the GA runs only on exploit steps | No effect on the selected point. See D2 |
| 7 | `optimizer.py:174`: `acq_budget = 5000 * f_dim` | frozen GA: population 100d, 50 generations = 5000d evaluations on an exploit step | Yes (budget on exploit steps) |

## Residual divergences (explicit)

- **D1, exploit branch.** His exploit point is the best-mean member of the
  non-dominated subset of the NSGA-II (mu, sigma) evaluation archive. Ours is the
  point returned by a single-objective GA that maximises the posterior mean, which is
  the pre-registered `ExploitNSGA2` arm. The best-mean point of any set is
  non-dominated in (mu, sigma), so both procedures target the posterior-mean optimum
  and differ in the search: his bi-objective search spends part of its 5000d
  evaluations on the high-sigma end of the front, the GA spends all of them on the
  mean. The protocol fixes this choice so that the arm differs from the Exploit arm in
  the epsilon coin only. The round-1 arm `EpsPFExactNSGA2` follows his front-archive
  mechanics instead, for eps-PF.
- **D2, unconditional front.** His front is built every iteration and discarded on
  explore steps. The selected point on an explore step does not depend on it.
- **D3, random-number discipline.** His coin and his uniform draw use the global
  numpy stream. Ours use a dedicated `torch.Generator` seeded from (problem,
  `eps-RS/coin`, optimiser, run seed), whose state persists over the 250 steps. The
  exploit branch delegates to an `ExploitNSGA2(seed, problem)` instance, so its pymoo
  seed is the Exploit arm's seed for the same (problem, run seed). Given the same
  fitted model, an exploit step of this arm returns exactly the Exploit arm's point.
  This differs from the pre-registered `EpsPFNSGA2`, whose exploit GA has its own seed
  suffix.
- **D4, NSGA-II implementation and surrogate stack.** As in
  `docs/exp13_ucb_schedule_audit.md` (D2 and D3 there): pymoo for his pygmo, and
  BoTorch `SingleTaskGP` at its 0.17.2 defaults (RBF kernel with ARD) for his GPy
  isotropic Matern-5/2 with fixed noise.

## Fidelity verification performed

`tests/test_posthoc_exp13.py`:

- Branch frequency: 20,000 coin draws at eps = 0.1 give an explore count within five
  binomial standard deviations of 2,000.
- Exploit branch: with eps = 0 the arm's selection on a fitted model equals the
  selection of `ExploitNSGA2` with the same seed and problem, bit for bit.
- Explore branch: points lie in the box, are identical for identical seeds and differ
  across seeds, have a mean near the centre of the box, and the draw leaves the global
  torch stream untouched.

Each production cell records `n_explore`, the number of explore steps taken, so the
realised explore fraction can be checked per cell.

## Addendum (2026-11-28): the exploit step in the paper and in the code

Algorithm 2b of De Ath et al. (page 10 of the author version) reads: with probability
epsilon a random point of the feasible space, otherwise the maximiser of the posterior
mean over the feasible space. The algorithm as printed does not involve the Pareto
front on the exploit step. His released code takes the best-mean member of the NSGA-II
front archive instead (mapping row 5). Both are approximations of the same step, the
maximiser of the posterior mean: the best-mean end of an exact front is that maximiser,
so the two coincide for an exact front and can differ for an approximate one. On the
exploit step `EpsRSNSGA2` approximates it by a separate single-objective search, as
the algorithm is printed, and his released code approximates it by the best-mean member
of the evolved archive (D1). The same holds for the pre-registered `EpsPFNSGA2` and
Algorithm 2a, while the round-1 arm `EpsPFExactNSGA2` follows the code. This is a
difference between two implementations of one step and not a text-versus-code
discrepancy in his paper.
