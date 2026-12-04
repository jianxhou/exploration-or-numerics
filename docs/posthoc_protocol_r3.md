# Post-hoc Protocol, Round 3 (exp_15)

**Status: Part 1 declared before any exp_15 cell exists.** This note extends the
integrity chain to a third post-hoc round. Nothing in the frozen pre-registration
(`phase3-prereg`, Amendment 1), the round-1 post-hoc protocol (`docs/posthoc_protocol.md`
and its Amendment A1), the round-2 protocols (`docs/posthoc_protocol_r2.md` with
Amendments R2-A2 to R2-A6, `docs/hilo_exploratory_protocol.md`), the frozen analysis
scripts, the three confirmatory verdicts (H1 not confirmed, H2a failed, H3 rejected), or
any status or number of rounds 1 and 2 is modified by anything below. Everything below is
post hoc and descriptive, enters no pre-registered criterion, assigns no status to any
claim, and is labelled round 3 wherever it is reported. It is a sensitivity analysis
placed beside the existing results. It replaces none of them.

The protocol has two parts, committed separately.

- **Part 1 (this commit): surrogate variants, arms, cells, gates, failure rule,
  disclosure.** Committed before any exp_15 cell is run, pilot cells included.
- **Part 2 (a later commit): analyses R1 to R7, the J3 comparison, and the framing
  rules with their sentences.** Committed before any of its analyses is computed and
  before any exp_15 result is read.

Amendments after results are allowed only to correct an error. Each one states what had
been seen when it was written.

## Motivation

An outside review of the Version 2 candidate (build of commit `62300c1`) found one gap.

Table 17 of that candidate sets this study's median regret beside the published runs of
De Ath et al. On their low-dimensional problems this study's medians are orders of
magnitude above theirs. Section 6.2 reports the gap and says "We assign no cause".
Table 6 of the candidate records a candidate cause without testing it. Their released
code fixes the Gaussian noise variance of the surrogate at 1e-6. This study's surrogate
(`src/al_benchmark/surrogates/gp.py`, BoTorch defaults) infers it, with a lower bound of
1e-4 in standardised units. A surrogate that does not interpolate can leave the maximiser
of the posterior mean away from the best observed point. A rule that always proposes
that maximiser can then stall there.

This is a hypothesis about the cause. If it holds, several statements of the Version 2
candidate describe BoTorch's default likelihood on noise-free problems and not the
methods of De Ath et al.: that Exploit fails in low dimension, the unmet criterion H2a,
the limited-budget qualifier of claim C1, and the secondary observation S1. This round
tests the hypothesis with an ablation of the surrogate's noise treatment on the
gradient-based code path. It also runs EI once with BoTorch's default restart seeding
(J3), because the frozen EI cells used a different rule and the paper calls the
gradient-based configuration standard BoTorch practice.

## Disclosure: what was visible when Part 1 was written

1. **Origin of the hypothesis.** It came from the outside review named above, not from
   this study's plan. The review proposed this round.
2. **Table 17 of the Version 2 candidate**, all of it. The review quoted three entries
   (this study against their published median): Exploit on Branin 5.1e-3 against 3.1e-6,
   Exploit on GoldsteinPriceLog 1.16 against 2.3e-6, EI on SixHumpCamelLog 4.67 against
   1.1e-4. Table 17 uses this study's NSGA-II arms.
3. **A stall diagnostic that the reviewer computed** from raw cells of
   `results/exp_08_matrix` before proposing this round (gradient-based, 30 seeds,
   medians over seeds). The six rows below were given to this round as already seen.

   | Problem | Arm | Index of best observation | NN distance within last 50 proposals | Distance of last 50 from best observed point | Best y minus median y of last 50 |
   |---|---|---|---|---|---|
   | Branin | Exploit | 95 | 3.25e-05 | 9.44e-03 | 1.10e-03 |
   | Branin | EI | 162 | 1.65e-01 | 6.31e+00 | 5.08e-01 |
   | Branin | eps-RS | 137 | 2.55e-04 | 5.37e-02 | 2.61e-03 |
   | BraninForrester | Exploit | 102 | 7.51e-05 | 2.57e-02 | 4.75e-03 |
   | BraninForrester | EI | 192 | 1.82e-01 | 1.06e+00 | 1.25e+00 |
   | BraninForrester | eps-RS | 176 | 2.52e-04 | 5.85e-02 | 6.31e-03 |

   The reviewer's exact definitions were not given. Part 2 fixes the definitions used
   here. The values computed here may differ from these rows.
4. **Everything in the Version 2 candidate and in the frozen analysis outputs of rounds
   1 and 2**, in particular every gradient-based result of exp_08 and exp_10 (all eight
   arms, all budgets), the baseline on the published runs of De Ath et al. (Table 25),
   and Table 6.
5. **Seen in this session before this commit.** The `versions` field and the mean wall
   time per problem of the exp_08 and exp_10 cells. The source code of this repository,
   of their released code, and of the installed BoTorch, GPyTorch and linear_operator,
   and GPy and paramz source read on the web
   (`docs/exp15_surrogate_audit.md`). The structure of the default and fixed-noise
   models on synthetic toy data, and the time of one fit of each variant on random
   points. No analysis of existing cells was computed in this session before this
   commit, and no exp_15 cell exists.
6. **Who planned and ran this round.** The author planned it after the review, in a
   written instruction that fixes the jobs, the analyses and the logic of the framing
   rules. This protocol, the code and the analyses were written and run in one
   unattended automated session that followed the instruction, with no independent
   human reviewer.

## Surrogate variants

The audit note `docs/exp15_surrogate_audit.md` gives their lines against ours and lists
what still differs.

- **S0.** The frozen default of this study (`GPSurrogate`, unchanged): BoTorch 0.17.2
  `SingleTaskGP` with inputs normalised to the unit cube by the problem bounds, outputs
  standardised, an RBF kernel with one lengthscale per input, a constant mean, and an
  inferred Gaussian noise variance with lower bound 1e-4 in standardised units. Existing
  cells of exp_08, plus the control re-run J0.
- **S1.** S0 with one change. The observation-noise variance is fixed at 1e-6 in raw
  objective units for every observation (BoTorch `train_Yvar`), the value fixed in the
  released code of De Ath et al. Kernel, lengthscale prior, mean, input normalisation,
  outcome standardisation and fitting routine are those of S0. Standardisation divides
  the fixed value by the variance of the observed values. GPyTorch rounds fixed noise up
  to a floor (`settings.min_fixed_noise`, 1e-6 in double precision), once, when the
  likelihood is built. S1 lowers the floor to 1e-30 so that the stated value is honoured
  after standardisation. **Rule for the floor.** If more than 5% of the S1 pilot cells
  fail under the failure rule below, S1 keeps GPyTorch's default floor instead. The
  decision is taken from the pilot, before any production cell, written to
  `results/exp_15_pilot_summary.json`, and reported with the effective noise that
  results. The likelihood class of a fitted model and the effective noise in
  standardised units for one problem per dimension (WangFreitas, Branin, Hartmann6Log,
  GSobolLog) are recorded from the pilot.
- **S2.** The surrogate settings of their released code, re-implemented in BoTorch and
  GPyTorch: zero mean, Matérn-5/2 kernel with one lengthscale for all inputs and a
  signal variance, raw inputs and raw outputs (no input scaling, no output normaliser),
  noise variance fixed at 1e-6 plus the constant 1e-8 that GPy adds to the diagonal,
  signal variance and lengthscale bounded in [1e-6, 1e6] through a logistic map, and the
  summed negative log marginal likelihood minimised by L-BFGS-B from ten starting points
  (the first at variance 1 and lengthscale 1, nine drawn from a standard normal on the
  unconstrained parameters), keeping the lowest objective. A new model at every
  iteration. Only the surrogate is theirs. The acquisition optimiser and the arms are
  this study's gradient-based ones.

## Cells

Experiment number **exp_15**, the next free number. All cells are gradient-based,
T = 250 evaluations including the initial design, 30 seeds (0 to 29), on the code path
of the frozen gradient-based core matrix (exp_08): the same problem classes, the same
strategy objects built by the exp_08 factories (ten restarts, 64 raw samples, probe on
for EI and LogEI, eps = 0.1, beta = 2), the same seed-to-design mapping (seed s uses
published design run s + 1 of De Ath et al.), the same single seeding call, the same
harness (two workers with four threads each, a fresh process pool per 40 cells, stall
watchdog, atomic writes, skip-existing). The frozen loop `run_bo` has the surrogate
built in, so the cells run through `run_bo_exp15`
(`src/al_benchmark/core/bo_loop_exp15.py`), which repeats the frozen loop statement by
statement with the surrogate as an argument. A unit test checks that with S0 it gives
the trajectory of the frozen loop bit for bit. Only the surrogate changes, except in J3.

Output: `results/exp_15_matrix/<job>/<Problem>__<arm>__s<seed>.json`, local and
untracked as in earlier rounds. Runner: `experiments/run_exp15_noise.py`.

Queue, two workers, strictly sequential, in this order.

| Job | Content | Cells |
|---|---|---|
| J0 | S0 control re-run: Branin and GoldsteinPriceLog, Exploit and EI | 120 |
| J1a | S1: Exploit, EI, eps-RS, eps-PF on the ten problems of De Ath et al. | 1200 |
| J1b | S1: LogEI and UCB (beta = 2) on the same ten problems | 600 |
| J2 | S2: Exploit, EI, eps-RS on their six problems with d at most 2 | 540 |
| J3 | S0, EI with BoTorch's default restart seeding, ten problems | 300 |

Total 2760 cells. The ten problems are those of exp_08: WangFreitas (d = 1),
BraninForrester, Branin, Cosines, GoldsteinPriceLog, SixHumpCamelLog (d = 2),
Hartmann6Log (d = 6), GSobolLog, RosenbrockLog, StyblinskiTangLog (d = 10). eps-PF is
the gradient-side arm of exp_08 (front taken over the Sobol candidate pool).

**J3.** The frozen EI and LogEI cells were produced with the probe on. The probe draws
64 Sobol points and picks the ten restart points with `initialize_q_batch`. BoTorch's
default for `ExpectedImprovement` is `initialize_q_batch_nonneg`. For LogEI, UCB and the
posterior mean BoTorch's default is `initialize_q_batch`, so every frozen arm except EI
used BoTorch's default rule. The J3 arm (label `EIdefault`) is `EI(probe=False)`, the
stock call `optimize_acqf(num_restarts=10, raw_samples=64)` of the frozen helper, on
S0. What differs from the frozen EI arm besides the rule: BoTorch's redraw of a larger
raw-sample pool when no raw sample has a positive value, BoTorch's second try with new
starting points after an optimisation warning, the absence of the probe record, and the
order in which the global random stream is consumed. BoTorch triggers the redraw through
a recorded warning, and the worker processes of this repository suppress warnings, which
would switch the redraw off. The J3 arm makes that one warning class visible during its
proposal step so that the default path behaves as it does under Python's default
filters (`src/al_benchmark/strategies/exp15_seeding.py`, audit note Section 4).

**Records.** Every cell stores the fields of an exp_08 cell (`x` in raw units, `y`,
`best_so_far`, wall time, versions, probe record for EI and LogEI) and, new in this
round: job, surrogate, noise floor, seeding rule, status, the list of failed attempts,
the largest jitter added to any factorisation and the number of times jitter was added,
and the fitted hyperparameters of the models fitted to the first 50 and 100
observations and of one extra model fitted to all 250 observations after the last
evaluation (noise variance in standardised and raw units, lengthscales, signal variance
where the kernel has one, the standard deviation used by the outcome standardisation).
The extra fit is not used by the run. An error in it is recorded and does not fail the
cell.

**Failure rule.** GPyTorch's default jitter ladder applies to every factorisation. In
this environment that is one attempt without jitter and then up to six attempts that add
1e-8 to 1e-3 to the diagonal in double precision (BoTorch raises the number of attempts
from three to six on import). BoTorch's own retries inside a model fit (up to five
attempts) apply unchanged. The cell records the largest jitter used. If an iteration
still raises an error in the model fit or in the proposal step, or returns a proposal
or an observation that is not finite, that iteration is repeated once with the same
training data and without resetting any random-number generator. If it fails again, the
cell is stored as failed with its trajectory so far. A failed cell is a cell file. It is
counted per arm and problem in every table and excluded pairwise with its S0 partner
(the S0 cell of the same problem, arm and seed; in comparisons between S1 and S2 a seed
is dropped if either cell failed). No cell is edited or rerun. A worker process that
dies is not a failed cell: the harness reruns that cell from the start, as in rounds 1
and 2. The rule applies to every exp_15 cell, S0 cells included.

## Gates

Per job, on all its cells (those of round 2, extended to the new records).

- (a) File count equals the declared number, every declared cell is present, every
  complete cell has 250 evaluations, every failed cell is stored under the failure rule.
- (b) Every stored `x` and `y` is finite, and the final regret of every complete cell
  is finite.
- (c) The initial design of every cell is byte-identical to the published design run
  s + 1 of De Ath et al. and to the gradient-based EI cell of exp_08 for the same
  problem and seed.
- (d) Recorded versions equal those of the exp_08 cells (Python 3.11.15, torch 2.12.0,
  BoTorch 0.17.2, GPyTorch 1.15.2, NumPy 2.4.6). Job, surrogate, noise floor, seeding
  rule and protocol reference are as declared. The likelihood class in every
  hyperparameter record is the one of the variant (inferred noise for S0, fixed noise
  for S1 and S2). Probe records are present for EI and LogEI and absent elsewhere.
- (e) Reported, not a pass criterion: the number of negative-regret clips, the number
  of failed cells per arm and problem, the number of cells with jitter and the largest
  jitter.

**J0 control gate.** For each of the four problem-arm pairs of J0, the median final
regret of the re-run must lie inside the 95% seed-bootstrap interval of the median
final regret of the June cells of exp_08 (the 30 seeds resampled with replacement,
10,000 resamples, generator seed 20261129, percentile interval, regret as the reference
optimum minus the best observed value). All 120 cells must be complete. If the gate
fails, the queue stops, the environment is diagnosed, and nothing else runs until the
control passes. The receipt also counts how many re-run trajectories equal the June
trajectories bit for bit. That count is reported and is not a pass criterion.

**Pilot.** Pilot cells use seeds 900 and above (pilot seed 900 + k uses design run
31 + k, which no production seed uses), live in `results/exp_15_pilot/`, and are never
analysed. The pilot reports cell counts, failures under the failure rule, finiteness,
wall time, jitter, likelihood class and effective noise. S1 pilot: Exploit, EI, eps-RS
and eps-PF on WangFreitas, Branin, GoldsteinPriceLog, Hartmann6Log and GSobolLog, two
seeds, 40 cells, with the lowered floor. S2, S0 and J3 are piloted on a few cells for
finiteness and timing. No performance is read from a pilot cell.

**No peeking.** No objective value or regret of a job is read, printed or summarised
before all its cells exist and its gates pass. Progress checks report counts only. The
J0 control gate reads the final regrets of the J0 cells and writes them to its receipt.
It prints pass or fail.

**Environment.** The `versions` field of all 2400 exp_08 cells and all 720 exp_10 cells
is one and the same set (Python 3.11.15, torch 2.12.0, BoTorch 0.17.2, GPyTorch 1.15.2,
NumPy 2.4.6). The current `oas-test` environment reports the same five versions. The
test suite passes there.

Part 2 follows in a separate commit.

---

# Part 2: analyses and framing rules

**Status: committed before any exp_15 result is read and before any analysis below is
computed.** When this part was written, Part 1 was committed (`fb95304`, tag
`exp15-protocol-part1`), the pilot was running, and no production cell existed. Nothing
had been seen beyond the disclosure of Part 1, with one addition: the progress counter
of the pilot (cell counts).

Everything below is post hoc, descriptive and labelled round 3. No analysis below
assigns a status to a claim, and none changes a status, a verdict or a number of rounds
1 and 2.

## Shared definitions

- **Variants.** S0 inferred noise (the frozen gradient-based cells of exp_08), S1 fixed
  noise (J1a, J1b), S2 their surrogate settings (J2). The J0 cells are a control. They
  enter no analysis except R7, because the exp_08 cells carry no hyperparameter record.
- **Arms.** Exploit, EI, eps-RS, eps-PF, LogEI, UCB (beta = 2), all gradient-based.
  eps-PF is the gradient-side arm of exp_08 (front over the Sobol candidate pool). It
  is not the exact-front arm of the NSGA-II tables.
- **Their runs.** The published runs of De Ath et al. for Exploit, EI, eRandom (set
  beside eps-RS) and eFront (set beside eps-PF), all 51 runs and runs 1 to 30. Runs 1
  to 30 share the initial designs of this study's seeds 0 to 29. LogEI and UCB with
  beta = 2 have no counterpart in their runs.
- **Regret.** Reference optimum of this study minus the best value so far, clipped at
  zero, for every column, theirs included (as in Table 17). **Log regret**: natural log
  of regret plus 1e-12. **Mean log regret** of a group: the mean over its problems of
  the per-problem mean over seeds.
- **Groups.** All 10, d at most 2 (six problems), d at least 6 (four problems).
- **Budgets.** T = 250 unless a measure names T = 50.
- **Pairing.** By seed. S1 and S2 cells are paired with the S0 cell of the same
  problem, arm and seed. A failed cell is excluded together with its partner, and the
  number of pairs is printed wherever it is below 30. Nothing is imputed.
- **Intervals.** 95% percentile bootstrap intervals with 10,000 resamples. The first
  interval resamples seeds within each problem (the same seeds for both members of a
  pair). The second, given beside it for groups of problems, resamples the problems.
  Generator seed 20261129 with a tag per quantity.
- **Interim rule.** An arm enters an analysis only when its job has all cells and
  passed gates. Checkpoint A covers J0 and J1a. Quantities that need J1b, J2 or J3 are
  not computed and not mentioned before those jobs pass.

## Analyses

- **R1. Medians.** Median regret (with unscaled MAD) at T = 250 per problem and arm
  under S0, S1 and S2, beside their 51 runs and their runs 1 to 30. One table in the
  appendix, in the layout of Table 17. A short table in the main text gives Exploit and
  EI on the six problems with d at most 2.
- **R2. S1 against S0.** S1 minus S0 in mean log regret at T = 250: per problem and
  arm with the seed interval, and per arm over the three groups with both intervals.
  Per arm, the number of problems (of 10) on which the S1 median is lower, and the
  number on which the per-problem interval lies below zero and above zero. The same
  for S2 minus S1 on the six problems and three arms of J2.
- **R3. Factor-of-ten count.** Among the 40 shared method-problem pairs (Exploit, EI,
  eps-RS, eps-PF on ten problems), the number of pairs whose median regret at T = 250
  is more than ten times the median of their runs 1 to 30 (their median floored at
  1e-12), under S0 and under S1. Also the reverse count (theirs more than ten times
  ours), the counts against their 51 runs, and the counts within d at most 2 (24
  pairs). The S0 count is new: Table 17 and its count of round 2 use the NSGA-II arms.
  Where S2 was run (18 pairs), the same count under S0, S1 and S2.
- **R4. Stall diagnostic.** For every arm and every problem with d at most 2, under S0,
  S1 and S2, per run, with x in raw input units as stored and y in the maximisation
  convention: (i) the index t* (1 to 250, initial design included) of the first best
  observation; (ii) the median, over the last 50 evaluated points, of the distance to
  the nearest of the other 49; (iii) the median distance of the last 50 points from the
  point x(t*); (iv) y(t*) minus the median y of the last 50 points. Reported as medians
  over seeds. The S0 values for the six rows of the reviewer's table are compared with
  that table.
- **R5. Round-2 measures in their gradient-based form.** (a) Mean log regret at
  T = 250 by arm and dimension group under S1 beside S0. (b) Under S0 and S1, beside
  the same quantity computed on their runs 1 to 30:
  - M1, M2: the number of problems (of 10) on which eps-RS, and eps-PF, is at least as
    effective as EI at T = 250 (M1) and at T = 50 (M2). Test and wording as in round 2
    (paired one-sided Wilcoxon signed-rank test, Holm correction, "at least as
    effective" when the arm's median is lower or the adjusted p-value is at least
    0.05). The Holm family is the same in all three columns: the two eps-greedy arms
    against EI on that problem at that budget. Table 25 used a family that includes
    their UCB, which has no arm here, so its counts can differ.
  - M3: the change in advantage over EI between the budgets (advantage at T = 50 minus
    advantage at T = 250, mean log regret, All 10) for eps-RS and for eps-PF, with
    both intervals.
  - M4: the counts of secondary observation S1 for eps-RS and for eps-PF: problems on
    which EI has the higher median at T = 50, and on which the log ratio of EI's
    median to the arm's is smaller at T = 250 than at T = 50.
  - M5: Exploit against EI (mean log regret of EI minus that of Exploit, positive when
    Exploit is better) at d at most 2 and at d at least 6, with both intervals.
  The rules of round 2 are used unchanged. No status is assigned.
- **R6. LogEI.** LogEI minus EI in mean log regret at T = 250 under S1 beside S0, over
  All 10 and by group, with both intervals.
- **R7. Hyperparameters.** From J0: the inferred noise variance under S0 (standardised
  and raw units), median and interquartile range by problem, arm and number of
  observations (50, 100, 250), and the share of fits at the lower bound 1e-4. From J0,
  J1a and J2: lengthscales under S0, S1 and S2 by problem and number of observations
  (the geometric mean over inputs for S0 and S1, in unit-cube units; for S2 the single
  lengthscale divided by the geometric mean of the box side lengths), the effective
  standardised noise under S1, and the signal variance under S2.
- **J3. Restart seeding.** EI with BoTorch's default seeding minus EI as run (frozen
  cells), and LogEI (frozen cells) minus EI with default seeding, in mean log regret at
  T = 250 over All 10 and by group with both intervals, and per problem with the seed
  interval.

## Framing rules

The sentences below are fixed now. Slots in angle brackets are filled by script from
the results. A sentence may lose a clause for length. Its outcome words may not change.
"Fixed noise" is written with the effective value if the pilot keeps GPyTorch's default
floor.

**Gap.** Let N0 and N1 be the R3 counts of 40 against their runs 1 to 30 under S0 and
S1, and K the number of the six problems with d at most 2 on which Exploit's median
regret falls by a factor of ten or more from S0 to S1 (S1 median floored at 1e-12).
Condition A: N1 is at most half of N0. Condition B: K is at least four.

- A and B hold: "Under the gradient-based optimiser the noise treatment of the
  surrogate accounts for most of the low-dimensional gap to their runs. With the noise
  fixed at their value, the number of method-problem pairs whose median regret is more
  than ten times theirs falls from <N0> to <N1> of 40, and Exploit's median regret
  falls by a factor of ten or more on <K> of the six problems with d at most 2."
- Neither holds: "Fixing the surrogate's noise at their value does not account for the
  low-dimensional gap to their runs. The number of method-problem pairs whose median
  regret is more than ten times theirs is <N0> of 40 with inferred noise and <N1> with
  fixed noise, and Exploit's median regret falls by a factor of ten or more on <K> of
  the six problems with d at most 2."
- Exactly one holds: "The noise treatment of the surrogate accounts for part of the
  low-dimensional gap to their runs. With the noise fixed at their value, the number
  of method-problem pairs whose median regret is more than ten times theirs goes from
  <N0> to <N1> of 40, and Exploit's median regret falls by a factor of ten or more on
  <K> of the six problems with d at most 2."
- If N0 is below 4, condition A is not evaluated. The paper reports N0, N1 and K and
  says that the gradient-based arms show no gap of that size under inferred noise.

Where S2 was run, one sentence follows without a rule: "With the remaining surrogate
settings of their code as well, the count on the 18 pairs that were run is <N2>,
against <N1'> with fixed noise alone and <N0'> with inferred noise."

**Ordering.** Two questions, on the gradient-based cells. (O1) Among the five planned
arms (EI, LogEI, UCB with beta = 2, Exploit, eps-PF), does Exploit have the highest
mean log regret over All 10 at T = 250 under S1, as it does under S0? (O2) Does the
point estimate of M5 at d at most 2 have a different sign under S1 than under S0? At
Checkpoint A, O1 is evaluated on the arms run so far and is labelled interim.

- Neither changes: "Under fixed noise Exploit is still the arm with the highest mean
  log regret over the ten problems, and it is still behind EI at d at most 2, by <M5
  under S1> against <M5 under S0> with inferred noise." No scope phrase is added.
- Either changes: "Under fixed noise Exploit <is no longer | is still> the arm with
  the highest mean log regret over the ten problems, and at d at most 2 its difference
  to EI <changes sign | keeps its sign>, from <M5 under S0> with inferred noise to
  <M5 under S1>." In this case every statement of Version 2 that Exploit fails or is
  worst in low dimension or overall, and the sentence on H2a, gain the scope "under
  BoTorch's default inferred-noise likelihood", and the abstract says so. The verdict
  of H2a is unchanged.

**Claims.** For each of M1 to M5, with v0, v1 and vT its values under S0, under S1 and
on their runs 1 to 30: S1 "moves it toward" their value if |v1 - vT| < |v0 - vT|,
"away from" it if |v1 - vT| > |v0 - vT|, and "leaves it at the same distance"
otherwise. Sentence per measure: "<Measure> is <v0> with inferred noise and <v1> with
fixed noise, against <vT> on their runs; fixed noise <moves it toward | moves it away
from | leaves it at the same distance from> their value." Summary sentence: "Fixed
noise moves <a> of the <n> measures toward their values on the published runs and <b>
away from them." No status changes. A sentence of Sections 2, 7 or 8 that reports one
of these measures for the NSGA-II arms keeps its numbers, because the ablation did not
run those arms. It gains a reference to the new subsection if the gradient-based form
of its measure moves toward their value.

**LogEI.** On the seed interval of LogEI minus EI over All 10 at T = 250 under S1.

- The interval lies below zero (LogEI has the lower regret): "With the noise fixed,
  LogEI has the lower mean log regret (LogEI minus EI <value and interval>, against
  <value and interval> with inferred noise). The absence of a LogEI advantage is
  specific to the inferred-noise surrogate." The sentences on the broken-EI hypothesis
  gain the scope "under BoTorch's default inferred-noise likelihood".
- Otherwise: "LogEI shows no advantage over EI under either noise treatment (LogEI
  minus EI <value and interval> with fixed noise, <value and interval> with inferred
  noise)." If the interval lies above zero, the sentence adds "and EI has the lower
  regret with fixed noise".

**Seeding.** Whatever J3 shows, "standard BoTorch practice" is replaced by a
description of what was run: BoTorch's `optimize_acqf` with ten restarts from 64 Sobol
points, where the restart points of EI and LogEI were picked by the rule that BoTorch
applies by default to LogEI, UCB and the posterior mean, and not by its default rule
for EI. On the seed interval of EI with default seeding minus EI as run over All 10:

- The interval excludes zero: "With BoTorch's default restart rule EI's mean log
  regret <is lower | is higher> by <value and interval>. Results for EI under the
  gradient-based optimiser belong to the restart rule that was run."
- Otherwise: "With BoTorch's default restart rule EI's mean log regret differs by
  <value and interval> from EI as run, an interval that includes zero."

On the seed interval of LogEI minus EI with default seeding over All 10: if it lies
below zero, "Against EI with the default rule, LogEI has the lower mean log regret
(<value and interval>), so the absence of a LogEI advantage under the gradient-based
optimiser depends on the restart rule", and the sentences on the broken-EI hypothesis
are scoped to the restart rule that was run. Otherwise: "Against EI with the default
rule, LogEI minus EI is <value and interval>, so the comparison with LogEI does not
depend on the restart rule."

**In every case.** The paper states which surrogate each result belongs to: "All arms
of rounds 1 and 2, the three pre-registered verdicts and every status of Table 1 were
obtained with the inferred-noise surrogate. The ablation covers the gradient-based
optimiser only. No NSGA-II arm was run with fixed noise."

**Abstract.** One sentence on this round, built from the outcomes above: "A post-hoc
ablation under the gradient-based optimiser shows that the surrogate's noise treatment
<accounts for most of | accounts for part of | does not account for> our
low-dimensional gap to their runs (<N1> of 40 pairs more than ten times theirs with
the noise fixed at their value, <N0> with inferred noise)<, and Exploit's failure at
low dimension belongs to BoTorch's default inferred-noise likelihood | , and Exploit
still trails EI at low dimension>."

**HILO note.** One sentence in "What this does not show": "Part 1 uses a surrogate
with inferred noise on noise-free functions; in the sensitivity analysis of the main
paper, fixing the noise <accounts for most of | accounts for part of | does not
account for> the low-dimensional gap to the runs of De Ath et al., so the Part 1
results belong to the inferred-noise surrogate."

**Reply draft.** One sentence in the paragraph of results that held up less cleanly:
"A reviewer then pointed out that your surrogate fixes the noise at 1e-6 where mine
infers it, and when I reran the gradient-based arms with it fixed <most of the gap
between my low-dimensional regret values and yours went away | part of the gap between
my low-dimensional regret values and yours went away | the gap between my
low-dimensional regret values and yours stayed><, and Exploit no longer failed there |
, though Exploit still trailed EI there>."

## Wording that weakens this paper's earlier statements

If the Gap rule gives "most" or "part", the sentence of Section 6.2 that says "We
assign no cause" is replaced by a reference to the new subsection, and the Limitations
name the noise treatment as a cause that was tested. If the Ordering rule changes,
the scope phrase applies wherever Version 2 says that Exploit fails, collapses or is
worst, in the abstract, Sections 1, 2, 5.4, 7 and 8, and to the sentence on H2a. If
the hypothesis is not supported (Gap "does not account for"), the paper says so in the
same places and keeps "We assign no cause" for the remaining differences.

---

# Amendment R3-A1 (after the results of J0 and J1a and one cold read)

**What had been seen when this was written.** The gates of J0 and J1a had passed and the
analyses of Part 2 had been computed on these two jobs: every number of R1 to R5 and R7
for Exploit, EI, eps-RS and eps-PF, the outcome of the Gap rule ("part": 19 and 9 of 40,
K = 3), the outcome of the Ordering rule (neither question changes, on the four arms run
so far), and the directions of the Claims rule (11 toward, 1 away). A first build of the
paper with these results had been read by two automated readers who were given only the
build, the protocol and the result files. Their findings are the reason for this
amendment. J1b, J2 and J3 were running. Nothing from them had been read.

**The error that is corrected.** The sentences of the Ordering rule say "still the arm
with the highest mean log regret" and "still behind EI". Part 2 chose between its two
sentences by the rank of the point estimates and by the sign of a point estimate, and did
not look at intervals. With fixed noise both differences have intervals that include
zero, so the sentence states an order that the data do not separate. That contradicts the
wording rule this paper has applied since round 2 (a difference is called larger or
smaller only where an interval supports it). Both readers marked the sentence as
misleading.

**What changes.**

1. *Wording of the Ordering sentences.* The two questions O1 and O2 and the condition
   for the scope phrase are unchanged. The sentence for "neither changes" becomes: "In
   point estimate Exploit has the highest mean log regret of the <arms compared> under
   fixed noise as under inferred noise. EI minus Exploit in mean log regret, negative
   when Exploit is worse, is <value and interval> over the ten problems and <value and
   interval> at d at most 2 with fixed noise, against <value and interval> and <value
   and interval> with inferred noise." It is followed by a generated statement of which
   of the two fixed-noise intervals include zero. The sentence for "either changes"
   takes the same second sentence.
2. *Clause on Exploit in the abstract sentence and in the reply sentence.* The fixed
   alternatives of Part 2 ("Exploit's failure at low dimension belongs to ...", "Exploit
   still trails EI", "Exploit no longer failed there", "Exploit still trailed EI there")
   are replaced by one clause that states a count of the Gap rule: Exploit's median
   regret fell at least tenfold on K of the six problems with d at most 2. The clause may
   be left out for length.
3. *First scope sentence.* "All arms of rounds 1 and 2" becomes "All arms of the earlier
   sections". The paper never defines round 1.
4. *Presentation asked for by the readers, added to the output. No rule uses it.* (a)
   The reverse counts, the counts against their 51 runs and the counts within d at most
   2 of R3 are printed, with the pairs behind the reverse count. Part 2 prescribes these
   counts and the first build left them out. (b) Both intervals are printed for M3 and
   M5, as Part 2 prescribes. (c) M5 per problem (EI minus Exploit, with the seed
   interval) for inferred noise, fixed noise and their runs 1 to 30, and the number of
   problems on which Exploit's median regret is below EI's in each of the three. These
   two are new. The readers had derived them from the printed medians: 7 of 10 problems
   with fixed noise against 3 with inferred noise, and a deficit in their runs that
   comes mostly from one problem. (d) The distance in mean log regret to their runs 1 to
   30 at d at most 2 per arm, with inferred and with fixed noise. The readers had
   computed it from two printed tables. (e) The kinds of error behind the failed
   attempts of the failure rule.
5. *What the paired exclusion covers.* Part 1 says a failed cell is excluded together
   with its partner. That applies to every paired quantity (R2, R5 measures, R6, J3).
   Medians (R1, R3) and mean log regret by arm (R5a) use the complete cells of each
   column, so that the inferred-noise columns equal the values of the earlier sections.
   The tables say which rule they use and name the failed cells.

No threshold, no condition and no outcome word of Part 2 changes. The Gap rule, the
Claims rule, the LogEI rule and the Seeding rule stand as written.

---

# Amendment R3-A2 (after the confirming pass on the corrections of the cold read)

**What had been seen when this was written.** Everything listed in Amendment R3-A1, the
quantities that R3-A1 added, and the report of the one confirming pass on the corrected
build. In that report a checker had recomputed two things from the cells and from the
published runs of De Ath et al., and both are disclosed here as seen: the mean absolute
per-problem difference in mean log regret to their runs 1 to 30 at d at most 2 with fixed
noise (Exploit 3.37, EI 5.48, eps-RS 3.94, eps-PF 4.06, against 5.61, 5.54, 6.03 and 6.24
with inferred noise), and the advantage of eps-RS and of eps-PF over EI at T = 50 with
fixed noise (about +1.49 and +1.60, with seed intervals above zero). J1b was running and
J2 and J3 had not started. Nothing from them had been read.

**The error that is corrected.** Item 4(d) of R3-A1 calls a difference between two group
means a "distance in mean log regret". With inferred noise every one of the 24
low-dimensional method-problem differences has the same sign, so the two coincide. With
fixed noise some pairs lie below their runs and offset pairs that remain above them, so
the net difference is smaller than the distance. The first corrected build printed the
net figure under the word distance, and the checker marked it as misleading.

**What changes.**

1. *Name and companion of the quantity of item 4(d).* The net figure is called "this
   study's mean log regret minus that of their runs 1 to 30 at d at most 2 (difference of
   group means)". Beside it the output gives the mean absolute per-problem difference:
   for each of the six problems the mean over seeds of log regret of this study (complete
   cells of the column) minus that of their runs 1 to 30, in absolute value, averaged over
   the six problems, per arm, with inferred and with fixed noise, and with their surrogate
   settings where those cells were run. No rule uses either figure.
2. *Terms of M3.* M3 of Part 2 is the advantage over EI at T = 50 minus the advantage at
   T = 250. Its two terms (EI minus the arm in mean log regret, All 10, with both
   intervals) are written out for inferred noise, fixed noise and their runs 1 to 30. They
   were computed inside M3 and not printed. No rule uses them.

No threshold, no condition and no outcome word of Part 2 or of R3-A1 changes.

---

# Amendment R3-A3 (after the results of all five jobs)

**What had been seen when this was written.** Everything listed in Amendments R3-A1 and
R3-A2, and the analysis of all five jobs, among them the two results of J3 over the ten
problems with the default surrogate: EI with BoTorch's default restart rule minus EI as
run is -0.31 [-0.50, -0.15] in mean log regret, and LogEI as run minus EI with the default
rule is +0.40 [+0.16, +0.66] (seed intervals).

**The error that is corrected.** The Seeding rule of Part 2 gives two sentences for LogEI
against EI with the default rule: one for an interval below zero, and one for every other
case, which ends "so the comparison with LogEI does not depend on the restart rule". Part
2 did not foresee an interval above zero. In that case the comparison itself changes
(LogEI is not separated from EI as run, and it is behind EI with the default rule), and
only the absence of a LogEI advantage is the same under both rules. The LogEI rule of
Part 2 has a clause for the corresponding case. The Seeding rule lacks it, and its
sentence would say more than the data.

**What changes.**

1. *Sentence for an interval above zero.* "Against EI with the default rule, LogEI has
   the higher mean log regret (<value and interval>), so the absence of a LogEI advantage
   with inferred noise does not depend on the restart rule." The condition under which the
   sentences on the broken-EI hypothesis are scoped to the restart rule (an interval below
   zero) is unchanged, and it is not met.
2. *Statement of what was not run. No rule uses it.* The arm with the default rule was
   run with the default surrogate only, as Part 1 declares. Beside the fixed-noise
   comparison of LogEI with EI the paper therefore says that this comparison was made with
   the restart rule that was run, and that EI with the default rule was not run with fixed
   noise.

No threshold, no condition and no outcome word of another rule changes.
