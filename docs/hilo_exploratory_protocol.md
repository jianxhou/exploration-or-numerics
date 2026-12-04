# Exploratory protocol: acquisition rules at human-in-the-loop budgets (exp_14)

**Status: declared before any exp_14 cell exists and before the truncation analysis of
Part 1 is computed.** Exploratory and descriptive. It tests no hypothesis, enters no
pre-registered criterion, and changes no claim of the main paper. Its results go into a
separate short note (`report/hilo_note/`).

## Question

Human-in-the-loop optimisation (HILO) in HCI and assistive technology runs Bayesian
optimisation with a person in the loop: every evaluation is a design that a participant
tries, so budgets are small and observations are noisy. The main study compares
acquisition rules, including the near-greedy rules of De Ath et al. (2021), at 250
noise-free evaluations. The question here is narrower: on synthetic objectives, how do
the same rules compare at the budgets, dimensions and noise handling that HILO studies
report?

## What the HILO sources report

From the sources read on 2026-11-28 (`docs/practice_review.md` Section 1.4,
`docs/reading_log.md`). Abbreviations: Liao26 (Liao et al., CHI 2026), Chan22 (Chan et
al., CHI 2022), Dudley19 (Dudley et al., CHI 2019), Kim17 (Kim et al., PLoS ONE 2017),
Kadner21 (Kadner et al., CHI 2021), Koyama20 (Koyama et al., ACM TOG 2020), Xu23 (Xu et
al., Front. Bioeng. Biotechnol. 2023).

- Evaluations per user or run: 10 (Liao26, Dudley19), 15 (Koyama20), 20 (Kim17),
  40 (Chan22), 61 (Xu23), 95 (Kadner21).
- Design parameters: 1 (Kim17), 2 (Liao26), 3 (Kadner21), 4 (Chan22, Xu23),
  5 (Dudley19), 12 for preference queries (Koyama20).
- Initial designs: none to 10 points, at most a quarter of the budget (Chan22: 10 of 40;
  Kim17: 3 of 20; Xu23: 1 of 61).
- Noise: no source reports an observation-noise standard deviation or a
  signal-to-noise ratio. Noise is handled by a fitted noise variance in the GP
  (Dudley19, Kim17), by averaging trials within an evaluation (Chan22, Xu23), or by a
  small fixed noise term (Kadner21).
- Acquisition: EI alone or as a component in five sources (Dudley19, Kim17, Xu23,
  Koyama20, Liao26), expected hypervolume improvement in Chan22, UCB in Kadner21.
- Acquisition optimisation: ten restarts in Chan22, Kim17 and Koyama20.
- Exploration as experienced by people: designers read worse proposals as a fault
  (Chan22), early designs looked odd or random (Liao26), unreadable exploratory fonts
  forced trial resets (Kadner21).

## Design

Each choice is followed by its source or by the word ASSUMPTION.

### Part 1: truncation of existing cells (no new runs)

- Data: the existing noise-free gradient-based cells (exp_08) of the seven problems with
  d at most 6: WangFreitas (d = 1), Branin, BraninForrester, Cosines, GoldsteinPriceLog,
  SixHumpCamelLog (d = 2), Hartmann6Log (d = 6). All eight arms: EI, LogEI, UCB
  (beta = 2), eps-RS, eps-PF, Exploit, Explore, Random. 30 seeds.
- Budgets: T in {20, 30, 40, 50}. Source: these lie inside the range of the sources
  (10 to 95). T = 10 is left out because the initial design of the d = 6 problem has 12
  points.
- Metric: regret of the best value observed, as in the main study, and its natural log.
- Scope note: these cells are noise-free and three of the seven problems are
  log-transformed as in De Ath's suite. ASSUMPTION that this is informative for HILO.

### Part 2: simulation with observation noise (exp_14)

- **Problems.** Branin (d = 2), SixHumpCamel (d = 2), Ackley (d = 4) and Hartmann6
  (d = 6), all untransformed, as implemented in `src/al_benchmark/problems/synthetic.py`.
  Source for d = 2: Liao26. Source for d = 4: Chan22, Xu23; Ackley at d = 4 is added to
  the default three problems for this reason. d = 6 is one above the largest dimension
  the sources report for measured signals (5, Dudley19): ASSUMPTION, kept as an upper
  edge.
- **Budget.** T = 40 evaluations including the initial design. Source: Chan22 (40 per
  designer); inside the range 10 to 95. Results are also read at T = 10 and T = 20
  (Liao26, Dudley19; Kim17), where the initial design is smaller than T (T = 10 for
  d at most 4 only).
- **Initial design.** Seeded Sobol design of size 2d (4, 4, 8 and 12 points), as in the
  main study. The sources use none to 10 points and at most a quarter of the budget;
  12 of 40 for d = 6 exceeds that: ASSUMPTION.
- **Noise.** Each evaluation returns f(x) plus Gaussian noise with standard deviation
  5% or 20% of the objective's range. The range is the maximum minus the minimum of f
  over a fixed scrambled Sobol sample of 65,536 points (seed 0). ASSUMPTION: no source
  gives a noise level, and real HILO noise need not be Gaussian, homoscedastic or
  stationary. One observation per evaluation; the trial averaging of Chan22 and Xu23 is
  not simulated.
- **Surrogate.** The surrogate of the main study: BoTorch `SingleTaskGP` at its 0.17.2
  defaults (RBF kernel with ARD), inputs normalised, outputs standardised, noise
  variance inferred at every refit. Source for an inferred noise variance: Dudley19,
  Kim17. Source for BoTorch `SingleTaskGP`: Liao26.
- **Arms**, all with the gradient-based optimiser at the frozen settings of the main
  study (ten restarts, 64 raw samples; ten restarts as in Chan22, Kim17, Koyama20):
  1. EI with the best noisy observation as incumbent (source for EI: five sources);
  2. LogEI, the same with the log-space formulation of the main study;
  3. LogNEI, BoTorch's `qLogNoisyExpectedImprovement` with q = 1, a noise-aware
     reference that no source uses: ASSUMPTION;
  4. UCB with beta = 2, the main study's setting. Kadner21 uses UCB with a larger
     exploration weight (kappa = 5 in its software's parametrisation): ASSUMPTION that
     beta = 2 is the relevant setting;
  5. Exploit; 6. eps-RS; 7. eps-PF, with epsilon = 0.1, the rules of De Ath et al. No
     HILO source uses them. They are the subject of the question.
- **Seeds and pairing.** 30 seeds. For a given problem and seed all arms share the
  initial design, and all arms and both noise levels share one sequence of standard
  normal draws indexed by evaluation number (common random numbers), scaled by the
  noise standard deviation.
- **Cells.** 4 problems x 2 noise levels x 7 arms x 30 seeds.

Total production cells: 1680

- **Metrics**, all computed on the noise-free function f:
  1. Recommendation regret at T: f* minus f at the recommended design, where the
     recommendation is the evaluated point with the highest posterior mean under the
     model fitted to the first T observations. Source: Chan22 and Kim17 judge the final
     design, not the running best of noisy readings.
  2. Best-evaluated regret at T: f* minus the best noise-free value among the first T
     evaluated points.
  3. Experienced regret: the mean of f* minus f(x) over the evaluations proposed after
     the initial design, up to T. Source: the reports that people notice poor
     exploratory proposals (Chan22, Liao26, Kadner21). This third metric is added to
     the default two for that reason.
- **Analysis.** Descriptive only. Per problem, noise level, budget and arm: the mean
  over the 30 seeds with a 95% bootstrap interval that resamples seeds; the rank of each
  arm; mean ranks over the problem-noise combinations. No hypothesis test.

## Gates for exp_14 (before any result is read)

- (a) 1680 files, each with 40 evaluations.
- (b) All values finite.
- (c) For every problem and seed, the initial design is byte-identical across the seven
  arms and the two noise levels, and the noise sequence (y minus f, divided by the noise
  standard deviation) is identical across arms and noise levels to within 1e-9.
- (d) Versions equal to those of the main study (Python 3.11.15, torch 2.12.0, botorch
  0.17.2, gpytorch 1.15.2, numpy 2.4.6, pymoo 0.6.1.6).

Pilot cells use seeds 900 and above, are written to `results/exp_14_pilot/`, and are
never analysed. Objective values and regrets of exp_14 are not read until all 1680 cells
exist and the gates have passed.

## Wording fixed in advance

- Results are stated for "these synthetic objectives with Gaussian noise". The note
  makes no claim about users, participants or real devices, and says that human
  responses differ (drift, learning, fatigue, preference feedback).
- If the near-greedy rules (Exploit, eps-RS, eps-PF) are within the bootstrap intervals
  of EI and LogNEI on recommendation regret at T = 40 in most problem-noise
  combinations, the note says that the choice among these rules made little difference
  at these budgets on these objectives. If they are worse, or worse at the higher noise
  level only, the note says so in those words. If they are better, likewise.
- The experienced-regret result is reported whichever way it comes out.
- Every design choice marked ASSUMPTION above is listed again in the note's section on
  what the study does not show.

## Disclosure

Written and executed in the same unattended automated session as the round-2 protocol
of the main study (2026-11-28), with no independent human reviewer.

Already visible when this protocol was written: every result of the main study at
T = 250; the round-2 budget table (`results/exp_13_analysis.json`, analysis A4), which
gives mean log regret at T = 50, 100, 150 and 250 for all arms, aggregated over
De Ath's ten problems and their low- and high-dimensional groups. In particular it was
known that, under the gradient-based optimiser and without noise, eps-PF and eps-RS
trail EI at T = 50 on the ten-problem aggregate. The same analysis computed per-problem
medians at T = 50 for EI and the eps-greedy arms (criterion S1); the counts seen were
that under the gradient-based optimiser EI had the higher median at T = 50 on 3 and 4
of 10 problems against eps-PF and eps-RS. Convergence figures for all problems had been
generated; the gradient-based one had not been inspected. The pre-registered
gradient-side analysis (`results/exp_09_analysis.json`) holds average ranks at T = 20
and T = 50 over the ten problems; this session had not read them. Not visible: any
result with observation noise, any result for the untransformed problems of Part 2 at
these budgets, and any per-problem value at T below 50 read by this session.

## Amendment H1 (recorded before any exp_14 cell exists and before Part 1 is computed)

Two points of presentation that the text above leaves open, fixed now.

- Regrets of Part 2 are also shown divided by the objective's range, so that they can be
  read against the two noise levels and compared across problems. Per-problem values in
  the objective's own units are kept in the analysis output.
- Where two arms are compared, the difference is taken seed by seed (designs and noise
  are shared) and its 95% bootstrap interval resamples seeds, 10,000 replicates. "Within
  the interval" in the wording rules above means that this interval contains zero.

The cells record `docs/hilo_exploratory_protocol.md@ea9b47e`, the commit of the protocol
before this amendment; the amendment changes no cell.

## Amendment H2 (recorded before any exp_14 cell exists)

Presentation only; no cell and no metric changes. A reader of the draft note pointed
out that the range of an untransformed test function is set by its extreme values, so a
noise level given as a share of the range is hard to read against the differences near
the optimum. The analysis therefore also reports, for each problem of Part 2, the
median of f over the fixed Sobol sample and the noise standard deviation as a multiple
of the gap between the optimum and that median. These numbers come from the function
definitions alone. The noise levels of the design stay as declared (5% and 20% of the
range), and this scaling issue is listed among the assumptions in the note.

# Deviation recorded after the runs (2026-11-28)

Found by a code review after the 1680 cells were complete and analysed; no cell was
rerun. The protocol says the arms other than LogNEI run "at the frozen settings of the
main study". For EI this holds for the restart count (ten) and the raw samples (64) but
not for how the restarts are seeded. The main study's EI and LogEI cells were run with
the diagnostic probe on, and that code path seeds the restarts with BoTorch's
`initialize_q_batch`. The runner of this simulation builds EI and LogEI without the
probe, so the call goes to `optimize_acqf` directly, and BoTorch 0.17.2 then seeds EI's
restarts with `initialize_q_batch_nonneg`, its rule for non-negative acquisition
functions. LogEI, LogNEI, UCB, Exploit, eps-RS and eps-PF use `initialize_q_batch`. EI
therefore differs from the main study's EI, and from LogEI within this simulation, in
the restart-seeding rule as well as in the acquisition function. The size of the effect
was not measured. The note states the difference in its section on what the study does
not show.

