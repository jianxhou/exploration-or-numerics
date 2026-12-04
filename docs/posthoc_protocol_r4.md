# Post-hoc Protocol, Round 4 (exp_16)

**Status: declared in one commit, before any exp_16 cell exists, pilot cells included,
and before any analysis below is computed.** This note extends the integrity chain to a
fourth post-hoc round. Nothing in the frozen pre-registration (`phase3-prereg`,
Amendment 1), the round-1 post-hoc protocol (`docs/posthoc_protocol.md` and its
Amendment A1), the round-2 protocols (`docs/posthoc_protocol_r2.md` with Amendments
R2-A2 to R2-A6, `docs/hilo_exploratory_protocol.md`), the round-3 protocol
(`docs/posthoc_protocol_r3.md` with Amendments R3-A1 to R3-A3), the frozen analysis
scripts, the three confirmatory verdicts (H1 not confirmed, H2a failed, H3 rejected), or
any status, outcome word or number of rounds 1 to 3 is modified by anything below.
Everything below is post hoc and descriptive, enters no pre-registered criterion,
assigns no status to any claim, and is labelled round 4 wherever it is reported. It adds
one control arm and a set of comparisons beside the existing results. Where a round-3
sentence is no longer the whole of what is known, rules L, G and T below say what
replaces it.

Amendments after results are allowed only to correct an error. Each one states what had
been seen when it was written.

## Motivation

Round 3 fixed the surrogate's noise on the gradient-based code path and compared arms
there. Two things are missing from it.

1. **A confound.** Round 3 reports that with fixed noise LogEI has the lower mean log
   regret than EI, and concludes that the absence of a LogEI advantage is specific to
   the inferred-noise surrogate. The EI arm of that comparison picks its restart points
   with `initialize_q_batch`, which is not BoTorch's default rule for EI. Job J3 of
   round 3 showed that with inferred noise the default rule lowers EI's mean log regret.
   EI with the default rule was never run with fixed noise. The probe record of the
   round-3 cells (second table of the disclosure) shows why the restart rule could
   matter more with fixed noise: on Branin and BraninForrester the EI arm as run finds
   EI exactly zero at all 64 raw samples in more than 80% of its iterations, and
   BoTorch's default rule redraws raw samples in exactly that situation. This is a
   hypothesis about the restart rule. Job J4 is the test.
2. **The title question under fixed noise.** Round 3 compares LogEI with EI under fixed
   noise, and the eps-greedy arms with EI. It never compares the eps-greedy arms with
   LogEI. That comparison is what "exploration or numerics" asks.

## Disclosure: what was visible when this protocol was written

1. **Everything of rounds 1 to 3**, including the fixed-noise results of every other
   arm (Exploit, EI as run, eps-RS, eps-PF, LogEI, UCB with beta = 2), the result of J3
   (EI with BoTorch's default restart rule under inferred noise), the Version 2
   candidate in its round-3 build (commit `afca0d9`) and every frozen analysis output.
2. **Numbers computed from round-3 cells before this protocol was written.** The author
   checked the round-3 build against the raw cells, and the instruction for this round
   gave the following numbers as already seen. They were computed from round-3 cells
   before this protocol was written, outside this session. All are gradient-based,
   fixed noise (S1), T = 250, mean log regret, first arm minus second, negative when the
   first arm is better. Intervals are 95% bootstrap intervals over seeds within
   problems. For the ten problems the interval over problems follows after the
   semicolon.

   | Quantity | Ten problems | d at most 2 | d at least 6 |
   |---|---|---|---|
   | LogEI minus EI (as run) | -1.07 [-1.42, -0.73]; [-2.44, +0.29] | -1.31 [-1.88, -0.74] | -0.71 [-0.85, -0.57] |
   | eps-PF minus LogEI | -0.73 [-1.06, -0.40]; [-2.28, +0.50] | -1.27 [-1.80, -0.75] | +0.10 [-0.09, +0.30] |
   | eps-RS minus LogEI | -0.59 [-0.99, -0.18]; [-1.78, +0.55] | -1.04 [-1.71, -0.38] | +0.10 [-0.11, +0.32] |
   | eps-PF minus EI (as run) | -1.78 [-2.13, -1.44]; [-3.67, -0.00] | -2.55 [-3.12, -2.01] | -0.62 [-0.82, -0.39] |
   | eps-RS minus EI (as run) | -1.64 [-2.13, -1.17]; [-2.76, -0.71] | | |
   | UCB (beta = 2) minus LogEI | -0.16 [-0.48, +0.17]; [-2.01, +1.55] | | |

   Per problem, LogEI minus EI (as run): WangFreitas +3.67, BraninForrester -5.29,
   Branin -3.35, Cosines -1.32, GoldsteinPriceLog -1.52, SixHumpCamelLog -0.05,
   Hartmann6Log -2.43, GSobolLog -0.07, RosenbrockLog -0.11, StyblinskiTangLog -0.24.

   Per problem, eps-PF minus LogEI: WangFreitas +0.55, BraninForrester +2.36, Branin
   +0.16, Cosines -6.49, GoldsteinPriceLog -3.06, SixHumpCamelLog -1.15, Hartmann6Log
   +0.24, GSobolLog -0.06, RosenbrockLog -0.04, StyblinskiTangLog +0.25.

   Share of iterations at which the EI arm as run has EI exactly zero at all 64 raw
   samples (probe field `candidate_pool.frac_acqf_zero` equal to 1, pooled over the
   complete cells of the 30 seeds; inferred noise from the June EI cells in
   `results/exp_08_matrix`, fixed noise from J1a).

   | Problem | Inferred noise | Fixed noise | Fixed, first 50 iterations | Fixed, last 100 iterations |
   |---|---|---|---|---|
   | WangFreitas | 0.010 | 0.346 | 0.000 | 0.587 |
   | BraninForrester | 0.006 | 0.861 | 0.361 | 0.990 |
   | Branin | 0.000 | 0.815 | 0.205 | 0.976 |
   | each of the other seven | at most 0.001 | 0.000 | 0.000 | 0.000 |

   So the answer of round 3 to every comparison below that does not involve J4 was
   known when this protocol was written: analysis A4 in full, the as-run halves of A1 to
   A3 and A5, and the first three columns of A8.
3. **Seen in this session before this commit.** The instruction for this round, the
   round-3 report, the round-3 protocol and the source of the frozen exp_15 runner,
   loop, surrogate, J3 class and analysis script. The `versions`, `noise_floor` and
   `seeding` fields of the J1a, J1b and J3 cells (see Environment). The source of the
   installed BoTorch initialisers (`botorch/optim/initializers.py`, version 0.17.2).
   No analysis of existing cells was computed in this session before this commit, and
   no exp_16 cell exists.
4. **The round is post hoc and not blind.** The rules below were written with the
   numbers of item 2 in view. Only the J4 half of each rule was unknown.
5. **Who planned and ran this round.** The author planned it after checking the round-3
   build against the raw cells, in a written instruction that fixes the job, the
   analyses and the rules with their sentences. This protocol, the code and the
   analyses were written and run in one unattended automated session that followed the
   instruction, with no independent human reviewer.

## Terminology note

The round-3 protocol, its analysis script and its event table call the source of the round-3 hypothesis an outside review and a reviewer. That source was a check of the round-2 build made for the author in a separate working session. It was not a review by an independent human reviewer. Those files are frozen and keep their wording. The paper no longer uses it.

## The job

Experiment number **exp_16**, the next free number. One job.

| Job | Content | Cells |
|---|---|---|
| J4 | S1 (noise fixed at 1e-6 in raw units, floor as decided in round 3), arm `EIdefault` exactly as in J3 (stock `optimize_acqf`, 10 restarts, 64 raw samples, BoTorch's redraw active, no probe), the ten problems, seeds 0 to 29 with the round-3 seed-to-design mapping, T = 250 | 300 |

No other cell is run. In particular no NSGA-II arm and no S2 arm is run. Both stay as
stated limitations.

- **Surrogate.** S1 of round 3, unchanged: `FixedNoiseGPSurrogate` of the frozen file
  `src/al_benchmark/surrogates/gp_exp15.py`, with the lowered floor that the round-3
  pilot decided (`results/exp_15_pilot_summary.json`, decision `lowered`). The
  observation-noise variance is 1e-6 in raw objective units for every observation.
- **Arm.** `EIdefault` of round 3, unchanged: the class `EIDefaultSeeding` of the frozen
  file `src/al_benchmark/strategies/exp15_seeding.py`, that is `EI(probe=False)`, the
  stock call `optimize_acqf(num_restarts=10, raw_samples=64)`, with the one warning
  class that triggers BoTorch's redraw made visible during the proposal step.
- **Loop.** `run_bo_exp15` of the frozen file `src/al_benchmark/core/bo_loop_exp15.py`,
  unchanged, with the hyperparameter record at 50, 100 and 250 observations, the jitter
  record and the failure rule of round 3.
- **Problems and designs.** The ten problems of exp_08: WangFreitas (d = 1),
  BraninForrester, Branin, Cosines, GoldsteinPriceLog, SixHumpCamelLog (d = 2),
  Hartmann6Log (d = 6), GSobolLog, RosenbrockLog, StyblinskiTangLog (d = 10). Seed s uses
  published design run s + 1 of De Ath et al., as in every gradient-based matrix. T = 250
  evaluations including the initial design.
- **Harness.** That of round 3: two workers with four threads each, a fresh process pool
  per 40 cells, stall watchdog, atomic writes, skip-existing. The worker processes
  suppress warnings, as in every matrix of this repository.
- **Runner.** A new file, `experiments/run_exp16_default_fixed.py`. It imports the frozen
  loop, surrogate and strategy code and changes none of it.
- **Output.** `results/exp_16_matrix/J4/<Problem>__EIdefault__s<seed>.json`, local and
  untracked as in earlier rounds, with the cell schema of exp_15 (job, surrogate, noise
  floor, seeding rule, status, failed attempts, jitter record, hyperparameters at 50,
  100 and 250 observations, `x`, `y`, `best_so_far`, wall time, versions, protocol
  reference; the probe field is empty because the arm runs without the probe).

**One addition to the cell record.** Each J4 cell stores the iterations at which
BoTorch's initialiser ended with its fallback warning, that is, found no positive raw
sample after its redraws. In BoTorch 0.17.2, `gen_batch_initial_conditions` draws 64,
128, 192 and 256 raw samples in turn while the rule for non-negative acquisition
functions reports that no raw sample is positive. If the fourth pool has none either, it
issues the warning "Unable to find non-zero acquisition function values - initial
conditions are being selected randomly." and returns ten randomly chosen points of the
last pool. The record is taken by catching that warning around the same call, with the
same filter as the J3 class: a new class in a new file
(`src/al_benchmark/strategies/exp16_recording.py`) subclasses the J3 class, calls its
`select_next` inside `warnings.catch_warnings(record=True)` with the filter
`simplefilter("always", category=BadInitialCandidatesWarning)`, and notes the number of
observations at which the fallback message was caught. It must not change any proposal.

**Check of the recording, in the pilot.** On one Branin cell (pilot seed 900, S1), where
the redraw occurs early, the J3 class is run twice and the recording class once with the
same seed. Reruns on this machine do not stay identical for a whole trajectory (round 3
found agreement on the first 64 evaluations and not always beyond). Let n(a, b) be the
number of leading evaluations on which two runs have bit-identical inputs `x`. The
recording class passes if it agrees with a J3-class run on at least as many leading
evaluations as the two J3-class runs agree with each other, that is, if the larger of
n(recording, first J3 run) and n(recording, second J3 run) is at least n(first J3 run,
second J3 run). If it does not pass, the recording is dropped, J4 runs with the J3 class
unchanged, the cell field says that nothing was recorded, and the reason is written in
the decision log. The decision is taken from the pilot, before any production cell, and
written to `results/exp_16_pilot_summary.json`. A unit test also checks, on a fixed
fitted model and from the same state of the random stream, that the recording class and
the J3 class return bit-identical proposals, once in a state where raw samples have
positive EI and once in a state where every raw sample has EI exactly zero.

**Pilot.** Pilot cells use seeds 900 and above (pilot seed 900 + k uses design run
31 + k, which no production seed uses), live in `results/exp_16_pilot/`, and are never
analysed. Two problems, Branin (d = 2) and GSobolLog (d = 10), pilot seed 900, S1:
on Branin the J3 class twice and the recording class once (the check above), on
GSobolLog the J3 class and the recording class once each. The pilot checks:

- that the fitted likelihood is fixed-noise (`FixedNoiseGaussianLikelihood` in every
  hyperparameter record) with the same effective noise as the J1a cells of the same
  problem: the noise variance in raw units equals 1e-6 at 50, 100 and 250 observations
  with the lowered floor, as in every J1a cell of that problem, so that the standardised
  value is 1e-6 divided by the variance used by the outcome standardisation, with no
  floor applied. The range of the standardised value is reported beside the range over
  the J1a cells of the same problem;
- that the seeding string of the cells equals the string stored in the J3 cells;
- the recording check above;
- the runtime per cell.

No performance is read from a pilot cell. The recording check compares inputs for
bit-identity and reads no objective value.

**Gates.** Those of round 3 for an S1 job, on all 300 cells, plus the seeding string.

- (a) File count equals 300, every declared cell is present, every complete cell has 250
  evaluations, every failed cell is stored under the failure rule.
- (b) Every stored `x` and `y` is finite, and the final regret of every complete cell is
  finite.
- (c) The initial design of every cell is byte-identical to the published design run
  s + 1 of De Ath et al. and to the gradient-based EI cell of exp_08 for the same
  problem and seed.
- (d) Recorded versions equal those of the exp_08 cells (Python 3.11.15, torch 2.12.0,
  BoTorch 0.17.2, GPyTorch 1.15.2, NumPy 2.4.6). Job, surrogate, noise floor and
  protocol reference are as declared. The likelihood class in every hyperparameter
  record is `FixedNoiseGaussianLikelihood`. No cell has a probe record. If the recording
  was kept, every cell has the fallback record and every recorded iteration lies between
  the size of the initial design and 249 observations.
- (s) The seeding string of every cell equals the seeding string stored in the 300 J3
  cells of round 3.
- (e) Reported, not a pass criterion: the number of negative-regret clips, the number of
  failed cells per problem, the number of cells with jitter and the largest jitter, and
  the number of cells with at least one recorded fallback.

**No peeking.** No objective value or regret of J4 is read, printed or summarised before
all 300 cells exist and the gates pass. Progress checks report counts only.

**Failure rule.** That of round 3, unchanged. GPyTorch's default jitter ladder applies
to every factorisation, and BoTorch's own retries inside a model fit apply unchanged.
The cell records the largest jitter used. If an iteration still raises an error in the
model fit or in the proposal step, or returns a proposal or an observation that is not
finite, that iteration is repeated once with the same training data and without
resetting any random-number generator. If it fails again, the cell is stored as failed
with its trajectory so far. A failed cell is a cell file. It is counted per problem in
every table. In every paired comparison a seed that is failed in either arm is dropped
from that pair. No cell is edited or rerun. A worker process that dies is not a failed
cell: the harness reruns that cell from the start. If more than 15 cells are stored as
failed, the rule sentences are still written, each with the failed count beside it, and
the report says so at the top.

**No control re-run.** J4 has no control re-run. It combines two code paths that round 3
validated separately: the fixed-noise surrogate (J0 control, J1a, J1b) and the
default-rule EI arm (J3). The runner imports both unchanged, and the gates check the
likelihood class, the noise floor and the seeding string of every cell against the
round-3 cells.

**Environment.** The `versions` field of all 1200 J1a cells, all 600 J1b cells and all
300 J3 cells is one and the same set (Python 3.11.15, torch 2.12.0, BoTorch 0.17.2,
GPyTorch 1.15.2, NumPy 2.4.6). The current `oas-test` environment reports the same five
versions. The test suite passes there. All 1800 fixed-noise cells of round 3 record the
lowered floor, and all 300 J3 cells record the seeding string
`optimize_acqf default: initialize_q_batch_nonneg, redraw active`.

## Shared definitions

All analyses are descriptive, post hoc, labelled round 4, gradient-based only. The
conventions are those of round 3.

- **Arms and cells.** Inferred noise: the frozen gradient-based cells of exp_08 (June)
  and J3 of round 3. Fixed noise (S1): J1a (Exploit, EI, eps-RS, eps-PF), J1b (LogEI,
  UCB with beta = 2) and J4. "EI (as run)" is the J1a EI arm. "EI (default rule)" is J4.
  eps-PF is the gradient-side arm of exp_08.
- **Regret.** Reference optimum of this study minus the best value so far, clipped at
  zero. **Log regret**: natural log of regret plus 1e-12. **Mean log regret** of a group:
  the mean over its problems of the per-problem mean over seeds.
- **Groups.** The ten problems, d at most 2 (six), d at least 6 (four).
- **Budgets.** T = 250 unless stated.
- **Pairing.** By seed. A seed that is failed in either arm is dropped from that pair.
  The number of pairs is printed wherever it is below 30. Nothing is imputed.
- **Differences.** First arm minus second, negative when the first is better.
- **Intervals.** 95% percentile bootstrap intervals with 10,000 resamples, over seeds
  within problems and over problems, both always reported. The function is `summarize`
  of the frozen round-3 analysis script (generator seed 20261129 with a tag per
  quantity). A quantity that the round-3 analysis output already holds is carried from
  `results/exp_15_analysis.json` unchanged wherever the paper printed it in round 3.
- **Script.** One new file, `experiments/exp_16_analysis.py`, committed before the first
  J4 production cell is read. A4 and A8 use round-3 cells only and may be computed while
  J4 runs. The others are computed only after J4's gates pass.
- **Cross-check.** The analysis recomputes every number of disclosure item 2 from the
  cells. Point estimates should agree within 0.02 and interval ends within 0.06. If they
  do not, the reason is found before anything is written.

## Analyses

All descriptive, post hoc, labelled round 4, gradient-based only. Conventions of round 3: mean log regret with the same regret definition, reference optimum and floor; the mean over problems of per-problem means; paired by seed; a seed that is failed in either arm is dropped from that pair; 95% bootstrap intervals over seeds within problems and over problems, both always reported. T = 250 unless stated. Groups: the ten problems, d at most 2 (six), d at least 6 (four). "EI (as run)" is the J1a EI arm. "EI (default rule)" is J4. Differences are first arm minus second, negative when the first is better.

The analysis script is one new file, committed before the first J4 production cell is read. A4 and A8 use round-3 cells only and may be computed while J4 runs. The others are computed only after J4's gates pass.

- A1. EI (default rule) minus EI (as run), fixed noise, at T = 250 and T = 50, by group and per problem, beside the J3 value with inferred noise. Also J4 minus J3, the effect of fixing the noise on EI with the default rule.
- A2. LogEI minus EI (default rule), fixed noise, by group and per problem. Rule L.
- A3. eps-PF, eps-RS, UCB (beta = 2) and Exploit, each minus EI (default rule), fixed noise, at T = 250 and T = 50, by group and per problem. Rule G for the two eps-greedy arms.
- A4. eps-PF, eps-RS, UCB (beta = 2) and Exploit, each minus LogEI, fixed noise, at T = 250 and T = 50, by group and per problem.
- A5. The three quantities of rule T, on the seeds complete in all three arms.
- A6. EI (default rule) with fixed noise against their runs 1 to 30: median regret per problem beside the columns of Table 4; of EI's ten pairs, the number whose median is more than ten times theirs and the number in the other direction; the mean absolute per-problem difference in mean log regret at d at most 2 (the quantity that round 3 reports as 5.54 with inferred and 5.48 with fixed noise for EI as run). The round-3 count over 40 pairs is repeated with EI (default rule) in place of EI (as run) and shown beside the round-3 value.
- A7. Every round-3 measure of the measures table (Table 35 of the round-3 build) and of the T = 50 sentences in which the fixed-noise EI arm enters, recomputed with EI (default rule) and shown beside the round-3 value. No status is assigned.
- A8. The probe under fixed noise beside inferred noise, for EI as run (June cells and J1a) and for LogEI as the control (June cells and J1b): per problem, the share of iterations at which EI is exactly zero at all 64 raw samples (whole run, first 50 iterations, last 100), and the share at which no raw sample has a non-zero gradient. For EI (default rule), the share of iterations with the fallback of Section 4, if it was recorded. State from the installed BoTorch source what each restart rule does with a pool whose values are all equal, and what the arm then proposes.

Notes on the analyses, fixed now.

- A1, J4 minus J3: paired by seed, J4 cell against the J3 cell of the same problem and
  seed.
- A5: for each eps-greedy arm the three quantities use the seeds complete in EI (default
  rule), LogEI and that arm.
- A6: "more than ten times" is the round-3 relation, applied to medians at T = 250
  against their runs 1 to 30 under one regret definition.
- A7: the measures are those of round 3 with the J4 cells in place of the J1a EI cells:
  the counts of problems on which an eps-greedy arm is at least as effective as EI at
  T = 250 and at T = 50 (round-2 relation, Holm over the two arms), the change in
  advantage between the two budgets with its two terms, the two counts of secondary
  observation S1, and EI minus Exploit by group. The T = 50 sentences are those of
  Section 7 of the round-3 build that give EI minus eps-RS and EI minus eps-PF at
  T = 50 with fixed noise.
- A8: the shares pool the iterations of the complete cells of the 30 seeds. "EI exactly
  zero at all 64 raw samples" is the probe field `candidate_pool.frac_acqf_zero` equal
  to 1. "No raw sample has a non-zero gradient" is `candidate_pool.frac_nonzero_grad`
  equal to 0. For LogEI the probe evaluates log EI, so the first field is a control
  marker and only the gradient share is comparable. The first 50 iterations are the
  first 50 proposals after the initial design. The last 100 are the last 100 proposals.
  For EI (default rule) the share is the number of iterations with a recorded fallback
  divided by the number of iterations, pooled the same way.

## Rules

Rules. Each is decided on the interval over seeds for the ten problems at T = 250, as the LogEI rule of round 3 was. An interval includes zero when its lower end is at most zero and its upper end is at least zero. The interval over problems follows each rule sentence in the same paragraph, with the remark that it includes zero where it does. Angle brackets stand for numbers from the analysis output.

**Rule L**, on LogEI minus EI (default rule).

- `both` (interval below zero): "With the noise fixed, LogEI has the lower mean log regret than EI under both restart rules (LogEI minus EI <x> [<a>, <b>] against EI with BoTorch's default rule, -1.07 [-1.42, -0.73] against EI as run)." The round-3 sentence that the absence of a LogEI advantage is specific to the inferred-noise surrogate stays.
- `as-run only` (interval includes zero): "With the noise fixed, LogEI is ahead of EI as run (-1.07 [-1.42, -0.73]) and is not separated from EI with BoTorch's default restart rule (<x> [<a>, <b>]). The fixed-noise advantage of LogEI depends on the restart rule." The round-3 sentence is replaced by: "With BoTorch's default restart rule for EI, LogEI is not ahead of EI under either noise treatment."
- `reversed` (interval above zero): "With the noise fixed and BoTorch's default restart rule, EI has the lower mean log regret (LogEI minus EI <x> [<a>, <b>]). The advantage of LogEI over EI as run (-1.07 [-1.42, -0.73]) belongs to the restart rule that was run." The round-3 sentence is replaced as under `as-run only`.

**Rule G**, for eps-PF and for eps-RS, on the arm minus EI (default rule).

- `ahead` (interval below zero): "With the noise fixed, <arm> has the lower mean log regret than EI under both restart rules (<x> [<a>, <b>] against EI with BoTorch's default rule, <y> [<c>, <d>] against EI as run)."
- `not separated` (interval includes zero): "With the noise fixed, <arm> is ahead of EI as run (<y> [<c>, <d>]) and is not separated from EI with BoTorch's default restart rule (<x> [<a>, <b>])."
- `behind` (interval above zero): "With the noise fixed and BoTorch's default restart rule, EI has the lower mean log regret than <arm> (<x> [<a>, <b>])."

The same three words are evaluated at T = 50 and decide how the sentence of Section 7 on a budget of 50 evaluations is completed.

**Rule T**, the title question under fixed noise. EI here means EI (default rule). Lead = EI minus eps-PF. Recovered = EI minus LogEI. Remaining = LogEI minus eps-PF. All three are computed on the same seeds, so that lead = recovered + remaining. The same is reported for eps-RS beside it.

- `no lead` (rule G for eps-PF is not `ahead`): "With the noise fixed and BoTorch's default restart rule, eps-PF does not lead EI (<lead> [<a>, <b>]), so there is no lead of eps-greedy over EI for a numerically stable EI to recover."
- `none` (G is `ahead`, L is not `both`): "With the noise fixed, eps-PF leads EI by <lead> [<a>, <b>] and LogEI does not (<recovered> [<c>, <d>]). A numerically stable EI recovers none of that lead."
- `part` (G is `ahead`, L is `both`, the interval of remaining lies above zero): "With the noise fixed, eps-PF leads EI by <lead> [<a>, <b>]. LogEI recovers <recovered> [<c>, <d>] of that lead, and eps-PF stays ahead of LogEI by <remaining> [<e>, <f>]."
- `all` (G is `ahead`, L is `both`, the interval of remaining includes zero or lies below it): "With the noise fixed, eps-PF leads EI by <lead> [<a>, <b>], LogEI leads EI by <recovered> [<c>, <d>], and LogEI and eps-PF are not separated (<remaining> [<e>, <f>])."

The word is determined for the ten problems and, with each group's own intervals for rules L and G, for each dimension group. The abstract and the summary sentences use the ten-problem word and name the group word where it differs. The paragraph ends, whatever the outcome, with: "These are post-hoc descriptions of gradient-based arms on ten problems. They are not a test of H1, and the three pre-registered verdicts stand."

Notes on the rules, fixed now.

- In the sentences of rule L the as-run value -1.07 [-1.42, -0.73] is the round-3 value,
  carried unchanged. In the sentences of rule G the as-run values <y> [<c>, <d>] are the
  arm minus EI (as run) at T = 250 with fixed noise, the round-3 quantity with its sign
  turned so that negative means the arm is better.
- Rule T uses the words of rules L and G as they are decided on their own pairs of seeds.
  Its three numbers are computed on the common seeds of A5. Where the lead on the common
  seeds differs from the value of rule G, both are in the analysis output.
- For a dimension group, rules L and G are evaluated on that group's interval over seeds
  with the same three cases, and rule T on that group's interval of remaining.
- At T = 50, rule G is evaluated on the interval over seeds for the ten problems at
  T = 50.
- If J4 has more than 15 failed cells, each rule sentence carries the failed count.

---

# Amendment R4-A1 (after the results of J4 and the one cold read)

**Status: committed before any quantity it adds is computed in this session.** This
amendment corrects wording and adds presentation. It changes no rule, no threshold, no
outcome word and no rule sentence. The sentences of rules L, G and T stay word for word in
the paragraph of Section 6.5 that reports them, with the words that the analysis output
of commit `2f323ad` gives: rule L `as-run only` (d at most 2 `as-run only`, d at least 6
`both`), rule G `ahead` for eps-PF and eps-RS at T = 250 and at T = 50, rule T `none`
(d at most 2 `none`, d at least 6 `all`).

## What had been seen when this amendment was written

1. Every result of round 4: the analysis output with J4 (commit `2f323ad`), the build of
   commit `6678481`, its gates and its numeric audit.
2. The one cold read of that build by two automated readers who were given only the built
   paper, the round-4 changes and the files their briefs name, and the check of each of
   their findings by a second automated reader. Of 42 findings the checks left 1 marked
   wrong and 10 marked misleading. None concerns a number. They concern what the summary
   sentences claim from the numbers:
   - the case `none` of rule T is printed as "recovers none of that lead", while the
     recovered part is +0.22 [-0.10, +0.54] of a lead of +0.99, an interval that includes
     zero and reaches more than half the lead;
   - the replacement sentence of rule L, "LogEI is not ahead of EI under either noise
     treatment", is true for the ten problems and not for d at least 6, where rule L gives
     `both`, and the summary sentences name the group word for rule T only;
   - the abstract, Section 7 and Section 8 reuse rule sentences without the interval over
     problems, which Section 3 of this protocol asks for after each rule sentence;
   - the words of rules L and T change if WangFreitas is left out, and the word of rule G
     changes if Cosines is left out, and the paper says neither;
   - the count "11 of the 12 measures" leaves out four tabulated rows without saying so;
   - the round-3 sentence on the gap to their runs is an aggregate, and for EI the
     per-problem distance to their runs does not move;
   - the abstract no longer calls the interval of the pre-registered LogEI result post hoc;
   - the paragraph of Appendix B on the cross-check counts rows as numbers and rounds two
     bounds down (the item marked wrong).
3. Values that the readers and their checkers computed themselves and reported. They are
   listed because everything item B below adds was known in this form before it was
   computed here.
   - Without WangFreitas: LogEI minus EI (default rule) -0.80 [-1.03, -0.56], over
     problems [-1.37, -0.28]; lead +1.71 [+1.44, +1.98], recovered +0.80 [+0.56, +1.03],
     remainder +0.91 [+0.64, +1.17]; rule L would read `both` and rule T `part` for
     eps-PF and `all` for eps-RS (remainder +0.28 [-0.11, +0.64]). WangFreitas is the only
     one of the ten problems whose removal changes the word of rule L.
   - Without Cosines: eps-PF minus EI (default rule) -0.25 [-0.66, +0.14], eps-RS -0.35
     [-0.80, +0.11]; rule G would read `not separated` for both arms and rule T `no lead`.
     Cosines is the only problem whose removal does this. Without WangFreitas the eps-PF
     difference is -1.71 [-1.97, -1.45].
   - The ten failed J4 cells stopped after 53 to 234 evaluations with regret between
     1.2e-7 and 1.6e-2. With that regret carried forward to T = 250: LogEI minus EI
     (default rule) -0.24 [-0.54, +0.08], eps-PF -0.96 [-1.34, -0.60], eps-RS -0.83
     [-1.25, -0.39]; lead +0.96, recovered +0.24 [-0.08, +0.55], remainder +0.73
     [+0.40, +1.05]. No word of rules L, G or T changes.
   - Cells of EI (default rule) that completed with a repeated step: 27 on
     BraninForrester, 21 on Branin, 8 on Cosines, none elsewhere.
   - With the stored values at T = 50 of the failed cells: eps-PF minus EI (default rule)
     -0.94 [-1.29, -0.57].
   - By median regret, Exploit is below EI (default rule) on 6 of the 10 problems with
     fixed noise.
   - With EI (default rule) in place of EI (as run), the twelve measures of the round-3
     Claims rule give 11 toward and 1 away; the four rows of the two terms of the budget
     measure move away with EI as run.
   - On WangFreitas the runs of both EI arms that reach the basin of the optimum do so
     before their first iteration with an all-zero pool or a fallback.

## A. Wording

The rule sentences stay as Section "Rules" fixes them. Beside them, and in the sentences
that summarise them elsewhere, the paper follows these corrections.

- A1. **The case `none`.** `none` is the case of rule T in which rule G reads `ahead` and
  the interval of rule L includes zero. It is not an estimate of zero. In Section 6.5 the
  sentence after the rule sentence says so and gives the point value. In the abstract and
  in Sections 2, 7 and 8 the case is expressed as: the part of the lead that LogEI
  recovers is not separated from zero, with that part and its interval.
- A2. **Scope of the replacement sentence of rule L.** Section 6.5 keeps the sentence
  word for word and says after it that it is for the ten problems at T = 250, and names
  the word of rule L for each dimension group where it differs, with the numbers under
  both noise treatments. It also gives LogEI minus EI (default rule) at T = 50, which
  analysis A2 holds. Elsewhere the sentence opens with "Over the ten problems" and is
  followed by the group word where it differs.
- A3. **Intervals over problems.** Wherever a rule sentence or its summary is reused
  (abstract, Section 7 at T = 50, Section 8), the remark that the interval over problems
  includes zero follows where it does. Section 6.5 also gives the intervals over problems
  of the as-run differences that the rule sentences quote.
- A4. **Which EI.** The round-4 paragraph says at its start which arm "EI as run" and
  "EI with the default rule" are, and before the sentence of rule T that EI there is EI
  (default rule) and that the three numbers use the seeds complete in all three arms. The
  abstract names the arm that eps-PF leads.
- A5. **Pairs.** The number of pairs is printed in the captions wherever it is below 30,
  as Section "Shared definitions" requires. The first build did not do this.
- A6. **Round-3 sentences reused beside round-4 results.** The round-3 sentences on the
  gap, on the count of measures and on EI minus Exploit are frozen. Where a round-4 number
  stands beside one of them, the paper adds what the round-3 sentence does not cover: for
  the gap, that EI's mean absolute per-problem difference to their runs does not move and
  that the acquisition search differs from theirs in every variant; for the count, which
  tabulated rows are outside it and how they move; for EI minus Exploit, the interval over
  problems beside the interval over seeds.
- A7. **Cross-check.** The paragraph of Appendix B counts quantities and not numbers,
  gives bounds that are rounded up, and says where a recomputed interval over problems
  includes zero and the listed one did not.
- A8. **Abstract.** The interval of the pre-registered LogEI result is called post hoc
  again.

## B. Added presentation

All of it is descriptive, post hoc, labelled as added after the results and the cold
read, and computed by one new script, `experiments/exp_16_sensitivity.py`, with the
functions of the frozen analysis scripts. The analysis script of round 4 and its output
are not changed.

- B1. **Leave one problem out.** For each of the ten problems left out in turn, over the
  other nine at T = 250 with fixed noise: LogEI minus EI (default rule), eps-PF and
  eps-RS minus EI (default rule), and lead, recovered and remaining for both eps-greedy
  arms on the common seeds, each with the interval over seeds, and the case that rules L,
  G and T would give on those nine problems. The paper reports the range of each point
  value and the problems whose removal changes a case, in Section 6.5 in at most two
  sentences and in one table of Appendix H. The words of the rules are the ten-problem
  words and do not change.
- B2. **Failed cells.** For every fixed-noise cell stored as failed in an arm of rules L,
  G and T (EI default rule, LogEI, EI as run), the regret when the cell stopped is carried
  forward to T = 250, and to T = 50 where the cell stopped earlier. Regret cannot rise, so
  this is an upper bound on the regret of that cell. The quantities of rules L, G and T
  are recomputed on all 30 seeds, at T = 250 and for rule G at T = 50, and the paper says
  whether any case changes. Appendix H also gives, per problem, the number of cells of EI
  (default rule) that completed with a repeated step and the regret of the failed cells
  at their stop beside the median final regret of the complete cells.
- B3. **Counts.** The number of problems on which Exploit's median regret is below that
  of EI (default rule) with fixed noise. For the round-3 Claims rule, the count toward
  and away with EI (default rule) as the fixed-noise EI arm, and the direction of the
  four rows of the budget terms. No status is assigned.

Nothing else is added. No cell is run.

---

# Amendment R4-A2 (after all results; wording of the main text only)

**Status: committed before the first edit of the paper source in round 5.** This
amendment is directed by the author. It was written on 2026-11-30, after every result of
rounds 1 to 4 had been computed and after the round-4 build of the paper (commit
`7b5c502`). It concerns wording only. It changes no rule, no threshold, no outcome word
and no number. No cell is run and no quantity is computed under it.

## What had been seen when this amendment was written

All results of rounds 1 to 4, the round-4 build of the paper and Amendment R4-A1.

## Why

The protocols of rounds 3 and 4 fixed sentences for outcomes. The protocol of round 4
fixed a closing sentence for one paragraph, and the protocol of round 3 required a scope
phrase in certain statements. Rounds 3 and 4 also placed statements of scope and of
process beside the results in several sections. In the round-4 main text the same scope
therefore stands in every section, and a result is hard to find among the statements
around it.

## What changes

1. **Record of the protocol sentences.** Appendix B of the paper gains one table that
   lists every protocol-fixed sentence that applied: the round, the rule, the outcome
   word and the sentence as the protocol has it. The table is generated by script from
   this file and from `docs/posthoc_protocol_r3.md`. The sentences are not retyped.
2. **Outcomes in plain words.** With that record in the paper, the main text (the
   abstract and Sections 1 to 8) may state the same outcome in plain words in place of
   the protocol sentence. The outcome word and the numbers do not change. No statement
   becomes stronger than its numbers: where an interval over seeds includes zero, the
   main text says that the two are not separated, or it gives the interval and uses no
   verb of leading.
3. **A scope once per section.** A scope that a protocol required beside a statement
   (the surrogate with inferred noise, the post-hoc status, the restart rule) is given
   once per section and no longer in every statement. The closing sentence that the
   rules of round 4 fix for their paragraph is recorded in the table. In the main text
   one sentence at the start of Section 6 takes its place: everything in that section is
   post hoc and leaves the three pre-registered verdicts as they are.
4. **Two names.** Section 6.5 defines "EI (as run)" and "EI (default rule)" once and
   gives the effect of the restart rule and the comparison of LogEI with both. Elsewhere
   in the main text a fixed-noise comparison with EI uses EI (default rule), calls it EI
   and points to Section 6.5.
5. **What stays as a result.** Two results of Amendment R4-A1 stay in Section 6.5, once
   each: the fixed-noise conclusions change when WangFreitas or Cosines is left out, and
   the intervals over problems include zero. The abstract and Section 8 give each as one
   clause. Each limitation stays once, in the Limitations paragraph of Section 7. The
   appendices keep every qualifier they have.
6. **Process wording.** Section 5.1 and Appendices B and H say what had been read,
   checked or computed before each amendment, and when. No fact about what had been seen
   or computed before an amendment changes. The statement that no independent reviewer
   was involved stays in Section 5.1 and in Appendix B.

## What does not change

No rule, threshold, outcome word, verdict, status or number changes, and no table body or
figure. The title, Section 4.3 and the cells of Table 1 stay as they are. Rules L, G and
T keep the words that the analysis output of commit `2f323ad` gives: rule L `as-run
only`, rule G `ahead` for eps-PF and eps-RS, rule T `none` (d at most 2 `none`, d at
least 6 `all`).

**Note to Amendment R4-A2, added on 2026-11-30 after the amendment was committed and
before the first edit of the paper source.** The list above says that Section 4.3 stays
as it is. Section 4.3 has since been checked against the original e-mails, and the author
directed four replacements of wording in it. They concern the account of the
correspondence. They change no rule, threshold, outcome word, verdict, status or number,
and nothing else in Section 4.3 changes. Everything else in this amendment stands.
