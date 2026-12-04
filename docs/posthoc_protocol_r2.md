# Post-hoc Protocol, Round 2 (exp_13)

**Status: Part 1 declared before any exp_13 cell exists.** This note extends the
Phase 3 integrity chain to a second post-hoc round. Nothing in the frozen
pre-registration (`phase3-prereg` @ `fccc28a`, Amendment 1 @ `aa53ba5`), the round-1
post-hoc protocol (`docs/posthoc_protocol.md` @ `54fb7e1` and its Amendment A1), the
frozen analysis scripts, or the three confirmatory verdicts (H1 not confirmed, H2a
failed, H3 rejected) is modified by anything below. Everything below is post hoc and
descriptive, enters no pre-registered criterion, and is labelled as such wherever it is
reported.

The protocol has two parts, committed separately.

- **Part 1 (this commit): arms, cells, gates, disclosure.** Committed before any
  exp_13 cell is run.
- **Part 2 (a later commit): analysis plan and framing rules.** Committed before any of
  its analyses is computed and before any exp_13 result is read.

## Motivation

Version 1 of the paper leaves three gaps for a reader who asks how the results of
De Ath et al. (2021) generalise.

1. The UCB arms of the main matrix use a fixed beta = 2. De Ath's released code
   computes beta at every step from the Theorem 2 schedule of Srinivas et al. Fixed-beta
   UCB was the strongest arm in high dimension in Version 1. The two arms differ in
   the schedule, so that result says nothing about his UCB.
2. eps-RS has gradient-based cells (exp_08, exp_10) but no NSGA-II arm. The
   pre-registration (Section 4.1) left it out because its exploit branch is covered by
   Exploit. eps-RS is one of his two eps-greedy methods, so a comparison with his
   NSGA-II results is incomplete without it.
3. Version 1 does not map his claims to evidence one by one, and reports no results
   below T = 250 for the NSGA-II arms. Part 2 addresses this with analyses of cells
   that already exist.

## Additions (Part 1)

All under experiment number **exp_13**, the next free number in the repository.
Output directory `results/exp_13_matrix/`, file name
`<Problem>__<ARM>__s<seed>.json`, same record schema as exp_12.

1. **UCB with De Ath's schedule, NSGA-II** (arm label `UCBschedNSGA2`, job J1). The
   acquisition is mu + sqrt(beta_t) sigma under this repository's maximisation
   convention. beta_t is taken from his released routine
   (`egreedy/acquisition_functions/standard_acq_funcs_minimize.py::UCB`, branch
   `beta="theorem2"`, the default, which `run_all_experiments.py` uses because it
   passes no arguments for UCB): delta = 0.01,
   a = b = 1, r = max(ub - lb), d the dimension, and t = n + 1 where n is the number of
   evaluations made so far (his `t=model.X.shape[0] + 1`). The acquisition is maximised
   by the frozen single-objective GA of the pre-registered NSGA-II regime, exactly as
   the pre-registered `UCBNSGA2` arm. The only difference from `UCBNSGA2` is beta.
   11 problems x 30 seeds = **330 cells**.
2. **eps-RS, NSGA-II** (arm label `epsRSNSGA2`, job J3). epsilon = 0.1. With
   probability 1 - epsilon the choice is the frozen `ExploitNSGA2` selection (GA
   maximiser of the posterior mean, same derived seed as that arm). Otherwise it is a
   uniform random point in the box, following his `eRandom` routine. 11 problems x 30
   seeds = **330 cells**.
3. **UCB with De Ath's schedule, gradient-based** (arm label `UCBsched`, job J4). Same
   beta_t. Maximised with `optimize_acqf` at the frozen gradient-based settings (ten
   restarts, 64 raw samples), exactly as the frozen `UCB` arm apart from beta.
   11 problems x 30 seeds = **330 cells**.

Total **990 cells**. Run order: J1, then the simulation of the separate exploratory
protocol (`docs/hilo_exploratory_protocol.md`, J2), then J3, then J4. Two workers,
strictly sequential jobs.

**Residual divergence stated in advance.** De Ath's released optimiser treats every
acquisition function the same way: it builds the NSGA-II (mu, sigma) front and returns
the front member that maximises the acquisition. The pre-registered NSGA-II regime
instead maximises a single-objective acquisition directly with a GA at the same 5000d
evaluation budget. The exp_13 NSGA-II arms follow the pre-registered regime so that each
new arm differs from an existing arm in one factor only (the beta schedule for arm 1,
the epsilon coin for arm 2). Code-audit notes map each arm to his lines and list the
remaining divergences: `docs/exp13_ucb_schedule_audit.md` and
`docs/exp13_epsrs_audit.md`.

## Pairing contract (identical to the main matrix)

- Seed *s* maps to De Ath design run *s + 1*. Ackley8 has no De Ath design and uses the
  same seeded Sobol fallback as in exp_10, exp_11 and exp_12. T = 250 evaluations
  including the initial design of size 2d.
- Same surrogate, same BO loop, same seeding discipline as the regime each arm belongs
  to (pre-registration Sections 4.4, 4.4a and 4.5 for the NSGA-II arms, the frozen
  gradient-based harness for arm 3).
- Same batch harness as exp_12: fresh worker pool per chunk of 40 cells, stall
  watchdog, atomic writes, skip-existing resume.

## Gates (run per arm when its job ends, before any result is read)

- (a) File count: 330 cells for the arm, each with 250 evaluations.
- (b) Finite final regret in every cell.
- (c) Paired designs: for every (problem, seed), not a sample, the first 2d rows of
  `x` are byte-identical to the mapped De Ath design file (ten De Ath problems), to the
  gradient-based EI cell of the same (problem, seed) (exp_08, or exp_10 for Ackley8),
  and to the NSGA-II EI cell of the same (problem, seed) (exp_11).
- (d) Versions: every cell records Python 3.11.15, torch 2.12.0, botorch 0.17.2,
  gpytorch 1.15.2, numpy 2.4.6, pymoo 0.6.1.6, the versions recorded in the exp_11 and
  exp_12 cells.
- (e) The number of negative-regret clips is reported. It is not a pass criterion.

The gate code reads objective values only to test finiteness and to count clips, and
prints counts only.

## Environment

Cells run in `/opt/anaconda3/envs/oas-test`. On 2026-11-28, before this protocol was
written, that environment reported the six versions above and passed the repository
test suite (34 tests). Hardware: an 8-core machine with 8 GB of memory, two workers
with four threads each.

## Pilot cells

Before production, two pilot cells per arm (one at d = 2, one at d = 10) check
finiteness and timing only. Pilot cells use run seeds 900 and above (seed 900 + k with
De Ath design run k + 1), are written to `results/exp_13_pilot/`, are never read by any
analysis script, and are not reported.

## Scope control

No mechanism probe is attached to any exp_13 arm, as in exp_12. No exp_13 quantity
enters an H1, H2a or H3 criterion or is used to reinterpret a verdict.

## No peeking

Objective values and regrets of an exp_13 arm are not read, printed or summarised until
all 330 cells of that arm exist and its gates have passed. Progress checks report cell
counts only.

## Disclosure

**Who.** This plan was written and executed in one unattended automated session on
2026-11-28, working from the author's written instructions. No independent human
reviewed the plan before the cells were run. The author reviews the plan and its
results afterwards.

**What already existed and was visible when Part 1 was written.**

- Every result of exp_08 to exp_12 as analysed by the frozen scripts, including the
  fixed-beta UCB arms under both optimisers at T = 250.
- eps-RS, gradient-based: 330 cells (exp_08: 300, exp_10: 30). Its results are in
  `results/exp_09_analysis.json`: Friedman and Nemenyi average ranks over the ten
  De Ath problems at T in {20, 50, 150, 250} (`analysis_A_cross_problem`), Wilcoxon
  comparisons against the best arm per problem at the same budgets, the pre-specified
  contrasts (`analysis_B_claim_verdicts`), and ranks in the high-dimension group at
  each of the four budgets (`C4_exploit`). The tracked figures
  `figures/rank_vs_budget_tier2.png` and `figures/cd_diagram_tier2_n10.png` and the
  notebook are drawn from the same analysis. eps-RS is not reported in Part 2 of the
  Version 1 paper.
- Budget slices: average ranks at T in {20, 50, 150, 250} existed for (i) De Ath's
  published runs (notebook entry on the Table 2 reproduction and
  `figures/budget_slices_deathdata.png`) and (ii) this study's gradient-based arms
  (`results/exp_09_analysis.json`, as above).
- De Ath's published results for all his methods on the ten shared problems, including
  UCB under his schedule and eps-RS (the Table 2 reproduction).

**What did not exist.**

- Any cell of UCB with his schedule on this stack, under either optimiser.
- Any eps-RS cell under NSGA-II.
- Any analysis below T = 250 for the NSGA-II arms (exp_11 and exp_12 were analysed at
  T = 250 only), any analysis at T = 100, and any convergence figure in this
  repository's paper assets.

**What the session writing this protocol had read.** Code, protocols, the key structure
of the analysis JSON files without their values, and notebook lines that summarise the
De Ath-data budget slices and the gradient-side Friedman result. No cell-level value of
any arm.

**Expectation recorded in advance.** Under the Theorem 2 schedule beta_t grows with t
and d and is far above 2 at d = 10. A plausible outcome is therefore that UCB with his
schedule explores more than fixed-beta UCB and does worse in high dimension. This is
written here so that it cannot later be presented as a finding of the plan.

---

# Part 2: analysis plan and framing rules

**Status: committed before any analysis below was computed and before any exp_13
result was read.** At the time of this commit the only exp_13 cells in existence are
pilot cells (seeds 900 and above), of which finiteness and wall time were checked and
nothing else.

All analyses are post hoc and descriptive. They are implemented in new files
(`experiments/exp_13_analysis.py`, `report/phase3_paper/make_assets_r2.py`) that read
the frozen regret helpers without modifying them and leave every existing generated
asset byte-identical. Output: `results/exp_13_analysis.json`.

## Shared definitions

- **Regret.** f* minus the best value observed so far, with f* from the merged
  optimal-value table of the frozen analysis (the "precise" regret of the
  pre-registration). Values below zero are clipped to zero and counted.
- **Log regret.** Natural log of regret plus 1e-12, as in the pre-registration.
- **Arms.** Gradient-based: EI, LogEI, UCB (beta = 2), eps-RS, eps-PF, Exploit,
  Explore, Random, and UCB (schedule) once J4 is complete. NSGA-II: EI, LogEI, UCB
  (beta = 2), Exploit, eps-PF (the pre-registered variant), eps-PF (exact front), and
  UCB (schedule) and eps-RS once J1 and J3 are complete. The random-search optimiser
  arms of exp_12 belong to neither regime and are left out. The Explore and Random
  arms exist under the gradient-based regime only.
- **Problems and groups.** De Ath's ten problems ("All 10"), their low-dimensional
  subset (d at most 2, six problems) and high-dimensional subset (d at least 6, four
  problems), as in the pre-registration. Ackley8 is reported separately and in
  11-problem aggregates where stated.
- **Representation of his methods.** His EI, UCB, Exploit, eps-RS and eps-PF are
  represented by the NSGA-II arms EI, UCB (schedule), Exploit, eps-RS and eps-PF
  (exact front). The last was added post hoc in round 1 and is labelled so.
- **Interim and final.** An arm enters a table only when all 330 of its cells exist and
  its gates have passed. Tables computed before J1, J3 and J4 are complete are
  labelled interim. Where a multiple-comparison family depends on the set of arms, the
  family is the set of arms in the table at that time, and the final table is the one
  with all arms.

## A1. Table in the layout of De Ath's Table 2

Per problem (eleven) and per optimiser, at T = 250: median regret and MAD per arm, the
arm with the lowest median, and the set of arms statistically equivalent to it.

- **Primary variant, as his text states it.** MAD without a scaling constant.
  One-sided paired Wilcoxon signed-rank test of the best-median arm against each other
  arm (alternative: the best arm has the lower regret), paired by seed, Holm-Bonferroni
  correction over all other arms in that table, equivalence when the corrected p is
  at least 0.05. If all paired differences are zero the arm is equivalent.
- **Appendix variant, as his released code computes it.** MAD multiplied by 1.4826
  (finding F2). Two-sided test (finding F3), with his handling of the all-zero case (p
  set to 0). Everything else as above.
- Both variants are reported and each is labelled with its source.

## A2. Side by side with his published runs

For the five shared methods and his ten problems: median regret and unscaled MAD at
T = 250 from (i) his 51 published runs (`results_paper/` of his repository), (ii) his
runs 1 to 30, which start from the same initial designs as this study's 30 seeds, and
(iii) this study's NSGA-II arm. One regret definition for all three columns, the one
above, so finding F1 (his stored optimum for logSixHumpCamel) does not enter. The
best-median method per problem is marked in each column. The differences between the
stacks (surrogate, NSGA-II implementation, acquisition-optimisation procedure, seeds)
are stated once, next to the table, in the paper / code / ours form of the audit notes.
No cause is assigned to a difference between columns (ii) and (iii).

## A3. Claims table

One row per claim. His claim is given in one sentence with its location in his paper,
worded after the first-hand reading recorded in `docs/practice_review.md` and
`docs/reading_log.md`. Where that reading found the blueprint wording
(`docs/phase2_blueprint.md` Section 3) stronger than his text, his text is followed.
The status is one of: **consistent**, **partly consistent**, **not consistent**,
**not tested**. The status is assigned on the NSGA-II arms, which share his
acquisition-optimisation regime. The same numbers under the gradient-based optimiser
are reported next to it without a status. A status is never stronger than its
evidence: where a criterion has two readings, the less favourable one sets the status.
A part of a claim that needs an arm which is not complete is "not tested" until that
arm is complete.

"At least as effective" for arm X against arm Y on a problem means: X has the lower
median regret at T = 250, or the one-sided paired Wilcoxon test of Y against X
(alternative: Y lower) does not reject at 0.05 after Holm correction over the
comparisons made for that claim on that problem.

| Claim | His statement (location) | Criterion fixed now | Status rule |
|---|---|---|---|
| C1 | eps-greedy methods are generally at least as effective as EI and UCB, particularly with a limited budget (Abstract; Section 4). | Number of his ten problems on which each eps-greedy arm is at least as effective as EI and as UCB (schedule), at T = 250. Budget part: the same count at T = 50 and T = 100, and the All-10 difference in mean log regret between the eps-greedy arm and EI at each budget (A4). | T = 250 part: consistent if every available eps-greedy arm reaches at least 8 of 10 against both comparators; partly consistent if at least 5 of 10 against both, or at least 8 against one only; otherwise not consistent. Budget part, separately: consistent if the All-10 advantage over EI is larger at T = 50 than at T = 250 for every available eps-greedy arm; not consistent if it is smaller for every one; otherwise partly consistent. |
| C2 | In higher dimensions eps-greedy approaches outperform conventional ones; on the three d = 10 problems the three lowest medians in his Table 2 are eps-RS, eps-PF and Exploit (Abstract; Section 4; Table 2). | On each of his three d = 10 problems: whether each eps-greedy arm has a lower median regret than both EI and UCB (schedule). logHartmann6 (d = 6) and Ackley8 are reported next to it. The same comparison against UCB (beta = 2) is reported separately, since that arm is not one of his methods. | Consistent if every available eps-greedy arm beats both comparators on all three; partly consistent if at least one eps-greedy arm beats both on at least two of the three; otherwise not consistent. |
| C3 | The Abstract says analysis and experiments suggest that the most effective strategy, particularly in higher dimensions, is mostly greedy with occasional exploration. The Conclusion says an effective strategy is to be mostly greedy. | Number of his ten problems, and of the four with d at least 6, on which an eps-greedy arm is the best-median arm or in the equivalent set of A1 (primary variant). Computed twice: among his five methods, and among all NSGA-II arms of this study, which adds LogEI and UCB (beta = 2). | For each reading: consistent if at least 8 of 10; partly consistent if 5 to 7; otherwise not consistent. The status is the less favourable of the two readings and both counts are shown. |
| C4 | Pure exploitation is competitive on most of the higher-dimensional problems, which the paper attributes to exploration induced by an inaccurate surrogate (Section 4; Conclusion). | Performance part: number of his three d = 10 problems on which Exploit is the best-median arm or in the equivalent set of A1 among his five methods. In his Table 2 this holds on two of the three. Mechanism part: needs a measurement of surrogate accuracy, which neither his paper nor this study has. | Performance: consistent if at least 2 of 3; partly consistent if 1; not consistent if 0. Mechanism: not tested. The pre-registered H2a verdict is separate and stays as it is. |
| C5 | Performance changes little with epsilon on the high-dimensional log problems, and epsilon = 0.1 is used for the headline results (Section 4, Figures 6 and 7; Conclusion). | This study ran epsilon = 0.1 only and no raw (untransformed) problems. | Not tested. |
| S1 | EI tends to improve more slowly at first and then catches up to a varying degree (Section 4; Figures 4 and 5). | Per problem and eps-greedy arm: (a) EI has the higher median regret at T = 50; (b) the log ratio of EI's median regret to the eps-greedy arm's is smaller at T = 250 than at T = 50. | Consistent if (a) and (b) both hold on at least 6 of 10 problems for every available eps-greedy arm; partly consistent if one of the two holds on at least 6, or both on 4 or 5; otherwise not consistent. |
| S2 | UCB performs poorly on the higher-dimensional problems, possibly because the beta schedule over-explores as the dimension grows (Section 4). | Poor: UCB (schedule) has a higher median regret than EI, Exploit and every available eps-greedy arm, counted over his four problems with d at least 6. Schedule: on the same four problems, UCB (schedule) against UCB (beta = 2), one-sided paired Wilcoxon (alternative: beta = 2 lower), Holm over the four problems. | Not tested until J1 is complete. Then, for the schedule part: consistent if beta = 2 is significantly better on at least 3 of 4; partly consistent if on 2; otherwise not consistent. The "poor" count is reported next to it. |
| S3 | On WangFreitas, Exploit does not find the vicinity of the optimum, exploratory moves let some runs of the eps-greedy methods converge, and eps-RS is the most effective method there (Section 4; Table 2). | A run "stalls" if its regret at T = 250 is at least 1 (his stalled methods have median regret 2.00). Fraction of the 30 seeds that stall, per arm. | Consistent if more than half of the Exploit seeds stall and fewer than half of the eps-RS seeds stall; partly consistent if only the first holds; otherwise not consistent. Not tested for the NSGA-II regime until J3 is complete; the gradient-based numbers are reported meanwhile without a status. |

## A4. Budget slices

Mean log regret per arm at T in {50, 100, 150, 250}, per optimiser, for All 10, the
low- and the high-dimensional group, and Ackley8. Each mean over problems of the
per-problem mean over seeds, as the pre-registered aggregate. Differences between arms
come with the bootstrap interval of A8.

## A5. Convergence curves

Median regret against the number of evaluations with an interquartile band over the 30
seeds, logarithmic vertical axis, regret floored at 1e-12 for plotting, a vertical
marker at the end of the initial design. One colour per arm in every figure of the
paper, from a colour-blind-safe palette. All eleven problems for both optimisers in the
appendix. Four panels in the main text, NSGA-II regime, chosen by this rule: the first
problem in alphabetical order of the repository's problem keys within each of d = 1,
d = 2, d = 6 and d = 10 (WangFreitas, Branin, Hartmann6Log, GSobolLog). Main-text
panels show EI, LogEI, UCB (beta = 2), Exploit, eps-PF (exact front), and UCB
(schedule) and eps-RS once complete.

## A6. UCB with his schedule against the other arms

UCB (schedule) against UCB (beta = 2), EI, eps-PF (exact front under NSGA-II, eps-PF
under the gradient-based optimiser) and eps-RS: difference in mean log regret for
All 10 and for d at least 6, with the interval of A8, and the probability of
improvement of A8. NSGA-II half when J1 is complete, gradient-based half when J4 is
complete.

## A7. eps-RS rows

eps-RS appears in every table of this round: gradient-based now, NSGA-II when J3 is
complete.

## A8. Two analyses adopted from the practice review

1. **Stratified bootstrap interval.** For a difference in mean log regret between two
   arms over a group of problems: resample the 30 seeds with replacement within each
   problem, the same resampled seeds for both arms (designs are paired by seed),
   10,000 replicates, percentile 95% interval. Agarwal et al. (2021) and Turner et al.
   (2021) are the sources. Per-problem intervals at 30 seeds are descriptive.
2. **Probability of improvement.** For arms X and Y on a problem: the fraction of the
   30 x 30 pairs of runs in which X has the lower regret at T = 250, ties counting one
   half. Averaged over the problems of a group, with the same bootstrap interval.
   Agarwal et al. (2021) is the source. An interval that excludes 0.5 is noted and no
   test is attached.

## Framing rules, fixed before any of the above is computed

**Wording.** Status words come from the closed list only. "Consistent with" is used,
never "confirms", "validates" or "refutes". No cause is assigned to a disagreement
beyond the single factor an arm isolates (the schedule for UCB, the coin for eps-RS).
An outcome unfavourable to De Ath's claims and an outcome unfavourable to this paper's
Version 1 reading get the same position and the same length as a favourable one. No
round-2 quantity is used to reinterpret H1, H2a or H3.

**Naming.** "UCB (schedule)" and "UCB (beta = 2)" are used everywhere, with one
defining sentence. "De Ath's UCB" is not used for an arm of this study; the arm is
"UCB with De Ath's schedule". "eps-PF (exact front)" keeps its round-1 naming rules.

**UCB with his schedule (J1, J4).**
- U1, the schedule arm is worse than beta = 2 for d at least 6 (interval excludes
  zero): the paper says that the weak high-dimensional result De Ath et al. report for
  UCB appears on this stack under their schedule, and that the Version 1 statement
  about UCB in high dimension is a statement about beta = 2. S2 is consistent on its
  schedule part.
- U2, the interval includes zero: the paper says that the schedule does not separate
  the two UCB arms here, that the Version 1 statement about UCB then extends to his
  schedule on this stack, and that S2's tentative explanation is not supported here.
- U3, the schedule arm is better: reported as such, first. S2 is not consistent.
- In every case the Version 1 sentences that say "UCB" are edited to name the arm.

**eps-RS under NSGA-II (J3).**
- R1, eps-RS is at least as good as eps-PF (exact front) on the All-10 aggregate
  (interval includes zero or favours eps-RS): the paper says both of his eps-greedy
  methods are among the best arms under NSGA-II.
- R2, eps-RS is worse than eps-PF (exact front) and better than EI: said in those
  words.
- R3, eps-RS is not better than EI on the All-10 aggregate: the paper says that the
  Version 1 corroboration of his eps-greedy design holds for eps-PF and not for
  eps-RS, and every sentence that says "eps-greedy" is narrowed to eps-PF.
- The low-dimensional group is reported for eps-RS in every case, because its exploit
  branch is the Exploit arm, which is weakest there.

**Budgets (A4).**
- B1, the eps-greedy advantage over EI is larger at T = 50 than at T = 250: reported
  as consistent with the budget qualifier of C1.
- B2, it is smaller or reversed: the paper says the budget qualifier is not supported
  here.

**De Ath-format table and claims table against Version 1.**
- If Exploit is in the equivalent set on at least two of his three d = 10 problems
  (C4 performance consistent) the paper says that his own evidence standard and the
  pre-registered H2a criterion give different answers about Exploit in high dimension,
  reports both, and keeps the H2a verdict as failed.
- If eps-PF (exact front) is the best-median or an equivalent arm on fewer than 5 of
  10 problems, the Version 1 sentence that calls his eps-greedy design corroborated is
  weakened to what the per-problem table shows.
- If a method's median in this study differs from his published median by more than
  a factor of ten on a problem (A2), the paper says the two stacks disagree on absolute
  regret there and compares orderings only.

**The abstract** mentions an arm only once that arm is complete and integrated.

## Disclosure for Part 2

Written and committed in the same unattended automated session as Part 1, with no
independent human reviewer. In addition to what Part 1 lists, the session had by then
seen: the T = 250 table of mean log regret of the Version 1 paper (five arms, two
optimisers, three groups), the per-problem shading of De Ath's Table 2 as recorded in
the practice review, and wall times of existing cells. The thresholds in the status
rules above were therefore chosen with knowledge of the T = 250 aggregates of the
existing arms. They were chosen without knowledge of any per-problem median or test of
this study's arms, of any result below T = 250 for the NSGA-II arms, and of any exp_13
result.

---

# Amendment R2-A2: clarifications and additions after the interim analysis

**Status: recorded after the Part 2 analyses had been computed on the arms of the
earlier sections and read, and before any exp_13 arm was complete or any exp_13 result
was read.** Three independent cold readers (automated, each given only the built
paper) reviewed the interim draft. Their points led to the changes below. None of them
changes an arm, a cell, a gate, a threshold or a status word of Part 2. Because they
were made with the interim numbers known, each is marked as such in the paper.

1. **Statuses are split by comparator while a comparator arm is missing.** Part 2
   already says that a part of a claim that needs an incomplete arm is "not tested".
   The first implementation applied the C1 and C2 rules to the comparator that was
   available (EI) and reported a single status. That was stronger than the rule allows.
   The analysis now reports a status per comparator (EI; UCB under their schedule) and
   gives no overall status for C1 at T = 250 or for C2 until both comparators exist.
2. **Arm sets, stated explicitly.** "eps-greedy arms" in the status rules are the
   NSGA-II representations of their two methods: eps-PF (exact front) and, once
   complete, eps-RS. The pre-registered eps-PF arm sets no status. Its counts are
   reported beside the exact-front arm's, because it shares the direct single-objective
   acquisition search of the EI and Exploit arms, whereas the exact-front arm uses the
   front mechanics of their released code. A comparison of the exact-front arm with EI
   or Exploit therefore mixes the acquisition rule with the search mechanics, and the
   paper says so. For C3, "all NSGA-II arms" leaves the pre-registered eps-PF arm out
   of both the comparison set and the candidates; the count with it included is
   reported as well.
3. **Counts at the smaller budgets.** The C1 criterion of Part 2 lists the count of
   problems at T = 50 and T = 100 next to the difference in mean log regret. The first
   implementation computed only the difference. The counts are now computed at all four
   budgets. The budget status rule is unchanged.
4. **A problem-level interval next to the seed-level one.** Differences in mean log
   regret keep the stratified seed-level interval of A8. The percentile interval of
   round 1, which resamples problems, is reported beside it, because the two answer
   different questions (seed noise on these problems; variation across problems) and
   the earlier sections of the paper use the second.
5. **Probability of improvement by budget.** The statistic of A8 is also computed at
   T = 50, 100 and 150 against EI, as a scale-free companion to the difference in mean
   log regret, which grows mechanically as regrets shrink.
6. **C4 on both definitions of "higher-dimensional".** The count over their four
   problems with d at least 6 is reported next to the count over the three with d = 10
   that sets the status.
7. **Two statements of their paper without a status rule.** Their abstract says the
   results are borne out on real-world problems (not tested here), and their conclusion
   says eps-PF and eps-RS perform almost equivalently. For the second, the difference
   between the two arms is reported with its intervals and no status, since any rule
   would now be written with the gradient-based numbers known.
8. **Reference optima.** The side-by-side table recomputes their published runs
   against this study's reference optimum. Where their stored optimum differs from it
   (logSixHumpCamel, finding F1, and BraninForrester, where the stored value is rounded
   to five decimals), the recomputed medians differ from their published ones. The
   analysis reports the difference per problem.
9. **Observation on the dimension qualifier.** The rules for C2 and C3 test levels and
   counts, not whether the eps-greedy advantage is larger in higher dimensions. The
   advantage over EI by dimension group is reported as an observation outside the rules.

# Amendment R2-A3: this study's measures on their published runs (baseline)

**Status: recorded at 2026-11-28 after Checkpoint B (UCB under their schedule under
NSGA-II integrated; exp_14 integrated), before the baseline below was computed by the
analysis script, and before any result of eps-RS under NSGA-II or of UCB under their
schedule under the gradient-based optimiser was read.**

**Why.** A reader in the role of the first author of the reproduced paper pointed out
that the paper words several rows as "not supported here" or "does not carry over" on
the strength of measures of our own choosing, without showing what the same measures
give on their published runs. Part 2 compared this study's measures with their
statements; it did not apply the measures to their data. That comparison is added.

**What was already visible when this was written.** That reader recomputed some of the
quantities below from their 51 published runs with scratch scripts and reported them.
They are not pipeline output and are recomputed here, but they were seen: mean log
regret over their ten problems of eps-PF -7.10, EI -6.38, Exploit -4.96, UCB -4.49; at
d <= 2 EI -10.29 and Exploit -7.83; at d >= 6 Exploit -0.64, EI -0.51, UCB +1.08;
advantage over EI at T = 50, 100, 150, 250 of eps-PF +0.67, +0.04, +0.11, +0.72 and of
eps-RS +0.43, -0.10, -0.07, +0.35; lead of eps-PF over EI +1.10 at d <= 2 and +0.15 at
d >= 6; S1 counts 8 and 5 of 10 for eps-PF and 9 and 6 for eps-RS; 15 of their runs 1 to
30 of eps-RS stall on WangFreitas; probability that an eps-PF run ends below an EI run
at T = 50 of 0.67. All results of this study's own arms listed in the earlier parts
were visible as well.

**A9. Baseline on their published runs.**

- Data: their published runs 1 to 30 of EI, UCB, Exploit, eps-RS (eRandom, epsilon =
  0.1) and eps-PF (eFront, epsilon = 0.1) on their ten problems, with this study's
  regret definition and reference optima, as in A2. Runs 1 to 30 start from the initial
  designs that this study's 30 seeds use, so every statistic has the number of runs
  and the pairing (by run number) of this study's. The 51-run medians stay in the
  side-by-side table of A2.
- B1. Mean log regret per method, group (All 10, d <= 2, d >= 6) and budget (50, 100,
  150, 250); advantage over EI of eps-PF, eps-RS, Exploit and UCB with the seed-level
  interval of A8 (runs resampled within problems) and the problem-level interval;
  probability of improvement over EI by budget for eps-PF and eps-RS.
- B2. The C1 counts: number of the ten problems on which eps-PF and eps-RS are at least
  as effective as EI and as UCB at each budget, with the test and the Holm family of
  C1.
- B3. The C2 quantities: on the three d = 10 problems, whether each eps-greedy method
  has a lower median than EI and than UCB; the lead over EI at d <= 2 and at d >= 6.
- B4. The C3 and C4 counts among their five methods, with the construction of A1.
- B5. The S1 counts (a) and (b) for eps-PF and eps-RS, and the S3 counts of runs that
  end with a regret of at least 1 on WangFreitas for Exploit and eps-RS.
- B6. The order of EI, UCB and Exploit by mean log regret over the ten problems, as a
  description.
- For each of C1 (both parts), C2, C3, C4 (performance), S1 and S3 the status rule of
  Part 2 is applied to these numbers and the resulting word is recorded as "their
  runs". S2 has no baseline (UCB with a fixed beta is not one of their methods), nor
  has anything that involves LogEI or the pre-registered eps-PF arm.

**Use, fixed now.**

1. The baseline sets no status of the claims table and changes none. The statuses
   remain defined on this study's arms. The pre-registered verdicts are untouched, and
   B6 is not used to reinterpret H2a.
2. The word that the rule yields on their runs is printed beside the status of each
   row it exists for.
3. Where the rule yields the same word on their runs as on this study's arms, the
   paper says that the measure shows the same pattern in their published runs, and
   does not say "does not carry over" for that item. Where the words differ, the paper
   says so and gives both sets of numbers. In neither case is a cause assigned.
4. "Consistent with" stays the strongest wording. Agreement of a status word between
   the two data sets is not called a reproduction.
5. An outcome that makes this paper's earlier wording look too strong, and one that
   makes it look too weak, are reported in the same place and at the same length.

# Amendment R2-A4: change between budgets, a scale-free form by dimension group, and two sensitivities of the baseline

**Status: recorded at 2026-11-28 after the baseline of Amendment R2-A3 had been computed
and written into a build, and after a second set of readers had checked that build; before
any of the quantities below was computed by the analysis script, and before any result of
eps-RS under NSGA-II or of UCB under their schedule under the gradient-based optimiser
was read.**

**Why.** The readers found that the build described the baseline more strongly than its
numbers allow. (i) It said that the measure shows the limited-budget qualifier for one of
their methods and not for the other, on the strength of two point estimates whose
intervals overlap. (ii) It compared the lead over EI between dimension groups in mean log
regret only, a scale-dependent measure, for this study and for their runs, although the
paper adds scale-free forms for the budget comparison for that reason. (iii) The S3 word
on their runs 1 to 30 is decided by a tie at the threshold of the rule. (iv) The C4 count
on their runs is taken among their five methods and stands beside a count among four.

**What was already visible when this was written.** Everything listed in the earlier
parts, block A9 in full, and these figures, which the readers computed with scratch
scripts from the published runs and from the cells of completed arms and reported:
change of the advantage over EI, T = 50 minus T = 250, on their runs 1 to 30, eps-PF
-0.09 [-0.62, +0.43] and eps-RS +0.17 [-0.33, +0.66]; the same without WangFreitas
+0.61 and +1.08; probability that a run of their eps-PF ends below a run of EI at
T = 250 of 0.59 at d <= 2, 0.79 at d >= 6 and 0.90 at d = 10, and of their eps-RS 0.57,
0.78 and 0.85; for this study's exact-front arm under NSGA-II 0.76 at d <= 2 and 0.80
at d >= 6; lead of their eps-PF over EI at d <= 2 without WangFreitas -0.08, and of the
exact-front arm +2.37; WangFreitas stalls over all 51 published runs, Exploit 45 and
eps-RS 24; C4 on their runs 1 to 30 among EI, UCB, Exploit and eps-PF, 2 of 3 and 3 of 4;
C1 count of eps-RS against EI at T = 250 with a Holm family of two, 9.

**A10. Additions.** For this study's arms under both optimisers and, as part of the
baseline, for their runs 1 to 30:

- D1. Change of the advantage over EI between budgets: advantage at T = 50 minus
  advantage at T = 250, over the ten problems, for every eps-greedy arm (this study: the
  status arms and the pre-registered eps-PF; their runs: eps-PF and eps-RS). Seed-level
  interval of A8 with the same resampled seeds at both budgets, and the problem-level
  interval.
- D2. Probability that a run of the arm ends below a run of EI at T = 250, averaged over
  the problems with d <= 2, with d >= 6 and with d = 10, with the seed-level interval, for
  the same arms.
- D3. Lead over EI in mean log regret at T = 250 over the five problems with d <= 2 other
  than WangFreitas, for the same arms.
- D4. Their runs only: the S3 counts and the word of the S3 rule over all 51 published
  runs; the C4 counts among those of their methods that have an NSGA-II arm in this
  study.

**Use, fixed now.**

1. No status and no baseline word changes. The words of the point-estimate rules stay as
   computed.
2. Budget. In prose, the advantage of an arm or method is called larger or smaller at
   T = 50 than at T = 250 only if the seed-level interval of D1 excludes zero. If it
   includes zero, the paper says that the measure does not separate the two budgets for
   that arm or method.
3. Dimension. A statement that a lead is or is not larger in higher dimensions names its
   measure, and D2 is printed beside the mean-log-regret lead for both sets of runs. The
   probability is called higher in one group only if the seed-level intervals of the two
   groups do not overlap.
4. D3 and D4 are sensitivities and are printed beside the quantity they vary. The S3 word
   on runs 1 to 30 is marked as lying on the threshold of the rule.
5. No cause is assigned, including to WangFreitas.
6. "Consistent with" stays the strongest wording, as in Amendment R2-A3.

# Amendment R2-A5: two sensitivities of the additions of R2-A4

**Status: recorded at 2026-11-28 after block A10 had been computed and a further check of
that build had been read; before the two quantities below were computed by the analysis
script, and before any result of eps-RS under NSGA-II or of UCB under their schedule
under the gradient-based optimiser was read.**

**Why.** The check found that the change between budgets on their runs (D1) is decided
by one problem. Over all ten problems its interval includes zero for both of their
methods; over the nine problems other than WangFreitas it excludes zero for both, in the
direction of their limited-budget qualifier. The paper prints a figure without
WangFreitas for C3, S1, the agreement of the best-median method and the low-dimensional
lead, and did not print one here. The check also found that the C1 counts on their runs
use a Holm family of four comparisons per problem where this study's single status arm
faces two in the interim build.

**What was already visible when this was written.** Everything listed in the earlier
parts, blocks A9 and A10 in full, and these figures computed by readers with scratch
scripts: D1 without WangFreitas on their runs 1 to 30, eps-PF +0.61 [+0.18, +1.02] and
eps-RS +1.08 [+0.70, +1.43]; the same for this study's exact-front arm under NSGA-II,
-1.22 [-1.51, -0.93]; the per-problem values of D1 for their two methods; the C1 count
of their eps-RS against EI at T = 250 with two comparisons per method, 9 of 10, and the
unchanged counts of their eps-PF.

**A11. Additions.**

- D5. D1 over the nine problems other than WangFreitas, with the seed-level and the
  problem-level interval, for the arms of D1 (this study under both optimisers; their
  runs 1 to 30).
- D6. Their runs only: the C1 counts at T = 250 and at T = 50 with the Holm correction
  taken over the comparisons of one eps-greedy method (two per problem).

**Use, fixed now.**

1. No status and no baseline word changes.
2. D5 is printed beside D1 wherever D1 is printed. Where the text says that the measure
   does not separate the two budgets for an arm or method over the ten problems, and the
   interval of D5 excludes zero for it, the same sentence or the next one says so and
   gives the direction. The wording is "consistent with" or "not consistent with" the
   qualifier, no stronger.
3. D6 is printed beside the counts it varies.
4. No cause is assigned, including to WangFreitas.

# Amendment R2-A6: one sensitivity of the C1 counts, and two readings of rules

**Status: recorded at 2026-11-28 after all three round-2 arms had been integrated and a
check of the final build had been read; before the quantity D7 below was computed by the
analysis script.**

**Why.** The C1 counts use the Holm family that Part 2 prescribes, the comparisons made
for the claim on a problem. With eps-RS under NSGA-II in the analysis that family has
four comparisons per problem (two eps-greedy arms, two comparators). Because the label
"at least as effective" rests on non-rejection, the family size moves two labels of
eps-RS against EI, and with them the word of the rule. Amendment R2-A5 printed the
counts with two comparisons per method for their runs only (D6). The same sensitivity is
added for this study's arms.

**What was already visible when this was written.** Every result of this study,
including the three round-2 arms, and these figures computed by readers of the final
build: with two comparisons per arm, the exact-front eps-PF arm is at least as effective
as EI on 10 of 10 problems at T = 250 and on 8 at T = 50, and eps-RS on 7 and 6; against
UCB (schedule) both arms have 10 at T = 250; the rule for C1 at T = 250 would then give
partly consistent.

**A12. Addition.**

- D7. This study's C1 counts at T = 250 and at T = 50 with the Holm correction taken over
  the comparisons of one eps-greedy arm (two per problem), under both optimisers, and the
  word that the T = 250 rule of C1 gives on those counts.

**Use, fixed now.** The status of C1 stays the one that the prescribed family gives. D7
and its word are printed beside it wherever the count of eps-RS against EI is used to
support a status, with the family named.

**Two readings, recorded.** Neither is a new computation; both were fixed in code that
was committed before the result of eps-RS under NSGA-II existed, and Part 2 does not
spell them out.

1. Framing rules R2 and R3 turn on whether eps-RS is "better than EI" over the ten
   problems. The generator of the reply and of the paper's numbers (commit 6b6c12f)
   decides this by the seed-level interval of A8, as rule R1 does for the comparison with
   eps-PF. In point estimate eps-RS is ahead of EI; the interval includes zero; R3
   applies. The paper prints the point estimate and the interval.
2. The status rule of S1 names every available eps-greedy arm in its first clause. The
   analysis script (commit ba7e35b) applies the second clause to every arm as well. With
   one arm reaching the level of the second clause and one not, this gives not
   consistent; if one arm sufficed it would give partly consistent. The paper prints the
   status of the script and says which reading it is.

**Correction to Amendment R2-A6, reading 1 (2026-11-28, after a check against the git
history).** The interval test that decides between R2 and R3 is in
`report/make_text_deliverables.py`, the generator of the README and of the reply draft,
since commit 2787f27, before any production cell of eps-RS under NSGA-II existed, and is
unchanged in commit 6b6c12f. `report/phase3_paper/make_assets_r2.py`, the generator of
the paper's numbers, had no such test at 6b6c12f; it took the same test over in commit
289d387, the commit that integrates the result. The sentence above that names "the
generator of the reply and of the paper's numbers (commit 6b6c12f)" is wrong in its
second half.
