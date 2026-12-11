# Exploration or Numerics?

A pre-registered, optimiser-controlled study of greedy Bayesian optimisation and LogEI on the synthetic suite of De Ath et al. (2021), built on a controlled benchmark of acquisition strategies.

**Report:** [`report/exploration_or_numerics.pdf`](report/exploration_or_numerics.pdf) (working paper, Version 2.1, December 2026). Version 2.1 qualifies the result at d >= 6 and limits one statement of Section 4.2, following comments from the first author of De Ath et al. (2021). Version 1 (September 2026) is kept as [`report/exploration_or_numerics_v1.pdf`](report/exploration_or_numerics_v1.pdf). What changed: the marked-up comparison [`report/v1_to_v2_diff.pdf`](report/v1_to_v2_diff.pdf) and Appendix F of the paper.

Author: Jianxiu Hou (jianxiuhou9@gmail.com).

## The question

De Ath et al. (2021) report that eps-greedy selection, which mostly evaluates the posterior-mean maximiser, generally matches or beats Expected Improvement (EI) on a synthetic suite, more so in higher dimensions. Ament et al. (2023) show that EI has numerical pathologies and that a repaired version, LogEI, improves on it. Whether the first result was partly an artefact of numerically broken EI is a hypothesis this study derives from the two papers; neither of them states it. The two studies also used different acquisition optimisers: De Ath et al. optimised all acquisition functions except PI with gradient-free NSGA-II, while Ament et al. analysed the pathology under gradient-based multi-start L-BFGS-B. This study varies the optimiser on their suite, with the analysis plan frozen in advance. Its software stack differs from theirs in the surrogate and in how the acquisition function is searched (see the table of settings under What was done).

## What holds and what does not

Table 1 of the paper takes ten statements from De Ath et al. (2021) and gives eight of them a status by a rule. The statuses rest on this study's NSGA-II arms with inferred noise and are post hoc. The evidence behind each row is in Section 2 of the paper.

| Statement of De Ath et al. (2021), in our wording | Status in this study |
|---|---|
| C1. eps-greedy is generally at least as effective as EI and UCB, particularly at limited budgets | Consistent at T = 250 (partly consistent with two comparisons per arm). The limited-budget qualifier is not consistent under our measure |
| C2. In higher dimensions eps-greedy outperforms the conventional methods | Partly consistent by the rule |
| C3. Their abstract suggests that the most effective strategy is mostly greedy with occasional exploration | Consistent, at the threshold of the rule |
| C4. Pure exploitation is competitive on most of the higher-dimensional problems, through exploration induced by an inaccurate surrogate | Consistent on performance at d = 10, at the threshold of the rule. The pre-registered criterion H2a, a different rule on the same question, was not met. The mechanism was not tested |
| C5. Performance changes little with epsilon | Not tested |
| S1. EI is slower at first and then catches up | Not consistent |
| S2. UCB does poorly in higher dimensions, possibly because of its beta schedule | Consistent for the schedule. Over-exploration was not tested |
| S3. On WangFreitas, Exploit stalls and eps-RS is the most effective method | Consistent |

Their statement that eps-PF and eps-RS perform almost equivalently has no status rule. Under NSGA-II the eps-RS arm is not separated from EI over the ten problems (+0.31 [-0.04, +0.68] in mean log regret), so what Version 1 called a corroboration of their eps-greedy design holds for eps-PF and not for eps-RS.

Not tested were the sensitivity to epsilon, their real-world problems, and EI, UCB, Exploit and eps-RS under the front mechanics of their code. Absolute regret differs between the two studies. On 23 of the 50 method-problem pairs shared with their 51 published runs this study's median is more than ten times theirs, and never the reverse. The surrogates differ (BoTorch's default RBF kernel with ARD here, a Matern-5/2 kernel in their study), as do the NSGA-II implementations and the acquisition search.

## Sensitivity to the surrogate's noise treatment (post hoc, rounds 3 and 4)

The surrogate of this study is BoTorch's default, which infers the noise variance with a lower bound of 1e-4 in standardised units. The released code of De Ath et al. fixes it at 1e-6 in raw units of the objective. Round 3 reruns the gradient-based arms with the noise fixed at their value and adds EI with BoTorch's default restart rule, which the gradient-based EI arm of the earlier sections did not use. Round 4 runs that EI arm with the noise fixed. The protocols are `docs/posthoc_protocol_r3.md` and `docs/posthoc_protocol_r4.md`, the audit of the surrogates is `docs/exp15_surrogate_audit.md`, and the results are in Section 6.5 of the paper.

- Fixed noise lowers the mean log regret of every arm that was rerun. The number of method-problem pairs whose median regret is more than ten times theirs goes from 19 to 9 of 40. For EI the mean absolute per-problem gap to their runs stays near 5.5.
- With fixed noise at T = 250, eps-PF leads EI with the default restart rule by 0.99 [0.61, 1.38] in mean log regret. LogEI recovers 0.22 [-0.10, 0.54] of that lead over the ten problems, and at d >= 6 it closes the gap to eps-PF on average, mostly through Hartmann6Log.
- Without Cosines the lead of eps-PF is not separated from zero, and without WangFreitas LogEI recovers part of it. Over problems the intervals include zero.
- No NSGA-II arm was run with fixed noise, so the three pre-registered verdicts and the statuses above are results for inferred noise.

Reproduce: `python experiments/run_exp15_noise.py --pilot`, then `--run --job J0` (and J1a, J1b, J2, J3), `--gates --job <job>`, `--control-gate`, then `python experiments/exp_15_analysis.py` and `python report/phase3_paper/make_assets_r3.py`. Round 4: `python experiments/run_exp16_default_fixed.py --pilot`, then `--run` and `--gates`, then `python experiments/exp_16_analysis.py`, `python experiments/exp_16_sensitivity.py` (the quantities of Amendment R4-A1: one problem left out, failed cells carried forward) and `python report/phase3_paper/make_assets_r4.py`; `results/exp_16_summary.json` holds the regret of every complete cell of the new arm at the same four budgets. The raw cells are not in the repository and are available on request; `results/exp_15_summary.json` holds the regret of every complete cell at 50, 100, 150 and 250 evaluations.
## What was done

**Part 1: reproduction and audit.** Every median-regret cell of their Table 2 is reproduced to three significant figures from the published runs (90/90 cells), and the published pipeline is re-executed inside their Docker image (88 fresh runs on Branin and logGSobol). The audit lists four text-versus-code discrepancies (F1, F2, F3, F5), which the first author confirmed as real and limited in scope; none changes the best-median method on any problem. The audit notes are in [`literature/`](literature/).

**Part 2: a pre-registered optimiser-axis experiment.** The analysis plan (hypotheses, estimands, decision criteria and the mechanism-probe protocol) was frozen and git-tagged before any production data existed, with an append-only post-data amendment recording the analysis-script and data-archive hashes ([`docs/preregistration_phase3.md`](docs/preregistration_phase3.md)). The experiment adds five NSGA-II acquisition arms (EI, LogEI, UCB, Exploit, eps-PF) to a frozen gradient-based matrix. Only the acquisition optimiser changes, except for eps-PF, whose front construction changes as well:

| Axis | Setting |
|---|---|
| Problems | the 10 synthetic problems of De Ath et al. plus Ackley-8, d = 1 to 10 |
| Arms | EI, LogEI, UCB (fixed beta = 2), Exploit (pure greedy, argmax of the posterior mean), eps-PF (an eps-greedy arm modelled on their eps-PF, over the mean and uncertainty front) |
| Optimisers | gradient-based multi-start L-BFGS-B (BoTorch) versus a gradient-free genetic algorithm (pymoo) at their NSGA-II settings (population 100d, 50 generations). Each acquisition function is searched directly, where their code selects the best member of the NSGA-II (mean, uncertainty) front |
| Surrogate | BoTorch `SingleTaskGP` at its 0.17.2 defaults: RBF kernel with ARD, inferred noise, normalised inputs, standardised outputs |
| Budget | 250 evaluations, 30 seeds per problem and arm, byte-identical initial designs across the paired optimisers |
| Size | 1650 NSGA-II cells paired with 1650 gradient-based cells drawn from a 2400-cell and a 720-cell matrix; a 990-cell post-hoc matrix declared separately |

**Post-hoc rounds.** Round 1 added an eps-PF arm that follows the front mechanics of their released code, up to documented divergences, and two random-search optimiser arms. Round 2 (Version 2) adds the claims check above, a table built like their Table 2, a side-by-side comparison with their published runs, results at 50, 100, 150 and 250 evaluations, and convergence curves ([`docs/posthoc_protocol_r2.md`](docs/posthoc_protocol_r2.md), [`results/exp_13_analysis.json`](results/exp_13_analysis.json)). It also adds arms, each of 330 runs: UCB with their beta schedule under NSGA-II; eps-RS under NSGA-II; UCB with their beta schedule under the gradient-based optimiser.

## Findings of the pre-registered experiment

- **LogEI does not improve on EI on this suite.** It beats neither raw EI nor the eps-greedy arm modelled on eps-PF, so on this software stack the study finds no support for the broken-EI hypothesis.
- **Exploit, the pure-greedy rule, is the worst of the five planned arms overall**, and under NSGA-II the planned arm with the lowest mean log regret is the eps-greedy arm; its lead over UCB with a fixed beta = 2 is within problem-level noise. In high dimensions Exploit beats EI and LogEI on average, but it ranks at or above EI on only 2 of their 4 problems with d >= 6. The pre-registered ordering criterion (H2a), which is this study's construction and not a claim of De Ath et al., was not met.
- **A probe confirms that EI's gradients vanish over much of the domain at low dimension, but repairing this brings no performance gain here**. Descriptively, and outside the frozen plan, the two optimisers largely preserve the arm ordering.
- None of the three criteria fixed in advance was met.

## Corrections in Version 2

- The section on the correspondence with the first author now reports only what the record of that correspondence supports.
- Statements about what De Ath et al. claim were checked against their paper and released code. The ordering tested by H2a is described as this study's construction, and the acquisition search of the NSGA-II arms is described as it was run (a direct search, not their front-based selection).
- The surrogate kernel is BoTorch's default RBF kernel with ARD. Version 1, the pre-registration text and two earlier notes (`docs/exp12_exactfront_audit.md`, `literature/ament_logei_protocol.md`) called it Matern-5/2. The code and every run are unchanged, and all arms share the surrogate.
- Sentences that described De Ath et al. as arguing that conventional acquisition functions over-explore now follow their text, which suggests over-exploration for UCB only.

## Exploratory note on human-in-the-loop budgets

A short exploratory note, [`report/hilo_note.pdf`](report/hilo_note.pdf), looks at the same acquisition rules at small budgets of the kind used in human-in-the-loop optimisation studies (20 to 50 evaluations). Without noise, on 7 problems of at most six dimensions, eps-RS trails EI in mean log regret by 0.60 at 20 evaluations and 0.66 at 50. By mean rank over the problems the two eps-greedy rules are ahead of EI at 20 evaluations, so the two views disagree, and the note says why. With simulated observation noise (4 test functions, two noise levels, 40 evaluations, 1680 runs), the recommended design of a near-greedy rule is worse than EI's, with a bootstrap interval that excludes zero, in 4 of 8 settings for Exploit, 3 for eps-RS and 1 for eps-PF, and better in none. The designs these rules propose on the way have a lower mean regret than EI's, with an interval that excludes zero, in 8, 7 and 7 of the 8 settings. It is a simulation on synthetic objectives and makes no claim about users.

## Earlier phase: a controlled benchmark of four acquisition strategies

The Part-2 experiment sits on top of a benchmark built first: four acquisition strategies (EI, UCB, pure-uncertainty, Sobol random) sharing an identical normalised Gaussian-process surrogate and BO loop, on six problems (d = 2 to 10, synthetic and engineering), 10 seeds each, 240 runs. Analysed at the problem level (Friedman + Nemenyi, N = 6, with a mixed-effects model on log final regret), the strategies that use the GP posterior mean (EI, UCB) lead on every problem, while pure-uncertainty sampling retains a small edge over the Sobol baseline.

![Critical Difference diagram](figures/cd_diagram_n6.png)

## Repository layout

```
src/al_benchmark/
  core/bo_loop.py        BO loop tying surrogate and strategy together; injectable initial designs
  core/noisy_loop.py     the same loop with observation noise (exploratory note)
  core/bo_loop_exp15.py  the loop of post-hoc rounds 3 and 4: the surrogate is an argument, and fitted
                         hyperparameters and jitter are recorded
  surrogates/gp.py       normalised SingleTaskGP wrapper (fixed-bounds input normalisation)
  surrogates/gp_exp15.py surrogate variants of post-hoc round 3 (inferred noise, fixed noise, the settings
                         of the released code of De Ath et al.); round 4 uses the fixed-noise one
  strategies/            EI, LogEI, UCB, Exploit, eps-RS, eps-PF, Uncertainty, Random, the NSGA-II
                         arms, the post-hoc exact-front arm and the two random-search optimiser arms of
                         round 1 (posthoc_exp12.py), the round-2 arms (posthoc_exp13.py), the noise-aware
                         reference arm of the exploratory note (hilo_exp14.py), and EI with BoTorch's
                         default restart rule of rounds 3 and 4 (exp15_seeding.py, exp16_recording.py)
  problems/              synthetic and engineering test functions; the suite of De Ath et al. (death.py)
  probe.py, mechanism_probe.py   EI value-underflow / gradient-vanishing probes
experiments/             numbered experiment scripts: exp_01-03 (the four-strategy benchmark),
                         exp_05-07 (Part-1 reproduction and Docker re-execution), exp_08-10
                         (gradient-based matrices and their pre-registered analysis), exp_11 (NSGA-II
                         matrix and confirmatory analysis), exp_12 (post-hoc round 1), exp_13
                         (post-hoc round 2), exp_14 (exploratory simulation with noise), exp_15
                         (post-hoc round 3: run_exp15_noise.py, exp_15_analysis.py,
                         exp_15_provenance.py), exp_16 (post-hoc round 4: run_exp16_default_fixed.py,
                         exp_16_analysis.py, exp_16_sensitivity.py, exp_16_provenance.py)
results/                 analysis summaries (JSON), those of rounds 3 and 4 included (exp_15_*.json,
                         exp_16_*.json); the tables, figures and numbers of rounds 2 to 4 are generated
                         from them alone, and round 5 ran nothing and added none
figures/                 display figures from the four-strategy benchmark
report/                  the paper (both versions), the marked-up comparison, the
                         exploratory note, a self-contained results browser (results_browser.html) with
                         its scripts (make_results_browser.py, make_results_browser_r3.py,
                         make_results_browser_r4.py), and the scripts that generate the figures, the
                         result tables and the numbers: phase3_paper/make_assets.py (Version 1),
                         make_assets_r2.py, make_assets_r3.py and make_assets_r4.py (rounds 2 to 4) and
                         make_assets_r5.py (round 5, which takes its tables and numbers from the assets
                         of rounds 2 to 4 and from the protocols of rounds 3 and 4)
docs/                    pre-registration (with its append-only amendment), the four post-hoc
                         protocols (posthoc_protocol.md, posthoc_protocol_r2.md,
                         posthoc_protocol_r3.md, posthoc_protocol_r4.md), the exploratory protocol,
                         code audits, practice review, reading log
literature/              audit notes on the paper, supplement and code of De Ath et al.; protocol extraction for Ament et al.
tests/                   regression tests
```

## Installation

Requires `conda` and Python 3.11.

```bash
conda env create -f environment.yml
conda activate al-benchmark
pip install -e .
pytest -q
```

`pytest -q` passes when the code and published runs of De Ath et al. are at `~/projects/egreedy` (see the notes under Reproducing). Without them, tests in two files are skipped and nine tests of `tests/test_exp15_loop.py` fail.

Pinned dependencies are in `requirements.txt` (BoTorch 0.17.2, GPyTorch 1.15.2, pymoo 0.6.1.6).

## Reproducing

Four-strategy benchmark on one problem (10 seeds, 20 iterations), then the Friedman + Nemenyi analysis:

```bash
python experiments/exp_02_strategies_per_problem.py --problem Branin
python experiments/exp_03_friedman_nemenyi.py
```

NSGA-II matrix (1650 cells; about 43 hours on an Apple M3 laptop with two workers), gates, and the confirmatory analysis:

```bash
python experiments/run_exp11_nsga2.py --run --workers 2
python experiments/run_exp11_nsga2.py --summarize
python experiments/exp_11_analysis.py
```

Post-hoc round 1: `experiments/run_exp12_posthoc.py --run` then `experiments/exp_12_analysis.py --bootstrap --arms`. Round 2: `experiments/run_exp13_posthoc.py --run --arms <arm>`, then `--gates --arms <arm> --gates-out results/exp_13_gates_<arm>.json`, then `experiments/exp_13_analysis.py` (an arm without a gate receipt is left out). Round-2 figures, tables and numbers: `python report/phase3_paper/make_assets_r2.py`, which runs from the files in this repository. The Version 1 figures and tables come from `python report/phase3_paper/make_assets.py`, which needs the raw run matrices of exp_08, exp_10 and exp_11; without them it overwrites the shipped figures and tables with empty output, so do not run it on this tree alone. Exploratory note: `experiments/run_exp14_hilo.py --run`, then `--gates --gates-out results/exp_14_gates.json`, `experiments/exp_14_analysis.py`, `python report/hilo_note/make_assets_hilo.py`. Results browser: `python report/make_results_browser.py`.

Notes:

- The raw per-cell run matrices (hundreds of megabytes) are not tracked; the analysis summaries under `results/*.json` are, and the content hashes of the frozen archives are recorded in the report and the pre-registration amendment. The raw matrices are available on request. The analysis scripts of exp_11 to exp_14 and those of rounds 3 and 4 (`experiments/exp_15_analysis.py`, `experiments/exp_16_analysis.py`, `experiments/exp_16_sensitivity.py`) read raw matrices of the earlier experiments as well, so regenerate those first or ask for the matrices.
- The released code and published runs of De Ath et al. (github.com/georgedeath/egreedy) are expected at `~/projects/egreedy`. All matrix runners (exp_08, 10, 11, 12, 13, and `experiments/run_exp15_noise.py` and `experiments/run_exp16_default_fixed.py` of rounds 3 and 4) load the initial designs from its `training_data` folder; the Part-1 reproduction scripts, the gates of the pre-registered gradient-side analysis (exp_09), the round-2 side-by-side comparison and the analyses of rounds 3 and 4 (`experiments/exp_15_analysis.py`, `experiments/exp_16_analysis.py`) read the published runs from it; tests in three files need it (`tests/test_exp15_loop.py` of round 3 among them). The Docker re-execution also needs their published image.
- The round-2 protocol and the reading log refer to the author's lab notebook, to a planning file (`docs/phase2_blueprint.md`) and to local copies of papers; these are not released. The runs of rounds 2 to 4 were made in a local conda environment with the pinned versions above.
- The released pre-registration is the frozen text except that the name of an intended publication outlet was removed in three places (a header line, a phrase in Section 1 and a phrase in the H3 pre-commitment sentence); nothing else differs. Its Section 4.5 calls the kernel Matern-5/2; see the corrections above.
