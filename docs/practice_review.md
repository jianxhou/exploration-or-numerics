# Practice review (2026-11-28)

Purpose: see how strong work of this kind is designed and reported, then adopt a small
number of concrete practices in the round-2 analyses, the Version 2 paper and the
exploratory HILO note. Every source below was retrieved and read on 2026-11-28. What
was read of each source, and how completely, is recorded in `docs/reading_log.md`
(tags VERIFIED, PARTIAL, NOT RETRIEVED). Statements here are paraphrases.

## 1. Sources

### 1.1 The two target papers

| Source | What it does | Worth copying |
|---|---|---|
| De Ath, Everson, Rahat, Fieldsend (2021), *Greed is Good*, ACM TELO | 51 runs per method and problem, 250 evaluations including 2d Latin hypercube points, the same initial sets for all methods. Table 2 gives the median regret at T = 250 with the MAD, marks the lowest median and the methods equivalent to it under a one-sided paired Wilcoxon signed-rank test with Holm-Bonferroni correction. Convergence plots show the median regret with an interquartile band and a marker at the end of the initial design. Box plots at T = 50, 150, 250. | Shared initial designs so that tests are paired. A per-problem table that names the statistic, the dispersion measure, the test, its sidedness, the correction and the threshold. Convergence curves with a stated band. |
| Ament, Daulton, Eriksson, Balandat, Bakshy (2023), *Unexpected Improvements to Expected Improvement*, NeurIPS | 32 replicates, mean with two standard errors, per-problem curves only, no aggregate over problems and no tests. The acquisition optimiser is specified exactly (L-BFGS-B from 16 random starts) and its initialisation and restart count are ablated in an appendix. A closing section says where LogEI may not help. | Exact optimiser configuration. Replicate count and band definition stated once for all figures. |

### 1.2 Benchmark reporting with few runs and several problems

| Source | What it does | Worth copying |
|---|---|---|
| Agarwal, Schwarzer, Castro, Courville, Bellemare (2021), *Deep RL at the Edge of the Statistical Precipice*, NeurIPS | Shows that point estimates over a handful of runs mislead. Recommends interval estimates from a stratified bootstrap (runs resampled within each task), the interquartile mean of normalised scores, performance profiles and the probability of improvement. Advises against significance tests as the main evidence. Reports that per-task bootstrap intervals under-cover even at 30 runs. | Stratified bootstrap intervals for aggregates. Probability of improvement for pairs of methods. Per-problem intervals at 30 seeds treated as descriptive. |
| Hvarfner, Hellsten, Nardi (2024), *Vanilla Bayesian Optimization Performs Great in High Dimensions*, ICML | 20 repetitions, one panel per task, a vertical line at the end of the initial design, no aggregate and no tests. The bands of the main figures are not defined in the text. | The initial-design marker. Its undefined bands are a reason to state ours. |
| Papenmeier, Poloczek, Nardi (2025), *Understanding High-Dimensional Bayesian Optimization*, ICML | Mean best value per iteration with standard-error bands, small multiples, an ordinal rank table by final performance without uncertainty. | Band and n given together in captions. |
| Turner, Eriksson, McCourt, Kiili, Laaksonen, Xu, Guyon (2021), *Bayesian Optimization is Superior to Random Search...* (NeurIPS 2020 competition analysis) | 60 problems, 30 trials. Scores are rescaled per problem before averaging because raw units differ. Uncertainty in the ranking comes from a bootstrap that resamples trials within each problem and re-ranks the methods in every replicate. | Within-problem resampling. No averaging of raw scores with different units. |
| Eriksson, Pearce, Gardner, Turner, Poloczek (2019), *TuRBO*, NeurIPS (partly read) | Mean with one standard error, 30 runs on the synthetic functions, no aggregate. | Nothing beyond the items above. |

### 1.3 Replication studies

| Source | What it does | Worth copying |
|---|---|---|
| Kirsch (2023), *Does "Deep Learning on a Data Diet" reproduce?*, TMLR, Reproducibility Certification (preprint read) | States the verdict per result in the title and abstract, agreement first. Quotes the disputed passage of the original. Reports the contact with the original authors as a sequence of facts and places the cause of the discrepancy in a third-party library. | Agreement first and failure scoped to its exact setting. Author contact reported as facts. |
| Abdel Sadek, Nulli, Velja, Vincenti (2024), *"Explaining RL Decisions with Trajectories": A Reproducibility Study*, TMLR, Reproducibility Certification | Restates four claims with short names reused in headings. One table crosses claims with settings and uses three marks, one of which is "cannot confirm or deny". States the decision rule behind each mark. | A claims table with a closed status list that includes a not-tested state, and a stated rule per status. |
| Harvey, Petrov, Hughes (2024), *Transfer Learning with Informative Priors: Simple Baselines Better than Previously Reported*, TMLR, Reproducibility Certification | A table of setup differences with one row per setting that separates what the original paper says, what its code does and what the replication does. Labels its explanation of the gap a best guess. | The paper / code / ours table of deviations. |
| Ahmed, Samuel (2022), *[Re] Nondeterminism and Instability in Neural Network Optimization*, ReScience C (ML Reproducibility Challenge 2021) | Three numbered claims, a table that maps experiments to claims and to extensions with compute cost, and a core-replication section kept apart from additional results. | Reproduction kept apart from extension. |
| TMLR editorial policy on certifications; ML Reproducibility Challenge task page and report template | The certification requires added value beyond verification. The challenge asks which parts reproduce and at what cost, wants claims that data can support or reject, and wants the original authors contacted. | A "scope of reproducibility" list of claims at the start. |

### 1.4 Human-in-the-loop optimisation in HCI and assistive devices

| Source | Evaluations per user or run; initial design | Parameters | Noise handling | Acquisition | Performance measure |
|---|---|---|---|---|---|
| Liao, Belo, Moon, Steimle, Feit (2026), CHI, mid-air keyboard | 10 per method; no random initial design (data collection phase: 20, of which 5 evenly spaced) | 2 | not stated | learned acquisition mixed with EI | running best per iteration against two prior-informed baselines |
| Chan, Liao, Mo, Dudley, Cheng, Kristensson, Oulasvirta (2022), CHI, 3D touch technique | 40 per designer; first 10 random | 4 | each evaluation is the mean of 36 trials | expected hypervolume improvement | re-measured final designs against a designer-led group |
| Dudley, Jacques, Kristensson (2019), CHI, crowdsourced interface design | 10 tasks per worker, batches of 200 observations; none described | 5 | noise variance fitted as a GP hyperparameter | EI over 1000 candidates | batch median time against uniform random sampling |
| Kim, Ding, Malcolm, Speeckaert, Siviy, Walsh, Kuindersma (2017), PLoS ONE, step frequency | 20 (two bouts of 10); 3 | 1 | noise variance refitted each iteration | EI | convergence time and error against a grid search |
| Kadner, Keller, Rothkopf (2021), CHI, font optimisation | 95 per participant; 10 random | 3 | small fixed noise parameter, no replication | UCB | reading speed of the best font cluster |
| Koyama, Sato, Goto (2020), ACM TOG, photo enhancement | 15 preference queries; random initial plane | 12 | preference likelihood | EI extended to planes | optimality gap on synthetic tasks; iterations to satisfaction |
| Xu, Liu, Chen, Yu, Yan, Yang, Zhou, Yang (2023), Front. Bioeng. Biotechnol., hip exoskeleton | 61; 1 | 4 | averaging over a time window | EI | reduction against baseline conditions and against CMA-ES |
| Ding, Kim, Kuindersma, Walsh (2018), Science Robotics, hip exosuit (abstract only) | not read | 2 | not read | Bayesian optimisation, details not read | metabolic cost reduction |
| Zhang et al. (2017), Science, exoskeleton assistance during walking (abstract only) | not read | not read | not read | optimiser not named in the abstract | metabolic cost reduction |

What these sources say about exploration: designers and users notice exploratory
proposals. In Chan et al. designers expected each proposal to improve and read worse
ones as a malfunction. Liao et al. report that early designs under one baseline looked
odd or random to participants. Kadner et al. had to reset trials when an exploratory
font was unreadable. Dudley et al. attribute a late rise in task time to EI returning to
uncertain regions. No source reports an observation-noise standard deviation or a
signal-to-noise ratio for its objective.

## 2. Adopted in Version 2 (six items)

1. **Claims table with a closed status list and a decision rule fixed in advance**
   (Abdel Sadek et al.; Ahmed and Samuel; ML Reproducibility Challenge template).
   Step: analysis A3 of `docs/posthoc_protocol_r2.md` and the section "What holds and
   what does not" of the paper. Each claim is located in De Ath et al. and
   stated as their paper states it.
2. **Paper / code / ours statement of deviations** (Harvey et al.). Step: the audit
   notes `docs/exp13_ucb_schedule_audit.md` and `docs/exp13_epsrs_audit.md`
   and the single statement of stack differences that accompanies the side-by-side
   comparison A2.
3. **A table in the layout of De Ath's Table 2 with every convention named**: the
   statistic, the MAD scaling, the test, its sidedness, the correction, the threshold
   and the comparison family (De Ath et al.). Step: analysis A1.
4. **Convergence curves in the reader's own convention**: median regret, interquartile
   band, logarithmic axis, a marker at the end of the initial design, n and the band
   stated in the caption (De Ath et al.; Hvarfner et al.; Papenmeier et al.). Step:
   analysis A5.
5. **Stratified bootstrap intervals and probability of improvement for pairs of
   arms** (Agarwal et al.; Turner et al.). Seeds are resampled within each problem.
   Step: the two further analyses of A8, applied to the comparisons of A6.
   Per-problem intervals at 30 seeds are described as descriptive.
6. **Author contact reported as facts** (Kirsch; Harvey et al.). Step: the correction
   of Section 4.3 of the paper (Section 3.3 of Version 1), where every statement about what De Ath said is supported
   by the author's record of the correspondence.

The HILO rows of Section 1.4 feed the exploratory protocol
`docs/hilo_exploratory_protocol.md` directly: budget, dimension, initial design,
noise handling and the choice of acquisition rules are taken from them, and every
choice they do not support is labelled an assumption there.

## 3. Not adopted

- Interquartile mean of scores normalised to [0, 1] (Agarwal et al.; Turner et al.). It
  needs a reference level per problem, and a second headline aggregate next to the
  pre-registered mean log regret would compete with it.
- Performance profiles (Agarwal et al.). They need the same normalisation.
- Verdict in the title (Kirsch). The Version 1 title is kept. The abstract and the
  section after the introduction state the answer.
- Box plots at several budgets (De Ath et al.). The budget slices of A4 are given as a
  table for length.
- Raw (not log-transformed) versions of the problems and a sweep over epsilon
  (De Ath et al.). Both need new cells outside the declared scope of this round.
- Ablation of restart count and initialisation of the gradient-based optimiser
  (Ament et al.). New cells outside the declared scope.
- Mean with standard-error bands for convergence curves (Ament et al.; Papenmeier et
  al.; Eriksson et al.). The curves follow De Ath's convention so that they can be read
  against his figures.
- Rank tables without uncertainty (Papenmeier et al.) and bands without a definition
  (Hvarfner et al.). Neither is good practice.
