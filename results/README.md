# Results behind the tables

| File | Content |
|---|---|
| `evaluation/level.csv` | type I error rate of every test |
| `evaluation/power.csv` | raw and size-adjusted power |
| `evaluation/leads.csv` | differences between two tests |
| `evaluation/level_reversed.csv` | type I error rate of every test, categories reversed |
| `evaluation/power_reversed.csv` | raw and size-adjusted power, categories reversed |
| `evaluation/leads_reversed.csv` | differences between two tests, categories reversed |
| `evaluation/kinds.csv` | power by kind of misfit |
| `evaluation/pools.csv` | data sets of every pool: made, fitted, and by model without (`bin0`, `ord0`) and with (`bin1`, `ord1`) a misfit; `pool` is the code of the pool in the programs |
| `further/hard.csv` | type I error rate on difficult designs |
| `further/parts.csv` | power when parts of the test are replaced |
| `further/heldout.csv` | power on a type of misfit that was left out of training |
| `further/places.csv` | how often the true covariate comes first |
| `further/other_designs.csv` | designs of other authors: every cell and test |
| `further/other_designs_published.csv` | rates printed in their papers (two papers read from figures) |
| `further/other_designs_check.csv` | our rates of the published tests next to the printed ones |
| `further/columns.csv` | power by the number of covariate columns |
| `further/collection.csv` | every file of the two public collections, with the reason why it was left out or the group it went to |
| `further/printed_rates_fagerland2013.csv` | rates printed in Fagerland and Hosmer (2013) |
| `further/choice.csv` | versions of the network on the development data (Table S2) |
| `further/spark.csv` | p-values of every data set in the simulation of the SPARK paper (Table S4); `xi` is the coefficient of the missing product |
| `further/spark_printed.csv` | rates read from the figure of the SPARK paper |
| `further/penalized_fit.csv` | p-values of the penalized fit of the R package on data sets without misfit and without a maximum likelihood fit (`penalized_fit.R`) |
| `further/further_numbers.csv` | all published tests together, leads by number of columns at equal strengths, other levels and more (`further_numbers.py`; `ours` is DeepGOF-2, `other` the test it is compared with) |
| `known_misfit/means.csv` | detection and false alarm, means |
| `known_misfit/rates.csv` | the same for every data set and sample size |
| `known_misfit/sets.csv` | the data sets |
| `theory/theory0.csv` | type I error rate of trained and of random networks by sample size |
| `theory/theory0_3200.csv` | type I error rate of trained and of random networks by sample size |
| `theory/theory.csv` | type I error rate of trained and of random networks by sample size |
| `theory/theory_3200.csv` | type I error rate of trained and of random networks by sample size |
| `theory/local_power.csv` | power against misfits that shrink with the sample size |
| `times.csv` | computing times in seconds |
| `times_added.csv` | computing times of the published tests added later (BAGofT with its package, one data set; `ygn` with the package assessor) |
| `textbook_observed.csv` | p-values for the observed responses of the textbook data |
| `evaluation/p_values_<pool>.csv.gz` | the p-value of every test on every data set of the evaluation (`_reversed`: with the order of the categories reversed) |
| `evaluation/figures.json` | the numbers behind Figures S1 to S8 (`figures_appendix.py`) |
| `evaluation/spec.json`, `spec_reversed.json` | what `report.py` needs to read the stored p-values |

In the files of p-values, `set` is the number of the data set in its pool, from which its seed follows; `data` is the public data set that gave the covariates (textbook and held-out pool);
`type` is the type of misfit: 0 none, 1 smooth, 2 interaction, 3 link, 4 non-proportional odds, 5 scale, 6 mixture; `kind` is the position, counted from zero, in the list `SUBS` of
`code/names.py`; `strength` is the number tau of Table S1.

Names of the tests: `pretrained` (DeepGOF-2: draws at the fit, the main version), `leverage` and `refits` (the two other versions of its p-value), `network1` to `network5` (single networks);
`direct` (the network that reads the responses, five networks) and `direct1` (one of them); `hl` Hosmer-Lemeshow, `lecessie` unweighted sum of squares (package rms), `stukel` score test of Stukel,
`projp` projection test, `proj` the same with raw residuals, `grp` generalized residual prediction, `gtps`, `gtks`, `gtli` global test with P-splines, smoothing and interactions,
`po` score test for proportional odds, `brant`, `lipsitz`, `hlord` ordinal Hosmer-Lemeshow; `mmd` and `skce` kernel tests, `c2st` and `c2stl` classifier two-sample test with accuracy and
mean output; added later: `szp` and `sz` Stute-Zhu with Pearson and raw residuals, `giviti` GiViTI calibration test, `mccg` McCullagh, `spark` SPARK, `bagoft` BAGofT (a random sample of 2,000
data sets of each pool), and, for binary and ordinal models, `ygn` the test of Yang, Genest and Neslehova (2026).

`textbook_observed.csv` has three data sets that are not in the pool (`lowbwt`, `lowbwt_bwt4`, `horse_colic_surgery`), because they have too few rows for their number of columns.
