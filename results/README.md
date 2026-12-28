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
| `evaluation/figures.json` | the numbers behind Figures S1 to S8 (`figures_appendix.py`) |
| `evaluation/spec.json` | what `report.py` needs to read the stored p-values |
| `fixed_places/choice.csv` | forms of the fixed places on the development data; the number behind | is their share of the weight |
| `fixed_places/development.csv` | the chosen form on the development data |
| `fixed_places/development_level.csv` | its type I error rate there |
| `fixed_places/confirmation.csv` | the confirmation: power against the trained kinds and against six new kinds |
| `fixed_places/confirmation_level.csv` | the confirmation: type I error rate |
| `fixed_places/confirmation_2.csv` | condition 2 on the enlarged sample |
| `fixed_places/confirmation_2_level.csv` | type I error rate on this sample |
| `fixed_places/new_kinds_bagoft.csv` | the test, BAGofT and GRP on the binary data sets with new kinds on which BAGofT ran |
| `fixed_places/new_kinds.csv` | power of all tests against the new kinds of misfit (Table 4 and the table of the development kinds) |
| `fixed_places/p_values_development.csv.gz` | p-values on the development data: the pools `PL`, `W2`, `W3` (trained kinds) and `new1` (thirteen new kinds); `label` is 1 for a data set with a misfit |
| `fixed_places/p_values_confirmation.csv.gz` | p-values of the confirmation: `conf1` (six new kinds), `null2` (no misfit), the others trained kinds |
| `fixed_places/p_values_published_confirmation.csv.gz` | p-values of the published tests on the data sets `conf1` (join by `set`) |
| `fixed_places/p_values_published_development.csv.gz` | p-values of the published tests on the data sets `new1` (join by `set`) |
| `fixed_places/p_values_growing_n.csv.gz` | p-values against two fixed misfits at growing sample size (check of the theorem on fixed misfits) |
| `fixed_places/p_values_many_functions.csv.gz` | p-values without misfit when the place of all covariates has more functions |
| `further/hard.csv` | type I error rate on difficult designs |
| `further/heldout.csv` | power on a type of misfit that was left out of training: networks trained on all types (`all`) and without the type (`without`), with the fixed places and without them (`_alone`) |
| `further/places.csv` | how often the true covariate comes first |
| `further/columns.csv` | power by the number of covariate columns |
| `further/misfit_types.csv` | type of misfit with the smallest p-value after a rejection |
| `further/omitted_covariate.csv` | rejection rate when a covariate that matters was left out of the model |
| `further/smallest_category.csv` | type I error rates of ordinal tests by the size of the smallest response category |
| `further/proportional_odds_tests.csv` | type I error rates of four tests of proportional odds |
| `further/other_designs.csv` | designs of other authors: every cell and test |
| `further/other_designs_published.csv` | rates printed in their papers (two papers read from figures) |
| `further/other_designs_check.csv` | our rates of the published tests next to the printed ones |
| `further/parts.csv` | power when parts of the test are replaced |
| `further/further_numbers.csv` | all published tests together, leads by number of columns at equal strengths, other levels and more (`further_numbers.py`; `ours` is DeepGOF-2, `other` the test it is compared with) |
| `further/spark.csv` | p-values of every data set in the simulation of the SPARK paper; `xi` is the coefficient of the missing product |
| `further/penalized_fit.csv` | p-values of the penalized fit of the R package on data sets without misfit and without a maximum likelihood fit (`penalized_fit.R`) |
| `further/collection.csv` | every file of the two public collections, with the reason why it was left out or the group it went to |
| `further/printed_rates_fagerland2013.csv` | rates printed in Fagerland and Hosmer (2013) |
| `further/choice.csv` | versions of the network on the development data (Table S2) |
| `further/spark_printed.csv` | rates read from the figure of the SPARK paper |
| `known_misfit/means.csv` | detection and false alarm, means |
| `known_misfit/rates.csv` | the same for every data set and sample size |
| `known_misfit/sets.csv` | the data sets |
| `known_misfit/p_values.csv.gz` | p-values of all tests on every subsample, for the main-effects and for the corrected model |
| `known_misfit/change.csv` | what the fixed places changed on the same subsamples, with standard errors (`known_misfit_change.py`) |
| `theory/theory0.csv` | type I error rate of trained and of random networks by sample size |
| `theory/theory0_3200.csv` | type I error rate of trained and of random networks by sample size |
| `theory/theory.csv` | type I error rate of trained and of random networks by sample size |
| `theory/theory_3200.csv` | type I error rate of trained and of random networks by sample size |
| `theory/local_power.csv` | power against misfits that shrink with the sample size |
| `times_test.csv` | computing times of the test (`draws`), of the networks alone (`alone`) and of the version with 199 refits (`refit`), in seconds |
| `times.csv` | computing times of the published tests and of the networks alone, in seconds |
| `times_added.csv` | computing times of the published tests added later (BAGofT with its package, one data set; `ygn` with the package assessor) |
| `textbook_observed.csv` | p-values for the observed responses of the textbook data |
| `evaluation/p_values_<pool>.csv.gz` | the p-value of every test on every data set of the evaluation (`_reversed`: with the order of the categories reversed) |
| `evaluation/figures.json` | the numbers behind the figures of Section S14 (`figures_appendix.py`) |
| `evaluation/spec.json`, `spec_reversed.json` | what `report.py` needs to read the stored p-values |

In the files of p-values, `set` is the number of the data set in its pool, from which its seed follows; `data` is the public data set that gave the covariates (textbook and held-out pool);
`type` is the type of misfit: 0 none, 1 smooth, 2 interaction, 3 link, 4 non-proportional odds, 5 scale, 6 mixture; `kind` is the position, counted from zero, in the list `SUBS` of
`code/names.py`, or the name of a new kind; `strength` is the number tau of Table S1, and for the new kinds the noncentrality of the best test that is told the function.

Names of the tests: `pretrained` (DeepGOF-2: the networks and the fixed places, draws at the fit), `leverage` (the same with the leverage factor), `networks_alone`, `networks_alone_leverage` and
`networks_alone_refits` (the five networks without the fixed places, with the three versions of the p-value; this was the test of version 1.0.0 of the archive), `fixed_places_alone`, `nothing_learned` and
`nothing_learned_fixed_places` (the version of Section 6.4 in which nothing is learned), `network1` to `network5` (single networks); `direct` (the network that reads the responses, five networks) and `direct1`
(one of them); `hl` Hosmer-Lemeshow, `lecessie` unweighted sum of squares (package rms), `stukel` score test of Stukel, `projp` projection test, `proj` the same with raw residuals, `grp` generalized residual
prediction, `gtps`, `gtks`, `gtli` global test with P-splines, smoothing and interactions of scaled covariates (`gtlir`: of raw covariates), `rst` and `rstc` RESET with the square and with the square and the cube, `het` score test against an unequal scale, `asy` against an asymmetric distribution, `imt` information matrix test, `osr` Osius-Rojek, `po` score test for proportional odds, `brant`, `lipsitz`, `hlord` ordinal Hosmer-Lemeshow, `term` the likelihood-ratio
test that is told the missing term; `mmd` and `skce` kernel tests, `c2st` and `c2stl` classifier two-sample test with accuracy and mean output; added later: `szp` and `sz` Stute-Zhu with Pearson and raw
residuals, `giviti` GiViTI calibration test, `mccg` McCullagh, `spark` SPARK, `bagoft` BAGofT (a random sample of the data sets), and, for binary and ordinal models, `ygn` the test of Yang, Genest and Neslehova (2026).

`textbook_observed.csv` has three data sets that are not in the pool (`lowbwt`, `lowbwt_bwt4`, `horse_colic_surgery`), because they have too few rows for their number of columns.
