# Further published tests (28 December 2026)

Written before any p-value of these tests was computed on the data sets of the evaluation. The evaluation with the other tests was known.

**Reason.** Some published tests that a reader can ask for were missing. The global test of all interactions had run on covariates that were not scaled, although the manual of its package (section 4.4.3) advises to scale them. The kernel test left out the terms i = j, which its authors keep.

| Test | Models | Form | p-value |
|---|---|---|---|
| RESET (Ramalho and Ramalho 2012; for the ordered logit Murphy 1996, incorrect functional form) | both | score test of the square of the linear predictor, and of the square and the cube, expected information; the authors recommend these two versions and no other | chi-squared, 1 and 2 df |
| Unequal scale (Davidson and MacKinnon 1984; ordered logit: Murphy 1996, Weiss 1997) | both | score test of gamma = 0 in the scale exp(z'gamma), z all covariates | chi-squared, p df |
| Asymmetric distribution (Murphy 1996, Weiss 1997) | ordinal | score test of alpha = 1 in F(e)^alpha, F logistic; binary models have the test of Stukel for this | chi-squared, 1 df |
| Information matrix (White 1982; binary: Orme 1988; ordered logit: Weiss 1997) | both | all different elements, covariance with expected values | rank among 999 outcomes drawn from the fit, because the chi-squared limit is known to be poor (Horowitz 1994) |
| Pearson statistic of single rows (Osius and Rojek 1992) | both | standardised by its variance after the estimation, two-sided | rank among the same draws |
| Global test, interactions (Goeman and le Cessie 2006) | binary, p > 1 | gtLI of the package on centred and scaled covariates | the package's |
| Kernel test (Lloyd and Ghahramani 2015), a method from machine learning | both, four pools | as before, with the terms i = j | 199 refits |

**Rules.** No test and no version is dropped after the results are seen. The measures do not change: size-adjusted power with the critical value of the pool, model and n; the best published test of a cell is the maximum over all tests and versions, now with the added ones; the rule for success (a lead of more than two standard errors in all eight combinations of pool and model) is checked again with them. Whatever comes out is reported, and the paper says that these tests were added after all other results.

**Checks before the results were read.** The score tests agree with likelihood-ratio tests of the fitted larger models on 4,000 rows and with a second program (`code/check_score_tests.py`), the global test on raw covariates gives the stored p-values, and the new program of the kernel test without the terms i = j agrees with the first one.
