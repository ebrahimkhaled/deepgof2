# Plan of the evaluation

This file quotes the working plan of the study as it stood on 17 December 2026, 03:25. At that moment no p-value of a network on the four
pools of the evaluation had been read, and the p-values of the published tests on these pools had not been read either. The quotes are
word for word. "[...]" marks places where notes on the choice among forms of the network, on the training and on the machines were left
out; Section S4 of the online appendix reports these comparisons. SHA256 of the complete file at that moment:

    586146142314db7769cdb89d9a448e65d67e3d543b34ebbc0021a8bf1659b1d9

The tests that were added later (Stukel, the projection test with Pearson residuals, McCullagh, Stute-Zhu, GiViTI, BAGofT and SPARK) are
named in Section 6.1 of the paper.

| Code in the plan | Meaning |
|---|---|
| p2, "old family" | basic pool or family |
| p3, "new family" | broad pool or family |
| p5 | data sets with covariates of the collection of public data sets; CF is the held-out pool |
| PE | textbook pool of the evaluation |
| PL | textbook data in the development pool: the same 20 data sets, other rows, responses and misfits |
| CF, V, W | evaluation, development and training-curve pools |
| N, L, B | the three versions of the p-value: draws at the fit, draws with the leverage factor, refits |
| eqnet_v3, R | the direct network of the paper, which reads the responses; EqNet is its form |
| BFNet | the network of the test |
| "the bank" | the collection of public data sets |
| d1c, d1d, d1e, d1h, d1k, d1l | earlier studies with the direct network; d1k: the difficult designs of Section S5; d1l: the known misfits of Section 6.7 |
| "rivals" | published tests |
| names of the form d1m_*.py, d1c_*.R | the programs in `code/`, which have other names there |

---

## Question

Can a new network, new training data, or both beat eqnet_v3 on data sets with real covariates without losing power on
the two simulated families? eqnet_v3 trails the best published test on real covariates in two places: smooth departures
in binary models and non-proportional effects in ordinal models (study d1h).

## Development pools (199 refits a set; none of them is used in the confirmation)

- new family: part 3 V, sets 1 to 12,000;   old family: part 2 V, sets 1 to 12,000
- real covariates 1: the d1e pool PL, 9,720 sets on 20 public data sets
- real covariates 2: part 5 V, 8,000 sets on the development group of the bank

Measure: size-adjusted power at 5%, pooled with equal weight over misfit type x n cells within a family (binary,
ordinal), as in studies d1c to d1k (code/d1m_compare.py); paired standard errors; level = share of p <= .05 among the
sets without misfit.

## Selection rule

1. Screen. An arm passes when, against the single networks of eqnet_v3 on the same sets,
   (a) it is not below by more than 2 SE in any of the eight pool x family cells, and
   (b) its mean over the four real-covariate cells is higher by more than 2 SE.
   Among the arms that pass, the highest mean over the eight cells wins; when two arms differ by less than .005 the
   cheaper one wins (first fewer weights, then less training data).
2. Five seeds (20261601 to 20261605) of the winner are trained. The five-network average must pass the same two
   conditions against R.
3. Level on the development pools: between .04 and .065 in every pool x family cell (SE about .004 to .006).
If no arm passes, eqnet_v3 stays and the study is reported as it is.

## Confirmation (once, after the choice is frozen)

Fresh seeds for the three pools of study d1h (new family, old family, covariates of the 20 public data sets), with the
published rivals computed again on them, and part 5 CF (the test group of the bank). The same measures. The numbers of
the paper come from these pools only. Afterwards the studies that describe the deployed network (component checks, level
at zero slopes, separation, timings, real outcomes) are repeated for the new network.

## Amendments

[...]

- 2026-12-16, 13:33: the confirmation pools are made now, while the choice of the network is open, because the machine has
  idle cores. Fresh seeds (DISJOINT_d1m.txt): part 3 CF and part 2 CF, sets 100,001 to 124,000; part 5 CF, sets 1 to
  12,000 (test group of the bank); PE, 19,440 sets on the 20 public data sets of study d1h (120 sets without misfit and 60
  of every misfit type per data set and n, twice as many as in PL and PC). Every set gets 199 refits and the published
  tests; projection.gof, GRPtest and the global test run on the binary sets. No network is scored on these pools before
  the choice is frozen, and the results of the published tests on them are not looked at before that either.
- 2026-12-16, 14:32 (seen so far: the W pools of screens 1 to 7, all of PL for the networks of screen 1, the quarter of PL for the
  prototypes; no V pool of part 2, 3 or 5):
  * A fault of the generators. Every simulated misfit enters with a positive coefficient (the strength is drawn between two
    positive bounds in d1c_gen.R, d1f_gen.R and d1m_gen.R; only the slopes have random signs), so a network can learn the sign of the
    departures, which no real data set guarantees. On PL with the categories in reverse order the networks of screen 1 with
    the correcting network lose .016 (SE .006) in binary and .027 to .053 (.006) in ordinal models, almost all of it for
    interactions (ordinal .40 to .24 for nce_psi); the averaged factor with centred priors loses nothing (-.002 and +.024). The option
    mirror of d1m_train.py (random signs of the covariates, categories reversed in half of the sets) existed and was off.
  * From now on every network is trained with --mirror 1, and the W pools are scored with random signs (--wflip 1). The
    comparisons of forms in screens 1 to 7 are void; the forms are compared again (screen 8).
  * The V pools and PL are scored in two versions: as generated, and with random signs (d1m_score.py --flip all). The choice and
    the conditions (a) and (b) use the version with random signs, for the new networks and for eqnet_v3 alike; the version as
    generated is reported next to it. In the confirmation the published tests and the network read the same sets as generated; a network trained
    with random signs has nothing to gain from their fixed sign, and its power with the categories reversed is reported too.
  [...]
- 2026-12-16, 18:00 (seen so far: the W pools of screens 8 to 10, the null sets of study d1k for one network of screen 8, the quarter
  of PL for the prototypes, the W curves of the first three epochs of the large training; no V pool of part 2, 3 or 5, nothing of PL
  for a network with random signs):
  * Form. The averaged factor without a correcting network, with centred priors, weights of the places that read the covariates, and
    the joint factor for a random part of the linear predictor (hv = 4; hq is left out). On the W pools with random signs, at exactly
    5%, the forms PM, PV, PN, PG and PH differ by at most .0033 on the mean of the six cells (SE of a difference .0025), so the choice
    among them is one of simplicity and of the theory, not of power.
  * Training. Five networks (seeds 20261601 to 20261605), 15 epochs, 63 draws at the fit, the six training pools p4/T, p5/T, p5/ST1,
    p5/ST2, p3/T2 and p2/T2 (1,761,880 sets with a misfit), random signs, observed residuals multiplied by the square root of one
    minus the leverage (lev = 1). The test statistic is the log of the mean of the five exponentiated scores.
  * Version of the p-value. Three versions use the same five networks: N, draws at the fit without the leverage factor; L, draws at the
    fit with it; B, 199 refits without it. Among the versions whose rejection rate at 5% is at most .065 in each of the six cells
    (pools p2, p3, p5 by family; V, random signs), in the two cells of PL and in each of the three groups of null sets of study d1k, the one with the
    highest mean raw power in the cells is the main version. A version that rejects less often than 5% is valid; what it loses shows in its raw power,
    so the lower bound .04 of the selection rule is dropped. All three versions are reported in the confirmation.
  * Conditions (a) and (b) against eqnet_v3 are checked with size-adjusted power of the main version; raw power is reported next to it.
  [...]
  * Standard errors. From here on the standard error of a size-adjusted power and of a lead includes the error of the critical values:
    bootstrap samples of the sets within every cell of family, sample size and misfit type, the same samples for all tests, critical
    values computed again in each sample (d1m_report.py, 400 samples). It is about 1.6 times the paired standard error with fixed
    critical values that the earlier studies report, so every rule of the form "more than two standard errors" becomes stricter.
  * Confirmation, scoring. The scores of the final networks and of eqnet_v3 on the confirmation pools are computed right after those on
    the V pools, because the machine is available for one night only (confirm.sh prints row counts, no rates). They are read, and
    joined with the published tests, only after the main version and the outcome of conditions (a) and (b) have been written into
    this file.
  * Claim of the confirmation. The claim of the paper holds if the main version has more size-adjusted power than the best published test
    of a pool and family by more than two standard errors (with the error of the critical values) in each of the eight cells: pools
    p2 CF, p3 CF, p5 CF and PE, binary and ordinal. The best published test of a cell is the one with the highest pooled size-adjusted
    power there, chosen after the run; for binary models the three versions of the global test (R package globaltest) now belong to the
    published tests, next to projection.gof, GRPtest, le Cessie-van Houwelingen and Hosmer-Lemeshow. Cells that miss the rule are
    reported as such. The power with the categories in reverse order is reported for the networks, and a lead over a published test that
    depends on the fixed sign of the simulated misfits is not claimed.
  [...]
- 2026-12-16, 19:05 (training of the five networks at epoch 4 of 15; no result of the confirmation pools has been read):
  * Three tests from machine learning (MMD, SKCE and the classifier two-sample test, programs of study d1i, 199 refits) run on the
    four confirmation pools on idle cores. They are reported in the tables next to the published goodness-of-fit tests. The claim of the
    confirmation stays tied to the list of published tests above; if one of the three has more power than the best test of
    that list in a cell, the text says so.
  * Ablations (screen 14: nothing learned; learned combination of fixed functions; no means over rows or covariates; the full network; two
    direct networks; three seeds each, the same small budget) and the networks without one type of misfit (screen 12) are scored on every
    second set of the confirmation pools after the confirmation itself (job s15). They explain the result and choose nothing.
  [...]
- 2026-12-17, 01:35 (the five networks are finished; no V pool, nothing of PL and no confirmation pool has been read for them):
  * Screens 12 and 13 are done (one network an arm, the small budget of screen 9, W pools with random signs, power at exactly 5%,
    mean of six cells). Against the reference lr2 (.5054): four times the learning rate -.0071 (SE .0021), training on real covariates
    only -.0242 (.0026; on the real covariates themselves .479 and .510 against .504 and .524), a last stage that maximises power
    -.0133 (.0023), a last stage of the same length with 199 draws and the usual objective -.0022 (.0015). None gains, so there is no second round of training
    and no further stage: the five networks with seeds 20261601 to 20261605 are the final ones.
  * Networks without one type of misfit, against d63 (.4974): smooth -.0491, link -.0352, interaction -.0257, mixture -.0228, scale
    -.0214, non-proportional odds -.0077 (SE .002 to .003). The loss lies in the type that was left out (binary smooth .764 to .478,
    interaction .597 to .414, link .256 to .133, scale .506 to .347, mixture .328 to .221; ordinal smooth .613 to .248, interaction .384
    to .193, link .450 to .202, non-proportional odds .476 to .295, scale .660 to .525, mixture .423 to .244); the other types keep their power.
- 2026-12-17, 03:25. CHOICE OF THE VERSION, written before any score of a network on a confirmation pool (p2 CF, p3 CF, p5 CF, PE) was read and before the
  published tests on these pools were read or joined. Networks: the five of the large training, joined by the log of the mean of their exponentials.
  * Rejection rates at 5% (V pools and PL with random signs; p5, p3, p2, PL, each binary / ordinal), limit .065:
    N .049/.051, .053/.057, .045/.051, .049/.050; L .038/.045, .037/.052, .037/.044, .032/.041; B .037/.048, .037/.052, .033/.046, .032/.044.
    Null sets of study d1k (all slopes zero, small slopes, one slope zero): N .058, .057, .052; L .045, .045, .043; B .050, .049, .042 (SE .0035).
    All three versions pass.
  * Mean raw power over the eight cells: N .5035, L .4838, B .4699. **The main version is N**: draws at the fit, without the leverage factor.
    Mean size-adjusted power: N .5027, L .5028, B .4915.
  * Conditions against eqnet_v3 (five networks, the same sets with random signs), size-adjusted power of N minus R (SE): p5 +.091 (.019) / +.078 (.015),
    p3 +.084 (.014) / +.048 (.014), p2 +.118 (.014) / +.093 (.012), PL +.063 (.019) / +.094 (.018). (a) not below by more than two SE in any cell: holds.
    (b) mean of the four cells with real covariates +.082 (SE .009): holds. The new networks replace eqnet_v3.
  * Not scored, for lack of time and not needed by the rule: version B on the V pools as generated, and version B on the confirmation pools with the categories
    reversed. The order of the work on the server was changed at 01:45 (trainings of screen 14 on both servers, main scores of the confirmation first); nothing else.
  * The programs that make the tables of the confirmation (d1m_report.py, paperC_bf_tables.py, scratchpad make_specs.py with the main version N) exist and are
    not changed after the results are seen, except for repairs that are noted here.
