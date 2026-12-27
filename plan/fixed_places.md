# Plan of the fixed places

The first evaluation (plan/README.md) was that of the networks alone. The fixed places were added after it, because the networks miss some
misfits that their training data do not contain. This file quotes the working plan of that step, which was written while the step went on; the
times are those of the entries. The rules for the choice and for the confirmation stand before the results that they decide. The quotes are
word for word, and "[...]" marks places where something was left out: the list of the forms that were compared (`code/fixed_places_forms.py` has
all of them), intermediate looks at the development data, and notes on programs and machines.

| Code in the plan | Meaning |
|---|---|
| PL | textbook data in the development pool |
| p2/W, p3/W, "W pools" | development pools of the basic and of the broad family; W2, W3, W2b, W3b are parts of them |
| new1, conf1 | data sets with new kinds of misfit: thirteen kinds for the choice, six others for the confirmation |
| ridge, xor, step2, corner3, sawtooth, bumpcut | zigzag, exclusive or, two steps, corner of three, sawtooth, bump in the categories (Table 4 of the paper) |
| null2 | data sets without misfit for the confirmation |
| study d1k | the difficult designs of Section S5 of the online appendix |
| "frozen test" | the five networks alone, the test of version 1.0.0 of this archive |
| D | the form that was chosen |
| d1n_fixed.py | `code/fixed_places.py` |

---

# 25 December 2026, 09:44, before any program of this study existed

The test finds the kinds of misfit it was trained on and those near them. The referee check of the same day showed two it cannot see (fast waves, products of four covariates). A fixed share of the average goes to directions that nobody trained, so that every fixed departure is found when n grows.

[...]

## Data (development data only; no pool of the paper's confirmation, no real response, no design of other authors)

1. PL: real covariates of 20 public data sets, six kinds of misfit, 9,236 sets with a fit, 2,563 of them without misfit.
2. W pools of p2 and p3 (simulated covariates, 1 to 15 columns, K = 2 to 5, 38% without misfit), a fixed part of each, chosen by the file number.
3. New kinds, made for this study from the covariates and the fitted models of sets of 1 and 2: waves of frequency 5 and 8, narrow bump, levels in tenths, notch in the middle of the range (one column); corner, ring, oblique wave, checkerboard (two columns); product of three and of four columns; for K >= 3 also a wave and a corner whose shifts cancel over the cut points. Strength = noncentrality of the best test that knows the function, 10 to 60, uniform on the log scale; "usual" below 25, "strong" from 25 on.
4. Null sets of study d1k (all slopes zero, small slopes, few rows for each parameter), 12,000.

## Measures

Size-adjusted power at 5% (critical value from the sets without misfit of the same pool, family and n), type I error rate at 5%, both with standard errors. Differences between forms are paired.

[...]

## Rule for the choice (fixed now)

1. A form is allowed if its pooled loss on the six trained kinds (PL and W together, binary and ordinal cells with equal weight) is at most .010 and its type I error rate is between .035 and .065 in every group of family and n of PL and W.
2. Among the allowed forms the one with the highest mean size-adjusted power over the new kinds (every kind the same weight, usual and strong together) wins. Within one standard error of the best the form with fewer places wins, then the smaller share.

## Rule for going on

The chosen form goes to a confirmation on fresh development data (new seeds, also kinds never tried here) if on this data
- the loss is at most .010 and with two standard errors inside .015, no cell of pool and family above .02;
- the power on the strong new kinds rises by at least .10 and by more than two standard errors;
- in the hard null sets (group 4) the type I error rate is not more than .01 above that of the frozen test.

Only after that confirmation are the tables of the paper computed again, with the form frozen. If a condition fails, the test stays as it is and the paper reports the blind spot.

[...]

- *Products of three and of four columns:* the product of the rank scores, one direction for each subset, common shift, the mean over all subsets of three and over all subsets of four. For binary columns these are the interactions of order three and four themselves.

[...]

## Added at 10:18: the confirmation, written before any p-value of it exists

*Data.* (1) conf1: 6,328 sets made with new seeds (seed 7) from the covariates of PL and of p3/W: six kinds never tried (ridge, xor, step2, corner3, sawtooth, bumpcut) and sets without misfit. (2) W2b and W3b: the files 8, 18, 28, ... of p2/W and 10, 20, 30, ... of p3/W, which nobody has scored with a general part. Their results go to a folder of their own (sealed) and are read once, after the form is chosen.
*Still allowed after the first pools:* on the new kinds the forms with products (B, D, E with products) are ahead of all others by more than two standard errors, so the W pools and the hard null sets are computed for these three only.
*Rule.* The chosen form is confirmed if
1. the type I error rate on the sets without misfit of conf1, W2b and W3b together is between .035 and .065 in each of the eight groups of family and n;
2. the loss on the six trained kinds of W2b and W3b is at most .010, and with two standard errors at most .015 (if only the second part fails because of the size of the sample, more files of the W pools are added once);
3. on the strong sets (strength 25 or more) of the six kinds never tried the size-adjusted power rises by at least .10 and more than two standard errors.
Point 3 was .10 already in the first version of this plan. If all hold, the form is frozen and the tables of the paper are computed again with it.

## 10:30: the choice, written before any p-value of the confirmation was read

[...]

*Level condition.* Not one test passes "between .035 and .065 in every group", the frozen one neither (.026 for binary models with 800 rows, .072 for ordinal ones with 200): a group holds only 330 to 750 sets without misfit, so its standard error is about .01. The condition was written for more sets than there are. Over all 4,525 sets the rates are .051 (frozen) and .045 (D). The level is therefore left to the confirmation, with more sets, see below.
*Choice.* E is best by .007, less than one standard error; D has the fewest places. **Form D, share .2.** [...]

## 10:30: more sets without misfit for point 1 of the confirmation (before any of its p-values was read)

conf1, W2b and W3b hold about 600 sets without misfit in each of the eight groups, a standard error of .009. A right test with a true rate of .045 would leave the limits in one of the eight groups in more than half of all such studies. So 16,000 sets without misfit are added (null2, seed 8, 2,000 in each group, covariates from PL, p2/W and p3/W); point 1 is decided on all of them together, standard error about .0045 in a group. The limits stay.

## 10:35: a cleaner definition of form D, before anything of the confirmation was read

A second program (C++, for the package) gave the same factors for the products, but not for the kernel places: with 30 to 60 functions the pivoted Cholesky factor depends on the row with which it starts, and the kernel matrix does not say which one that is. The p-values moved by up to .025. Such a test would depend on the order of the rows and on rounding. The running confirmation (conf1, 14 of 32 blocks scored, no p-value formed or read) was stopped.

*Form D with cosines.* h = mid-rank of a covariate divided by n, c_j(h) = sqrt(2) cos(j pi h), c_0 = 1. A random series of these functions with variances exp{-(j pi l)^2 / 2} is a Gaussian process with the Gaussian kernel of length l on (0, 1), reflected at the ends, so it is the same prior as before without a factorisation.
- one column: j = 1 to 40, 20, 10 for l = .03, .06, .12 (at most n/3 functions);
- two columns: c_j c_m with 1 <= j^2 + m^2 <= 32 (30 functions), l = .15;
- products of the standardised mid-ranks of three and of four columns, as before;
- all p columns: products of c_(j_k) with 1 <= sum of j_k^2 <= D, D the largest number that gives at most min(60, n/3) functions, lengths .15 and .3 times sqrt(p), separate components.
Everything else (sizes, weights .35 .25 .075 .075 .25, common 2/3 and separate 1/3, share .2) stays. The functions are the same for every order of the rows and of the columns, and the theorem becomes easier: products of cosines are dense in the continuous functions on the cube.

*What has to hold on the development data before the confirmation:* loss on the trained kinds of PL, W2 and W3 at most .010, gain on the strong new kinds not more than two standard errors below the .264 of the first program. Then the confirmation runs with this definition and the rules above.

## 10:50: all development data

`development.csv`. Trained kinds of PL, W2, W3 (six cells of pool and family): .506 with the fixed places against .508 for the networks alone, change -.0011 (SE .0055), worst cell -.013. New kinds: strong .561 against .295 (+.267, SE .010), all .388 against .212. The version in which nothing is learned has .427, with the fixed places .442. Both conditions of 10:35 hold, so the confirmation is read next. Type I error rate on these 6,125 sets .044 (networks alone .050); binary models .033, so point 1 of the confirmation may come out at the lower limit.

## 11:08: the confirmation is opened

`confirmation.csv`, `confirmation_level.csv` (conf1 6,328 sets, W2b 2,490, W3b 2,465, null2 16,298).

1. *Level.* 21,041 sets without misfit: .0369, .0447, .0491, .0546 (binary, n = 100, 200, 400, 800) and .0504, .0419, .0558, .0531 (ordinal), standard error about .0043. All eight groups are inside .035 to .065. Together .0485 (networks alone .0510); at the 1% level .0086, at 10% .1022. **Holds.**
2. *Trained kinds.* .493 against .499, change -.0057 (SE .0076). At most .010: holds. With two standard errors .021, more than .015: does not hold, because of the size of the sample. As written before, more files of the W pools are added once: the files 1, 2, 4, 5, 11, 12, 14, 15, ... of p2/W and 1, 2, 3, 4, 11, ... of p3/W, about 20,000 sets that nobody has scored with fixed places. The decision on point 2 is made on them and W2b, W3b together, with the same two limits.
3. *Six kinds never tried, strong.* .531 against .295 for the networks alone, +.236 (SE .012). **Holds.** By kind: ridge .24 (.07), xor .48 (.41), step2 .53 (.39), corner3 .29 (.21), sawtooth .23 (.07), bumpcut .45 (.18).

## 11:24: point 2 on the enlarged sample

`confirmation point 2.csv`. 19,813 further sets of p2/W and p3/W (files 1, 2, 4, 5 and 1, 2, 3, 4), together with W2b and W3b 24,768 sets, 9,910 of them without misfit. Trained kinds, size-adjusted: .5014 with the fixed places against .5035 for the networks alone, change -.0021 (SE .0031), worst of the four cells -.005. At most .010: holds. With two standard errors .0083, at most .015: **holds.** Type I error rate on these sets .0512 (networks alone .0532), .0086 at 1%, .1046 at 10%.

**All three points of the confirmation hold. The form of 10:35 with share .2 is final and is not changed any more.**
