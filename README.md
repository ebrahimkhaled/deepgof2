# A Pretrained Goodness-of-Fit Test for Logistic and Ordinal Regression: code and results

Programs, trained networks and stored results behind the paper

> Ebrahim, E. K., Hussein, O. A. and El-Kotory, A. *A Pretrained Goodness-of-Fit Test for Logistic and Ordinal Regression.*

Permanent copies of all versions are on Zenodo: [doi:10.5281/zenodo.25574282](https://doi.org/10.5281/zenodo.25574282). This is version 1.1.0.

The paper proposes a goodness-of-fit test, DeepGOF-2, for fitted binary logistic and proportional-odds models. A neural network reads
only the covariates and the fitted model, and proposes functions that the model may have missed. One fifth of the weight belongs to the
*fixed places*, further functions that are the same for every data set and can take any smooth shape. Each group of functions gives a
Bayes factor in closed form, the test statistic is the weighted average of these factors, and the p-value comes from responses drawn
from the fitted model.

Version 1.0.0 of this archive had the networks alone. Version 1.1.0 adds the fixed places, and all results are those of the complete
test; the p-values of the networks alone are in the columns `networks_alone`.

To **use** the test, install the R package [`deepgof`](https://github.com/ebrahimkhaled/deepgof). This repository is for **checking and
repeating** the study.

| Folder | Content |
|---|---|
| `networks/` | the five trained networks, `s1` to `s5`: weights (`last.pt`) and settings (`config.json`), and the course of the training (`training.csv`); `nothing_learned` has the functions written down by hand |
| `code/` | all programs (R and Python) |
| `strength/` | the ranges of the strength of every kind of misfit |
| `results/` | the p-value of every test on every data set of the evaluation, and the numbers behind the tables, as csv files; `results/README.md` lists them |
| `plan/` | the plan of the evaluation, with its rule for success, as it stood before any result was read (`README.md`), the plan of the fixed places with the rules for their choice and their confirmation (`fixed_places.md`), and the plan of the published tests that were added last (`added_tests.md`) |

## The main results in a minute

Table 1 of the paper follows from the stored p-values. This needs Python with `numpy` and `pandas`, no simulation and no graphics card:

```sh
cd code
python table1.py --reps 400
```

The other tables and figures of the evaluation can be written from the same p-values (add `scipy` and `matplotlib`; with 400 bootstrap
samples the first two lines take several minutes, and `--reps 20` is enough for a first look):

```sh
mkdir -p ../work/report ../paper/tables ../paper/figures && cp ../results/evaluation/pools.csv ../work/report/POOLS.csv
python report.py --spec ../results/evaluation/spec.json --out ../work/report/no --kinds
python report.py --spec ../results/evaluation/spec_reversed.json --out ../work/report/y
python tables_main.py --conf ../work/report --versions N,L,A,G --single 0 --tex ../paper      # type I error rate, power, leads by type
python tables_short.py --conf ../work/report --top 8 --tex ../paper     # Table 1 and Figure 1
python figure_types.py --conf ../work/report --tex ../paper     # Figure 3
python figures_appendix.py --draw                               # Figures S2 to S9 (needs playwright and pypdf)
```

## Setup

* R 4.4 or later with `generalhoslem`, `rms`, `ebrahim.gof`, `GRPtests` (CRAN archive), `globaltest` (Bioconductor) and `MASS` for the
  published tests; `givitiR` and `BAGofT` for those that were added later; `aplore3`, `mlbench`, `carData` and
  `catdata` for the textbook data; `AER`, `lbreg` and `VGAM`, and the file `cath.rda` of `medicaldata`, for the known misfits. `gofcat` is optional.
* A C compiler for R (Rtools on Windows). Some tests are compiled when a program starts.
* Python 3.11 or later with `torch`, `numpy`, `scipy`, `pandas`, `numba` and `matplotlib`. Training needs a graphics card; scoring with draws
  runs on a processor, too (`--device cpu`).

The programs find their folders through environment variables. `GOF_CODE`, `GOF_DATA` and `GOF_RES` are always needed, `TEXTBOOK_DATA`
and `TEXTBOOK_RES` for the textbook data, and `KNOWN_DATA` and `KNOWN_RES` for the known misfits. The options of every program are described
at the top of its file.

```sh
export GOF_CODE=$PWD/code GOF_DATA=$PWD/data GOF_RES=$PWD/work TEXTBOOK_DATA=$PWD/data/textbook TEXTBOOK_RES=$PWD/work \
       KNOWN_DATA=$PWD/data/known KNOWN_RES=$PWD/work
mkdir -p $GOF_DATA $GOF_RES $TEXTBOOK_DATA $KNOWN_DATA && cp strength/*.csv $GOF_RES/
cd code
```

## Data sets

A pool is a folder of small binary files, one for each data set, with the covariates, the response, the fit, and the 199 refits where
they are needed (`data_files.py` describes the layout). Every data set follows from its own seed, so a pool can be made again in pieces
and on any number of cores.

| Pool in the paper | Code | Program | Options |
|---|---|---|---|
| basic | `p2` | `simulate_basic.R` | `pool part=2 pool=CF from=100001 to=124000 boot=199 rivals=1` |
| broad | `p3` | `simulate_broad.R` | `pool part=3 pool=CF from=100001 to=124000 boot=199 rivals=1` |
| held-out | `p5` | `simulate_real.R` | `pool part=5 pool=CF from=1 to=12000 boot=199 rivals=1` |
| textbook | `PE` | `simulate_textbook.R` | `sets`, then `tasks R0=120 R1=60`, then `pool pool=PE from=1 to=19440 slow=1` |
| difficult designs | | `simulate_hard.R` | `part=2 cond=a from=1 to=2000`, the same for `part=3` and `cond=b`, `cond=c` |
| known misfits in real data | `L1`, `L2` | `known_misfit_simulate.R` | `sets`, `tasks`, `pool pool=L1`, `pool pool=L2` |

A first check that everything works: `Rscript simulate_basic.R pool part=2 pool=CF from=100001 to=100012 boot=199 rivals=1 workers=3`,
followed by the call of `score.py` below, gives the first twelve p-values of `results/evaluation/p_values_basic.csv.gz`.

The pools with real covariates need the public data first. The order is

```sh
bash download_collections.sh ../data/collections                 # Rdatasets and PMLB, the commits used in the paper
mkdir -p data/textbook_raw && cp -r ../data/collections/pmlb data/textbook_raw/pmlb
Rscript textbook_data.R A && Rscript textbook_data.R B           # which textbook data sets are used, and why others are not
Rscript simulate_textbook.R sets
Rscript keep_out.R $TEXTBOOK_DATA/sets.rds ../work/KEEPOUT.rds   # data sets that must not enter the collection
Rscript collection.R ../data/collections ../work/KEEPOUT.rds $GOF_RES
```

`collection.R` writes the list `COLLECTION.csv` of all files, with the reason why a file was left out.

The published tests run in three steps: the fast ones with the pools (`rivals=1`), the projection test and the GRP test afterwards with the
mode `slow` of the same programs, and the others with programs of their own: `global_test.R` (global test), `stukel.py` (score test of Stukel),
`projection_pearson.R` (projection test with Pearson residuals), `published_tests_added.R` (Stute-Zhu, SPARK, GiViTI, McCullagh, and BAGofT with
`bagoft_c.R`) and `published_test_discrete.R` (the test of Yang, Genest and Neslehova 2026, for binary and ordinal models). The RESET test, the score tests
against an unequal scale and an asymmetric distribution, the information matrix test and the test of Osius and Rojek are in `published_score_tests.py` (checked by
`check_score_tests.py`), the global test on scaled covariates in `global_test_scaled.R` and the kernel test in `kernel_test.py`; they read the compact files of
`compact_files.R`, and `collect_added_tests.py` puts them beside the others. The other methods from machine learning run with `ml_tests_run.py`.

Other studies of the paper: `other_designs.R` (simulation designs of other authors), `design_spark.R` and `design_spark_test.R` (simulation of the SPARK paper),
`theory_check.py`, `local_power.py`, `consistency.py` and `many_functions.py` (checks of the theory), `penalized_fit.R` (the penalized fit of the R package),
`timing.R`, `timing_added.R`, `timing_discrete.R` and `timing_fixed.R` (computing times), `examples.R` (the two examples), `misfit_types.R` (from a rejection to the type of
the misfit), `omitted_covariate.R` (a covariate that was left out), `category_counts.R`, `proportional_odds_tests.R` and `proportional_odds_ratio.R` (tests of proportional odds
with small response categories).

## Training

| Source | Program | Data sets |
|---|---|---|
| basic family | `simulate_basic.R` | `pool part=2 pool=T`, 1 to 700,000 |
| broad family | `simulate_broad.R` | `pool part=3 pool=T`, 1 to 900,000 |
| real covariates | `simulate_real.R` | `pool part=5 pool=T`, 1 to 350,000, and `pool=ST`, 1 to 1,200,000 |

```sh
Rscript simulate_basic.R pool part=2 pool=T from=1 to=700000 workers=44
python make_cache.py --part 2 --pool T
python train.py --train p2/T,p3/T,p5/T,p5/ST --wpool p2/W,p3/W,p5/W --out ../networks/s1 --seed 20261601 --epochs 15 \
       --net arch=bfnet,psi=1,pure=1,pw=1,hv=4,hidden=64,h1=6,r1=6,h0=3,r0=6,h2=4,r2=6,lev=1 \
       --rows 102400 --draws 63 --copies 0 --bce 0 --lr 2.92e-3 --warmup 0.3
```

The five networks have the seeds 20261601 to 20261605. Together they take about ten hours on one NVIDIA RTX PRO 6000. `quick_power.py`
and `compare_forms.py` compare versions of the network on development pools (pool `W`).

## Evaluation from new p-values

```sh
python fixed_places.py --pool $GOF_DATA/p2/CF --out ../work/scores/p2.csv --name p2 --hand --lev
python report.py --spec spec.json --out ../work/report/no --kinds
```

`fixed_places.py` gives the p-values of the test and of its parts: `p_F` the test, `p_FL` with the leverage factor, `p_N` and `p_NL` the networks alone, `p_G` the fixed
places alone, and with `--hand` `p_H` and `p_HF`, the version in which nothing is learned, without and with the fixed places. `collect_p_values.py` puts them into the
folders that the report programs read. `score.py` gives the p-values of the networks alone, with draws or, without `--draws`, with the stored refits. `report.py` gives the type I error rates, the size-adjusted power and the standard errors; its file `spec.json`
names the folders with the p-values of every test (the format is described at the top of `report.py`). The programs `tables_*.py` write
the tables of the paper and of the online appendix from these results.

The programs use short codes for the versions of the test: `N` the test (draws at the fit), `L` with the leverage factor, `A` and `AL` the networks alone, `G` the fixed places
alone, `H` and `HF` nothing learned, without and with the fixed places, `A1` to `A5` single networks, `R` the direct network. In `score.py`, which knows no fixed places,
`N`, `L` and `B` are the networks alone with draws, with the leverage factor and with refits.

## Fixed places

`fixed_places.py` is the reference program of the fixed places; the R package has them in C++. Their form was chosen with `fixed_places_kernels.py`, `fixed_places_products.py`,
`fixed_places_forms.py` and `fixed_places_table.py` on development data, and confirmed with `fixed_places_check.py`. The data sets with new kinds of misfit come from
`simulate_new_kinds.py`, the published tests on them from `new_kinds_for_r.py` and `published_tests_new_kinds.R`, and `tables_new_kinds.py` makes the tables:

```sh
python simulate_new_kinds.py --source $TEXTBOOK_DATA/PL $GOF_DATA/p3/W --out ../work/new_kinds --seed 7 --kinds 21-26
python fixed_places.py --pool ../work/new_kinds --out ../work/new_kinds.csv --name conf1 --hand
```

What the fixed places cost on real responses is in `results/known_misfit/change.csv` (`known_misfit_change.py`).

## Direct network

The direct network, which reads the responses and serves for comparison, is made by `direct_network.py` and `direct_score.py`. Its weights are
in the R package `deepgof`, as version `eqnet_v3`.

## Licence

Code: GPL-3 (`code/LICENSE`); `code/bagoft_c.R` follows the source code of the R packages BAGofT and randomForest. Networks, results, plan and text:
CC BY 4.0. See `LICENSE`. The public data sets are not part of this archive and keep their own licences.
