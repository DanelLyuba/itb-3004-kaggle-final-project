# Project report

## Submission details

- Project title: Pricing houses from their architecture: time-aware valuation with calibrated price intervals (Ames, Iowa)
- Target level (A, B, or D): A
- Kaggle competition or dataset URL: https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques
- Repository URL: https://github.com/DanelLyuba/itb-3004-kaggle-final-project
Follow the submission steps in [README.md](README.md).

## Prediction task and data

**Question.** What will a house sell for, given its architectural and physical characteristics (building type and style, construction and remodelling year, quality and condition ratings, floor areas, rooms, basement, garage, materials, lot and neighbourhood)? And how sure is that estimate?

**Intended use.** A valuation aid for an appraiser, lender or buyer. It gives (1) a point estimate of the sale price of a house that is *about to be sold* and (2) a 90 % price interval that should contain the true price for 9 out of 10 houses. Because the model will always be applied to future sales, it is evaluated on sales that happened after all the training sales.

**Target.** `SalePrice` in US dollars, regression. Models are trained on `log(SalePrice)` (see experiments). The unit of observation is one residential sale in Ames, Iowa, between January 2006 and July 2010. `Id` is unique and no house appears twice.

**Data.** Kaggle `train.csv`: 1,460 labelled sales, 79 explanatory columns. Kaggle's `test.csv` has no labels, so following the course rules I built my own held-out test set from the labelled data. Four row-wise features were added (house age at sale, years since remodelling, total floor area, total bathrooms); `YrSold` is used only for the split. That gives 82 model inputs (38 numeric, 44 categorical).

**Source and terms.** The data come from the Kaggle "Getting Started" competition *House Prices – Advanced Regression Techniques*. The competition's Data tab lists the data licence as **MIT**, which allows reuse with attribution; downloading requires joining the competition and accepting its rules. The underlying Ames Housing data were compiled by Dean De Cock for teaching (De Cock, 2011, *Journal of Statistics Education* 19(3)). **The data are not redistributed here:** `data/` is in `.gitignore`, and only aggregate results are committed.

**How to obtain the data.** See [Reproduction steps](#reproduction-steps). The scripts check the SHA-1 of `train.csv` against the original Kaggle file (`585e9cc93e70b39160e7921475f9bcd7d31219ce`).

## Data preparation and split

**Data issues and how they were handled** (`results/summary_main.json`, `results/eda_missing.csv`, [figure 1](figures/01_eda_price_and_time.png)):

- **Missing values in 19 columns.** Most are *structural*: "NA" means the house has no such feature. PoolQC 1,453 missing, MiscFeature 1,406, Alley 1,369, Fence 1,179, MasVnrType 872, FireplaceQu 690, and 81 for the garage columns / 37–38 for the basement columns (no garage / no basement). For categorical columns, missing becomes its own level `"None"`. Genuinely unknown numeric values are LotFrontage (259), MasVnrArea (8) and GarageYrBlt (81, no garage); these get the training median plus a missing-indicator column. All imputers are fitted inside the training part of each fold.
- **Skewed target.** Price skewness is 1.88 and drops to 0.12 after the log transform. Errors in house prices are naturally relative (a $20k miss matters more on a $100k house than on a $500k one).
- **Outliers.** Four houses have more than 4,000 sq ft of living area. Two of them (Ids 524 and 1299, Edwards, *partial* sales of new construction) sold for only $160–185k, far below what their size suggests. They are kept: no target-based filtering. Id 524 (2007) falls in the training period; Id 1299 (2008 H1) falls in a validation window, where it breaks the linear model (see experiments).
- **Unusual sales.** 101 abnormal sales (foreclosures, short sales), 125 partial sales of new homes, and a few family, allocation and adjoining-land sales. They are kept and analysed as a group below.
- **Time.** The median price moved from $167k (2007) to $155k (2010) around the 2008 housing crisis.

![EDA](figures/01_eda_price_and_time.png)

**Split strategy: time-based.** The task is predicting *future* sales, and prices drift over time, so a random split would let the model learn from sales after the ones it is tested on. Sales are ordered by `(YrSold, MoSold)`:

- **Held-out test set:** all 2010 sales (January–July), **175 houses**. Not used for any decision before the final evaluation.
- **Development set:** all 2006–2009 sales, **1,285 houses**.
- **Validation: expanding windows**, four consecutive 6-month windows. Each window trains on *every* sale before it:

| Validation window | Training sales (all earlier) | Validation sales |
|---|---|---|
| 2008 H1 | 643 | 156 |
| 2008 H2 | 799 | 148 |
| 2009 H1 | 947 | 163 |
| 2009 H2 | 1,110 | 175 |

**Leakage checks.**

1. Training rows always precede validation and test rows in time; the code asserts this.
2. All preprocessing (imputers, scaler, one-hot and ordinal encoders) lives inside scikit-learn `Pipeline`s, so it is refit on each training window.
3. The engineered features are computed row by row, with no statistics across rows.
4. `Id` is dropped. `YrSold` is not a feature, because the model would have to extrapolate to an unseen year.
5. In the A-level experiment, the conformal calibration set is carved out of the training window only.
6. Hyperparameters were fixed in advance, and the only choices made from the data used the validation windows.
7. Feature availability: all features describe the house and are known when it is listed. `SaleCondition` and `SaleType` are known at the time of sale; I kept them, but they would not be available for a valuation long before a sale. This is noted as a limitation.

## Metric, baseline, and experiments

**Metric: RMSE of log(price), lower is better.** It measures *relative* error (0.10 ≈ a typical 10 % miss), which suits prices spanning $35k–$755k. It is also the official metric of the Kaggle competition, so scores are comparable. For readability, MAE in dollars is also reported; for the A-level interval experiment, the metrics are coverage and interval width.

**Baselines (both simple and transparent):**
- the training median price for every house;
- an appraiser-style rule: the median price of the house's *neighbourhood* in the training data.

**Trained model families (same windows, same metric):**
1. **Ridge regression** (linear): one-hot categories, standardised numerics, `alpha = 10`.
2. **Gradient boosting** (`HistGradientBoostingRegressor`): 500 trees, learning rate 0.05, `min_samples_leaf = 20`, L2 = 1, ordinal-encoded categories, no early stopping (so it is deterministic).
3. **Random forest** (300 trees, `max_features = 0.33`, `min_samples_leaf = 2`), as a third reference.

**Consequential settings compared, everything else fixed:**
- **Target scale (raw $ vs log $)**, for both Ridge and GBM. This decides whether the loss counts absolute or relative errors.
- **Tree depth for GBM** (unlimited vs depth 3), which controls how many features each tree can combine.

**Validation results: RMSE of log price by window** (`results/cv_windows.csv`, `results/cv_summary.csv`)

| Model | 2008 H1 | 2008 H2 | 2009 H1 | 2009 H2 | Mean | Std | Mean MAE ($) |
|---|---|---|---|---|---|---|---|
| Baseline: global median | 0.3598 | 0.4007 | 0.4150 | 0.4240 | 0.3999 | 0.0284 | 54,045 |
| Baseline: neighbourhood median | 0.2691 | 0.2776 | 0.2939 | 0.2844 | 0.2813 | 0.0105 | 36,658 |
| Ridge, raw-price target | 0.1781 | 0.1498 | 0.1657 | 0.1902 | 0.1709 | 0.0173 | 19,019 |
| Ridge, log-price target | 0.2082 | 0.1316 | 0.1373 | 0.1424 | 0.1549 | 0.0358 | 17,802 |
| GBM, raw-price target | 0.1373 | 0.1433 | 0.1536 | 0.1439 | 0.1445 | 0.0068 | 17,272 |
| GBM, log-price target | 0.1251 | 0.1381 | 0.1542 | 0.1436 | 0.1403 | 0.0121 | 16,767 |
| **GBM, log target, depth 3** | 0.1267 | 0.1263 | 0.1489 | 0.1378 | **0.1349** | 0.0107 | **15,664** |
| Random forest, log target | 0.1339 | 0.1413 | 0.1589 | 0.1488 | 0.1457 | 0.0107 | 16,625 |

![CV windows](figures/02_cv_windows.png)

**How results varied, and what the settings did.**
- **All trained models beat both baselines in every window.** The neighbourhood rule cuts the global baseline's error by 30 %, and the best model halves it again.
- **The log target helps both families:** Ridge goes from 0.171 to 0.155 and GBM from 0.145 to 0.140.
- **Restricting GBM depth to 3 helps again** (0.140 → 0.135). Shallow trees generalise better from about 650–1,100 training sales.
- **Ridge with log target is the least stable model** (std 0.036). It does well from 2008 H2 on but fails in the first window (0.208). The cause is a single house: Id 1299 (5,642 sq ft, a partial sale at $160k) falls in the 2008 H1 window. The linear model extrapolates its huge area to about $1.6M (log error +2.33), while tree models cannot extrapolate beyond the prices they have seen. This is a concrete trade-off between the two families.
- **The GBMs are stable** (std about 0.01). For every model, 2009 H1 is the hardest window: the post-crisis 2009 market differs most from the training years.

**Choice of final approach.** The rule, fixed in advance, was the lowest mean validation RMSE among trained models. That selects **GBM, log target, depth 3** (0.1349 ± 0.0107). It also has the lowest dollar error, and it is best or nearly best in each window.

## Final result and limitations

**Held-out performance.** The selected model is refit on all 1,285 sales from 2006–2009 and evaluated once on the 175 sales from 2010 (`results/summary_main.json`):

| Model | Test RMSE (log) | Test MAE | Test median AE | Test MAPE |
|---|---|---|---|---|
| Baseline: global median | 0.4058 | $55,485 | – | – |
| Baseline: neighbourhood median | 0.2549 | $35,880 | – | – |
| **GBM, log target, depth 3** | **0.1135** | **$14,236** | **$10,021** | **8.6 %** |

The test error is lower than the validation mean (0.135). Two likely reasons: the final model trains on more data (1,285 vs at most 1,110 sales), and the 2010 window contains fewer non-standard sales (12 % vs 18 % in the whole dataset). With only 175 test houses this difference is within the range of window-to-window variation.

![Test predictions](figures/03_test_pred_vs_actual.png)

**Error comparison across groups** (`results/test_errors_by_group.csv`; bias = mean of log(pred / actual), so +0.065 ≈ prices overestimated by 6.7 %):

| Grouping | Group | n | RMSE (log) | Bias (log) | MAE ($) |
|---|---|---|---|---|---|
| Price band | < $130k | 49 | 0.148 | +0.065 | 11,702 |
| Price band | $130–200k | 73 | 0.104 | −0.010 | 12,195 |
| Price band | $200–300k | 40 | 0.075 | −0.004 | 14,186 |
| Price band | > $300k | 13 | 0.113 | −0.034 | 35,397 |
| Year built | before 1950 | 30 | 0.113 | +0.015 | 9,930 |
| Year built | 1950–1999 | 106 | 0.125 | +0.021 | 14,620 |
| Year built | 2000+ | 39 | 0.073 | −0.023 | 16,503 |
| Sale condition | Normal | 154 | 0.100 | +0.003 | 13,132 |
| Sale condition | Abnormal | 11 | 0.178 | +0.088 | 15,729 |
| Sale condition | Partial (new homes) | 7 | 0.111 | −0.023 | 35,361 |
| Sale condition | Other (family / allocation) | 3 | 0.303 | +0.206 | 16,110 |

![Errors by group](figures/04_test_error_by_group.png)

**What the comparison reveals.**
- **Cheap houses are systematically over-valued.** Under $130k the relative error is about twice that of $200–300k houses (0.148 vs 0.075), with a +6.7 % bias.
- **The same holds for non-standard sales.** Abnormal sales (foreclosures, short sales) are over-predicted by about 9 %, and family or allocation sales by about 23 %. The model sees the *house* but not the *circumstances* of the sale, and distressed sales cluster at the cheap end.
- **Newer houses (2000+) are the easiest** (0.073). They are homogeneous and well represented in training.
- **Expensive houses** have a small relative error but the largest dollar error ($35k), because a 10 % miss on $400k is a lot of money.
- **Group sizes matter.** The groups "Partial", "Other" and "> $300k" have 3–13 houses, so their estimates are indicative only.

**Failure case** (`results/test_worst.csv`). The worst prediction is house Id 813 (IDOTRR, built 1952, 1,044 sq ft, *allocation* sale). It sold for $55,993 and was predicted at $93,943, i.e. **68 % too high**. The second worst is an abnormal sale in NAmes ($97,500 vs $138,377). Neither price is explained by the building, so the model cannot know it. A valuation tool should flag non-standard sales, or keep them out of comparables.

**What drives predictions** (permutation importance on the 2009 H2 validation window, not the test set; [figure 5](figures/05_permutation_importance.png)): total floor area, overall quality, overall condition, number of bathrooms, house age and neighbourhood.

**Limitations.**
1. Data from one small city and one five-year period that includes a housing crisis, so it may not transfer elsewhere.
2. Only 175 test sales; group estimates for small groups are uncertain.
3. `SaleCondition`/`SaleType` are known only near the time of sale.
4. The point estimate alone says nothing about uncertainty. This is addressed by the A-level interval experiment, which shows that the plain quantile model's intervals are over-confident.

**Kaggle result link:** N/A. I made no leaderboard submission: Kaggle's test labels are hidden, and the course rules make it optional. All reported results use my own time-based holdout.

## Reproduction steps

1. **Environment** (Python 3.13 used; 3.11+ should work):
   ```bash
   python -m venv .venv
   source .venv/bin/activate          # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. **Data.** Join the competition on its Kaggle page (accept the rules). Put your Kaggle API token in `~/.kaggle/kaggle.json` (never commit it; it is in `.gitignore`). Then:
   ```bash
   kaggle competitions download -c house-prices-advanced-regression-techniques -p data
   unzip data/house-prices-advanced-regression-techniques.zip -d data
   ```
   Only `data/train.csv` is used. The scripts warn if its SHA-1 differs from the original file.
3. **Run, in this order, from the repository root:**
   ```bash
   python src/run_main.py     # EDA, CV, final test, error analysis   (~40 s)
   python src/run_cqr.py      # A-level CQR experiment + robustness   (~4 min)
   ```
   Outputs: tables in `results/` (CSV + `summary_main.json`, `summary_cqr.json`), figures in `figures/`.
4. **Seeds.** `SEED = 42` in `src/common.py` is used for all model `random_state`s and permutation importance. The control experiment uses random splits with seeds 42–61 (and 142–161 for the scale check). Time splits are deterministic. A rerun reproduces every number in this report.

Code layout:
- `src/common.py`: data loading and checks, features, time split, model definitions, plot style.
- `src/run_main.py`: B-level experiments.
- `src/run_cqr.py`: A-level experiments.

## Sources and assistance

- **Data:** Kaggle competition *House Prices – Advanced Regression Techniques*; De Cock, D. (2011). Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project. *Journal of Statistics Education*, 19(3).
- **Paper:** Romano, Patterson & Candès (2019), see the A-level section. The CQR calibration step is implemented by me from the paper's description (conformity score and the corrected quantile level ⌈(n+1)(1−α)⌉/n); the authors' code (https://github.com/yromano/cqr) was not used.
- **Libraries:** scikit-learn (pipelines, Ridge, HistGradientBoosting incl. quantile loss, random forest, permutation importance), pandas, NumPy, matplotlib.
- **No Kaggle notebooks were copied.** The log-price target and total-floor-area feature are common practice for this competition.
- **AI assistance:** I used Claude (Anthropic) as an AI assistant throughout this project. I chose the topic area and the final dataset from the options it proposed, created the fork and uploaded the project. Claude proposed the experiment design (time-based split, model comparison and the CQR experiment), wrote the code, drafted this report and the defence outline, ran the experiments and checked that the numbers in the report match the outputs.

## Defence materials

Defence outline with the order of figures, a live reproduction plan and prepared answers: [DEFENCE.md](DEFENCE.md). All figures are in [figures/](figures/).

## Related machine learning paper (A level)

**Citation.** Romano, Y., Patterson, E., & Candès, E. J. (2019). Conformalized Quantile Regression. *Advances in Neural Information Processing Systems 32 (NeurIPS 2019)*, pp. 3543–3553. https://proceedings.neurips.cc/paper/2019/hash/5103c3584b063c431bd1268e9b5e76fb-Abstract.html · arXiv: https://arxiv.org/abs/1905.03222

**Research question.** How can we build prediction intervals that have valid coverage in finite samples *without* distributional assumptions (as conformal prediction does), but whose width adapts to how uncertain each individual prediction is (as quantile regression does)?

**Method.**
1. Split the training data into a *proper training set* and a *calibration set*.
2. Fit lower and upper quantile regressors (α/2 and 1−α/2) on the proper set.
3. On the calibration set, compute the conformity score E = max(q̂_lo(x) − y, y − q̂_hi(x)): how far the true value falls outside the quantile band.
4. Take its ⌈(n+1)(1−α)⌉/n empirical quantile Q.
5. The interval for a new point is [q̂_lo(x) − Q, q̂_hi(x) + Q].

**Key findings and limitation.**
- The paper proves that, if the data are *exchangeable*, the interval covers the true value with probability at least 1 − α.
- In experiments on regression benchmarks, CQR tends to give shorter intervals than other conformal methods, because the width varies with x.
- **Limitation:** the guarantee is *marginal* (on average over all x), not conditional on x, and it relies on exchangeability.

**Idea adapted.** I added the CQR calibration step to my house-price model, to give each prediction a 90 % price interval (α = 0.10). The quantile models are the same GBM as the final point model (depth 3, log price, same features and pipeline) with quantile loss at 5 % and 95 %. In each training window, the most recent 25 % of sales form the calibration set, so even calibration respects time. Code: `fit_intervals()` in [src/run_cqr.py](src/run_cqr.py).

**Controlled comparison: same expanding windows and same 2010 test set as the main experiment.**

| Arm | What it is |
|---|---|
| QR-full | quantile GBM on the whole training window, no calibration (*without the idea*) |
| QR-proper | the same, trained on the proper set only (*ablation: same data as CQR, minus the conformal step*) |
| **CQR** | QR-proper + conformal correction (*with the idea*) |
| SC | split conformal around the point GBM, constant width on the log scale (the paper's main comparison method) |

**Hypothesis (what I expected the idea to change).** The raw quantile intervals will *under-cover*, because boosting fits the training data closely, so its quantiles are too narrow on new sales. Adding the CQR step should restore coverage to about 90 %, at the cost of wider intervals. Following the paper, I also expected CQR to be narrower than SC for similar coverage.

**Results** (`results/cqr_main_by_window.csv`, `results/cqr_main_summary.csv`):

| Arm | Coverage 2008 H1 | 2008 H2 | 2009 H1 | 2009 H2 | **Mean (4 windows)** | **Test 2010** | Mean width, test |
|---|---|---|---|---|---|---|---|
| QR-full | 76.3 % | 76.4 % | 81.0 % | 72.0 % | 76.4 % | 72.0 % | $52,464 |
| QR-proper | 73.1 % | 77.7 % | 79.8 % | 68.6 % | 74.8 % | 74.9 % | $53,841 |
| **CQR** | 96.8 % | 89.9 % | 87.7 % | 88.0 % | **90.6 %** | **93.7 %** | $81,702 |
| SC | 96.8 % | 84.5 % | 86.5 % | 88.6 % | 89.1 % | 92.0 % | $74,260 |

![CQR main comparison](figures/06_cqr_main.png)

- **Coverage: hypothesis confirmed.** Without the conformal step, the "90 %" intervals cover only 69–81 % of sales: they are over-confident. With the CQR step, on the same windows, coverage rises to 88–97 % (mean 90.6 %; 93.7 % on the 2010 test). The QR-proper arm shows the gain comes from the calibration step itself, not from different training data.
- **Width: the paper's efficiency claim is *not* reproduced.** CQR intervals are wider than SC on average ($81.7k vs $74.3k on test; 17 % wider over the validation windows), while the median widths are almost equal ($64.5k vs $63.6k).
- **Conditional coverage (test, by price band, `results/cqr_test_coverage_by_price_band.csv`).** CQR covers 83.7 % of cheap houses (< $130k, n = 49), 98.6 % at $130–200k (n = 73), 97.5 % at $200–300k (n = 40) and 92.3 % above $300k (n = 13). The guarantee is *marginal*: the over-valued cheap houses from the main error analysis are exactly where intervals miss. This is the limitation the paper states.

**Why CQR is not narrower here: a follow-up check** (`results/cqr_scale_check_summary.csv`, 20 random exchangeable splits). CQR's advantage should come from heteroscedasticity, and the log transform already removes most of it: on the log scale, a constant-width interval is proportional to price in dollars. Repeating CQR vs SC on **raw dollar prices**:

| Scale | Method | Coverage | Mean width | Median width |
|---|---|---|---|---|
| log price | CQR | 91.2 % | $79,053 | $63,784 |
| log price | SC | 91.2 % | $70,406 | $63,739 |
| raw price | CQR | 91.5 % | $80,843 | **$65,094** |
| raw price | SC | 91.4 % | $75,286 | $75,286 |

On raw prices, CQR gives a typical (median) house a **14 % narrower** interval than SC, which is the adaptivity the paper describes. It pays for that with very wide intervals for the few expensive, unusual houses, so the *mean* width is still larger. In our setting, "shorter intervals" holds for the typical house, but only when the target is heteroscedastic.

**Robustness check: a later validation window (time shift).** The guarantee assumes exchangeability; a model calibrated on old data and applied to later sales violates it. This is justified because a real valuation tool is calibrated once and then used for months. Everything (quantile models and calibration) is fitted *once* on 2006–2007 sales and evaluated, without refitting, on ever later windows up to the 2010 test. Control: 20 random (exchangeable) 80/20 splits, where the theory should hold. Results in `results/cqr_robustness_stale.csv` and `results/cqr_control_summary.csv`:

| Evaluation window | 2008 H1 | 2008 H2 | 2009 H1 | 2009 H2 | 2010 (test) |
|---|---|---|---|---|---|
| CQR, stale calibration | 96.8 % | 96.0 % | 93.9 % | 90.3 % | 94.3 % |
| QR-full, stale | 76.3 % | 73.0 % | 80.4 % | 66.9 % | 72.0 % |
| SC, stale | 96.8 % | 96.0 % | 94.5 % | 94.3 % | 94.3 % |
| CQR, refit every window | 96.8 % | 89.9 % | 87.7 % | 88.0 % | 93.7 % |

| Control: random splits (20 repeats) | Coverage mean (min–max) | Mean width |
|---|---|---|
| QR-full | 78.3 % (74.3–83.2) | $56,677 |
| CQR | **91.2 % (88.0–94.5)** | $79,461 |
| SC | 91.6 % (86.6–95.2) | $72,623 |

![Robustness](figures/07_cqr_robustness_stale.png)

- **Under exchangeability the paper's guarantee holds** (CQR 91.2 % on average, never below 88 %). This also validates my implementation.
- **Under time shift, stale CQR still stays above 90 %, but the margin shrinks as the gap grows:** 96.8 % → 90.3 % by 2009 H2. Coverage held for two reasons. First, the 2006–2007 calibration set produced a *large* correction (Q = 0.122 on the log scale, vs 0.043–0.079 when recalibrated on later data), so the stale intervals are conservative: about 21 % wider on the test set ($98.8k vs $81.7k). Second, Ames prices fell only about 7 % (median $167k → $155k), a mild shift.
- **The uncalibrated QR stays badly under-covered throughout** (67–80 %). So the calibration step matters much more than staleness.

**What this says about the paper in my setting.**
- **Agrees:**
  - Conformalising quantile regression turns over-confident 72–76 % intervals into ones that reach the 90 % target, on the same evaluation windows.
  - The guarantee holds on exchangeable splits.
  - Coverage is marginal, not conditional: it is uneven across price bands.
- **Differs:**
  - CQR was *not* more efficient than standard split conformal on the log-price target. Its adaptivity only pays off for typical houses on the raw dollar scale.
  - The paper's benchmarks used random splits. Under a realistic time shift the guarantee is no longer formal; here it survived only thanks to a conservative calibration and a mild price shift.
- **Practical lesson for the valuation tool:** recalibrate regularly on recent sales, and report coverage per price band.
