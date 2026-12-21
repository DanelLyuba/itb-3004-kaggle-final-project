# Defence outline (about 10 minutes + questions)

Figures are in [figures/](figures/); every number comes from [results/](results/) and [PROJECT.md](PROJECT.md).

## 1. Task and user (1 min)
- Predict the **sale price of a house** from its architecture and physical features (style, type, year built, quality, areas, rooms, garage, basement, neighbourhood), **plus a 90 % price interval**.
- User: an appraiser, lender or buyer valuing a house that is about to be sold.
- Data: Kaggle *House Prices – Advanced Regression Techniques* (Ames, Iowa, 2006–2010). 1,460 labelled sales and 82 inputs. Data not committed; the SHA-1 is checked.

## 2. Data issues (1 min) — figure 01
- Missing values are mostly "feature absent" (no pool, alley, garage). They become a "None" category; numeric gaps get median + indicator, inside the pipeline.
- Price skew 1.88 → 0.12 after log. A few huge partial sales (e.g. Id 1299: 5,642 sq ft, $160k).
- Prices shift over time around the 2008 crisis (median $167k in 2007 → $155k in 2010).

## 3. Split (1 min) — figure 01, right panel
- **Time-based**, because the tool predicts future sales.
- Test = all 2010 sales (175), untouched until the end.
- Development = 2006–2009 (1,285) with **4 expanding 6-month validation windows** (train on everything before each window).
- Leakage guards: time ordering asserted in code; preprocessing inside `Pipeline`; `Id` and `YrSold` not used as features.
- **10 automated tests** (`python -m pytest -q`) check these guards: ordered and disjoint split, past-only training windows, no target or `Id` in the features, imputer medians from training rows only, calibration inside the training window.

## 4. Metric, baselines, models (2 min) — figure 02
- Metric: **RMSE of log price** (relative error; the Kaggle metric). Dollar MAE is also shown.
- Baselines: global median (0.400) and neighbourhood median (0.281).
- Families: Ridge, gradient boosting, random forest, all on the same 4 windows.
- Consequential choices:
  - log vs raw target: helps both families (Ridge 0.171 → 0.155, GBM 0.145 → 0.140);
  - GBM depth: depth 3 is best (0.135).
- Variation: GBM std about 0.01. Ridge is unstable (0.208 in 2008 H1) because it extrapolates the 5,642 sq ft house to about $1.6M.
- **Selected: GBM, log target, depth 3** — lowest mean validation RMSE (0.1349 ± 0.0107).

## 5. Held-out result (1 min) — figure 03
- 2010 test: **RMSE(log) 0.1135 [95 % bootstrap CI 0.095–0.132], MAE $14,236, median error $10,021, MAPE 8.6 %**, vs $35,880 MAE for the neighbourhood rule.
- Honest caveat: on the test set, the lead over the unlimited-depth GBM and the log Ridge is within noise (the CI of the difference includes 0). Only the forest and the baselines are reliably worse.

## 6. Error analysis and limitation (1.5 min) — figure 04
- Cheap houses (< $130k, n = 49): RMSE 0.148 and over-valued by about 7 %. Newer homes (2000+, n = 39) are easiest: 0.073.
- Abnormal sales (n = 11) are over-predicted by about 9 %.
- **Failure case:** Id 813, an allocation sale. Sold for $56k, predicted $94k (+68 %). The price reflects the sale circumstances, not the building.
- Limitation: one city, one period, small groups. `SaleCondition` is known only near the sale.

## 7. Paper: Romano, Patterson & Candès, *Conformalized Quantile Regression*, NeurIPS 2019 (2.5 min) — figures 06, 07
- **Question:** intervals with guaranteed coverage that also adapt their width to each case.
- **Method:** quantile models on the proper set → conformity scores on a calibration set → widen by the ⌈(n+1)(1−α)⌉/n quantile.
- **Finding:** coverage ≥ 1 − α under exchangeability. **Limitation:** only marginal coverage.
- **My adaptation:** CQR around my quantile GBM (5 %/95 %), calibrated on the latest 25 % of each training window. Compared on the *same* windows and test set: QR-full, QR-proper (ablation), CQR, split conformal.
- **Result:** coverage of the "90 %" intervals goes from 72–76 % (QR) to **90.1 % on the windows and 93.7 % on test** (CQR; test CI 90.3–97.1 % vs 65.1–78.9 % for QR, no overlap).
- **A test caught a bug:** my first conformal quantile picked one order statistic too high (floating-point rounding in ⌈20 × 0.9⌉). It is fixed, and all numbers come from the corrected version.
- **Disagreement with the paper:** CQR is *not* narrower than split conformal on log prices. On raw dollar prices it is 13 % narrower for the typical (median) house. Conditional coverage is uneven: 83.7 % for cheap houses.
- **Robustness (later windows, stale calibration from 2006–07):** coverage erodes with time (96.8 % → 89.1 % by 2009 H2, slightly below target), even though the early calibration was conservative (+18 % width) and the price shift was mild. On random splits, CQR averages 90.8 %, so the guarantee holds where its assumption holds.

## 8. Live reproduction (if asked)
```bash
pip install -r requirements.txt
python scripts/run_all.py   # data + checksum → 10 tests → main (~1 min) → CQR (~4 min)
# or step by step:
python scripts/download_data.py
python -m pytest -q
python src/run_main.py      # → results/summary_main.json, figures 01–05
python src/run_cqr.py       # → results/summary_cqr.json, figures 06–07
```
Show in code:
- `time_split()` and `expanding_folds()` in `src/common.py`;
- the `Pipeline`s in `make_models()`;
- `fit_intervals()` and `conformal_q()` in `src/cqr.py`;
- a test in `tests/test_project.py`, e.g. `test_validation_windows_only_train_on_the_past`.

## Prepared answers
- **Why not a random split?** The tool prices *future* sales, and prices drift. A random split would train on sales after the ones being tested.
- **Why RMSE of log price?** Errors in prices are relative; it is the competition metric; it is not dominated by a few mansions.
- **Main trade-off of the chosen model?** GBM depth 3 is accurate and stable but cannot extrapolate. That is safer than Ridge, which extrapolated one mansion to $1.6M, but it would under-price a genuinely new luxury segment.
- **Why is the test score better than validation?** More training data (1,285 vs ≤ 1,110 sales) and fewer non-standard sales in 2010 (12 % vs 18 %). Within normal window-to-window variation.
- **Where does leakage hide in this project?** Future sales in training (prevented by the time split); imputers fitted on all data (prevented by pipelines); calibration on test data (the calibration set is inside the training window).
- **What would you do next?** Recalibrate intervals on recent sales; group-conditional (Mondrian) conformal per price band; flag non-standard sales.
