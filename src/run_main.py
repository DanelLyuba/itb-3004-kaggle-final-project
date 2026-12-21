"""Main experiment: EDA, time split, baselines vs trained models on expanding windows,
final held-out test on 2010 sales, error analysis by group.

Run from the repository root:  python src/run_main.py
"""
import json

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance

import common as K
from common import C, INK, plt

df = K.add_features(K.load_raw())
feats, num, cat = K.feature_lists(df)
dev, test = K.time_split(df)
folds = K.expanding_folds(dev)
summary = {"seed": K.SEED, "n_rows": len(df), "n_features": len(feats),
           "n_numeric": len(num), "n_categorical": len(cat)}

# ------------------------------------------------------------------ EDA
miss = df[feats].isna().sum()
miss = miss[miss > 0].sort_values(ascending=False)
summary["eda"] = {
    "missing_by_column": miss.to_dict(),
    "price": df.SalePrice.describe().round(0).to_dict(),
    "skew_price": round(float(df.SalePrice.skew()), 2),
    "skew_log_price": round(float(df.logPrice.skew()), 2),
    "median_price_by_year": df.groupby("YrSold").SalePrice.median().to_dict(),
    "sales_per_window": df.groupby("Window").size().to_dict(),
    "sale_condition_counts": df.SaleCondition.value_counts().to_dict(),
    "huge_houses_over_4000sqft": df.loc[df.GrLivArea > 4000, ["Id", "GrLivArea", "SalePrice", "YrSold", "SaleCondition"]].to_dict("records"),
}
pd.DataFrame({"missing": miss, "share": (miss / len(df)).round(3)}).to_csv(K.RES / "eda_missing.csv")

fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.0), gridspec_kw={"width_ratios": [1, 1, 1.6]})
axes[0].hist(df.SalePrice / 1000, bins=40, color=C[0], edgecolor="white", linewidth=0.5)
axes[0].set_xlabel("Sale price, $k"); axes[0].set_ylabel("Houses")
axes[0].set_title(f"Price: skew {summary['eda']['skew_price']}")
axes[1].hist(df.logPrice, bins=40, color=C[0], edgecolor="white", linewidth=0.5)
axes[1].set_xlabel("log(sale price)"); axes[1].set_title(f"log price: skew {summary['eda']['skew_log_price']}")
w = df.groupby("Window").SalePrice.agg(["median", lambda s: s.quantile(.25), lambda s: s.quantile(.75), "size"])
w.columns = ["med", "q1", "q3", "n"]
x = np.arange(len(w))
cols = [C[2] if k in K.TEST_WINDOWS else (C[1] if k in K.CV_WINDOWS else C[0]) for k in w.index]
axes[2].vlines(x, w.q1 / 1000, w.q3 / 1000, color=cols, lw=6, alpha=0.35)
axes[2].scatter(x, w.med / 1000, color=cols, s=28, zorder=3)
axes[2].set_xticks(x); axes[2].set_xticklabels([f"{k[2:]}\n{n}" for k, n in zip(w.index, w.n)], fontsize=6.5)
axes[2].set_xlabel("Half-year (YYHn) and number of sales")
axes[2].set_ylabel("Median & IQR price, $k")
axes[2].set_title("Sales over time and the time split")
for col, lab in [(C[0], "train only"), (C[1], "validation windows"), (C[2], "test (2010)")]:
    axes[2].scatter([], [], color=col, s=20, label=lab)
axes[2].legend(fontsize=7, loc="lower left")
fig.tight_layout(); fig.savefig(K.FIG / "01_eda_price_and_time.png"); plt.close(fig)

# ------------------------------------------------------------------ expanding-window CV
models = K.make_models(num, cat)
rows = []
for name, (est, target) in models.items():
    for w_name, tr, va in folds:
        p = K.fit_predict_log(clone(est), target, dev.loc[tr, feats], dev.loc[tr], dev.loc[va, feats])
        y = dev.loc[va, "logPrice"]
        rows.append({"model": name, "window": w_name, "n_train": len(tr), "n_val": len(va),
                     "RMSE_log": K.rmse(y, p),
                     "MAE_usd": float(np.mean(np.abs(np.exp(p) - np.exp(y))))})
cv = pd.DataFrame(rows)
cv.round(5).to_csv(K.RES / "cv_windows.csv", index=False)
cv_sum = cv.groupby("model", sort=False).agg(mean_RMSE_log=("RMSE_log", "mean"), std=("RMSE_log", "std"),
                                             min=("RMSE_log", "min"), max=("RMSE_log", "max"),
                                             mean_MAE_usd=("MAE_usd", "mean")).round(4)
cv_sum.to_csv(K.RES / "cv_summary.csv")
print(cv_sum)

trained = cv_sum.drop(index=[m for m in cv_sum.index if m.startswith("Baseline")])
final_name = trained.mean_RMSE_log.idxmin()
summary["selected_model"] = final_name
summary["fold_windows"] = [{"window": w, "n_train": len(tr), "n_val": len(va)} for w, tr, va in folds]

piv = cv.pivot(index="model", columns="window", values="RMSE_log").loc[list(models)]
fig, ax = plt.subplots(figsize=(8.6, 3.6))
bw = 0.2
for i, wname in enumerate(K.CV_WINDOWS):
    ax.bar(np.arange(len(piv)) + (i - 1.5) * bw, piv[wname], bw * 0.88, color=C[i], label=f"Validate on {wname}")
ax.set_xticks(range(len(piv)))
ax.set_xticklabels([m.replace(", ", "\n").replace(": ", ":\n").replace("neighbourhood ", "neighbourhood\n").replace("raw-price ", "raw-price\n").replace("log-price ", "log-price\n") for m in piv.index], fontsize=7)
ax.set_ylabel("Validation RMSE of log price")
ax.set_title("Expanding-window validation: score in each 6-month window")
ax.legend(fontsize=7.5, ncol=4, loc="upper right")
fig.tight_layout(); fig.savefig(K.FIG / "02_cv_windows.png"); plt.close(fig)

# ------------------------------------------------------------------ final test (2010)
est, target = models[final_name]
final = clone(est)
test = test.copy()
test["pred_log"] = K.fit_predict_log(final, target, dev[feats], dev, test[feats])
test["pred"] = np.exp(test.pred_log)
test["err_log"] = test.pred_log - test.logPrice
test["abs_err_usd"] = (test.pred - test.SalePrice).abs()
summary["test"] = {"model": final_name, "n": len(test),
                   "RMSE_log": round(K.rmse(test.logPrice, test.pred_log), 4),
                   "MAE_usd": round(float(test.abs_err_usd.mean()), 0),
                   "MedAE_usd": round(float(test.abs_err_usd.median()), 0),
                   "MAPE_pct": round(float((test.abs_err_usd / test.SalePrice).mean() * 100), 2)}
base = {}
for bname in ["Baseline: global median", "Baseline: neighbourhood median"]:
    be, bt = models[bname]
    bp = K.fit_predict_log(clone(be), bt, dev[feats], dev, test[feats])
    base[bname] = {"RMSE_log": round(K.rmse(test.logPrice, bp), 4),
                   "MAE_usd": round(float(np.mean(np.abs(np.exp(bp) - test.SalePrice))), 0)}
summary["test_baselines"] = base
print("TEST", summary["test"], base)

# bootstrap 95% CIs on the test set (2,000 resamples of the 175 houses, seed 42).
# All models are refit on 2006-2009 and scored here only AFTER the selection above; these
# numbers are reported for context and are not used to (re)select a model.
test_preds = {}
for name, (e, t) in models.items():
    test_preds[name] = test["pred_log"].to_numpy() if name == final_name else \
        K.fit_predict_log(clone(e), t, dev[feats], dev, test[feats])
y_true = test["logPrice"].to_numpy()
p_true = test["SalePrice"].to_numpy()
rng_b = np.random.default_rng(K.SEED)
B = rng_b.integers(0, len(test), size=(2000, len(test)))
fin_sq = (test_preds[final_name] - y_true) ** 2
boot_rows = []
for name, p in test_preds.items():
    sq = (p - y_true) ** 2
    ae = np.abs(np.exp(p) - p_true)
    r_b = np.sqrt(sq[B].mean(1))
    d_b = np.sqrt(sq[B].mean(1)) - np.sqrt(fin_sq[B].mean(1))  # paired: this model minus final
    boot_rows.append({"model": name, "selected": name == final_name,
                      "RMSE_log": np.sqrt(sq.mean()), "ci_low": np.percentile(r_b, 2.5),
                      "ci_high": np.percentile(r_b, 97.5), "MAE_usd": ae.mean(),
                      "diff_vs_final": np.sqrt(sq.mean()) - np.sqrt(fin_sq.mean()),
                      "diff_ci_low": np.percentile(d_b, 2.5), "diff_ci_high": np.percentile(d_b, 97.5),
                      "share_boot_final_better": float((d_b > 0).mean())})
boot = pd.DataFrame(boot_rows)
boot.round(4).to_csv(K.RES / "test_all_models_bootstrap.csv", index=False)
summary["test_bootstrap"] = boot.round(4).to_dict("records")
print(boot.round(4))

# error analysis by groups
test["Price band"] = pd.cut(test.SalePrice, [0, 130_000, 200_000, 300_000, 1e9],
                            labels=["<130k", "130-200k", "200-300k", ">300k"])
test["Built"] = pd.cut(test.YearBuilt, [0, 1949, 1999, 3000], labels=["before 1950", "1950-1999", "2000+"])
test["Sale condition"] = test.SaleCondition.where(test.SaleCondition.isin(["Normal", "Partial", "Abnorml"]), "Other")


def grp(col):
    t = test.groupby(col, observed=True).agg(n=("err_log", "size"),
                                              RMSE_log=("err_log", lambda e: float(np.sqrt(np.mean(e ** 2)))),
                                              bias_log=("err_log", "mean"),
                                              MAE_usd=("abs_err_usd", "mean")).reset_index()
    t.insert(0, "grouping", col)
    return t.rename(columns={col: "group"})


gt = pd.concat([grp("Price band"), grp("Built"), grp("Sale condition")], ignore_index=True)
gt.round(4).to_csv(K.RES / "test_errors_by_group.csv", index=False)
print(gt.round(3))

worst = test.reindex(test.err_log.abs().sort_values(ascending=False).index).head(8)
worst[["Id", "Neighborhood", "GrLivArea", "OverallQual", "YearBuilt", "SaleCondition", "SalePrice", "pred", "err_log"]].round(3).to_csv(K.RES / "test_worst.csv", index=False)

fig, ax = plt.subplots(figsize=(4.8, 4.4))
for i, g in enumerate(["Normal", "Partial", "Abnorml", "Other"]):
    s = test[test["Sale condition"] == g]
    ax.scatter(s.SalePrice / 1000, s.pred / 1000, s=16, color=C[i], alpha=0.85, linewidths=0, label=f"{g} (n={len(s)})")
lim = [30, 650]
ax.plot(lim, lim, color="#c2c2c2", lw=1, zorder=0)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("Actual price, $k (log scale)"); ax.set_ylabel("Predicted, $k (log scale)")
ax.set_title(f"2010 test sales: {final_name}")
ax.legend(fontsize=7.5, title="Sale condition", title_fontsize=7.5)
fig.tight_layout(); fig.savefig(K.FIG / "03_test_pred_vs_actual.png"); plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.0), gridspec_kw={"width_ratios": [4, 3, 3]})
for ax, g in zip(axes, ["Price band", "Built", "Sale condition"]):
    t = gt[gt.grouping == g]
    ax.bar(range(len(t)), t.RMSE_log, 0.6, color=C[0])
    for i, (r, n) in enumerate(zip(t.RMSE_log, t.n)):
        ax.text(i, r, f"{r:.3f}\nn={n}", ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_xticks(range(len(t))); ax.set_xticklabels(t.group, fontsize=7.5); ax.set_xlabel(g)
    ax.set_ylim(0, gt.RMSE_log.max() * 1.3)
axes[0].set_ylabel("Test RMSE of log price")
fig.suptitle("Where the final model errs on 2010 sales", fontsize=10, color=INK)
fig.tight_layout(); fig.savefig(K.FIG / "04_test_error_by_group.png"); plt.close(fig)

# permutation importance on the LAST validation window (not the test set)
w_name, tr, va = folds[-1]
m_imp = clone(est)
K.fit_predict_log(m_imp, target, dev.loc[tr, feats], dev.loc[tr], dev.loc[va, feats])
yv = dev.loc[va, "logPrice"] if target == "log" else dev.loc[va, "SalePrice"]
pi = permutation_importance(m_imp, dev.loc[va, feats], yv, n_repeats=10, random_state=K.SEED,
                            scoring="neg_root_mean_squared_error", n_jobs=2)
imp = pd.Series(pi.importances_mean, index=feats).sort_values(ascending=False)
imp.round(5).to_csv(K.RES / "permutation_importance_2009H2.csv", header=["importance"])
top = imp.head(12)[::-1]
fig, ax = plt.subplots(figsize=(5.2, 3.6))
ax.barh(range(len(top)), top.values, 0.65, color=C[0])
ax.set_yticks(range(len(top))); ax.set_yticklabels(top.index, fontsize=7.5)
ax.set_xlabel("Increase in RMSE (log) when shuffled")
ax.set_title("Permutation importance, validation window 2009H2")
fig.tight_layout(); fig.savefig(K.FIG / "05_permutation_importance.png"); plt.close(fig)
summary["top_features"] = imp.head(8).round(4).to_dict()

with open(K.RES / "summary_main.json", "w") as f:
    json.dump(summary, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print("Done.")
