"""A-level experiment: Conformalized Quantile Regression (Romano, Patterson & Candes, 2019).

Idea adapted: wrap the quantile model of house prices in a conformal calibration step so that
the 90% price interval has valid coverage. Controlled comparison on exactly the same
expanding windows and 2010 test set as the main experiment:
  QR-full   : quantile GBM (5% / 95%) trained on the whole training window   (no idea)
  QR-proper : the same quantile GBM trained on the proper-training part only (no idea, ablation)
  CQR       : QR-proper + conformal correction from the calibration part     (the idea)
  SC        : split conformal around the point model (the paper's main comparison method)
Robustness: (1) stale calibration - fit and calibrate once on 2006-2007 and evaluate on ever
later windows (exchangeability, the paper's key assumption, is broken by time);
(2) control - random (exchangeable) splits, where the paper's guarantee should hold.

Run from the repository root:  python src/run_cqr.py
"""
import json

import numpy as np
import pandas as pd
from sklearn.base import clone

import common as K
from common import C, plt

ALPHA = 0.10
CAL_SHARE = 0.25  # latest 25% of each training window is the calibration set

df = K.add_features(K.load_raw())
feats, num, cat = K.feature_lists(df)
dev, test = K.time_split(df)

QLO = K.hgb(num, cat, quantile=ALPHA / 2, max_depth=3)
QHI = K.hgb(num, cat, quantile=1 - ALPHA / 2, max_depth=3)
POINT = K.hgb(num, cat, max_depth=3)  # = the selected point model


def conformal_q(scores, alpha=ALPHA):
    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))


def fit_intervals(train, cal_share=CAL_SHARE, rng=None, target="logPrice"):
    """Return a function X -> dict of (lo, hi) in log-price for every method.
    train must be sorted by time unless rng is given (random calibration split)."""
    n = len(train)
    n_cal = int(round(cal_share * n))
    if rng is None:
        proper, cal = train.iloc[: n - n_cal], train.iloc[n - n_cal:]
    else:
        idx = rng.permutation(n)
        proper, cal = train.iloc[idx[n_cal:]], train.iloc[idx[:n_cal]]
    Xf, yf = train[feats], train[target]
    Xp, yp = proper[feats], proper[target]
    Xc, yc = cal[feats], cal[target]

    lo_full, hi_full = clone(QLO).fit(Xf, yf), clone(QHI).fit(Xf, yf)
    lo_p, hi_p = clone(QLO).fit(Xp, yp), clone(QHI).fit(Xp, yp)
    pt = clone(POINT).fit(Xp, yp)

    lo_c, hi_c = lo_p.predict(Xc), hi_p.predict(Xc)
    q_cqr = conformal_q(np.maximum(lo_c - yc, yc - hi_c))  # CQR conformity score
    q_sc = conformal_q(np.abs(yc - pt.predict(Xc)))        # absolute-residual score

    def predict(X):
        lp, hp = lo_p.predict(X), hi_p.predict(X)
        m = pt.predict(X)
        return {"QR-full": (lo_full.predict(X), hi_full.predict(X)),
                "QR-proper": (lp, hp),
                "CQR": (lp - q_cqr, hp + q_cqr),
                "SC": (m - q_sc, m + q_sc)}

    predict.info = {"n_proper": len(proper), "n_cal": len(cal), "q_cqr": q_cqr, "q_sc": q_sc}
    return predict


def evaluate(intervals, frame, label, target="logPrice"):
    y = frame[target].to_numpy()
    out = []
    for meth, (lo, hi) in intervals.items():
        lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
        w_usd = np.exp(hi) - np.exp(lo) if target == "logPrice" else hi - lo
        out.append({"eval": label, "method": meth, "n": len(y),
                    "coverage": float(np.mean((y >= lo) & (y <= hi))),
                    "mean_width_usd": float(w_usd.mean()), "median_width_usd": float(np.median(w_usd)),
                    "width_log_sd": float(np.std(np.log(np.exp(hi) / np.exp(lo)) if target == "logPrice"
                                                 else np.log(np.clip(hi, 1, None) / np.clip(lo, 1, None))))})
    return out


summary = {"alpha": ALPHA, "cal_share": CAL_SHARE}

# ------------------------------------------------------------------ main controlled comparison
rows, infos, test_intervals = [], {}, None
for w_name, tr, va in K.expanding_folds(dev):
    f = fit_intervals(dev.iloc[tr])
    infos[w_name] = f.info
    rows += evaluate(f(dev.iloc[va][feats]), dev.iloc[va], w_name)
f = fit_intervals(dev)
infos["test 2010"] = f.info
test_intervals = f(test[feats])
rows += evaluate(test_intervals, test, "test 2010")
main = pd.DataFrame(rows)
main.round(4).to_csv(K.RES / "cqr_main_by_window.csv", index=False)
cv_part = main[main["eval"] != "test 2010"]
main_sum = cv_part.groupby("method", sort=False).agg(mean_coverage=("coverage", "mean"),
                                                     sd_coverage=("coverage", "std"),
                                                     min_coverage=("coverage", "min"),
                                                     mean_width_usd=("mean_width_usd", "mean"),
                                                     width_log_sd=("width_log_sd", "mean"))
test_part = main[main["eval"] == "test 2010"].set_index("method")[["coverage", "mean_width_usd", "median_width_usd", "width_log_sd"]]
main_sum = main_sum.join(test_part.add_prefix("test_"))
main_sum.round(4).to_csv(K.RES / "cqr_main_summary.csv")
summary["main"] = main_sum.round(4).reset_index().to_dict("records")
summary["calibration_info"] = infos
print(main.round(3)); print(main_sum.round(3))

# conditional coverage on test by price band (paper's guarantee is marginal only)
band = pd.cut(test.SalePrice, [0, 130_000, 200_000, 300_000, 1e9], labels=["<130k", "130-200k", "200-300k", ">300k"])
y = test["logPrice"].to_numpy()
cc = []
for meth in ["QR-full", "CQR", "SC"]:
    lo, hi = test_intervals[meth]
    hit = (y >= lo) & (y <= hi)
    w_usd = np.exp(hi) - np.exp(lo)
    for b in band.cat.categories:
        m = (band == b).to_numpy()
        cc.append({"method": meth, "price_band": b, "n": int(m.sum()),
                   "coverage": float(hit[m].mean()), "mean_width_usd": float(w_usd[m].mean())})
cc = pd.DataFrame(cc)
cc.round(4).to_csv(K.RES / "cqr_test_coverage_by_price_band.csv", index=False)
print(cc.round(3))

# ------------------------------------------------------------------ robustness 1: stale calibration
early = dev[dev.YrSold <= 2007].reset_index(drop=True)
f_stale = fit_intervals(early)
later = pd.concat([dev[dev.YrSold >= 2008], test]).reset_index(drop=True)
later["eval"] = later.Window.where(~later.Window.isin(K.TEST_WINDOWS), "2010 (test)")
stale_rows = []
for lab, part in later.groupby("eval", sort=True):
    res = evaluate(f_stale(part[feats]), part, lab)
    stale_rows += [r for r in res if r["method"] in ("QR-full", "CQR", "SC")]
stale = pd.DataFrame(stale_rows)
# the same windows when models are refit and recalibrated every window (from the main run)
fresh = main[main.method.isin(["QR-full", "CQR", "SC"])].copy()
fresh["eval"] = fresh["eval"].replace({"test 2010": "2010 (test)"})
stale["setting"], fresh["setting"] = "stale (fit on 2006-2007 only)", "refit every window"
rob = pd.concat([stale, fresh], ignore_index=True)
rob.round(4).to_csv(K.RES / "cqr_robustness_stale.csv", index=False)
summary["stale_info"] = f_stale.info
summary["stale"] = stale.groupby("method").agg(mean_cov=("coverage", "mean"), min_cov=("coverage", "min")).round(4).to_dict("index")
print(rob.round(3))

# ------------------------------------------------------------------ robustness 2: exchangeable control
ctrl = []
for r in range(20):
    rng = np.random.default_rng(K.SEED + r)
    idx = rng.permutation(len(df))
    n_te = int(0.2 * len(df))
    tr_df, te_df = df.iloc[idx[n_te:]].reset_index(drop=True), df.iloc[idx[:n_te]].reset_index(drop=True)
    f_r = fit_intervals(tr_df, rng=rng)
    for row in evaluate(f_r(te_df[feats]), te_df, f"random split {r}"):
        row["repeat"] = r
        ctrl.append(row)
ctrl = pd.DataFrame(ctrl)
ctrl.round(4).to_csv(K.RES / "cqr_control_random_splits.csv", index=False)
ctrl_sum = ctrl.groupby("method", sort=False).agg(mean_coverage=("coverage", "mean"), sd=("coverage", "std"),
                                                  min=("coverage", "min"), max=("coverage", "max"),
                                                  mean_width_usd=("mean_width_usd", "mean")).round(4)
ctrl_sum.to_csv(K.RES / "cqr_control_summary.csv")
summary["control_random"] = ctrl_sum.reset_index().to_dict("records")
print(ctrl_sum)

# ------------------------------------------------------------------ extra: raw-price scale
# CQR's efficiency advantage comes from heteroscedasticity. On log prices the spread is nearly
# constant; on raw prices it grows with price. Same methods, random (exchangeable) splits.
raw = []
for r in range(20):
    rng = np.random.default_rng(K.SEED + r)
    idx = rng.permutation(len(df))
    n_te = int(0.2 * len(df))
    tr_df, te_df = df.iloc[idx[n_te:]].reset_index(drop=True), df.iloc[idx[:n_te]].reset_index(drop=True)
    for tgt in ["logPrice", "SalePrice"]:
        f_r = fit_intervals(tr_df, rng=np.random.default_rng(K.SEED + 100 + r), target=tgt)
        for row in evaluate(f_r(te_df[feats]), te_df, f"random split {r}", target=tgt):
            row.update(repeat=r, scale="log price" if tgt == "logPrice" else "raw price ($)")
            raw.append(row)
raw = pd.DataFrame(raw)
raw = raw[raw.method.isin(["CQR", "SC"])]
raw.round(4).to_csv(K.RES / "cqr_scale_check_random_splits.csv", index=False)
raw_sum = raw.groupby(["scale", "method"]).agg(mean_coverage=("coverage", "mean"),
                                               mean_width_usd=("mean_width_usd", "mean"),
                                               median_width_usd=("median_width_usd", "mean")).round(4)
raw_sum.to_csv(K.RES / "cqr_scale_check_summary.csv")
summary["scale_check"] = raw_sum.reset_index().to_dict("records")
print(raw_sum)

# ------------------------------------------------------------------ figures
meths = ["QR-full", "QR-proper", "CQR", "SC"]
evals = list(dict.fromkeys(main["eval"]))
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
off = np.linspace(-0.24, 0.24, len(meths))
for i, meth in enumerate(meths):
    s = main[main.method == meth].set_index("eval").loc[evals]
    axes[0].scatter(np.arange(len(evals)) + off[i], s.coverage * 100, s=46, color=C[i], zorder=3,
                    edgecolors="white", linewidths=1.5, label=meth)
    axes[1].bar(np.arange(len(evals)) + off[i], s.mean_width_usd / 1000, 0.14, color=C[i], label=meth)
axes[0].axhline(90, color="#666666", lw=1, ls="--")
axes[0].text(-0.4, 90.8, "target 90%", fontsize=7.5, color="#666666")
axes[0].set_ylim(60, 100); axes[0].set_ylabel("Coverage of 90% interval, %")
axes[1].set_ylabel("Mean interval width, $k")
for ax in axes:
    ax.set_xticks(range(len(evals))); ax.set_xticklabels(evals, fontsize=7.5)
axes[0].set_title("Coverage: same windows, with vs without conformal step")
axes[1].set_title("Price of coverage: interval width")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig(K.FIG / "06_cqr_main.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.4, 3.4))
order = sorted(stale["eval"].unique())
for i, meth in enumerate(["QR-full", "CQR", "SC"]):
    col = C[[0, 2, 3][i]]
    s = stale[stale.method == meth].set_index("eval").loc[order]
    fr = fresh[fresh.method == meth].set_index("eval").reindex(order)
    ax.plot(order, s.coverage * 100, "-o", color=col, lw=2, ms=6, label=f"{meth}, stale (fit on 2006-07)")
    ax.plot(order, fr.coverage * 100, "--", color=col, lw=1.2, alpha=0.8, label=f"{meth}, refit each window")
cm = ctrl_sum.loc["CQR", "mean_coverage"] * 100
ax.axhline(90, color="#666666", lw=1, ls=":")
ax.text(0, 90.5, "target 90%", fontsize=7.5, color="#666666")
ax.set_ylim(50, 100); ax.set_ylabel("Coverage of 90% interval, %")
ax.set_xlabel("Evaluation window (later = further from calibration data)")
ax.set_title(f"Robustness: coverage under time shift (CQR on random splits: {cm:.1f}%)")
ax.legend(fontsize=7, ncol=2, loc="lower left")
fig.tight_layout(); fig.savefig(K.FIG / "07_cqr_robustness_stale.png"); plt.close(fig)

with open(K.RES / "summary_cqr.json", "w") as fh:
    json.dump(summary, fh, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print("Done.")
