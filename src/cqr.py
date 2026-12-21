"""Conformalized Quantile Regression (Romano, Patterson & Candes, 2019) and the comparison arms.

Kept in its own module so the method can be unit-tested (tests/test_project.py) and reused
by src/run_cqr.py.
"""
import numpy as np
from sklearn.base import clone

import common as K


def conformal_q(scores, alpha):
    """Finite-sample corrected (1 - alpha) quantile of conformity scores: level ceil((n+1)(1-alpha))/n."""
    scores = np.sort(np.asarray(scores, dtype=float))
    n = len(scores)
    # k-th smallest score with k = ceil((n+1)(1-alpha)). The small epsilon guards against
    # floating-point error (e.g. 20 * 0.9 = 18.000000000000004 would otherwise give k = 19).
    k = int(np.ceil((n + 1) * (1 - alpha) - 1e-9))
    if k > n:  # too few calibration points for this alpha: the interval must be infinite
        return float("inf")
    return float(scores[k - 1])


def split_proper_calibration(train, cal_share, rng=None):
    """Time-ordered split by default: the LATEST cal_share of the training window calibrates.
    With rng, a random split (used only for the exchangeable control)."""
    n = len(train)
    n_cal = int(round(cal_share * n))
    if rng is None:
        return train.iloc[: n - n_cal], train.iloc[n - n_cal:]
    idx = rng.permutation(n)
    return train.iloc[idx[n_cal:]], train.iloc[idx[:n_cal]]


def fit_intervals(train, feats, num, cat, alpha, cal_share, rng=None, target="logPrice"):
    """Fit all four interval methods on one training window. Returns predict(X) -> {method: (lo, hi)}."""
    qlo = K.hgb(num, cat, quantile=alpha / 2, max_depth=3)
    qhi = K.hgb(num, cat, quantile=1 - alpha / 2, max_depth=3)
    point = K.hgb(num, cat, max_depth=3)  # = the selected point model

    proper, cal = split_proper_calibration(train, cal_share, rng)
    Xf, yf = train[feats], train[target]
    Xp, yp = proper[feats], proper[target]
    Xc, yc = cal[feats], cal[target]

    lo_full, hi_full = clone(qlo).fit(Xf, yf), clone(qhi).fit(Xf, yf)
    lo_p, hi_p = clone(qlo).fit(Xp, yp), clone(qhi).fit(Xp, yp)
    pt = clone(point).fit(Xp, yp)

    lo_c, hi_c = lo_p.predict(Xc), hi_p.predict(Xc)
    q_cqr = conformal_q(np.maximum(lo_c - yc, yc - hi_c), alpha)  # CQR conformity score
    q_sc = conformal_q(np.abs(yc - pt.predict(Xc)), alpha)        # absolute-residual score

    def predict(X):
        lp, hp = lo_p.predict(X), hi_p.predict(X)
        m = pt.predict(X)
        return {"QR-full": (lo_full.predict(X), hi_full.predict(X)),
                "QR-proper": (lp, hp),
                "CQR": (lp - q_cqr, hp + q_cqr),
                "SC": (m - q_sc, m + q_sc)}

    predict.info = {"n_proper": len(proper), "n_cal": len(cal), "q_cqr": q_cqr, "q_sc": q_sc,
                    "cal_ids": cal["Id"].tolist() if "Id" in cal else None}
    return predict
