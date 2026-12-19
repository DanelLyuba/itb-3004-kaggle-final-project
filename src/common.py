"""Shared data loading, feature preparation, time split, models and plotting style."""
import hashlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "train.csv"
RES = ROOT / "results"
FIG = ROOT / "figures"
RES.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

# SHA-1 of the original Kaggle train.csv (same file as published by d2l.ai for this competition).
KAGGLE_TRAIN_SHA1 = "585e9cc93e70b39160e7921475f9bcd7d31219ce"

# ------------------------------------------------------------------ data
def load_raw():
    if not DATA.exists():
        raise FileNotFoundError("data/train.csv not found - see 'Reproduction steps' in PROJECT.md")
    sha1 = hashlib.sha1(DATA.read_bytes()).hexdigest()
    if sha1 != KAGGLE_TRAIN_SHA1:
        print(f"WARNING: data/train.csv SHA-1 is {sha1}, expected {KAGGLE_TRAIN_SHA1}. "
              "Numbers may differ from the report.")
    # In this file the string "NA" usually means "feature absent" (no pool, no alley, ...)
    # and "None" means no masonry veneer. Both are read as missing here and handled in the
    # pipelines: categorical -> its own level "None", numeric -> median + missing indicator.
    df = pd.read_csv(DATA)
    assert df.shape == (1460, 81) and df["Id"].is_unique
    return df


def add_features(df):
    """Row-wise features only (no statistics across rows), so they cannot leak."""
    out = df.copy()
    out["MSSubClass"] = "MS" + out["MSSubClass"].astype(str)  # a dwelling-type code, not a number
    out["HouseAge"] = out["YrSold"] - out["YearBuilt"]
    out["YearsSinceRemod"] = out["YrSold"] - out["YearRemodAdd"]
    out["TotalSF"] = out["TotalBsmtSF"].fillna(0) + out["1stFlrSF"] + out["2ndFlrSF"]
    out["TotalBath"] = (out["FullBath"] + 0.5 * out["HalfBath"]
                        + out["BsmtFullBath"].fillna(0) + 0.5 * out["BsmtHalfBath"].fillna(0))
    out["SaleTime"] = out["YrSold"] + (out["MoSold"] - 0.5) / 12  # used for ordering only
    out["Window"] = out["YrSold"].astype(str) + np.where(out["MoSold"] <= 6, "H1", "H2")
    out["logPrice"] = np.log(out["SalePrice"])
    return out.sort_values(["SaleTime", "Id"]).reset_index(drop=True)


# Columns never used as features: identifier, target, ordering helpers. YrSold is dropped
# because a time split would ask the model to extrapolate to an unseen year; its useful
# content enters through HouseAge / YearsSinceRemod.
DROP = ["Id", "SalePrice", "logPrice", "SaleTime", "Window", "YrSold"]


def feature_lists(df):
    feats = [c for c in df.columns if c not in DROP]
    cat = [c for c in feats if not pd.api.types.is_numeric_dtype(df[c])]
    num = [c for c in feats if c not in cat]
    return feats, num, cat


# ------------------------------------------------------------------ time split
TEST_WINDOWS = ["2010H1", "2010H2"]              # Jan-Jul 2010: untouched test
CV_WINDOWS = ["2008H1", "2008H2", "2009H1", "2009H2"]  # expanding-window validation


def time_split(df):
    test = df[df.Window.isin(TEST_WINDOWS)].reset_index(drop=True)
    dev = df[~df.Window.isin(TEST_WINDOWS)].reset_index(drop=True)
    assert dev.SaleTime.max() < test.SaleTime.min()
    return dev, test


def expanding_folds(dev):
    """Train on every sale before the window, validate on the window (6 months)."""
    folds = []
    for w in CV_WINDOWS:
        va = np.where(dev.Window == w)[0]
        tr = np.where(dev.SaleTime < dev.SaleTime.iloc[va].min())[0]
        folds.append((w, tr, va))
    return folds


# ------------------------------------------------------------------ models
def ohe_prep(num, cat):
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
                          ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="None", keep_empty_features=True)),
                          ("oh", OneHotEncoder(handle_unknown="ignore", min_frequency=5,
                                               sparse_output=False))]), cat),
    ])


def ord_prep(num, cat):
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="None", keep_empty_features=True)),
                          ("ord", OrdinalEncoder(handle_unknown="use_encoded_value",
                                                 unknown_value=-1))]), cat),
    ], verbose_feature_names_out=False)


class NeighborhoodMedian(BaseEstimator, RegressorMixin):
    """Appraiser-style baseline: median log price of the house's neighbourhood in training."""

    def fit(self, X, y):
        s = pd.Series(np.asarray(y), index=X.index)
        self.table_ = s.groupby(X["Neighborhood"]).median()
        self.global_ = float(np.median(y))
        return self

    def predict(self, X):
        return X["Neighborhood"].map(self.table_).fillna(self.global_).to_numpy()


def hgb(num, cat, loss="squared_error", quantile=None, max_depth=None):
    params = dict(learning_rate=0.05, max_iter=500, max_depth=max_depth, min_samples_leaf=20,
                  l2_regularization=1.0, early_stopping=False, random_state=SEED)
    if quantile is not None:
        params.update(loss="quantile", quantile=quantile)
    return Pipeline([("prep", ord_prep(num, cat)),
                     ("model", HistGradientBoostingRegressor(**params))])


def make_models(num, cat):
    """name -> (estimator, target) where target is 'log' or 'raw' (prices in $)."""
    return {
        "Baseline: global median": (Pipeline([("m", DummyRegressor(strategy="median"))]), "log"),
        "Baseline: neighbourhood median": (NeighborhoodMedian(), "log"),
        "Ridge, raw-price target": (Pipeline([("prep", ohe_prep(num, cat)), ("m", Ridge(alpha=10.0))]), "raw"),
        "Ridge, log-price target": (Pipeline([("prep", ohe_prep(num, cat)), ("m", Ridge(alpha=10.0))]), "log"),
        "GBM, raw-price target": (hgb(num, cat), "raw"),
        "GBM, log-price target": (hgb(num, cat), "log"),
        "GBM, log target, depth 3": (hgb(num, cat, max_depth=3), "log"),
        "Random forest, log target": (Pipeline([("prep", ord_prep(num, cat)),
                                                ("m", RandomForestRegressor(n_estimators=300, max_features=0.33,
                                                                            min_samples_leaf=2, random_state=SEED,
                                                                            n_jobs=2))]), "log"),
    }


def fit_predict_log(est, target, X_tr, df_tr, X_te):
    """Fit on the chosen target scale, always return predictions of log(price)."""
    y = df_tr["logPrice"] if target == "log" else df_tr["SalePrice"]
    p = est.fit(X_tr, y).predict(X_te)
    return p if target == "log" else np.log(np.clip(p, 10_000, None))


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


# ------------------------------------------------------------------ plotting
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({
    "figure.dpi": 130, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 9, "axes.titlesize": 10,
    "axes.titlecolor": INK, "legend.frameon": False,
})
