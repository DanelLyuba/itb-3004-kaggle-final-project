"""Leakage and correctness checks. Run from the repository root:  python -m pytest -q

Tests marked `needs_data` are skipped if data/train.csv is not downloaded yet.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import common as K  # noqa: E402
import cqr as CQ  # noqa: E402

needs_data = pytest.mark.skipif(not K.DATA.exists(), reason="data/train.csv not downloaded")


@pytest.fixture(scope="module")
def data():
    df = K.add_features(K.load_raw())
    feats, num, cat = K.feature_lists(df)
    dev, test = K.time_split(df)
    return df, feats, num, cat, dev, test


# ------------------------------------------------------------ conformal method (no data needed)
def test_conformal_quantile_uses_finite_sample_correction():
    # n = 9, alpha = 0.1: k = ceil(10 * 0.9) = 9  -> the 9th smallest (largest) score
    assert CQ.conformal_q(np.arange(1, 10), 0.1) == 9
    # n = 19: k = ceil(20 * 0.9) = 18 -> the 18th smallest score, not the maximum
    assert CQ.conformal_q(np.arange(1, 20), 0.1) == 18
    # n = 99: k = ceil(100 * 0.9) = 90
    assert CQ.conformal_q(np.arange(1, 100), 0.1) == 90
    # n = 5 is too small for alpha = 0.1 (k = 6 > n): infinite interval
    assert CQ.conformal_q(np.arange(1, 6), 0.1) == float("inf")


def test_conformal_coverage_on_exchangeable_simulation():
    # The paper's guarantee: with exchangeable data, coverage >= 1 - alpha on average.
    rng = np.random.default_rng(0)
    covers = []
    for _ in range(3000):
        cal = np.abs(rng.standard_normal(60))
        new = abs(rng.standard_normal())
        covers.append(new <= CQ.conformal_q(cal, 0.1))
    assert 0.895 <= np.mean(covers) <= 0.935


def test_calibration_set_is_the_latest_part_of_the_window():
    train = pd.DataFrame({"t": np.arange(100)})
    proper, cal = CQ.split_proper_calibration(train, 0.25)
    assert len(cal) == 25 and proper.t.max() < cal.t.min()


# ------------------------------------------------------------ split and leakage (needs data)
@needs_data
def test_time_split_is_ordered_and_disjoint(data):
    df, feats, num, cat, dev, test = data
    assert (len(dev), len(test)) == (1285, 175)
    assert dev.SaleTime.max() < test.SaleTime.min()
    assert set(dev.Id).isdisjoint(set(test.Id))
    assert set(test.YrSold) == {2010}


@needs_data
def test_validation_windows_only_train_on_the_past(data):
    df, feats, num, cat, dev, test = data
    folds = K.expanding_folds(dev)
    assert [w for w, _, _ in folds] == K.CV_WINDOWS
    for _, tr, va in folds:
        assert dev.SaleTime.iloc[tr].max() < dev.SaleTime.iloc[va].min()
        assert not set(tr) & set(va)


@needs_data
def test_target_id_and_split_columns_are_not_features(data):
    df, feats, num, cat, dev, test = data
    for col in ["SalePrice", "logPrice", "Id", "YrSold", "SaleTime", "Window"]:
        assert col not in feats


@needs_data
def test_engineered_features_are_row_wise(data):
    # Computing features on 5 rows alone must give the same values as on the full table,
    # i.e. no statistic across rows (which could leak test information) is used.
    raw = K.load_raw()
    full = K.add_features(raw).set_index("Id")
    part = K.add_features(raw.sample(5, random_state=1)).set_index("Id")
    cols = ["HouseAge", "YearsSinceRemod", "TotalSF", "TotalBath"]
    pd.testing.assert_frame_equal(part[cols], full.loc[part.index, cols])


@needs_data
def test_imputer_statistics_come_from_training_rows_only(data):
    df, feats, num, cat, dev, test = data
    _, tr, _ = K.expanding_folds(dev)[0]
    train = dev.iloc[tr]
    prep = K.ohe_prep(num, cat).fit(train[feats])
    medians = prep.named_transformers_["num"].named_steps["imp"].statistics_
    expected = train[num].median().to_numpy()
    np.testing.assert_allclose(medians, expected)
    # and they differ from medians over all rows for at least one column (so the check bites)
    assert not np.allclose(medians, df[num].median().to_numpy())


@needs_data
def test_neighbourhood_baseline_learns_from_training_rows_only(data):
    df, feats, num, cat, dev, test = data
    m = K.NeighborhoodMedian().fit(dev[feats], dev["logPrice"])
    expected = dev.groupby("Neighborhood")["logPrice"].median()
    pd.testing.assert_series_equal(m.table_.sort_index(), expected.sort_index(), check_names=False)


@needs_data
def test_cqr_calibration_rows_are_inside_the_training_window(data):
    df, feats, num, cat, dev, test = data
    _, tr, va = K.expanding_folds(dev)[-1]
    train, val = dev.iloc[tr], dev.iloc[va]
    f = CQ.fit_intervals(train, feats, num, cat, alpha=0.1, cal_share=0.25)
    cal_ids = set(f.info["cal_ids"])
    assert cal_ids <= set(train.Id)
    assert cal_ids.isdisjoint(set(val.Id)) and cal_ids.isdisjoint(set(test.Id))
    # calibration rows are the most recent sales of the window
    assert train[train.Id.isin(cal_ids)].SaleTime.min() >= train[~train.Id.isin(cal_ids)].SaleTime.max()
    lo, hi = f(val[feats])["CQR"]
    assert np.all(hi >= lo)
