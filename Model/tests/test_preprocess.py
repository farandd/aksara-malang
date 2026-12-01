"""Tes preprocessing: statistik hanya dari data latih, data uji tidak memengaruhi fit,
data uji tidak dibuang oleh IQR, round-trip target, dan simpan/muat."""
import numpy as np
import pandas as pd
import pytest

from conftest import ROOT
from preprocess import (HousePreprocessor, drop_invalid_rows, inverse_target, iqr_bounds,
                        transform_target)


@pytest.fixture(scope="module")
def data():
    tr = pd.read_csv(ROOT / "data/processed/train.csv")
    te = pd.read_csv(ROOT / "data/processed/test.csv")
    return tr, te


@pytest.fixture(scope="module")
def fitted(data):
    tr, _ = data
    pp = HousePreprocessor()
    X, y, tr_kept = pp.fit_transform_train(tr)
    return pp, X, y, tr_kept


def test_median_equals_manual_train(data, fitted):
    tr, _ = data
    pp = fitted[0]
    for c, v in pp.median_.items():
        assert v == pytest.approx(tr[c].median())


def test_iqr_bounds_equal_manual(data, fitted):
    tr, _ = data
    pp = fitted[0]
    for c, (lo, hi) in pp.iqr_bounds_.items():
        s = np.log1p(tr[c].fillna(pp.median_.get(c, np.nan))) if pp.iqr_mode == "log" else tr[c]
        q1, q3 = s.quantile([.25, .75])
        exp_lo, exp_hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        if pp.iqr_mode == "log":
            exp_lo, exp_hi = np.expm1(exp_lo), np.expm1(exp_hi)
        assert (lo, hi) == pytest.approx((exp_lo, exp_hi))


def test_label_maps_from_train_only(data, fitted):
    tr, _ = data
    pp = fitted[0]
    for c in ["kecamatan", "kelurahan"]:
        assert set(pp.label_maps_[c]) == set(tr[c].astype(str))


def test_changing_test_does_not_change_fit(data, fitted):
    tr, te = data
    pp = fitted[0]
    te_mod = te.copy()
    te_mod["harga"] *= 100
    te_mod["luas_tanah_m2"] = 1
    te_mod["kelurahan"] = "KelurahanPalsu"
    pp2 = HousePreprocessor().fit(drop_invalid_rows(tr))    # fit ulang tidak melihat test
    pp.transform(te_mod)                                      # transform tidak boleh mengubah atribut
    assert pp2.median_ == pp.median_
    assert pp2.iqr_bounds_ == pp.iqr_bounds_
    assert pp2.label_maps_ == pp.label_maps_


def test_test_rows_not_removed_by_iqr(data, fitted):
    _, te = data
    pp = fitted[0]
    te_valid = drop_invalid_rows(te)
    Xte = pp.transform(te_valid)
    assert len(Xte) == len(te_valid) == len(te)


def test_unknown_category_is_nan(fitted):
    pp = fitted[0]
    row = pd.DataFrame([{"luas_tanah_m2": 100, "luas_bangunan_m2": 80, "jumlah_kamar_tidur": 3,
                         "jumlah_kamar_mandi": 2, "kecamatan": "Lowokwaru", "kelurahan": "TidakAda"}])
    X = pp.transform(row)
    assert np.isnan(X.loc[0, "kelurahan"]) and not np.isnan(X.loc[0, "kecamatan"])


def test_inference_without_target_and_njop(data, fitted):
    _, te = data
    pp = fitted[0]
    cols = ["luas_tanah_m2", "luas_bangunan_m2", "jumlah_kamar_tidur", "jumlah_kamar_mandi", "kecamatan", "kelurahan"]
    a = pp.transform(te[cols].head(50))                       # tanpa harga & NJOP (seperti aplikasi)
    b = pp.transform(te.head(50))
    pd.testing.assert_frame_equal(a, b)


def test_target_roundtrip():
    y = np.array([4e7, 1.25e9, 5e10])
    assert np.allclose(inverse_target(transform_target(y)), y, rtol=1e-12)


def test_iqr_bounds_function():
    s = pd.Series([1, 2, 3, 4, 100])
    lo, hi = iqr_bounds(s)
    assert (lo, hi) == (-1.0, 7.0)


def test_save_load_identical(tmp_path, data, fitted):
    _, te = data
    pp = fitted[0]
    pp.save(tmp_path / "pp.joblib")
    pp2 = HousePreprocessor.load(tmp_path / "pp.joblib")
    pd.testing.assert_frame_equal(pp.transform(te), pp2.transform(te))


def test_ablation_drops_njop(data):
    tr, _ = data
    pp = HousePreprocessor(use_njop=False).fit(drop_invalid_rows(tr))
    assert not {"njop_bumi_m2", "njop_bangunan_m2"} & set(pp.feature_names_)
