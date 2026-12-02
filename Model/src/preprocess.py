"""Preprocessing berstandar scikit-learn untuk data listing rumah Kota Malang.

Semua statistik dipelajari HANYA dari data latih lewat `fit(train)`, lalu diterapkan ke data
mana pun lewat `transform(df)` — termasuk data uji dan input aplikasi web (tanpa kolom target).

Urutan (proposal §3.1.3):
  1. buang baris target kosong (fit)          4. outlier IQR — hanya untuk data latih
  2. missing numerik: <5% median,             5. target log1p / balik expm1
     5–30% KNNImputer(k=5), >30% kolom dibuang 6. label encoding kecamatan & kelurahan
  3. missing kategorikal: modus / "Tidak Diketahui"   (kategori baru -> NaN)

Atribut hasil fit yang bisa diinspeksi:
  missing_rate_, num_strategy_, kept_columns_, median_, knn_, knn_scaler_, cat_fill_,
  iqr_bounds_, label_maps_, njop_lookup_, feature_names_, categorical_features_
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler

TARGET = "harga"
NUM_COLS = ["luas_tanah_m2", "luas_bangunan_m2", "jumlah_kamar_tidur", "jumlah_kamar_mandi", "jumlah_lantai"]
NJOP_COLS = ["njop_bumi_m2", "njop_bangunan_m2"]
CAT_COLS = ["kecamatan", "kelurahan"]
IQR_COLS = ["harga", "luas_tanah_m2", "luas_bangunan_m2"]
UNKNOWN = "Tidak Diketahui"


# ---------------------------------------------------------------------
# Fungsi bantu
# ---------------------------------------------------------------------
def iqr_bounds(s: pd.Series, k: float = 1.5, mode: str = "raw") -> tuple[float, float]:
    """Batas IQR (Q1 − k·IQR, Q3 + k·IQR). mode='log' menghitung batas pada log1p(s)
    lalu dikembalikan ke skala asli (cocok untuk data right-skewed)."""
    s = pd.Series(s).dropna().astype(float)
    if mode == "log":
        s = np.log1p(s)
    q1, q3 = s.quantile([0.25, 0.75])
    lo, hi = q1 - k * (q3 - q1), q3 + k * (q3 - q1)
    if mode == "log":
        lo, hi = np.expm1(lo), np.expm1(hi)
    return float(lo), float(hi)


def drop_invalid_rows(df: pd.DataFrame, require_target: bool = True) -> pd.DataFrame:
    """Satu-satunya pembuangan baris yang boleh dikenakan pada data uji: harga/luas ≤ 0 atau kosong."""
    m = (df["luas_tanah_m2"] > 0) & (df["luas_bangunan_m2"] > 0)
    if require_target and TARGET in df:
        m &= df[TARGET] > 0
    return df[m.fillna(False)].copy()


def transform_target(y):
    return np.log1p(np.asarray(y, dtype=float))


def inverse_target(y_log):
    return np.expm1(np.asarray(y_log, dtype=float))


# ---------------------------------------------------------------------
class HousePreprocessor(BaseEstimator, TransformerMixin):
    """Transformer fitur listing rumah. Lihat docstring modul untuk urutan langkah.

    Parameter
    ---------
    use_njop : bool       False untuk analisis ablasi (fitur NJOP dibuang).
    iqr_mode : str        'raw' (skala asli, sesuai teks proposal), 'log', atau 'none'.
    iqr_cols : list[str]  kolom yang dikenai aturan IQR (hanya data latih).
    """

    def __init__(self, num_cols=None, njop_cols=None, cat_cols=None, use_njop: bool = True,
                 median_max: float = 0.05, knn_max: float = 0.30, knn_k: int = 5,
                 cat_mode_max: float = 0.05, iqr_cols=None, iqr_mode: str = "log", iqr_k: float = 1.5):
        self.num_cols = num_cols
        self.njop_cols = njop_cols
        self.cat_cols = cat_cols
        self.use_njop = use_njop
        self.median_max = median_max
        self.knn_max = knn_max
        self.knn_k = knn_k
        self.cat_mode_max = cat_mode_max
        self.iqr_cols = iqr_cols
        self.iqr_mode = iqr_mode
        self.iqr_k = iqr_k

    # ---------- fit ----------
    def fit(self, X: pd.DataFrame, y=None):
        num = list(NUM_COLS if self.num_cols is None else self.num_cols)
        cats = list(CAT_COLS if self.cat_cols is None else self.cat_cols)
        njop = list(NJOP_COLS if self.njop_cols is None else self.njop_cols) if self.use_njop else []
        df = X.copy()
        if TARGET in df:
            df = df[df[TARGET].notna()]                            # langkah 1

        # langkah 2: strategi missing numerik berdasar proporsi di data latih
        self.missing_rate_ = df[num].isna().mean().to_dict()
        self.num_strategy_ = {}
        for c, r in self.missing_rate_.items():
            self.num_strategy_[c] = ("median" if r < self.median_max else
                                     "knn" if r <= self.knn_max else "drop")
        kept_num = [c for c in num if self.num_strategy_[c] != "drop"]
        self.median_ = {c: float(df[c].median()) for c in kept_num if self.num_strategy_[c] == "median"}
        self.knn_cols_ = [c for c in kept_num if self.num_strategy_[c] == "knn"]
        self.knn_, self.knn_scaler_ = None, None
        if self.knn_cols_:
            base = df[kept_num].fillna(self.median_)                 # kolom median diisi dulu
            self.knn_scaler_ = StandardScaler().fit(base)
            self.knn_ = KNNImputer(n_neighbors=self.knn_k).fit(self.knn_scaler_.transform(base))

        # langkah 3: missing kategorikal
        self.cat_fill_ = {}
        for c in cats:
            r = df[c].isna().mean()
            self.cat_fill_[c] = df[c].mode().iat[0] if r < self.cat_mode_max else UNKNOWN

        # langkah 6: label encoding (mapping dari data latih)
        self.label_maps_ = {}
        for c in cats:
            vals = sorted(df[c].fillna(self.cat_fill_[c]).astype(str).unique())
            self.label_maps_[c] = {v: i for i, v in enumerate(vals)}

        # NJOP: nilai eksternal per kelurahan; disimpan agar aplikasi cukup mengirim kelurahan.
        # Kelurahan tanpa NJOP (Kotalama) dibiarkan NaN -> ditangani native oleh LightGBM (D7).
        self.njop_lookup_ = (df.groupby("kelurahan")[njop].first().to_dict("index") if njop else {})

        # langkah 4: batas IQR dihitung setelah imputasi, dari data latih
        imp = self._impute_numeric(df[kept_num])
        tmp = pd.concat([imp, df[[TARGET]]], axis=1) if TARGET in df else imp
        self.iqr_bounds_ = {}
        if self.iqr_mode != "none":
            for c in (self.iqr_cols or IQR_COLS):
                if c in tmp:
                    self.iqr_bounds_[c] = iqr_bounds(tmp[c], k=self.iqr_k, mode=self.iqr_mode)

        self.kept_columns_ = kept_num + njop + cats
        self.dropped_columns_ = [c for c in num if c not in kept_num] + ([] if self.use_njop else list(self.njop_cols or NJOP_COLS))
        self.feature_names_ = list(self.kept_columns_)
        self.categorical_features_ = cats
        self.n_train_fit_ = int(len(df))
        return self

    # ---------- transform ----------
    def _impute_numeric(self, num_df: pd.DataFrame) -> pd.DataFrame:
        out = num_df.astype(float).fillna(self.median_)
        if self.knn_cols_:
            cols = list(out.columns)
            filled = self.knn_scaler_.inverse_transform(self.knn_.transform(self.knn_scaler_.transform(out[cols])))
            filled = pd.DataFrame(filled, index=out.index, columns=cols)
            for c in self.knn_cols_:
                out[c] = out[c].fillna(filled[c])
        return out

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Ubah data mentah (train/test/input aplikasi) menjadi matriks fitur. Tidak membuang baris."""
        df = X.copy()
        kept_num = [c for c in self.kept_columns_ if c in self.num_strategy_]
        njop = [c for c in self.kept_columns_ if c in (self.njop_cols or NJOP_COLS)]
        for c in kept_num:
            if c not in df:
                df[c] = np.nan
        out = self._impute_numeric(df[kept_num])

        for c in njop:                                              # isi NJOP otomatis bila tidak dikirim
            from_lookup = df["kelurahan"].map(lambda k: self.njop_lookup_.get(k, {}).get(c, np.nan))
            out[c] = (df[c].astype(float).fillna(from_lookup) if c in df else from_lookup).astype(float)

        for c in self.categorical_features_:
            v = df[c].fillna(self.cat_fill_[c]).astype(str)
            out[c] = v.map(self.label_maps_[c]).astype(float)       # kategori baru -> NaN
        return out[self.feature_names_]

    # ---------- outlier (khusus data latih) ----------
    def outlier_mask(self, X: pd.DataFrame) -> pd.Series:
        """True = baris dipertahankan. Hanya untuk data LATIH."""
        imp = self._impute_numeric(X[[c for c in self.kept_columns_ if c in self.num_strategy_]])
        keep = pd.Series(True, index=X.index)
        for c, (lo, hi) in self.iqr_bounds_.items():
            s = X[c] if c == TARGET else imp[c]
            keep &= s.between(lo, hi)
        return keep

    def fit_transform_train(self, train: pd.DataFrame):
        """fit pada data latih -> buang outlier IQR (data latih saja) -> (X, y_log, info)."""
        train = drop_invalid_rows(train)
        self.fit(train)
        keep = self.outlier_mask(train)
        tr = train[keep]
        self.n_outlier_removed_ = int((~keep).sum())
        return self.transform(tr), transform_target(tr[TARGET]), tr

    # ---------- simpan/muat ----------
    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path) -> "HousePreprocessor":
        return joblib.load(path)

    def summary(self) -> pd.DataFrame:
        rows = [{"atribut": "kolom_dipakai", "nilai": self.kept_columns_},
                {"atribut": "kolom_dibuang", "nilai": self.dropped_columns_},
                {"atribut": "missing_rate", "nilai": {k: round(v, 4) for k, v in self.missing_rate_.items()}},
                {"atribut": "strategi_numerik", "nilai": self.num_strategy_},
                {"atribut": "median", "nilai": self.median_},
                {"atribut": "kolom_knn", "nilai": self.knn_cols_},
                {"atribut": "isian_kategorikal", "nilai": self.cat_fill_},
                {"atribut": f"batas_iqr ({self.iqr_mode})", "nilai": {k: (round(a), round(b)) for k, (a, b) in self.iqr_bounds_.items()}},
                {"atribut": "jumlah_kategori", "nilai": {k: len(v) for k, v in self.label_maps_.items()}}]
        return pd.DataFrame(rows)


def from_config(cfg: dict, **override) -> HousePreprocessor:
    """Bangun HousePreprocessor dari bagian `preprocess` di config.yaml."""
    params = {**cfg["preprocess"], **override}
    return HousePreprocessor(**params)


if __name__ == "__main__":
    # Ringkasan fit preprocessing pada data latih (untuk laporan); tidak menyentuh data uji
    # selain menghitung jumlah barisnya setelah drop_invalid_rows.
    from common import load_config, p

    cfg = load_config()
    pdir, rdir = cfg["paths"]["processed_dir"], cfg["paths"]["results_dir"]
    train = pd.read_csv(p(f"{pdir}/train.csv"))
    test = pd.read_csv(p(f"{pdir}/test.csv"))
    pp = from_config(cfg)
    X, y, tr_kept = pp.fit_transform_train(train)
    te_valid = drop_invalid_rows(test)
    pd.set_option("display.max_colwidth", 200, "display.width", 200)
    print(pp.summary().to_string(index=False))
    counts = pd.DataFrame([
        {"tahap": "Data latih", "jumlah": len(train)},
        {"tahap": f"Data latih setelah buang outlier IQR ({pp.iqr_mode})", "jumlah": len(X)},
        {"tahap": "  outlier terbuang", "jumlah": pp.n_outlier_removed_},
        {"tahap": "Data uji", "jumlah": len(test)},
        {"tahap": "Data uji setelah buang baris tidak valid (tanpa IQR)", "jumlah": len(te_valid)},
    ])
    print("\n" + counts.to_string(index=False))
    print(f"\nFitur akhir ({len(pp.feature_names_)}): {pp.feature_names_}")
    pp.summary().to_csv(p(f"{rdir}/preprocess_ringkasan.csv"), index=False)
    counts.to_csv(p(f"{rdir}/preprocess_jumlah_data.csv"), index=False)
