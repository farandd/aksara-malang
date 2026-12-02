"""Utilitas pemodelan, metrik evaluasi, dan cross-validation anti-leakage."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from preprocess import HousePreprocessor, TARGET, drop_invalid_rows, from_config, inverse_target, transform_target


def compute_metrics(y_true_rp: np.ndarray, y_pred_rp: np.ndarray) -> dict[str, float]:
    """Hitung metrik regresi pada skala Rupiah asli dan skala log1p."""
    y_true = np.asarray(y_true_rp, dtype=float)
    y_pred = np.maximum(np.asarray(y_pred_rp, dtype=float), 0.0)
    mask = y_true > 0
    ape = np.abs(y_true[mask] - y_pred[mask]) / y_true[mask] * 100.0 if mask.any() else np.array([float("nan")])
    mape = float(np.mean(ape))
    med_ape = float(np.median(ape))
    bias_rp = float(np.mean(y_pred - y_true))

    y_true_log = np.log1p(np.maximum(y_true, 0.0))
    y_pred_log = np.log1p(y_pred)

    return {
        "rmse_rp": float(root_mean_squared_error(y_true, y_pred)),
        "mae_rp": float(mean_absolute_error(y_true, y_pred)),
        "mape_pct": mape,
        "median_ape_pct": med_ape,
        "bias_rp": bias_rp,
        "r2_rp": float(r2_score(y_true, y_pred)),
        "rmse_log": float(root_mean_squared_error(y_true_log, y_pred_log)),
        "r2_log": float(r2_score(y_true_log, y_pred_log)),
    }


def make_lgbm(params: dict[str, Any], seed: int = 42, n_jobs: int = -1) -> lgb.LGBMRegressor:
    """Bangun LGBMRegressor dengan parameter default yang bersih dan deterministik."""
    base = {
        "objective": "regression",
        "metric": "rmse",
        "random_state": seed,
        "n_jobs": n_jobs,
        "verbose": -1,
        "deterministic": True,
    }
    base.update(params)
    return lgb.LGBMRegressor(**base)


def run_cv_lgbm(
    train_df: pd.DataFrame,
    cfg: dict,
    lgb_params: dict[str, Any],
    seed: int = 42,
    use_njop: bool = True,
    early_stopping_rounds: int | None = 50,
    cat_cols: list[str] | None = None,
    n_jobs: int = 1,
    iqr_mode: str | None = None,
) -> tuple[dict[str, float], pd.DataFrame, pd.DataFrame]:
    """Jalankan K-fold CV menggunakan kolom `fold` yang terkunci.

    Di setiap fold, HousePreprocessor di-fit HANYA pada fold latih (termasuk batas IQR),
    lalu di-transform ke fold validasi (tanpa pembuangan outlier di validasi).
    """
    folds = sorted(train_df["fold"].unique())
    oof_parts: list[pd.DataFrame] = []
    fold_rows: list[dict[str, Any]] = []
    pp_kw: dict[str, Any] = {"use_njop": use_njop}
    if cat_cols is not None:
        pp_kw["cat_cols"] = cat_cols
    if iqr_mode is not None:
        pp_kw["iqr_mode"] = iqr_mode

    for f in folds:
        tr_fold = train_df[train_df["fold"] != f]
        va_fold = drop_invalid_rows(train_df[train_df["fold"] == f])

        pp = from_config(cfg, **pp_kw)
        X_tr, y_tr_log, _ = pp.fit_transform_train(tr_fold)
        X_va = pp.transform(va_fold)
        y_va_log = transform_target(va_fold[TARGET])

        model = make_lgbm(lgb_params, seed=seed, n_jobs=n_jobs)
        fit_kw: dict[str, Any] = {"categorical_feature": pp.categorical_features_}
        if early_stopping_rounds is not None:
            fit_kw["eval_X"] = X_va
            fit_kw["eval_y"] = y_va_log
            fit_kw["callbacks"] = [lgb.early_stopping(early_stopping_rounds, verbose=False)]

        model.fit(X_tr, y_tr_log, **fit_kw)
        pred_log = model.predict(X_va)
        pred_rp = np.maximum(inverse_target(pred_log), 0.0)
        y_true_rp = va_fold[TARGET].to_numpy(dtype=float)

        m = compute_metrics(y_true_rp, pred_rp)
        best_iter = int(getattr(model, "best_iteration_", 0) or model.n_estimators)
        fold_rows.append({"fold": int(f), "n_train": len(X_tr), "n_val": len(X_va), "best_iter": best_iter, **m})

        part = pd.DataFrame({
            "id_listing": va_fold["id_listing"].to_numpy(),
            "fold": int(f),
            "y_true": y_true_rp,
            "y_pred": pred_rp,
        })
        oof_parts.append(part)

    oof_df = pd.concat(oof_parts, ignore_index=True)
    fold_df = pd.DataFrame(fold_rows)
    oof_metrics = compute_metrics(oof_df["y_true"].to_numpy(), oof_df["y_pred"].to_numpy())
    summary = {
        **oof_metrics,
        "mean_fold_rmse_rp": float(fold_df["rmse_rp"].mean()),
        "std_fold_rmse_rp": float(fold_df["rmse_rp"].std(ddof=1)),
        "mean_fold_rmse_log": float(fold_df["rmse_log"].mean()),
        "std_fold_rmse_log": float(fold_df["rmse_log"].std(ddof=1)),
        "mean_best_iter": int(round(fold_df["best_iter"].mean())),
    }
    return summary, fold_df, oof_df


def fit_full_lgbm(
    train_df: pd.DataFrame,
    cfg: dict,
    lgb_params: dict[str, Any],
    seed: int = 42,
    use_njop: bool = True,
    n_estimators_override: int | None = None,
    cat_cols: list[str] | None = None,
    n_jobs: int = 1,
    iqr_mode: str | None = None,
) -> tuple[HousePreprocessor, lgb.LGBMRegressor]:
    """Fit preprocessor + LightGBM pada seluruh data latih."""
    pp_kw: dict[str, Any] = {"use_njop": use_njop}
    if cat_cols is not None:
        pp_kw["cat_cols"] = cat_cols
    if iqr_mode is not None:
        pp_kw["iqr_mode"] = iqr_mode
    pp = from_config(cfg, **pp_kw)
    X_tr, y_tr_log, _ = pp.fit_transform_train(train_df)
    params = dict(lgb_params)
    if n_estimators_override is not None:
        params["n_estimators"] = max(1, int(n_estimators_override))
    model = make_lgbm(params, seed=seed, n_jobs=n_jobs)
    model.fit(X_tr, y_tr_log, categorical_feature=pp.categorical_features_)
    return pp, model


def evaluate_on_test(
    pp: HousePreprocessor,
    model: lgb.LGBMRegressor,
    test_df: pd.DataFrame,
) -> tuple[dict[str, float], pd.DataFrame]:
    """Evaluasi model pada data uji tanpa membuang outlier."""
    te = drop_invalid_rows(test_df)
    X_te = pp.transform(te)
    pred_rp = np.maximum(inverse_target(model.predict(X_te)), 0.0)
    y_true_rp = te[TARGET].to_numpy(dtype=float)
    metrics = compute_metrics(y_true_rp, pred_rp)
    pred_df = te[["id_listing", "kecamatan", "kelurahan", "luas_tanah_m2", "luas_bangunan_m2", TARGET]].copy()
    pred_df["y_true"] = y_true_rp
    pred_df["y_pred"] = pred_rp
    pred_df["residual"] = pred_df["y_pred"] - pred_df["y_true"]
    pred_df["abs_error"] = pred_df["residual"].abs()
    pred_df["ape_pct"] = 100.0 * pred_df["abs_error"] / pred_df["y_true"]
    return metrics, pred_df


def save_bundle(path: str | Path, pp: HousePreprocessor, model: lgb.LGBMRegressor, meta: dict[str, Any]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"preprocessor": pp, "model": model, "meta": meta}, path)


def load_bundle(path: str | Path) -> dict[str, Any]:
    return joblib.load(path)
