"""Tahap 05 — Model baseline (Dummy Median, Ridge Regression, dan LightGBM default).

Jalankan dari root proyek:  python src/05_baseline.py
Masukan  : data/processed/train.csv, test.csv
Keluaran :
  results/baseline_cv.csv
  results/baseline_test.csv
  models/baseline_lgbm.joblib
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common import load_config, p
from modeling import compute_metrics, evaluate_on_test, fit_full_lgbm, run_cv_lgbm, save_bundle
from preprocess import TARGET, drop_invalid_rows, from_config, inverse_target, transform_target


def run_cv_sklearn_baseline(train_df: pd.DataFrame, cfg: dict, kind: str) -> dict[str, float]:
    """CV 5-fold untuk pembanding sederhana (Dummy Median atau Ridge Regression)."""
    folds = sorted(train_df["fold"].unique())
    oof_true, oof_pred = [], []
    for f in folds:
        tr_fold = train_df[train_df["fold"] != f]
        va_fold = drop_invalid_rows(train_df[train_df["fold"] == f])
        pp = from_config(cfg)
        X_tr, y_tr_log, _ = pp.fit_transform_train(tr_fold)
        X_va = pp.transform(va_fold)

        if kind == "dummy_median":
            est = DummyRegressor(strategy="median")
            est.fit(X_tr, y_tr_log)
            pred_log = est.predict(X_va)
        elif kind == "ridge":
            num_cols = [c for c in pp.feature_names_ if c not in pp.categorical_features_]
            cat_cols = pp.categorical_features_
            # LightGBM native NaN pada NJOP diisi median fold-train khusus untuk Ridge
            med_njop = X_tr[num_cols].median()
            X_tr_r = X_tr.copy()
            X_va_r = X_va.copy()
            X_tr_r[num_cols] = np.log1p(X_tr_r[num_cols].fillna(med_njop).clip(lower=0))
            X_va_r[num_cols] = np.log1p(X_va_r[num_cols].fillna(med_njop).clip(lower=0))
            ct = ColumnTransformer([
                ("num", StandardScaler(), num_cols),
                ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ])
            est = Ridge(alpha=1.0)
            est.fit(ct.fit_transform(X_tr_r), y_tr_log)
            pred_log = est.predict(ct.transform(X_va_r))
        else:
            raise ValueError(f"Unknown baseline kind: {kind}")

        oof_true.append(va_fold[TARGET].to_numpy(dtype=float))
        oof_pred.append(np.maximum(inverse_target(pred_log), 0.0))

    return compute_metrics(np.concatenate(oof_true), np.concatenate(oof_pred))


def fit_eval_sklearn_test(train_df: pd.DataFrame, test_df: pd.DataFrame, cfg: dict, kind: str) -> dict[str, float]:
    pp = from_config(cfg)
    X_tr, y_tr_log, _ = pp.fit_transform_train(train_df)
    te = drop_invalid_rows(test_df)
    X_va = pp.transform(te)
    if kind == "dummy_median":
        est = DummyRegressor(strategy="median").fit(X_tr, y_tr_log)
        pred_log = est.predict(X_va)
    else:
        num_cols = [c for c in pp.feature_names_ if c not in pp.categorical_features_]
        cat_cols = pp.categorical_features_
        med_njop = X_tr[num_cols].median()
        X_tr_r = X_tr.copy()
        X_va_r = X_va.copy()
        X_tr_r[num_cols] = np.log1p(X_tr_r[num_cols].fillna(med_njop).clip(lower=0))
        X_va_r[num_cols] = np.log1p(X_va_r[num_cols].fillna(med_njop).clip(lower=0))
        ct = ColumnTransformer([
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ])
        est = Ridge(alpha=1.0).fit(ct.fit_transform(X_tr_r), y_tr_log)
        pred_log = est.predict(ct.transform(X_va_r))
    return compute_metrics(te[TARGET].to_numpy(dtype=float), np.maximum(inverse_target(pred_log), 0.0))


def main():
    cfg = load_config()
    pdir, mdir, rdir = cfg["paths"]["processed_dir"], cfg["paths"]["models_dir"], cfg["paths"]["results_dir"]
    seed = int(cfg["split"]["seed"])

    train_df = pd.read_csv(p(f"{pdir}/train.csv"))
    test_df = pd.read_csv(p(f"{pdir}/test.csv"))

    print("== Tahap 05: Evaluasi Baseline (5-Fold CV & Test) ==")
    cv_rows = []
    test_rows = []

    for kind, label in [("dummy_median", "Dummy (Median)"), ("ridge", "Ridge Regression")]:
        m_cv = run_cv_sklearn_baseline(train_df, cfg, kind)
        m_te = fit_eval_sklearn_test(train_df, test_df, cfg, kind)
        cv_rows.append({"model": label, **m_cv})
        test_rows.append({"model": label, **m_te})
        print(f"  {label:24s} | CV RMSE=Rp {m_cv['rmse_rp']/1e6:,.1f} jt | Test R2={m_te['r2_rp']:.4f} | Test MAPE={m_te['mape_pct']:.2f}%")

    # Baseline LightGBM (hyperparameter default)
    lgb_default_params: dict = {}
    cv_summary, fold_df, _ = run_cv_lgbm(train_df, cfg, lgb_default_params, seed=seed, early_stopping_rounds=None)
    pp, model = fit_full_lgbm(train_df, cfg, lgb_default_params, seed=seed)
    te_metrics, _ = evaluate_on_test(pp, model, test_df)

    cv_rows.append({"model": "LightGBM Default", **cv_summary})
    test_rows.append({"model": "LightGBM Default", **te_metrics})

    print(f"  {'LightGBM Default':24s} | CV RMSE=Rp {cv_summary['rmse_rp']/1e6:,.1f} jt | Test R2={te_metrics['r2_rp']:.4f} | Test MAPE={te_metrics['mape_pct']:.2f}%")

    pd.DataFrame(cv_rows).to_csv(p(f"{rdir}/baseline_cv.csv"), index=False)
    fold_df.to_csv(p(f"{rdir}/baseline_lgbm_folds.csv"), index=False)
    pd.DataFrame(test_rows).to_csv(p(f"{rdir}/baseline_test.csv"), index=False)

    save_bundle(p(f"{mdir}/baseline_lgbm.joblib"), pp, model, {
        "model_name": "LightGBM Default",
        "seed": seed,
        "params": lgb_default_params,
        "cv_metrics": cv_summary,
        "test_metrics": te_metrics,
    })
    print(f"\nTersimpan: {rdir}/baseline_cv.csv, {rdir}/baseline_test.csv, {mdir}/baseline_lgbm.joblib")


if __name__ == "__main__":
    main()
