"""Tahap 05 — Model baseline (Dummy Median, Ridge alpha=1.0, RidgeCV, dan LightGBM default 5 seed).

Jalankan dari root proyek:  python src/05_baseline.py
Masukan  : data/processed/train.csv, test.csv
Keluaran :
  results/baseline_cv.csv
  results/baseline_test.csv
  results/baseline_lgbm_multiseed.csv
  results/preds_per_seed/dummy_median.csv
  results/preds_per_seed/ridge_alpha1.csv
  results/preds_per_seed/ridge_cv.csv
  results/preds_per_seed/default_seed{s}.csv
  models/baseline_lgbm.joblib
"""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common import load_config, p
from modeling import compute_metrics, evaluate_on_test, fit_full_lgbm, run_cv_lgbm, save_bundle
from preprocess import TARGET, drop_invalid_rows, from_config, inverse_target

RIDGE_ALPHAS = np.logspace(-3, 4, 50)


def _ridge_design_matrices(X_tr: pd.DataFrame, X_va: pd.DataFrame, num_cols: list[str], cat_cols: list[str]):
    med_njop = X_tr[num_cols].median()
    X_tr_r = X_tr.copy()
    X_va_r = X_va.copy()
    X_tr_r[num_cols] = np.log1p(X_tr_r[num_cols].fillna(med_njop).clip(lower=0))
    X_va_r[num_cols] = np.log1p(X_va_r[num_cols].fillna(med_njop).clip(lower=0))
    ct = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])
    return ct.fit_transform(X_tr_r), ct.transform(X_va_r)


def tune_ridge_alpha_on_folds(train_df: pd.DataFrame, cfg: dict) -> tuple[float, dict[str, float]]:
    """Tala alpha Ridge menggunakan 5 lipatan CV stratifikasi yang sama persis dengan LightGBM."""
    folds = sorted(train_df["fold"].unique())
    fold_mats = []
    for f in folds:
        tr_fold = train_df[train_df["fold"] != f]
        va_fold = drop_invalid_rows(train_df[train_df["fold"] == f])
        pp = from_config(cfg)
        X_tr, y_tr_log, _ = pp.fit_transform_train(tr_fold)
        X_va = pp.transform(va_fold)
        num_cols = [c for c in pp.feature_names_ if c not in pp.categorical_features_]
        cat_cols = pp.categorical_features_
        Xt, Xv = _ridge_design_matrices(X_tr, X_va, num_cols, cat_cols)
        fold_mats.append((Xt, y_tr_log, Xv, va_fold[TARGET].to_numpy(dtype=float)))

    best_alpha = 1.0
    best_metrics: dict[str, float] | None = None
    for alpha in RIDGE_ALPHAS:
        oof_true, oof_pred = [], []
        for Xt, y_tr_log, Xv, y_va_rp in fold_mats:
            est = Ridge(alpha=float(alpha)).fit(Xt, y_tr_log)
            oof_true.append(y_va_rp)
            oof_pred.append(np.maximum(inverse_target(est.predict(Xv)), 0.0))
        m = compute_metrics(np.concatenate(oof_true), np.concatenate(oof_pred))
        if best_metrics is None or m["rmse_log"] < best_metrics["rmse_log"]:
            best_metrics = m
            best_alpha = float(alpha)
    assert best_metrics is not None
    return best_alpha, best_metrics


def run_cv_sklearn_baseline(train_df: pd.DataFrame, cfg: dict, kind: str) -> tuple[dict[str, float], float | None]:
    """CV 5-fold untuk pembanding sederhana (Dummy Median, Ridge alpha=1.0, atau RidgeCV)."""
    if kind == "ridge_cv":
        best_alpha, m_cv = tune_ridge_alpha_on_folds(train_df, cfg)
        return m_cv, best_alpha

    folds = sorted(train_df["fold"].unique())
    oof_true, oof_pred = [], []
    for f in folds:
        tr_fold = train_df[train_df["fold"] != f]
        va_fold = drop_invalid_rows(train_df[train_df["fold"] == f])
        pp = from_config(cfg)
        X_tr, y_tr_log, _ = pp.fit_transform_train(tr_fold)
        X_va = pp.transform(va_fold)

        if kind == "dummy_median":
            est = DummyRegressor(strategy="median").fit(X_tr, y_tr_log)
            pred_log = est.predict(X_va)
        elif kind == "ridge":
            num_cols = [c for c in pp.feature_names_ if c not in pp.categorical_features_]
            cat_cols = pp.categorical_features_
            Xt, Xv = _ridge_design_matrices(X_tr, X_va, num_cols, cat_cols)
            est = Ridge(alpha=1.0).fit(Xt, y_tr_log)
            pred_log = est.predict(Xv)
        else:
            raise ValueError(f"Unknown baseline kind: {kind}")

        oof_true.append(va_fold[TARGET].to_numpy(dtype=float))
        oof_pred.append(np.maximum(inverse_target(pred_log), 0.0))

    return compute_metrics(np.concatenate(oof_true), np.concatenate(oof_pred)), (1.0 if kind == "ridge" else None)


def fit_eval_sklearn_test(
    train_df: pd.DataFrame, test_df: pd.DataFrame, cfg: dict, kind: str, alpha_override: float | None = None
) -> tuple[dict[str, float], pd.DataFrame, float | None]:
    pp = from_config(cfg)
    X_tr, y_tr_log, _ = pp.fit_transform_train(train_df)
    te = drop_invalid_rows(test_df)
    X_va = pp.transform(te)
    best_alpha: float | None = None
    if kind == "dummy_median":
        est = DummyRegressor(strategy="median").fit(X_tr, y_tr_log)
        pred_log = est.predict(X_va)
    else:
        num_cols = [c for c in pp.feature_names_ if c not in pp.categorical_features_]
        cat_cols = pp.categorical_features_
        Xt, Xv = _ridge_design_matrices(X_tr, X_va, num_cols, cat_cols)
        best_alpha = float(alpha_override) if alpha_override is not None else 1.0
        est = Ridge(alpha=best_alpha).fit(Xt, y_tr_log)
        pred_log = est.predict(Xv)
    y_true = te[TARGET].to_numpy(dtype=float)
    y_pred = np.maximum(inverse_target(pred_log), 0.0)
    pred_df = pd.DataFrame({"id_listing": te["id_listing"].to_numpy(), "y_true": y_true, "y_pred": y_pred})
    return compute_metrics(y_true, y_pred), pred_df, best_alpha


def main():
    cfg = load_config()
    pdir, mdir, rdir = cfg["paths"]["processed_dir"], cfg["paths"]["models_dir"], cfg["paths"]["results_dir"]
    seeds = list(cfg["experiment"]["seeds"])
    preds_dir = p(f"{rdir}/preds_per_seed/.keep").parent
    preds_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(p(f"{pdir}/train.csv"))
    test_df = pd.read_csv(p(f"{pdir}/test.csv"))

    print(f"== Tahap 05: Evaluasi Baseline (5-Fold CV & Test; seeds={seeds}) ==")
    cv_rows = []
    test_rows = []
    ridge_meta = {}

    for kind, label, fname in [
        ("dummy_median", "Dummy (Median)", "dummy_median.csv"),
        ("ridge", "Ridge (alpha=1.0)", "ridge_alpha1.csv"),
        ("ridge_cv", "RidgeCV (tuned)", "ridge_cv.csv"),
    ]:
        m_cv, cv_alpha = run_cv_sklearn_baseline(train_df, cfg, kind)
        m_te, pred_df, te_alpha = fit_eval_sklearn_test(train_df, test_df, cfg, kind, alpha_override=cv_alpha)
        pred_df.to_csv(preds_dir / fname, index=False)
        cv_rows.append({"model": label, **m_cv})
        test_rows.append({"model": label, **m_te})
        if kind == "ridge_cv":
            ridge_meta = {"cv_mean_alpha": cv_alpha, "full_train_alpha": te_alpha}
        print(
            f"  {label:24s} | CV RMSE_log={m_cv['rmse_log']:.4f} | Test MAE=Rp {m_te['mae_rp']/1e6:,.2f} jt | "
            f"Test RMSE=Rp {m_te['rmse_rp']/1e6:,.2f} jt | Test R2={m_te['r2_rp']:.4f} | Test MAPE={m_te['mape_pct']:.2f}%"
            + (f" | alpha={te_alpha:.4f}" if te_alpha is not None and kind == "ridge_cv" else "")
        )

    # Baseline LightGBM (hyperparameter default) — 5 seeds
    lgb_default_params: dict = {}
    lgb_seed_rows = []
    best_default: dict | None = None
    for s in seeds:
        cv_summary, fold_df, _ = run_cv_lgbm(train_df, cfg, lgb_default_params, seed=s, early_stopping_rounds=None, n_jobs=1)
        pp, model = fit_full_lgbm(train_df, cfg, lgb_default_params, seed=s, n_jobs=1)
        te_metrics, pred_df = evaluate_on_test(pp, model, test_df)
        pred_df[["id_listing", "y_true", "y_pred"]].to_csv(preds_dir / f"default_seed{s}.csv", index=False)
        row = {
            "seed": s,
            **{f"cv_{k}": v for k, v in cv_summary.items() if isinstance(v, (int, float))},
            **{f"test_{k}": v for k, v in te_metrics.items()},
        }
        lgb_seed_rows.append(row)
        print(
            f"  LightGBM Default s={s:4d} | CV RMSE_log={cv_summary['rmse_log']:.4f} | "
            f"Test MAE=Rp {te_metrics['mae_rp']/1e6:,.2f} jt | Test RMSE=Rp {te_metrics['rmse_rp']/1e6:,.2f} jt | "
            f"Test R2={te_metrics['r2_rp']:.4f} | Test MAPE={te_metrics['mape_pct']:.2f}%"
        )
        if best_default is None or cv_summary["rmse_log"] < best_default["cv_rmse_log"]:
            best_default = {
                "seed": s,
                "cv_rmse_log": cv_summary["rmse_log"],
                "cv_summary": cv_summary,
                "fold_df": fold_df,
                "te_metrics": te_metrics,
                "pp": pp,
                "model": model,
            }

    assert best_default is not None
    lgb_ms_df = pd.DataFrame(lgb_seed_rows)
    lgb_ms_df.to_csv(p(f"{rdir}/baseline_lgbm_multiseed.csv"), index=False)

    # Mean metrics across 5 seeds for summary table
    mean_cv = {k.replace("cv_", ""): float(lgb_ms_df[k].mean()) for k in lgb_ms_df.columns if k.startswith("cv_")}
    mean_te = {k.replace("test_", ""): float(lgb_ms_df[k].mean()) for k in lgb_ms_df.columns if k.startswith("test_")}
    cv_rows.append({"model": "LightGBM Default (5-seed mean)", **mean_cv})
    test_rows.append({"model": "LightGBM Default (5-seed mean)", **mean_te})

    pd.DataFrame(cv_rows).to_csv(p(f"{rdir}/baseline_cv.csv"), index=False)
    best_default["fold_df"].to_csv(p(f"{rdir}/baseline_lgbm_folds.csv"), index=False)
    pd.DataFrame(test_rows).to_csv(p(f"{rdir}/baseline_test.csv"), index=False)
    with open(p(f"{rdir}/ridge_cv_meta.json"), "w", encoding="utf-8") as f:
        json.dump(ridge_meta, f, indent=2)

    save_bundle(p(f"{mdir}/baseline_lgbm.joblib"), best_default["pp"], best_default["model"], {
        "model_name": "LightGBM Default",
        "seed": best_default["seed"],
        "params": lgb_default_params,
        "cv_metrics": best_default["cv_summary"],
        "test_metrics": best_default["te_metrics"],
    })
    print(f"\nTersimpan: baseline_cv.csv, baseline_test.csv, baseline_lgbm_multiseed.csv, baseline_lgbm.joblib")


if __name__ == "__main__":
    main()
