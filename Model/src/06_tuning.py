"""Tahap 06 — Optimasi Hyperparameter LightGBM: Bayesian Optimization (TPE) vs Random Search.

Jalankan dari root proyek:
  python src/06_tuning.py --smoke           # uji cepat (5 trial, 1 seed)
  python src/06_tuning.py                   # penuh sesuai config.yaml (100 trial x 5 seed)
  python src/06_tuning.py --trials 50 --seeds 42 43

Masukan  : data/processed/train.csv, test.csv
Keluaran :
  results/tuning_trials.csv
  results/tuning_summary.csv
  results/tuning_best_params.json
  models/best_bo_lgbm.joblib
  models/best_rs_lgbm.joblib
"""
from __future__ import annotations

import argparse
import json
import time
from typing import Any

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd

from common import load_config, p
from modeling import compute_metrics, evaluate_on_test, fit_full_lgbm, make_lgbm, save_bundle
from preprocess import TARGET, drop_invalid_rows, from_config, inverse_target, transform_target

optuna.logging.set_verbosity(optuna.logging.WARNING)


def prepare_folds(train_df: pd.DataFrame, cfg: dict, use_njop: bool = True) -> list[dict[str, Any]]:
    """Precompute matriks fitur tiap fold sekali saja agar ribuan trial tuning cepat dan konsisten."""
    folds_data = []
    for f in sorted(train_df["fold"].unique()):
        tr_fold = train_df[train_df["fold"] != f]
        va_fold = drop_invalid_rows(train_df[train_df["fold"] == f])
        pp = from_config(cfg, use_njop=use_njop)
        X_tr, y_tr_log, _ = pp.fit_transform_train(tr_fold)
        X_va = pp.transform(va_fold)
        y_va_log = transform_target(va_fold[TARGET])
        folds_data.append({
            "fold": int(f),
            "X_tr": X_tr,
            "y_tr_log": y_tr_log,
            "X_va": X_va,
            "y_va_log": y_va_log,
            "y_va_rp": va_fold[TARGET].to_numpy(dtype=float),
            "cat_features": pp.categorical_features_,
        })
    return folds_data


def suggest_lgbm_params(trial: optuna.Trial) -> dict[str, Any]:
    """Ruang pencarian hyperparameter LightGBM (identik untuk BO dan Random Search)."""
    return {
        "n_estimators": 2000,
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.20, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 15, 127),
        "max_depth": trial.suggest_int("max_depth", 3, 12),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "subsample_freq": 1,
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
    }


def eval_prepared_cv(folds_data: list[dict[str, Any]], params: dict[str, Any], seed: int) -> tuple[dict[str, float], int]:
    oof_true, oof_pred = [], []
    best_iters = []
    for fd in folds_data:
        model = make_lgbm(params, seed=seed)
        model.fit(
            fd["X_tr"],
            fd["y_tr_log"],
            categorical_feature=fd["cat_features"],
            eval_X=fd["X_va"],
            eval_y=fd["y_va_log"],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        pred_rp = np.maximum(inverse_target(model.predict(fd["X_va"])), 0.0)
        oof_true.append(fd["y_va_rp"])
        oof_pred.append(pred_rp)
        best_iters.append(int(getattr(model, "best_iteration_", 0) or params["n_estimators"]))

    metrics = compute_metrics(np.concatenate(oof_true), np.concatenate(oof_pred))
    return metrics, int(round(np.mean(best_iters)))


def run_study(
    method: str,
    seed: int,
    n_trials: int,
    folds_data: list[dict[str, Any]],
) -> tuple[optuna.Study, list[dict[str, Any]], float]:
    sampler = (
        optuna.samplers.TPESampler(seed=seed)
        if method == "BO"
        else optuna.samplers.RandomSampler(seed=seed)
    )
    study = optuna.create_study(direction="minimize", sampler=sampler, study_name=f"{method}_seed{seed}")
    trial_rows: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    def objective(trial: optuna.Trial) -> float:
        params = suggest_lgbm_params(trial)
        metrics, mean_best_iter = eval_prepared_cv(folds_data, params, seed=seed)
        trial.set_user_attr("mean_best_iter", mean_best_iter)
        for k, v in metrics.items():
            trial.set_user_attr(k, v)
        trial_rows.append({
            "method": method,
            "seed": seed,
            "trial": trial.number,
            "mean_best_iter": mean_best_iter,
            **metrics,
            **{k: v for k, v in params.items() if k not in ("n_estimators", "subsample_freq")},
        })
        return metrics["rmse_log"]

    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    elapsed = time.perf_counter() - t0
    return study, trial_rows, elapsed


def main():
    parser = argparse.ArgumentParser(description="Optimasi Hyperparameter LightGBM (BO vs RS)")
    parser.add_argument("--smoke", action="store_true", help="Jalankan smoke test cepat (smoke_trials, 1 seed)")
    parser.add_argument("--trials", type=int, default=None, help="Jumlah trial per metode per seed")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Daftar seed eksperimen")
    args = parser.parse_args()

    cfg = load_config()
    pdir, mdir, rdir = cfg["paths"]["processed_dir"], cfg["paths"]["models_dir"], cfg["paths"]["results_dir"]
    exp_cfg = cfg["experiment"]

    if args.smoke:
        n_trials = int(args.trials or exp_cfg["smoke_trials"])
        seeds = list(args.seeds or [exp_cfg["seeds"][0]])
    else:
        n_trials = int(args.trials or exp_cfg["n_trials"])
        seeds = list(args.seeds or exp_cfg["seeds"])

    train_df = pd.read_csv(p(f"{pdir}/train.csv"))
    test_df = pd.read_csv(p(f"{pdir}/test.csv"))
    folds_data = prepare_folds(train_df, cfg, use_njop=cfg["preprocess"]["use_njop"])

    print(f"== Tahap 06: Optimasi Hyperparameter ({n_trials} trials x {len(seeds)} seeds) ==")
    all_trials: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    best_per_method: dict[str, dict[str, Any]] = {}

    for method in ["RS", "BO"]:
        best_overall: dict[str, Any] | None = None
        for seed in seeds:
            study, rows, elapsed = run_study(method, seed, n_trials, folds_data)
            all_trials.extend(rows)
            bt = study.best_trial
            best_params = {
                **bt.params,
                "subsample_freq": 1,
                "n_estimators": int(bt.user_attrs["mean_best_iter"]),
            }
            pp, model = fit_full_lgbm(train_df, cfg, best_params, seed=seed, use_njop=cfg["preprocess"]["use_njop"])
            te_metrics, _ = evaluate_on_test(pp, model, test_df)

            row = {
                "method": method,
                "seed": seed,
                "n_trials": n_trials,
                "elapsed_sec": round(elapsed, 2),
                "best_trial": bt.number,
                "best_iter": best_params["n_estimators"],
                "cv_rmse_log": bt.user_attrs["rmse_log"],
                "cv_rmse_rp": bt.user_attrs["rmse_rp"],
                "cv_mae_rp": bt.user_attrs["mae_rp"],
                "cv_mape_pct": bt.user_attrs["mape_pct"],
                "cv_r2_rp": bt.user_attrs["r2_rp"],
                "test_rmse_log": te_metrics["rmse_log"],
                "test_rmse_rp": te_metrics["rmse_rp"],
                "test_mae_rp": te_metrics["mae_rp"],
                "test_mape_pct": te_metrics["mape_pct"],
                "test_r2_rp": te_metrics["r2_rp"],
            }
            summary_rows.append(row)
            print(
                f"  {method} seed={seed} | time={elapsed:5.1f}s | "
                f"CV rmse_log={row['cv_rmse_log']:.4f} | Test RMSE=Rp {row['test_rmse_rp']/1e6:,.1f} jt | "
                f"Test R2={row['test_r2_rp']:.4f} | Test MAPE={row['test_mape_pct']:.2f}%"
            )

            if best_overall is None or row["cv_rmse_log"] < best_overall["cv_rmse_log"]:
                best_overall = {
                    **row,
                    "params": best_params,
                    "pp": pp,
                    "model": model,
                }

        assert best_overall is not None
        out_model = p(f"{mdir}/best_{method.lower()}_lgbm.joblib")
        save_bundle(
            out_model,
            best_overall["pp"],
            best_overall["model"],
            {
                "model_name": f"LightGBM + {method}",
                "seed": best_overall["seed"],
                "params": best_overall["params"],
                "cv_rmse_log": best_overall["cv_rmse_log"],
                "test_metrics": {
                    k.replace("test_", ""): best_overall[k]
                    for k in ["test_rmse_log", "test_rmse_rp", "test_mae_rp", "test_mape_pct", "test_r2_rp"]
                },
            },
        )
        best_per_method[method] = {
            "seed": best_overall["seed"],
            "params": best_overall["params"],
            "cv_rmse_log": best_overall["cv_rmse_log"],
            "test_rmse_rp": best_overall["test_rmse_rp"],
            "test_r2_rp": best_overall["test_r2_rp"],
            "test_mape_pct": best_overall["test_mape_pct"],
        }

    pd.DataFrame(all_trials).to_csv(p(f"{rdir}/tuning_trials.csv"), index=False)
    pd.DataFrame(summary_rows).to_csv(p(f"{rdir}/tuning_summary.csv"), index=False)
    with open(p(f"{rdir}/tuning_best_params.json"), "w", encoding="utf-8") as f:
        json.dump(best_per_method, f, indent=2)

    print(f"\nTersimpan: {rdir}/tuning_trials.csv, {rdir}/tuning_summary.csv, {rdir}/tuning_best_params.json")


if __name__ == "__main__":
    main()
