"""Tahap 06 — Optimasi Hyperparameter LightGBM: Bayesian Optimization (TPE) vs Random Search.

Jalankan dari root proyek:
  python src/06_tuning.py --smoke           # uji cepat (5 trial, 1 seed)
  python src/06_tuning.py                   # penuh sesuai config.yaml (100 trial x 5 seed)
  python src/06_tuning.py --trials 50 --seeds 42 7

Masukan  : data/processed/train.csv, test.csv
Keluaran :
  results/optuna_studies/{method}_seed{seed}.db   (SQLite storage per study)
  results/tuning_trials.csv
  results/tuning_summary.csv
  results/tuning_best_params.json
  results/preds_per_seed/{rs|bo}_seed{seed}.csv
  models/best_bo_lgbm.joblib
  models/best_rs_lgbm.joblib
  models/best_lgbm.joblib                         (model produksi terpilih berdasarkan CV-RMSE log)
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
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
    """Ruang pencarian 8 hyperparameter LightGBM (+ n_estimators melalui early stopping 50 putaran)."""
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


def eval_prepared_cv(
    folds_data: list[dict[str, Any]], params: dict[str, Any], seed: int, n_jobs: int = 1
) -> tuple[dict[str, float], int]:
    oof_true, oof_pred = [], []
    best_iters = []
    for fd in folds_data:
        model = make_lgbm(params, seed=seed, n_jobs=n_jobs)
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


def _run_one_seed_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Jalankan satu study (method, seed) pada proses terpisah dengan n_jobs=1 dan storage SQLite."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    method: str = task["method"]
    seed: int = int(task["seed"])
    n_trials: int = int(task["n_trials"])
    cfg: dict = task["cfg"]
    pdir = cfg["paths"]["processed_dir"]
    rdir = cfg["paths"]["results_dir"]

    train_df = pd.read_csv(p(f"{pdir}/train.csv"))
    test_df = pd.read_csv(p(f"{pdir}/test.csv"))
    folds_data = prepare_folds(train_df, cfg, use_njop=cfg["preprocess"]["use_njop"])

    studies_dir = p(f"{rdir}/optuna_studies/.keep").parent
    studies_dir.mkdir(parents=True, exist_ok=True)
    db_path = studies_dir / f"{method.lower()}_seed{seed}.db"
    if db_path.exists():
        db_path.unlink()
    storage_url = f"sqlite:///{db_path}"

    sampler = (
        optuna.samplers.TPESampler(seed=seed)
        if method == "BO"
        else optuna.samplers.RandomSampler(seed=seed)
    )
    study = optuna.create_study(
        direction="minimize",
        sampler=sampler,
        study_name=f"{method}_seed{seed}",
        storage=storage_url,
    )

    trial_rows: list[dict[str, Any]] = []
    t0_wall = time.perf_counter()
    t0_cpu = time.process_time()

    def objective(trial: optuna.Trial) -> float:
        tt0 = time.perf_counter()
        params = suggest_lgbm_params(trial)
        metrics, mean_best_iter = eval_prepared_cv(folds_data, params, seed=seed, n_jobs=1)
        tt_elapsed = time.perf_counter() - tt0
        trial.set_user_attr("mean_best_iter", mean_best_iter)
        trial.set_user_attr("trial_elapsed_sec", round(tt_elapsed, 4))
        for k, v in metrics.items():
            trial.set_user_attr(k, v)
        trial_rows.append({
            "method": method,
            "seed": seed,
            "trial": trial.number,
            "trial_elapsed_sec": round(tt_elapsed, 4),
            "mean_best_iter": mean_best_iter,
            **metrics,
            **{k: v for k, v in params.items() if k not in ("n_estimators", "subsample_freq")},
        })
        return metrics["rmse_log"]

    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    elapsed_wall = time.perf_counter() - t0_wall
    elapsed_cpu = time.process_time() - t0_cpu

    # Hitung trial ke-berapa mencapai <= 1.005 * best_cv_rmse_log (99.5% optimum) dan <= 1.01 * best (99% optimum)
    rmse_seq = np.array([r["rmse_log"] for r in trial_rows], dtype=float)
    best_so_far = np.minimum.accumulate(rmse_seq)
    final_best = float(best_so_far[-1])
    trial_reach_99pct = int(np.argmax(best_so_far <= final_best * 1.01) + 1)
    trial_reach_995pct = int(np.argmax(best_so_far <= final_best * 1.005) + 1)
    trial_times = np.array([r["trial_elapsed_sec"] for r in trial_rows], dtype=float)

    bt = study.best_trial
    best_params = {
        **bt.params,
        "subsample_freq": 1,
        "n_estimators": int(bt.user_attrs["mean_best_iter"]),
    }

    # Latih ulang pada seluruh data latih dan evaluasi di data uji
    pp, model = fit_full_lgbm(train_df, cfg, best_params, seed=seed, use_njop=cfg["preprocess"]["use_njop"], n_jobs=1)
    te_metrics, pred_df = evaluate_on_test(pp, model, test_df)

    preds_dir = p(f"{rdir}/preds_per_seed/.keep").parent
    preds_dir.mkdir(parents=True, exist_ok=True)
    pred_df[["id_listing", "y_true", "y_pred"]].to_csv(
        preds_dir / f"{method.lower()}_seed{seed}.csv", index=False
    )

    summary_row = {
        "method": method,
        "seed": seed,
        "n_trials": n_trials,
        "elapsed_sec": round(elapsed_wall, 2),
        "cpu_sec": round(elapsed_cpu, 2),
        "trial_sec_mean": round(float(trial_times.mean()), 4),
        "trial_sec_std": round(float(trial_times.std(ddof=1)) if len(trial_times) > 1 else 0.0, 4),
        "best_trial": int(bt.number + 1),
        "trial_reach_99pct": trial_reach_99pct,
        "trial_reach_995pct": trial_reach_995pct,
        "best_iter": int(best_params["n_estimators"]),
        "cv_rmse_log": float(bt.user_attrs["rmse_log"]),
        "cv_r2_log": float(bt.user_attrs["r2_log"]),
        "cv_rmse_rp": float(bt.user_attrs["rmse_rp"]),
        "cv_mae_rp": float(bt.user_attrs["mae_rp"]),
        "cv_mape_pct": float(bt.user_attrs["mape_pct"]),
        "cv_median_ape_pct": float(bt.user_attrs["median_ape_pct"]),
        "cv_r2_rp": float(bt.user_attrs["r2_rp"]),
        "test_rmse_log": float(te_metrics["rmse_log"]),
        "test_r2_log": float(te_metrics["r2_log"]),
        "test_rmse_rp": float(te_metrics["rmse_rp"]),
        "test_mae_rp": float(te_metrics["mae_rp"]),
        "test_mape_pct": float(te_metrics["mape_pct"]),
        "test_median_ape_pct": float(te_metrics["median_ape_pct"]),
        "test_bias_rp": float(te_metrics["bias_rp"]),
        "test_r2_rp": float(te_metrics["r2_rp"]),
    }

    return {
        "method": method,
        "seed": seed,
        "summary_row": summary_row,
        "trial_rows": trial_rows,
        "best_params": best_params,
    }


def main():
    parser = argparse.ArgumentParser(description="Optimasi Hyperparameter LightGBM (BO vs RS)")
    parser.add_argument("--smoke", action="store_true", help="Jalankan smoke test cepat (smoke_trials, 1 seed)")
    parser.add_argument("--trials", type=int, default=None, help="Jumlah trial per metode per seed")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Daftar seed eksperimen")
    parser.add_argument("--workers", type=int, default=5, help="Jumlah proses paralel antar seed")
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

    print(f"== Tahap 06: Optimasi Hyperparameter ({n_trials} trials x {len(seeds)} seeds={seeds}, workers={args.workers}) ==")
    all_trials: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    best_per_method: dict[str, dict[str, Any]] = {}

    for method in ["RS", "BO"]:
        t_m0 = time.perf_counter()
        tasks = [{"method": method, "seed": s, "n_trials": n_trials, "cfg": cfg} for s in seeds]
        n_workers = min(args.workers, len(tasks))
        if n_workers > 1:
            with ProcessPoolExecutor(max_workers=n_workers) as ex:
                results = list(ex.map(_run_one_seed_worker, tasks))
        else:
            results = [_run_one_seed_worker(t) for t in tasks]

        method_wall = time.perf_counter() - t_m0
        print(f"\n-- {method} selesai dalam {method_wall:.1f}s (paralel {n_workers} worker) --")
        best_overall: dict[str, Any] | None = None
        for res in sorted(results, key=lambda x: seeds.index(x["seed"])):
            row = res["summary_row"]
            summary_rows.append(row)
            all_trials.extend(res["trial_rows"])
            print(
                f"  {method} seed={row['seed']:4d} | time={row['elapsed_sec']:5.1f}s ({row['trial_sec_mean']:.2f}s/tr) | "
                f"best@{row['best_trial']:3d} | CV rmse_log={row['cv_rmse_log']:.5f} | "
                f"Test MAE=Rp {row['test_mae_rp']/1e6:,.2f} jt | Test RMSE=Rp {row['test_rmse_rp']/1e6:,.2f} jt | "
                f"Test R2={row['test_r2_rp']:.4f} | Test MAPE={row['test_mape_pct']:.2f}%"
            )
            # Pemilihan model terbaik MURNI berdasarkan CV RMSE (log), bukan metrik uji
            if best_overall is None or row["cv_rmse_log"] < best_overall["row"]["cv_rmse_log"]:
                best_overall = {"row": row, "params": res["best_params"]}

        assert best_overall is not None
        bo_seed = int(best_overall["row"]["seed"])
        bo_params = best_overall["params"]
        pp, model = fit_full_lgbm(train_df, cfg, bo_params, seed=bo_seed, use_njop=cfg["preprocess"]["use_njop"], n_jobs=1)
        te_metrics, _ = evaluate_on_test(pp, model, test_df)

        out_model = p(f"{mdir}/best_{method.lower()}_lgbm.joblib")
        save_bundle(
            out_model,
            pp,
            model,
            {
                "model_name": f"LightGBM + {method}",
                "selection_criterion": "lowest_5fold_cv_rmse_log",
                "seed": bo_seed,
                "params": bo_params,
                "cv_rmse_log": best_overall["row"]["cv_rmse_log"],
                "test_metrics": te_metrics,
            },
        )
        best_per_method[method] = {
            "seed": bo_seed,
            "selection_criterion": "lowest_5fold_cv_rmse_log",
            "params": bo_params,
            "cv_rmse_log": best_overall["row"]["cv_rmse_log"],
            "cv_r2_log": best_overall["row"]["cv_r2_log"],
            "test_rmse_log": te_metrics["rmse_log"],
            "test_r2_log": te_metrics["r2_log"],
            "test_rmse_rp": te_metrics["rmse_rp"],
            "test_mae_rp": te_metrics["mae_rp"],
            "test_mape_pct": te_metrics["mape_pct"],
            "test_median_ape_pct": te_metrics["median_ape_pct"],
            "test_r2_rp": te_metrics["r2_rp"],
        }

    # Pilih model produksi berdasarkan CV-RMSE (log) terendah antara BO dan RS
    prod_method = "BO" if best_per_method["BO"]["cv_rmse_log"] <= best_per_method["RS"]["cv_rmse_log"] else "RS"
    prod_src = p(f"{mdir}/best_{prod_method.lower()}_lgbm.joblib")
    prod_dst = p(f"{mdir}/best_lgbm.joblib")
    prod_dst.write_bytes(prod_src.read_bytes())
    best_per_method["production_model"] = {
        "selected_method": prod_method,
        "selection_criterion": "lowest_5fold_cv_rmse_log",
        "source_file": f"best_{prod_method.lower()}_lgbm.joblib",
        "cv_rmse_log": best_per_method[prod_method]["cv_rmse_log"],
        "seed": best_per_method[prod_method]["seed"],
    }

    pd.DataFrame(all_trials).to_csv(p(f"{rdir}/tuning_trials.csv"), index=False)
    pd.DataFrame(summary_rows).to_csv(p(f"{rdir}/tuning_summary.csv"), index=False)
    with open(p(f"{rdir}/tuning_best_params.json"), "w", encoding="utf-8") as f:
        json.dump(best_per_method, f, indent=2)

    print(
        f"\nModel produksi terpilih (CV RMSE log terendah): LightGBM + {prod_method} "
        f"(seed={best_per_method[prod_method]['seed']}, CV RMSE log={best_per_method[prod_method]['cv_rmse_log']:.5f})"
    )
    print(f"Tersimpan: tuning_trials.csv, tuning_summary.csv, tuning_best_params.json, best_bo_lgbm.joblib, best_rs_lgbm.joblib, best_lgbm.joblib")


if __name__ == "__main__":
    main()
