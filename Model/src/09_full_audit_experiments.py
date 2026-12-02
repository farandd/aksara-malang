"""Tahap 09 — Eksperimen Audit Lengkap (Bootstrap CI, Ablasi 4 Skenario x 5 Seed, Near-Duplicate,
Dedup/IQR Mini-Experiments, Ekstrapolasi >15M, Kalibrasi Rentang Harga OOF CV, dan Audit Hipotesis SHAP).

Jalankan dari root proyek:  python src/09_full_audit_experiments.py
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import re
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from common import load_config, p
from modeling import compute_metrics, evaluate_on_test, fit_full_lgbm, load_bundle, make_lgbm, run_cv_lgbm
from preprocess import CAT_COLS, TARGET, drop_invalid_rows, from_config, inverse_target, transform_target

optuna.logging.set_verbosity(optuna.logging.WARNING)


def bootstrap_metrics_ci(
    y_true: np.ndarray, y_pred: np.ndarray, n_boot: int = 1000, seed: int = 42
) -> dict[str, tuple[float, float, float]]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    point = compute_metrics(y_true, y_pred)
    keys = ["mae_rp", "rmse_rp", "mape_pct", "median_ape_pct", "r2_rp", "r2_log", "rmse_log"]
    samples = {k: np.empty(n_boot, dtype=float) for k in keys}
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        m = compute_metrics(y_true[idx], y_pred[idx])
        for k in keys:
            samples[k][b] = m[k]
    return {
        k: (point[k], float(np.percentile(samples[k], 2.5)), float(np.percentile(samples[k], 97.5)))
        for k in keys
    }


def bootstrap_diff_ci(
    y_true: np.ndarray, y_pred_a: np.ndarray, y_pred_b: np.ndarray, n_boot: int = 1000, seed: int = 42
) -> dict[str, tuple[float, float, float]]:
    """Bootstrap CI 95% untuk selisih metrik (Model A - Model B) pada indeks resample yang sama."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    ma = compute_metrics(y_true, y_pred_a)
    mb = compute_metrics(y_true, y_pred_b)
    keys = ["mae_rp", "rmse_rp", "mape_pct", "median_ape_pct", "r2_rp", "r2_log", "rmse_log"]
    diffs = {k: np.empty(n_boot, dtype=float) for k in keys}
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        a_m = compute_metrics(y_true[idx], y_pred_a[idx])
        b_m = compute_metrics(y_true[idx], y_pred_b[idx])
        for k in keys:
            diffs[k][b] = a_m[k] - b_m[k]
    return {
        k: (ma[k] - mb[k], float(np.percentile(diffs[k], 2.5)), float(np.percentile(diffs[k], 97.5)))
        for k in keys
    }


def _retune_ablation_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Retuning 30 trial BO khusus satu skenario ablasi (seed=42) untuk cek objektivitas tanpa bias hyperparameter."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    cfg = task["cfg"]
    sc_id = task["sc_id"]
    use_njop = task["use_njop"]
    cat_cols = task["cat_cols"]
    n_trials = int(task["n_trials"])
    seed = int(task["seed"])
    pdir = cfg["paths"]["processed_dir"]

    train_df = pd.read_csv(p(f"{pdir}/train.csv"))
    test_df = pd.read_csv(p(f"{pdir}/test.csv"))

    folds_data = []
    for f in sorted(train_df["fold"].unique()):
        tr_fold = train_df[train_df["fold"] != f]
        va_fold = drop_invalid_rows(train_df[train_df["fold"] == f])
        pp = from_config(cfg, use_njop=use_njop, cat_cols=cat_cols)
        X_tr, y_tr_log, _ = pp.fit_transform_train(tr_fold)
        X_va = pp.transform(va_fold)
        y_va_log = transform_target(va_fold[TARGET])
        folds_data.append((X_tr, y_tr_log, X_va, y_va_log, va_fold[TARGET].to_numpy(dtype=float), pp.categorical_features_))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))

    def obj(trial: optuna.Trial) -> float:
        params = {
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
        oof_t, oof_p, iters = [], [], []
        for X_tr, y_tr_log, X_va, y_va_log, y_va_rp, cats in folds_data:
            m = make_lgbm(params, seed=seed, n_jobs=1)
            m.fit(
                X_tr, y_tr_log,
                categorical_feature=cats,
                eval_X=X_va, eval_y=y_va_log,
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
            oof_t.append(y_va_rp)
            oof_p.append(np.maximum(inverse_target(m.predict(X_va)), 0.0))
            iters.append(int(getattr(m, "best_iteration_", 0) or 2000))
        met = compute_metrics(np.concatenate(oof_t), np.concatenate(oof_p))
        trial.set_user_attr("mean_best_iter", int(round(np.mean(iters))))
        return met["rmse_log"]

    study.optimize(obj, n_trials=n_trials, show_progress_bar=False)
    bt = study.best_trial
    best_params = {**bt.params, "subsample_freq": 1, "n_estimators": int(bt.user_attrs["mean_best_iter"])}
    pp, model = fit_full_lgbm(train_df, cfg, best_params, seed=seed, use_njop=use_njop, cat_cols=cat_cols, n_jobs=1)
    te_m, _ = evaluate_on_test(pp, model, test_df)
    return {
        "skenario": sc_id,
        "n_trials": n_trials,
        "cv_rmse_log": float(bt.value),
        "best_iter": best_params["n_estimators"],
        **{f"test_{k}": v for k, v in te_m.items()},
    }


def main():
    cfg = load_config()
    pdir, mdir, rdir = cfg["paths"]["processed_dir"], cfg["paths"]["models_dir"], cfg["paths"]["results_dir"]
    seeds = list(cfg["experiment"]["seeds"])
    preds_dir = p(f"{rdir}/preds_per_seed/.keep").parent

    train_df = pd.read_csv(p(f"{pdir}/train.csv"))
    test_df = pd.read_csv(p(f"{pdir}/test.csv"))
    te_valid = drop_invalid_rows(test_df)

    with open(p(f"{rdir}/tuning_best_params.json"), encoding="utf-8") as f:
        best_json = json.load(f)

    prod_method = best_json["production_model"]["selected_method"]
    prod_info = best_json[prod_method]
    prod_params = prod_info["params"]
    prod_seed = int(prod_info["seed"])
    bo_seed = int(best_json["BO"]["seed"])
    rs_seed = int(best_json["RS"]["seed"])

    print(f"== Tahap 09: Audit Eksperimen Lengkap (Production: {prod_method}, seed={prod_seed}) ==")

    # ------------------------------------------------------------------
    # 1. BOOTSTRAP 95% CI (1,000 resamples) — Model Utama & Selisih Berpasangan
    # ------------------------------------------------------------------
    print("\n[1/7] Bootstrap 95% CI (1.000 resample data uji)...")
    model_preds: dict[str, np.ndarray] = {}
    y_true_ref = pd.read_csv(preds_dir / "dummy_median.csv")["y_true"].to_numpy(dtype=float)

    load_map = {
        "Dummy (Median)": "dummy_median.csv",
        "Ridge (alpha=1.0)": "ridge_alpha1.csv",
        "RidgeCV (tuned)": "ridge_cv.csv",
        "LightGBM Default": f"default_seed{seeds[0]}.csv",
        f"LightGBM + RS (best CV seed={rs_seed})": f"rs_seed{rs_seed}.csv",
        f"LightGBM + BO (best CV seed={bo_seed})": f"bo_seed{bo_seed}.csv",
    }
    for label, fn in load_map.items():
        dfp = pd.read_csv(preds_dir / fn)
        assert np.allclose(dfp["y_true"].to_numpy(dtype=float), y_true_ref)
        model_preds[label] = dfp["y_pred"].to_numpy(dtype=float)

    # Also compute 5-seed ensemble/average prediction for BO and RS
    bo_mean_pred = np.mean([pd.read_csv(preds_dir / f"bo_seed{s}.csv")["y_pred"].to_numpy(dtype=float) for s in seeds], axis=0)
    rs_mean_pred = np.mean([pd.read_csv(preds_dir / f"rs_seed{s}.csv")["y_pred"].to_numpy(dtype=float) for s in seeds], axis=0)
    model_preds["LightGBM + RS (5-seed avg pred)"] = rs_mean_pred
    model_preds["LightGBM + BO (5-seed avg pred)"] = bo_mean_pred

    boot_rows = []
    for label, yp in model_preds.items():
        ci = bootstrap_metrics_ci(y_true_ref, yp, n_boot=1000, seed=42)
        row = {"model": label}
        for k, (pt, lo, hi) in ci.items():
            row[k] = pt
            row[f"{k}_ci_lo"] = lo
            row[f"{k}_ci_hi"] = hi
        boot_rows.append(row)
        print(
            f"  {label:38s} | MAE={ci['mae_rp'][0]/1e6:6.2f} [{ci['mae_rp'][1]/1e6:6.2f}, {ci['mae_rp'][2]/1e6:6.2f}] jt | "
            f"RMSE={ci['rmse_rp'][0]/1e6:7.2f} [{ci['rmse_rp'][1]/1e6:7.2f}, {ci['rmse_rp'][2]/1e6:7.2f}] jt | "
            f"MAPE={ci['mape_pct'][0]:5.2f}% [{ci['mape_pct'][1]:5.2f}, {ci['mape_pct'][2]:5.2f}] | "
            f"MedAPE={ci['median_ape_pct'][0]:5.2f}%"
        )
    pd.DataFrame(boot_rows).to_csv(p(f"{rdir}/bootstrap_ci_models.csv"), index=False)

    bo_key = f"LightGBM + BO (best CV seed={bo_seed})"
    rs_key = f"LightGBM + RS (best CV seed={rs_seed})"
    pair_specs = [
        ("BO - RS (best CV seed)", bo_key, rs_key),
        ("BO - RS (5-seed avg pred)", "LightGBM + BO (5-seed avg pred)", "LightGBM + RS (5-seed avg pred)"),
        ("BO - Default", bo_key, "LightGBM Default"),
        ("RS - Default", rs_key, "LightGBM Default"),
        ("BO - Ridge (alpha=1.0)", bo_key, "Ridge (alpha=1.0)"),
        ("BO - RidgeCV", bo_key, "RidgeCV (tuned)"),
    ]
    diff_rows = []
    for name, a_k, b_k in pair_specs:
        dci = bootstrap_diff_ci(y_true_ref, model_preds[a_k], model_preds[b_k], n_boot=1000, seed=42)
        row = {"comparison": name}
        for k, (pt, lo, hi) in dci.items():
            row[f"diff_{k}"] = pt
            row[f"diff_{k}_ci_lo"] = lo
            row[f"diff_{k}_ci_hi"] = hi
        diff_rows.append(row)
        print(
            f"  DIFF {name:28s} | dMAE={dci['mae_rp'][0]/1e6:+6.2f} [{dci['mae_rp'][1]/1e6:+6.2f}, {dci['mae_rp'][2]/1e6:+6.2f}] jt | "
            f"dRMSE_log={dci['rmse_log'][0]:+.5f} [{dci['rmse_log'][1]:+.5f}, {dci['rmse_log'][2]:+.5f}]"
        )
    pd.DataFrame(diff_rows).to_csv(p(f"{rdir}/bootstrap_ci_diffs.csv"), index=False)

    # ------------------------------------------------------------------
    # 2. ABLASI NJOP 4 SKENARIO x 5 SEED + BOOTSTRAP CI + FAIR RETUNED CHECK
    # ------------------------------------------------------------------
    print("\n[2/7] Studi Ablasi NJOP 4 Skenario x 5 Seed + Bootstrap 95% CI...")
    scenarios = [
        ("S1: Penuh (Fisik + Lokasi + NJOP, 8 fitur)", True, list(CAT_COLS)),
        ("S2: Tanpa NJOP (Fisik + Lokasi, 6 fitur)", False, list(CAT_COLS)),
        ("S3: Tanpa Kec/Kel (Fisik + NJOP, 6 fitur)", True, []),
        ("S4: Hanya Fisik (4 fitur)", False, []),
    ]
    abl_seed_rows = []
    abl_preds_by_sc: dict[str, list[np.ndarray]] = {sc[0]: [] for sc in scenarios}
    for sc_label, use_njop, cat_cols in scenarios:
        for s in seeds:
            cv_m, _, _ = run_cv_lgbm(
                train_df, cfg, prod_params, seed=s, use_njop=use_njop,
                early_stopping_rounds=None, cat_cols=cat_cols, n_jobs=1,
            )
            pp_ab, mod_ab = fit_full_lgbm(
                train_df, cfg, prod_params, seed=s, use_njop=use_njop, cat_cols=cat_cols, n_jobs=1
            )
            te_m, pred_df = evaluate_on_test(pp_ab, mod_ab, test_df)
            abl_preds_by_sc[sc_label].append(pred_df["y_pred"].to_numpy(dtype=float))
            abl_seed_rows.append({
                "skenario": sc_label,
                "seed": s,
                "n_fitur": len(pp_ab.feature_names_),
                **{f"cv_{k}": v for k, v in cv_m.items() if isinstance(v, (int, float))},
                **{f"test_{k}": v for k, v in te_m.items()},
            })
    abl_seed_df = pd.DataFrame(abl_seed_rows)
    abl_seed_df.to_csv(p(f"{rdir}/ablasi_njop_4skenario_per_seed.csv"), index=False)

    abl_sum_rows = []
    for sc_label, _, _ in scenarios:
        sub = abl_seed_df[abl_seed_df["skenario"] == sc_label]
        mean_pred = np.mean(abl_preds_by_sc[sc_label], axis=0)
        ci = bootstrap_metrics_ci(y_true_ref, mean_pred, n_boot=1000, seed=42)
        row = {"skenario": sc_label, "n_fitur": int(sub["n_fitur"].iloc[0])}
        for col in ["cv_rmse_log", "test_rmse_log", "test_r2_log", "test_rmse_rp", "test_mae_rp", "test_mape_pct", "test_median_ape_pct", "test_r2_rp"]:
            row[f"{col}_mean"] = float(sub[col].mean())
            row[f"{col}_std"] = float(sub[col].std(ddof=1))
        for k in ["mae_rp", "rmse_rp", "mape_pct", "r2_rp", "r2_log", "rmse_log"]:
            row[f"boot_{k}_lo"] = ci[k][1]
            row[f"boot_{k}_hi"] = ci[k][2]
        abl_sum_rows.append(row)
        print(
            f"  {sc_label:46s} | Test MAE={row['test_mae_rp_mean']/1e6:6.2f}±{row['test_mae_rp_std']/1e6:4.2f} jt | "
            f"RMSE={row['test_rmse_rp_mean']/1e6:7.2f}±{row['test_rmse_rp_std']/1e6:5.2f} jt | "
            f"MAPE={row['test_mape_pct_mean']:5.2f}% | R2_log={row['test_r2_log_mean']:.4f}"
        )
    pd.DataFrame(abl_sum_rows).to_csv(p(f"{rdir}/ablasi_njop_4skenario_summary.csv"), index=False)

    # Bootstrap CI selisih antar skenario ablasi (using prod_seed index in seeds)
    pidx = seeds.index(prod_seed) if prod_seed in seeds else 0
    s1_l, s2_l, s3_l, s4_l = [sc[0] for sc in scenarios]
    abl_diff_rows = []
    for cname, a_l, b_l in [
        ("S1 - S2 (Dampak NJOP saat lokasi ada)", s1_l, s2_l),
        ("S1 - S3 (Dampak Kec/Kel saat NJOP ada)", s1_l, s3_l),
        ("S3 - S4 (Dampak NJOP tanpa Kec/Kel)", s3_l, s4_l),
        ("S1 - S4 (Dampak total lokasi + NJOP)", s1_l, s4_l),
    ]:
        # Using 5-seed averaged prediction for stability AND single prod_seed
        dci = bootstrap_diff_ci(y_true_ref, np.mean(abl_preds_by_sc[a_l], axis=0), np.mean(abl_preds_by_sc[b_l], axis=0), n_boot=1000, seed=42)
        row = {"comparison": cname}
        for k, (pt, lo, hi) in dci.items():
            row[f"diff_{k}"] = pt
            row[f"diff_{k}_ci_lo"] = lo
            row[f"diff_{k}_ci_hi"] = hi
        abl_diff_rows.append(row)
        print(
            f"  ABL DIFF {cname:38s} | dMAE={dci['mae_rp'][0]/1e6:+6.2f} [{dci['mae_rp'][1]/1e6:+6.2f}, {dci['mae_rp'][2]/1e6:+6.2f}] jt | "
            f"dRMSE_log={dci['rmse_log'][0]:+.5f} [{dci['rmse_log'][1]:+.5f}, {dci['rmse_log'][2]:+.5f}]"
        )
    pd.DataFrame(abl_diff_rows).to_csv(p(f"{rdir}/ablasi_njop_bootstrap_ci.csv"), index=False)

    # Fair retuned check (30 BO trials per scenario in parallel)
    print("  Menjalankan cek ablasi retuned independen (30 trial BO per skenario, paralel 4 worker)...")
    retune_tasks = [
        {"cfg": cfg, "sc_id": sc_label, "use_njop": use_njop, "cat_cols": cat_cols, "n_trials": 30, "seed": 42}
        for sc_label, use_njop, cat_cols in scenarios
    ]
    with ProcessPoolExecutor(max_workers=4) as ex:
        retune_res = list(ex.map(_retune_ablation_worker, retune_tasks))
    retune_df = pd.DataFrame(retune_res)
    retune_df.to_csv(p(f"{rdir}/ablasi_njop_retuned.csv"), index=False)
    for r in retune_res:
        print(
            f"  [Retuned 30tr] {r['skenario']:46s} | CV_rmse_log={r['cv_rmse_log']:.5f} | "
            f"Test MAE={r['test_mae_rp']/1e6:6.2f} jt | MAPE={r['test_mape_pct']:5.2f}% | R2_log={r['test_r2_log']:.4f}"
        )

    # ------------------------------------------------------------------
    # 3. AUDIT NEAR-DUPLICATE & SENSITIVITAS KUNCI DEDUPLIKASI (Item #7)
    # ------------------------------------------------------------------
    print("\n[3/7] Audit Near-Duplicate (5 kunci tanpa harga) & Sensitivitas 4/5/6 Kunci...")
    key5 = ["kelurahan", "luas_tanah_m2", "luas_bangunan_m2", "jumlah_kamar_tidur", "jumlah_kamar_mandi"]
    key4 = ["harga", "luas_tanah_m2", "luas_bangunan_m2", "kelurahan"]
    key6 = ["harga", "luas_tanah_m2", "luas_bangunan_m2", "kelurahan", "jumlah_kamar_tidur", "jumlah_kamar_mandi"]

    def make_key_series(df: pd.DataFrame, cols: list[str]) -> pd.Series:
        return df[cols].fillna(-1).astype(str).agg("|".join, axis=1)

    tr_k5 = set(make_key_series(train_df, key5))
    te_k5_series = make_key_series(te_valid, key5)
    has_twin = te_k5_series.isin(tr_k5).to_numpy()
    n_groups_tr = len(tr_k5)
    n_groups_te = len(set(te_k5_series))
    n_overlap_groups = len(tr_k5.intersection(set(te_k5_series)))

    prod_bundle = load_bundle(p(f"{mdir}/best_lgbm.joblib"))
    _, prod_pred_df = evaluate_on_test(prod_bundle["preprocessor"], prod_bundle["model"], test_df)
    y_t_all = prod_pred_df["y_true"].to_numpy(dtype=float)
    y_p_all = prod_pred_df["y_pred"].to_numpy(dtype=float)

    m_with_twin = compute_metrics(y_t_all[has_twin], y_p_all[has_twin])
    m_no_twin = compute_metrics(y_t_all[~has_twin], y_p_all[~has_twin])
    m_all = compute_metrics(y_t_all, y_p_all)

    # GroupShuffleSplit by 5-key (zero near-duplicate overlap)
    full_unique = pd.concat([train_df.drop(columns=["fold"], errors="ignore"), test_df], ignore_index=True)
    full_unique = drop_invalid_rows(full_unique)
    groups = make_key_series(full_unique, key5)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    g_tr_idx, g_te_idx = next(gss.split(full_unique, groups=groups))
    g_tr = full_unique.iloc[g_tr_idx].copy()
    g_te = full_unique.iloc[g_te_idx].copy()
    pp_g, mod_g = fit_full_lgbm(g_tr, cfg, prod_params, seed=prod_seed, n_jobs=1)
    m_gss, _ = evaluate_on_test(pp_g, mod_g, g_te)

    # Dedup key sensitivity on interim/data_dengan_njop.csv
    njop_merged_path = p(f"{cfg['paths']['interim_dir']}/listing_clean.csv")
    dedup_sens = []
    if njop_merged_path.exists():
        raw_clean = pd.read_csv(njop_merged_path)
        n_before = len(raw_clean)
        for label, cols in [
            ("4 kunci (harga, LT, LB, kelurahan)", key4),
            ("5 kunci tanpa harga (kelurahan, LT, LB, KT, KM)", key5),
            ("6 kunci aktif (harga, LT, LB, kelurahan, KT, KM)", key6),
        ]:
            n_after = len(raw_clean.drop_duplicates(subset=cols))
            dedup_sens.append({
                "konfigurasi_kunci": label,
                "jumlah_sebelum": n_before,
                "jumlah_unik": n_after,
                "dibuang": n_before - n_after,
                "persen_dibuang": round(100.0 * (n_before - n_after) / n_before, 2),
            })
        pd.DataFrame(dedup_sens).to_csv(p(f"{rdir}/audit_dedup_sensitivity.csv"), index=False)

    near_dup_audit = {
        "n_test_total": int(len(y_t_all)),
        "n_groups_train": n_groups_tr,
        "n_groups_test": n_groups_te,
        "n_overlap_groups": n_overlap_groups,
        "n_test_with_twin": int(has_twin.sum()),
        "pct_test_with_twin": round(100.0 * has_twin.mean(), 2),
        "n_test_without_twin": int((~has_twin).sum()),
        "metrics_all_test": m_all,
        "metrics_with_twin": m_with_twin,
        "metrics_without_twin": m_no_twin,
        "group_shuffle_split": {
            "n_train": int(len(g_tr)),
            "n_test": int(len(g_te)),
            "metrics": m_gss,
        },
        "dedup_sensitivity": dedup_sens,
    }
    with open(p(f"{rdir}/audit_near_duplicate.json"), "w", encoding="utf-8") as f:
        json.dump(near_dup_audit, f, indent=2)
    print(
        f"  Overlap 5-kunci: {n_overlap_groups} grup ({has_twin.sum()}/{len(y_t_all)} baris uji = {100*has_twin.mean():.2f}%)"
    )
    print(
        f"  Test WITH twin   : MAE={m_with_twin['mae_rp']/1e6:.2f} jt | MAPE={m_with_twin['mape_pct']:.2f}% | R2_log={m_with_twin['r2_log']:.4f}"
    )
    print(
        f"  Test WITHOUT twin: MAE={m_no_twin['mae_rp']/1e6:.2f} jt | MAPE={m_no_twin['mape_pct']:.2f}% | R2_log={m_no_twin['r2_log']:.4f}"
    )
    print(
        f"  GroupShuffleSplit: MAE={m_gss['mae_rp']/1e6:.2f} jt | MAPE={m_gss['mape_pct']:.2f}% | R2_log={m_gss['r2_log']:.4f}"
    )

    # ------------------------------------------------------------------
    # 4. EKSPERIMEN KECIL DEDUP & IQR (raw vs log vs none) (Item #8)
    # ------------------------------------------------------------------
    print("\n[4/7] Eksperimen Kecil Dedup (tanpa vs dengan) dan IQR (raw vs log vs none)...")
    mini_rows = []
    # (a) IQR comparison on identical train.csv -> test.csv
    for mode in ["log", "raw", "none"]:
        pp_i, mod_i = fit_full_lgbm(train_df, cfg, prod_params, seed=prod_seed, n_jobs=1, iqr_mode=mode)
        m_i, _ = evaluate_on_test(pp_i, mod_i, test_df)
        mini_rows.append({
            "eksperimen": "IQR Mode",
            "konfigurasi": f"IQR {mode}",
            "n_train_used": int(len(train_df) - pp_i.n_outlier_removed_),
            "n_outlier_removed": int(pp_i.n_outlier_removed_),
            "n_test_eval": int(len(te_valid)),
            **m_i,
        })
        print(
            f"  IQR={mode:4s} | n_train={len(train_df)-pp_i.n_outlier_removed_:5d} (buang {pp_i.n_outlier_removed_:4d}) | "
            f"Test MAE={m_i['mae_rp']/1e6:6.2f} jt | RMSE={m_i['rmse_rp']/1e6:7.2f} jt | MAPE={m_i['mape_pct']:5.2f}% | R2_log={m_i['r2_log']:.4f}"
        )

    # (b) Split tanpa dedup vs dengan dedup
    if njop_merged_path.exists():
        raw_clean = drop_invalid_rows(pd.read_csv(njop_merged_path))
        # Naive random 80/20 split BEFORE dedup (exact leakage scenario)
        rng = np.random.default_rng(42)
        perm = rng.permutation(len(raw_clean))
        n_te_naive = int(round(0.20 * len(raw_clean)))
        naive_te = raw_clean.iloc[perm[:n_te_naive]].copy()
        naive_tr = raw_clean.iloc[perm[n_te_naive:]].copy()
        # Count exact 6-key leakage between naive_tr and naive_te
        k6_tr = set(make_key_series(naive_tr, key6))
        leak_mask = make_key_series(naive_te, key6).isin(k6_tr)
        pp_nd, mod_nd = fit_full_lgbm(naive_tr, cfg, prod_params, seed=prod_seed, n_jobs=1, iqr_mode="log")
        m_nd_naive_te, _ = evaluate_on_test(pp_nd, mod_nd, naive_te)
        # Also evaluate no-dedup model trained on non-test duplicates against clean test.csv (dedup vs weighted duplicates)
        k6_clean_te = set(make_key_series(te_valid, key6))
        tr_with_dups_only = raw_clean[~make_key_series(raw_clean, key6).isin(k6_clean_te)].copy()
        pp_nd_clean, mod_nd_clean = fit_full_lgbm(tr_with_dups_only, cfg, prod_params, seed=prod_seed, n_jobs=1, iqr_mode="log")
        m_nd_clean_te, _ = evaluate_on_test(pp_nd_clean, mod_nd_clean, test_df)

        mini_rows.append({
            "eksperimen": "Deduplikasi",
            "konfigurasi": f"Split tanpa dedup (bocor {int(leak_mask.sum())} baris / {100*leak_mask.mean():.1f}%)",
            "n_train_used": int(len(naive_tr) - pp_nd.n_outlier_removed_),
            "n_outlier_removed": int(pp_nd.n_outlier_removed_),
            "n_test_eval": int(len(naive_te)),
            **m_nd_naive_te,
        })
        mini_rows.append({
            "eksperimen": "Deduplikasi",
            "konfigurasi": "Latih tanpa dedup -> Uji bersih identik (test.csv)",
            "n_train_used": int(len(tr_with_dups_only) - pp_nd_clean.n_outlier_removed_),
            "n_outlier_removed": int(pp_nd_clean.n_outlier_removed_),
            "n_test_eval": int(len(te_valid)),
            **m_nd_clean_te,
        })
        mini_rows.append({
            "eksperimen": "Deduplikasi",
            "konfigurasi": "Dedup 6 kunci sebelum split (pipeline aktif)",
            "n_train_used": int(len(train_df) - prod_bundle["preprocessor"].n_outlier_removed_),
            "n_outlier_removed": int(prod_bundle["preprocessor"].n_outlier_removed_),
            "n_test_eval": int(len(te_valid)),
            **m_all,
        })
        print(
            f"  Naive split NO dedup (leak={leak_mask.sum()}/{len(naive_te)} = {100*leak_mask.mean():.1f}%): "
            f"Test MAE={m_nd_naive_te['mae_rp']/1e6:.2f} jt | MAPE={m_nd_naive_te['mape_pct']:.2f}% | R2_log={m_nd_naive_te['r2_log']:.4f} (SKOR SEMU!)"
        )
        print(
            f"  Train NO dedup -> Clean test.csv: "
            f"Test MAE={m_nd_clean_te['mae_rp']/1e6:.2f} jt | MAPE={m_nd_clean_te['mape_pct']:.2f}% | R2_log={m_nd_clean_te['r2_log']:.4f}"
        )
    pd.DataFrame(mini_rows).to_csv(p(f"{rdir}/audit_dedup_iqr_experiments.csv"), index=False)

    # ------------------------------------------------------------------
    # 5. AUDIT EKSTRAPOLASI > Rp 15 MILIAR (Ridge vs LightGBM) (Item #6)
    # ------------------------------------------------------------------
    print("\n[5/7] Audit Ekstrapolasi Properti > Rp 15 Miliar (Ridge vs LightGBM)...")
    ext_rows = []
    masks = [
        ("Semua data uji", np.ones(len(y_true_ref), dtype=bool)),
        ("<= Rp 15 Miliar", y_true_ref <= 15e9),
        ("> Rp 15 Miliar", y_true_ref > 15e9),
        ("> Rp 10 Miliar", y_true_ref > 10e9),
    ]
    for seg_name, msk in masks:
        for m_label in ["Ridge (alpha=1.0)", "RidgeCV (tuned)", bo_key, rs_key]:
            yp = model_preds[m_label]
            met = compute_metrics(y_true_ref[msk], yp[msk])
            ext_rows.append({
                "segmen": seg_name,
                "n": int(msk.sum()),
                "model": m_label,
                "rmse_jt": round(met["rmse_rp"] / 1e6, 2),
                "mae_jt": round(met["mae_rp"] / 1e6, 2),
                "mape_pct": round(met["mape_pct"], 2),
                "median_ape_pct": round(met["median_ape_pct"], 2),
                "bias_jt": round(met["bias_rp"] / 1e6, 2),
                "r2_rp": round(met["r2_rp"], 4),
                "r2_log": round(met["r2_log"], 4),
            })
    ext_df = pd.DataFrame(ext_rows)
    ext_df.to_csv(p(f"{rdir}/audit_extrapolation_15m.csv"), index=False)
    print(ext_df[ext_df["segmen"].isin(["<= Rp 15 Miliar", "> Rp 15 Miliar"])].to_string(index=False))

    # ------------------------------------------------------------------
    # 6. KALIBRASI RENTANG HARGA EMPIRIS DARI OOF CV (ZERO TEST LEAKAGE) (Item #10)
    # ------------------------------------------------------------------
    print("\n[6/7] Kalibrasi Rentang Harga Empiris OOF CV (P10-P90, target ~80% cakupan)...")
    _, _, oof_df = run_cv_lgbm(train_df, cfg, prod_params, seed=prod_seed, early_stopping_rounds=None, n_jobs=1)
    oof_df["log_err"] = np.log1p(oof_df["y_true"]) - np.log1p(oof_df["y_pred"])

    # Definisikan 5 batas segmen dari kuantil y_pred OOF (konsisten dengan Q1-Q5 data latih)
    q_edges = np.quantile(oof_df["y_pred"], [0.20, 0.40, 0.60, 0.80])
    # Bulatkan batas ke kelipatan 50 jt agar bersih di UI
    edges_rp = [round(float(e) / 50e6) * 50e6 for e in q_edges]
    seg_meta = [
        ("Terjangkau (Q1)", "Entry-Level (Q1)"),
        ("Menengah Bawah (Q2)", "Lower-Middle (Q2)"),
        ("Menengah (Q3)", "Mid-Market (Q3)"),
        ("Menengah Atas (Q4)", "Upper-Middle (Q4)"),
        ("Mewah / Premium (Q5)", "Luxury / Premium (Q5)"),
    ]
    bounds_max = edges_rp + [float("inf")]

    oof_bands = []
    prev_lo = 0.0
    for idx, ((seg_id, seg_en), hi_rp) in enumerate(zip(seg_meta, bounds_max)):
        if np.isinf(hi_rp):
            sub_oof = oof_df[oof_df["y_pred"] > prev_lo]
            sub_te = prod_pred_df[prod_pred_df["y_pred"] > prev_lo]
        else:
            sub_oof = oof_df[(oof_df["y_pred"] > prev_lo) & (oof_df["y_pred"] <= hi_rp)]
            sub_te = prod_pred_df[(prod_pred_df["y_pred"] > prev_lo) & (prod_pred_df["y_pred"] <= hi_rp)]

        q10 = float(np.percentile(sub_oof["log_err"], 10))
        q90 = float(np.percentile(sub_oof["log_err"], 90))
        low_mult = float(np.exp(q10))
        high_mult = float(np.exp(q90))
        low_pct = round((1.0 - low_mult) * 100.0, 1)
        high_pct = round((high_mult - 1.0) * 100.0, 1)

        oof_cov = float(((sub_oof["y_true"] >= sub_oof["y_pred"] * low_mult) & (sub_oof["y_true"] <= sub_oof["y_pred"] * high_mult)).mean() * 100.0)
        te_cov = float(((sub_te["y_true"] >= sub_te["y_pred"] * low_mult) & (sub_te["y_true"] <= sub_te["y_pred"] * high_mult)).mean() * 100.0)

        oof_bands.append({
            "segment_index": idx + 1,
            "min_rp": int(prev_lo),
            "max_rp": None if np.isinf(hi_rp) else int(hi_rp),
            "seg_id": seg_id,
            "seg_en": seg_en,
            "oof_n": int(len(sub_oof)),
            "test_n": int(len(sub_te)),
            "q10_log_err": round(q10, 5),
            "q90_log_err": round(q90, 5),
            "low_mult": round(low_mult, 4),
            "high_mult": round(high_mult, 4),
            "low_pct": low_pct,
            "high_pct": high_pct,
            "oof_coverage_pct": round(oof_cov, 2),
            "test_coverage_pct": round(te_cov, 2),
        })
        prev_lo = hi_rp

    # Overall coverage on test.csv (new OOF P10-P90 vs old Median APE band)
    in_new = np.zeros(len(prod_pred_df), dtype=bool)
    for b in oof_bands:
        lo_r, hi_r = b["min_rp"], (float("inf") if b["max_rp"] is None else b["max_rp"])
        m = (prod_pred_df["y_pred"] > lo_r) & (prod_pred_df["y_pred"] <= hi_r)
        in_new |= m & (prod_pred_df["y_true"] >= prod_pred_df["y_pred"] * b["low_mult"]) & (prod_pred_df["y_true"] <= prod_pred_df["y_pred"] * b["high_mult"])
    overall_new_cov = float(in_new.mean() * 100.0)

    # Check old median-APE band coverage on test.csv for exact honest comparison
    old_bands = [(550e6, 0.168), (1000e6, 0.162), (1600e6, 0.188), (2700e6, 0.171), (float("inf"), 0.228)]
    in_old = np.zeros(len(prod_pred_df), dtype=bool)
    p_lo = 0.0
    for hi_r, marg in old_bands:
        m = (prod_pred_df["y_pred"] > p_lo) & (prod_pred_df["y_pred"] <= hi_r)
        in_old |= m & (prod_pred_df["y_true"] >= prod_pred_df["y_pred"] * (1 - marg)) & (prod_pred_df["y_true"] <= prod_pred_df["y_pred"] * (1 + marg))
        p_lo = hi_r
    overall_old_cov = float(in_old.mean() * 100.0)

    interval_payload = {
        "method": "OOF_CV_5fold_log_residual_P10_P90",
        "target_coverage_pct": 80.0,
        "overall_oof_coverage_pct": round(float(np.mean([b["oof_coverage_pct"] for b in oof_bands])), 2),
        "overall_test_coverage_pct": round(overall_new_cov, 2),
        "old_median_ape_test_coverage_pct": round(overall_old_cov, 2),
        "bands": oof_bands,
    }
    with open(p(f"{rdir}/oof_price_intervals.json"), "w", encoding="utf-8") as f:
        json.dump(interval_payload, f, indent=2)
    print(f"  Cakupan empiris di data uji: LAMA (Median APE) = {overall_old_cov:.2f}% -> BARU (OOF P10-P90) = {overall_new_cov:.2f}%")
    for b in oof_bands:
        print(
            f"    {b['seg_id']:22s} | -{b['low_pct']:4.1f}% / +{b['high_pct']:4.1f}% | "
            f"OOF cov={b['oof_coverage_pct']:5.2f}% | Test cov={b['test_coverage_pct']:5.2f}% (n={b['test_n']})"
        )

    # ------------------------------------------------------------------
    # 7. AUDIT HIPOTESIS SHAP (Kata 'kost' & Korelasi Kamar Mandi vs LB) (Item #12)
    # ------------------------------------------------------------------
    print("\n[7/7] Audit Hipotesis SHAP (kata 'kost/kos' di judul & korelasi KM-LB)...")
    full_df = pd.concat([train_df, test_df], ignore_index=True)
    full_df = drop_invalid_rows(full_df)
    is_kost = full_df["judul_listing"].fillna("").str.contains(r"\b(?:kost|kos|kosan|indekos|kontrakan)\b", case=False, regex=True)
    high_km = full_df["jumlah_kamar_mandi"].fillna(0) >= 6
    corr_km_lb_pearson = float(full_df[["jumlah_kamar_mandi", "luas_bangunan_m2"]].corr(method="pearson").iloc[0, 1])
    corr_km_lb_spearman = float(full_df[["jumlah_kamar_mandi", "luas_bangunan_m2"]].corr(method="spearman").iloc[0, 1])
    corr_km_kt_spearman = float(full_df[["jumlah_kamar_mandi", "jumlah_kamar_tidur"]].corr(method="spearman").iloc[0, 1])

    shap_hyp = {
        "n_total": int(len(full_df)),
        "n_kost_keyword": int(is_kost.sum()),
        "pct_kost_keyword": round(100.0 * is_kost.mean(), 2),
        "n_high_km_ge6": int(high_km.sum()),
        "pct_kost_among_high_km_ge6": round(100.0 * is_kost[high_km].mean(), 2) if high_km.any() else 0.0,
        "pct_kost_among_low_km_lt6": round(100.0 * is_kost[~high_km].mean(), 2),
        "median_km_kost": float(full_df.loc[is_kost, "jumlah_kamar_mandi"].median()),
        "median_km_non_kost": float(full_df.loc[~is_kost, "jumlah_kamar_mandi"].median()),
        "median_harga_kost_jt": round(float(full_df.loc[is_kost, "harga"].median()) / 1e6, 2),
        "median_harga_non_kost_jt": round(float(full_df.loc[~is_kost, "harga"].median()) / 1e6, 2),
        "corr_km_lb_pearson": round(corr_km_lb_pearson, 4),
        "corr_km_lb_spearman": round(corr_km_lb_spearman, 4),
        "corr_km_kt_spearman": round(corr_km_kt_spearman, 4),
    }
    with open(p(f"{rdir}/audit_shap_hypotheses.json"), "w", encoding="utf-8") as f:
        json.dump(shap_hyp, f, indent=2)
    print(f"  SHAP Hypothesis Audit: {json.dumps(shap_hyp, indent=2)}")
    print("\n== Tahap 09 Selesai! Semua berkas audit tersimpan di results/ ==")


if __name__ == "__main__":
    main()
