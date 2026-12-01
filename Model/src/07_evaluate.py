"""Tahap 07 — Evaluasi akhir pada data uji, studi ablasi NJOP, dan analisis error.

Jalankan dari root proyek:  python src/07_evaluate.py
Masukan  :
  data/processed/train.csv, test.csv
  models/baseline_lgbm.joblib, best_rs_lgbm.joblib, best_bo_lgbm.joblib
  results/tuning_summary.csv, tuning_trials.csv, tuning_best_params.json
Keluaran :
  results/evaluasi_test_utama.csv
  results/evaluasi_multiseed.csv
  results/ablasi_njop.csv
  results/error_per_kecamatan.csv
  results/error_per_kuantil.csv
  results/prediksi_test_bo.csv
  results/evaluasi/*.png
"""
from __future__ import annotations

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from common import load_config, p
from modeling import compute_metrics, evaluate_on_test, fit_full_lgbm, load_bundle, run_cv_lgbm

sns.set_theme(style="whitegrid", font_scale=1.0)


def group_error_table(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    rows = []
    for g, sub in df.groupby(group_col, observed=True):
        m = compute_metrics(sub["y_true"].to_numpy(), sub["y_pred"].to_numpy())
        rows.append({
            group_col: g,
            "n": len(sub),
            "median_harga_jt": round(sub["y_true"].median() / 1e6, 2),
            "rmse_jt": round(m["rmse_rp"] / 1e6, 2),
            "mae_jt": round(m["mae_rp"] / 1e6, 2),
            "mape_pct": round(m["mape_pct"], 2),
            "r2_rp": round(m["r2_rp"], 4),
            "r2_log": round(m["r2_log"], 4),
        })
    return pd.DataFrame(rows)


def plot_tuning_convergence(trials_df: pd.DataFrame, out_path: Path) -> None:
    if trials_df.empty:
        return
    df = trials_df.sort_values(["method", "seed", "trial"]).copy()
    df["best_so_far"] = df.groupby(["method", "seed"])["rmse_log"].cummin()
    agg = df.groupby(["method", "trial"])["best_so_far"].agg(["mean", "std"]).reset_index()

    fig, ax = plt.subplots(figsize=(8, 4.8))
    for method, label, color in [("RS", "Random Search", "#64748b"), ("BO", "Bayesian Optimization (TPE)", "#2563eb")]:
        sub = agg[agg["method"] == method]
        if sub.empty:
            continue
        ax.plot(sub["trial"] + 1, sub["mean"], label=label, color=color, linewidth=2)
        if sub["std"].notna().any():
            ax.fill_between(sub["trial"] + 1, sub["mean"] - sub["std"], sub["mean"] + sub["std"], color=color, alpha=0.15)
    ax.set(title="Konvergensi Optimasi Hyperparameter (CV RMSE Log)", xlabel="Trial ke-", ylabel="Best-so-far CV RMSE (log1p)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_actual_vs_pred(pred_df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 5))
    y_t = pred_df["y_true"] / 1e6
    y_p = pred_df["y_pred"] / 1e6

    ax[0].scatter(y_t, y_p, alpha=0.28, s=14, color="#2563eb")
    lim = max(y_t.quantile(0.99), y_p.quantile(0.99))
    ax[0].plot([0, lim], [0, lim], "r--", lw=1.5)
    ax[0].set(xlim=(0, lim), ylim=(0, lim), title="Aktual vs Prediksi (Rp Juta, s.d. P99)",
              xlabel="Harga Aktual (Rp Juta)", ylabel="Harga Prediksi (Rp Juta)")

    lt, lp = np.log1p(pred_df["y_true"]), np.log1p(pred_df["y_pred"])
    ax[1].scatter(lt, lp, alpha=0.28, s=14, color="#059669")
    mn, mx = min(lt.min(), lp.min()), max(lt.max(), lp.max())
    ax[1].plot([mn, mx], [mn, mx], "r--", lw=1.5)
    ax[1].set(title="Aktual vs Prediksi (Skala log1p)", xlabel="log1p(Harga Aktual)", ylabel="log1p(Harga Prediksi)")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_error_segments(err_kec: pd.DataFrame, err_q: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.8))
    sns.barplot(data=err_kec.sort_values("mape_pct"), x="kecamatan", y="mape_pct", ax=ax[0], color="#3b82f6")
    ax[0].set(title="MAPE (%) per Kecamatan (Data Uji)", xlabel="Kecamatan", ylabel="MAPE (%)")
    ax[0].tick_params(axis="x", rotation=20)

    sns.barplot(data=err_q, x="kuantil_harga", y="mape_pct", ax=ax[1], color="#10b981")
    ax[1].set(title="MAPE (%) per Kuantil Harga (Data Uji)", xlabel="Kuantil Harga", ylabel="MAPE (%)")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    cfg = load_config()
    pdir, mdir, rdir = cfg["paths"]["processed_dir"], cfg["paths"]["models_dir"], cfg["paths"]["results_dir"]
    eval_dir = p(f"{rdir}/evaluasi/.keep").parent

    train_df = pd.read_csv(p(f"{pdir}/train.csv"))
    test_df = pd.read_csv(p(f"{pdir}/test.csv"))

    # 1. Perbandingan model utama di Test Set
    utama_rows = []
    bo_pred_df = None
    for name, fname in [
        ("LightGBM Default", "baseline_lgbm.joblib"),
        ("LightGBM + Random Search", "best_rs_lgbm.joblib"),
        ("LightGBM + Bayesian Opt", "best_bo_lgbm.joblib"),
    ]:
        bundle = load_bundle(p(f"{mdir}/{fname}"))
        m, pred_df = evaluate_on_test(bundle["preprocessor"], bundle["model"], test_df)
        utama_rows.append({"model": name, **m})
        if fname == "best_bo_lgbm.joblib":
            bo_pred_df = pred_df.merge(test_df[["id_listing", "kuantil_harga"]], on="id_listing", how="left")

    utama_df = pd.DataFrame(utama_rows)
    utama_df.to_csv(p(f"{rdir}/evaluasi_test_utama.csv"), index=False)
    print("== Perbandingan Model di Test Set ==")
    print(utama_df[["model", "rmse_rp", "mae_rp", "mape_pct", "r2_rp", "rmse_log"]].to_string(index=False))

    # 2. Ringkasan Multi-seed
    summary_path = p(f"{rdir}/tuning_summary.csv")
    if summary_path.exists():
        tsum = pd.read_csv(summary_path)
        ms = (
            tsum.groupby("method")[["cv_rmse_log", "cv_rmse_rp", "cv_mape_pct", "cv_r2_rp",
                                    "test_rmse_log", "test_rmse_rp", "test_mae_rp", "test_mape_pct", "test_r2_rp"]]
            .agg(["mean", "std"])
        )
        ms.columns = [f"{c}_{s}" for c, s in ms.columns]
        ms.reset_index().to_csv(p(f"{rdir}/evaluasi_multiseed.csv"), index=False)

    # 3. Studi Ablasi NJOP (dengan vs tanpa fitur NJOP)
    with open(p(f"{rdir}/tuning_best_params.json"), encoding="utf-8") as f:
        best_params_json = json.load(f)
    bo_info = best_params_json["BO"]
    bo_params = bo_info["params"]
    bo_seed = int(bo_info["seed"])

    abl_rows = []
    for use_njop, label in [(True, "Dengan NJOP"), (False, "Tanpa NJOP (Ablasi)")]:
        cv_m, _, _ = run_cv_lgbm(train_df, cfg, bo_params, seed=bo_seed, use_njop=use_njop, early_stopping_rounds=None)
        pp_ab, mod_ab = fit_full_lgbm(train_df, cfg, bo_params, seed=bo_seed, use_njop=use_njop)
        te_m, _ = evaluate_on_test(pp_ab, mod_ab, test_df)
        abl_rows.append({"konfigurasi": label, "split": "CV", **cv_m})
        abl_rows.append({"konfigurasi": label, "split": "Test", **te_m})
    abl_df = pd.DataFrame(abl_rows)
    abl_df.to_csv(p(f"{rdir}/ablasi_njop.csv"), index=False)
    print("\n== Studi Ablasi NJOP (LightGBM + BO) ==")
    print(abl_df[["konfigurasi", "split", "rmse_rp", "mae_rp", "mape_pct", "r2_rp", "rmse_log"]].to_string(index=False))

    # 4. Analisis Error Model Terbaik (BO)
    assert bo_pred_df is not None
    err_kec = group_error_table(bo_pred_df, "kecamatan")
    err_q = group_error_table(bo_pred_df, "kuantil_harga")
    err_kec.to_csv(p(f"{rdir}/error_per_kecamatan.csv"), index=False)
    err_q.to_csv(p(f"{rdir}/error_per_kuantil.csv"), index=False)
    bo_pred_df.to_csv(p(f"{rdir}/prediksi_test_bo.csv"), index=False)

    # 5. Grafik Evaluasi
    trials_path = p(f"{rdir}/tuning_trials.csv")
    if trials_path.exists():
        plot_tuning_convergence(pd.read_csv(trials_path), eval_dir / "01_konvergensi_tuning.png")
    plot_actual_vs_pred(bo_pred_df, eval_dir / "02_aktual_vs_prediksi.png")
    plot_error_segments(err_kec, err_q, eval_dir / "03_error_per_segmen.png")
    print(f"\nGrafik evaluasi tersimpan di {eval_dir}/")


if __name__ == "__main__":
    main()
