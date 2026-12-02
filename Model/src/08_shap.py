"""Tahap 08 — Interpretabilitas model menggunakan SHAP (TreeExplainer).

Jalankan dari root proyek:  python src/08_shap.py
Masukan  :
  data/processed/test.csv
  models/best_bo_lgbm.joblib
Keluaran :
  results/shap_importance.csv
  results/shap/01_shap_bar.png
  results/shap/02_shap_beeswarm.png
  results/shap/03_shap_dependence.png
  results/shap/04_shap_waterfall_contoh.png
"""
from __future__ import annotations

import io
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd
from PIL import Image
import shap

from common import load_config, p
from modeling import load_bundle
from preprocess import drop_invalid_rows


def main():
    cfg = load_config()
    pdir, mdir, rdir = cfg["paths"]["processed_dir"], cfg["paths"]["models_dir"], cfg["paths"]["results_dir"]
    shap_dir = p(f"{rdir}/shap/.keep").parent

    bundle_path = p(f"{mdir}/best_lgbm.joblib") if p(f"{mdir}/best_lgbm.joblib").exists() else p(f"{mdir}/best_bo_lgbm.joblib")
    bundle = load_bundle(bundle_path)
    pp, model = bundle["preprocessor"], bundle["model"]

    test_df = drop_invalid_rows(pd.read_csv(p(f"{pdir}/test.csv")))
    X_te = pp.transform(test_df)

    print(f"== Tahap 08: Analisis SHAP ({len(X_te)} baris data uji) ==")
    explainer = shap.TreeExplainer(model)
    shap_exp = explainer(X_te)
    shap_vals = shap_exp.values

    # 1. Tabel global feature importance
    mean_abs = np.abs(shap_vals).mean(axis=0)
    imp_df = (
        pd.DataFrame({"fitur": pp.feature_names_, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    imp_df["kontribusi_pct"] = 100.0 * imp_df["mean_abs_shap"] / imp_df["mean_abs_shap"].sum()
    imp_df.to_csv(p(f"{rdir}/shap_importance.csv"), index=False)
    print(imp_df.to_string(index=False))

    # 2. Bar plot
    plt.figure(figsize=(8.8, 5.0))
    shap.plots.bar(shap_exp, show=False)
    plt.title("Global Feature Importance (Mean |SHAP|, Skala log1p Harga)", fontsize=11.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(shap_dir / "01_shap_bar.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 3. Beeswarm summary plot
    plt.figure(figsize=(9.2, 5.4))
    shap.plots.beeswarm(shap_exp, show=False)
    plt.title("Distribusi Dampak Fitur (SHAP Beeswarm)", fontsize=11.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(shap_dir / "02_shap_beeswarm.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 4. Dependence plot untuk 4 fitur numerik teratas
    num_candidates = [f for f in imp_df["fitur"] if f not in pp.categorical_features_][:4]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.8))
    for ax, feat in zip(axes.ravel(), num_candidates):
        if feat == "jumlah_kamar_tidur":
            # Saring 2 outlier typo ekstrem (>100 kamar) hanya untuk visualisasi agar skala kelipatan 10 terbaca jelas
            mask = X_te[feat].fillna(0) <= 100
            n_hidden = int((~mask).sum())
            shap.dependence_plot(
                feat,
                shap_vals[mask.values],
                X_te.loc[mask],
                ax=ax,
                show=False,
                alpha=0.35,
            )
            ax.set_xlim(-2, 90)
            ax.xaxis.set_major_locator(MultipleLocator(10))
            if n_hidden > 0:
                ax.text(
                    0.98,
                    0.04,
                    f"*{n_hidden} outlier ekstrem (>100) tidak ditampilkan",
                    transform=ax.transAxes,
                    ha="right",
                    va="bottom",
                    fontsize=8,
                    style="italic",
                    color="#555555",
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#DDDDDD", alpha=0.88),
                )
        else:
            shap.dependence_plot(feat, shap_vals, X_te, ax=ax, show=False, alpha=0.35)
            if feat == "jumlah_kamar_mandi":
                ax.xaxis.set_major_locator(MultipleLocator(10))
        ax.set_title(f"SHAP Dependence: {feat}", fontsize=11, fontweight="bold")
    fig.tight_layout(pad=1.8)
    fig.savefig(shap_dir / "03_shap_dependence.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 5. Waterfall contoh lokal (kuantil rendah, menengah, tinggi)
    # Catatan: shap.plots.waterfall mengatur ulang ukuran figure secara internal,
    # sehingga tiap sampel dirender pada figure terpisah lalu digabung vertikal agar tidak tumpang tindih.
    preds = np.expm1(model.predict(X_te))
    order = np.argsort(preds)
    sample_idxs = [int(order[int(0.10 * len(order))]), int(order[int(0.50 * len(order))]), int(order[int(0.90 * len(order))])]
    labels = ["Segmen Terjangkau (P10)", "Segmen Menengah (P50)", "Segmen Mewah (P90)"]

    panel_images = []
    for idx, lab in zip(sample_idxs, labels):
        aktual_jt = test_df.iloc[idx]["harga"] / 1e6
        pred_jt = preds[idx] / 1e6
        kel = test_df.iloc[idx]["kelurahan"]

        # Buat salinan Explanation dengan nilai data ramah-baca (mis. NJOP dalam jt/m²) agar label kiri tidak bertumpuk
        exp_i = shap.Explanation(
            values=shap_exp[idx].values,
            base_values=shap_exp[idx].base_values,
            data=shap_exp[idx].data,
            feature_names=list(pp.feature_names_),
        )

        fig = plt.figure(figsize=(10.5, 4.4))
        shap.plots.waterfall(exp_i, max_display=8, show=False)
        fig = plt.gcf()
        fig.set_size_inches(10.5, 4.4)
        fig.suptitle(
            f"{lab} — {kel} | Aktual: Rp {aktual_jt:,.0f} jt | Prediksi: Rp {pred_jt:,.0f} jt",
            fontsize=11.5,
            fontweight="bold",
            y=0.98,
        )
        plt.subplots_adjust(left=0.31, right=0.94, top=0.84, bottom=0.17)

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=300, bbox_inches="tight", pad_inches=0.22, facecolor="white")
        plt.close(fig)
        buf.seek(0)
        panel_images.append(Image.open(buf).convert("RGB"))

    # Gabungkan 3 panel waterfall secara vertikal dengan jarak bersih
    gap = 36
    max_w = max(im.width for im in panel_images)
    total_h = sum(im.height for im in panel_images) + gap * (len(panel_images) - 1) + 30
    canvas = Image.new("RGB", (max_w, total_h), "white")
    y_cursor = 15
    for im in panel_images:
        x_offset = (max_w - im.width) // 2
        canvas.paste(im, (x_offset, y_cursor))
        y_cursor += im.height + gap
    canvas.save(shap_dir / "04_shap_waterfall_contoh.png", dpi=(300, 300))
    print(f"\nGrafik SHAP tersimpan di {shap_dir}/")


if __name__ == "__main__":
    main()
