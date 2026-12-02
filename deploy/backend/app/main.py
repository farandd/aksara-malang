"""Aplikasi Web Prediksi Harga Penawaran Rumah Kota Malang (FastAPI).

Jalankan dari root proyek `Model/`:
  .venv/bin/uvicorn app.main:app --reload --port 8000
"""
from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
APP_DIR = Path(__file__).resolve().parent
for d in (str(SRC_DIR), str(APP_DIR)):
    if d not in sys.path:
        sys.path.insert(0, d)

from common import load_config, p  # noqa: E402
from consultant import (  # noqa: E402
    build_consultant_analysis,
    build_market_stats,
    compute_price_range,
    find_comparables,
)
from modeling import load_bundle  # noqa: E402
from preprocess import inverse_target  # noqa: E402

FEATURE_LABELS = {
    "luas_tanah_m2": "Luas Tanah (m²)",
    "luas_bangunan_m2": "Luas Bangunan (m²)",
    "jumlah_kamar_tidur": "Kamar Tidur",
    "jumlah_kamar_mandi": "Kamar Mandi",
    "njop_bumi_m2": "NJOP Bumi / m²",
    "njop_bangunan_m2": "NJOP Bangunan / m²",
    "kecamatan": "Kecamatan",
    "kelurahan": "Kelurahan",
}

app = FastAPI(
    title="Prediksi Harga Rumah Kota Malang",
    description="LightGBM + Bayesian Optimization dengan analisis pasar otomatis (berbasis aturan), rumah pembanding independen, dan TreeSHAP",
    version="1.2.0",
)


def _resolve_model_path() -> Path:
    env_path = os.environ.get("APP_MODEL_PATH")
    if env_path:
        return Path(env_path)
    cfg = load_config()
    mdir = cfg["paths"]["models_dir"]
    for cand in [f"{mdir}/best_lgbm.joblib", f"{mdir}/best_bo_lgbm.joblib", f"{mdir}/best_rs_lgbm.joblib", f"{mdir}/baseline_lgbm.joblib"]:
        path = p(cand)
        if path.exists():
            return path
    raise FileNotFoundError("Belum ada model tersimpan di folder models/. Jalankan 05_baseline.py atau 06_tuning.py dulu.")


@lru_cache(maxsize=1)
def get_state() -> dict[str, Any]:
    model_path = _resolve_model_path()
    bundle = load_bundle(model_path)
    pp, model, meta = bundle["preprocessor"], bundle["model"], bundle.get("meta", {})

    cfg = load_config()
    kec_to_kel: dict[str, list[str]] = {k: [] for k in sorted(pp.label_maps_.get("kecamatan", {}).keys())}
    njop_csv = p(f"{cfg['paths']['interim_dir']}/njop_per_kelurahan.csv")
    if njop_csv.exists():
        ndf = pd.read_csv(njop_csv)
        for r in ndf.itertuples():
            if r.kecamatan in kec_to_kel and r.kelurahan in pp.label_maps_.get("kelurahan", {}):
                kec_to_kel[r.kecamatan].append(r.kelurahan)
    for _, (kel, kec) in cfg["data"].get("kelurahan_manual", {}).items():
        if kec in kec_to_kel and kel not in kec_to_kel[kec] and kel in pp.label_maps_.get("kelurahan", {}):
            kec_to_kel[kec].append(kel)
    for k in kec_to_kel:
        kec_to_kel[k] = sorted(set(kec_to_kel[k]))

    train_csv = p(f"{cfg['paths']['processed_dir']}/train.csv")
    if train_csv.exists():
        use_cols = [
            "id_listing",
            "judul_listing",
            "kecamatan",
            "kelurahan",
            "luas_tanah_m2",
            "luas_bangunan_m2",
            "jumlah_kamar_tidur",
            "jumlah_kamar_mandi",
            "harga",
            "njop_bumi_m2",
            "njop_bangunan_m2",
        ]
        listings_df = pd.read_csv(train_csv, usecols=lambda c: c in use_cols)
        listings_df = listings_df[(listings_df["harga"] > 0) & (listings_df["luas_tanah_m2"] > 0) & (listings_df["luas_bangunan_m2"] > 0)].copy()
    else:
        listings_df = pd.DataFrame(columns=["id_listing", "judul_listing", "kecamatan", "kelurahan", "luas_tanah_m2", "luas_bangunan_m2", "jumlah_kamar_tidur", "jumlah_kamar_mandi", "harga"])

    market_stats = build_market_stats(listings_df, pp.njop_lookup_, kec_to_kel, meta)

    return {
        "model_path": str(model_path),
        "pp": pp,
        "model": model,
        "meta": meta,
        "kec_to_kel": kec_to_kel,
        "listings_df": listings_df,
        "market_stats": market_stats,
    }


def format_rupiah(val: float) -> str:
    if val >= 1e9:
        return f"Rp {val / 1e9:,.2f} Miliar".replace(",", "X").replace(".", ",").replace("X", ".")
    if val >= 1e6:
        return f"Rp {val / 1e6:,.1f} Juta".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"Rp {val:,.0f}".replace(",", ".")


class PredictRequest(BaseModel):
    kecamatan: str = Field(..., min_length=1)
    kelurahan: str = Field(..., min_length=1)
    luas_tanah_m2: float = Field(..., gt=0, le=50000)
    luas_bangunan_m2: float = Field(..., gt=0, le=50000)
    jumlah_kamar_tidur: float = Field(..., ge=0, le=100)
    jumlah_kamar_mandi: float = Field(..., ge=0, le=100)
    njop_bumi_m2: float | None = Field(default=None, ge=0)
    njop_bangunan_m2: float | None = Field(default=None, ge=0)


@app.get("/")
def index():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/api/health")
def health():
    st = get_state()
    return {
        "status": "ok",
        "model_name": st["meta"].get("model_name", "LightGBM"),
        "features": st["pp"].feature_names_,
        "test_metrics": st["meta"].get("test_metrics", {}),
    }


@app.get("/api/metadata")
def metadata():
    st = get_state()
    pp = st["pp"]
    njop_clean = {
        kel: {
            k: (None if pd.isna(v) else float(v))
            for k, v in vals.items()
        }
        for kel, vals in pp.njop_lookup_.items()
    }
    return {
        "kecamatan_to_kelurahan": st["kec_to_kel"],
        "njop_lookup": njop_clean,
        "model_name": st["meta"].get("model_name", "LightGBM"),
        "test_metrics": st["meta"].get("test_metrics", {}),
    }


@app.get("/api/market-stats")
def market_stats():
    st = get_state()
    ms = st["market_stats"]
    return {
        "overview": ms["overview"],
        "kecamatan": ms["kecamatan"],
        "kelurahan": ms["kelurahan"],
    }


@app.post("/api/predict")
def predict(req: PredictRequest):
    st = get_state()
    pp, model = st["pp"], st["model"]

    if req.kecamatan not in pp.label_maps_.get("kecamatan", {}):
        raise HTTPException(status_code=400, detail=f"Kecamatan tidak dikenal: {req.kecamatan}")

    row = pd.DataFrame([{
        "kecamatan": req.kecamatan,
        "kelurahan": req.kelurahan,
        "luas_tanah_m2": req.luas_tanah_m2,
        "luas_bangunan_m2": req.luas_bangunan_m2,
        "jumlah_kamar_tidur": req.jumlah_kamar_tidur,
        "jumlah_kamar_mandi": req.jumlah_kamar_mandi,
        "njop_bumi_m2": np.nan if req.njop_bumi_m2 is None else req.njop_bumi_m2,
        "njop_bangunan_m2": np.nan if req.njop_bangunan_m2 is None else req.njop_bangunan_m2,
    }])

    X = pp.transform(row)
    pred_log = float(model.predict(X)[0])
    pred_rp = float(max(inverse_target(pred_log), 0.0))
    price_per_m2 = pred_rp / req.luas_tanah_m2

    # TreeSHAP langsung dari LightGBM C++ (instan tanpa memuat matplotlib/shap)
    shap_vals = np.asarray(model.predict(X, pred_contrib=True))[0, :-1]
    raw_display = {
        "luas_tanah_m2": f"{req.luas_tanah_m2:g} m²",
        "luas_bangunan_m2": f"{req.luas_bangunan_m2:g} m²",
        "jumlah_kamar_tidur": f"{req.jumlah_kamar_tidur:g}",
        "jumlah_kamar_mandi": f"{req.jumlah_kamar_mandi:g}",
        "njop_bumi_m2": "-" if pd.isna(X.iloc[0].get("njop_bumi_m2")) else format_rupiah(float(X.iloc[0]["njop_bumi_m2"])),
        "njop_bangunan_m2": "-" if pd.isna(X.iloc[0].get("njop_bangunan_m2")) else format_rupiah(float(X.iloc[0]["njop_bangunan_m2"])),
        "kecamatan": req.kecamatan,
        "kelurahan": req.kelurahan,
    }

    contributions = sorted(
        [
            {
                "feature": feat,
                "label": FEATURE_LABELS.get(feat, feat),
                "display_value": raw_display.get(feat, ""),
                "shap_log": round(float(sv), 4),
            }
            for feat, sv in zip(pp.feature_names_, shap_vals)
        ],
        key=lambda d: abs(d["shap_log"]),
        reverse=True,
    )

    njop_b = X.iloc[0]["njop_bumi_m2"] if "njop_bumi_m2" in X else np.nan
    njop_bg = X.iloc[0]["njop_bangunan_m2"] if "njop_bangunan_m2" in X else np.nan
    njop_b_used = None if pd.isna(njop_b) else float(njop_b)
    njop_bg_used = None if pd.isna(njop_bg) else float(njop_bg)

    price_range = compute_price_range(pred_rp)
    consultant = build_consultant_analysis(
        kecamatan=req.kecamatan,
        kelurahan=req.kelurahan,
        luas_tanah_m2=req.luas_tanah_m2,
        luas_bangunan_m2=req.luas_bangunan_m2,
        jumlah_kamar_tidur=req.jumlah_kamar_tidur,
        jumlah_kamar_mandi=req.jumlah_kamar_mandi,
        pred_rp=pred_rp,
        price_per_m2=price_per_m2,
        njop_bumi=njop_b_used,
        njop_bangunan=njop_bg_used,
        contributions=contributions,
        market_stats=st["market_stats"],
        price_range=price_range,
    )
    comparables = find_comparables(
        listings_df=st["listings_df"],
        kecamatan=req.kecamatan,
        kelurahan=req.kelurahan,
        luas_tanah_m2=req.luas_tanah_m2,
        luas_bangunan_m2=req.luas_bangunan_m2,
        jumlah_kamar_tidur=req.jumlah_kamar_tidur,
        jumlah_kamar_mandi=req.jumlah_kamar_mandi,
        pred_rp=pred_rp,
        top_k=3,
    )

    return {
        "estimasi_harga": round(pred_rp),
        "demo": False,
        "predicted_price_rp": round(pred_rp),
        "predicted_price_formatted": format_rupiah(pred_rp),
        "price_per_m2_land_rp": round(price_per_m2),
        "njop_bumi_m2_used": njop_b_used,
        "njop_bangunan_m2_used": njop_bg_used,
        "model_name": st["meta"].get("model_name", "LightGBM"),
        "price_range": price_range,
        "consultant": consultant,
        "shap_contributions": contributions,
        "comparables": comparables,
    }
