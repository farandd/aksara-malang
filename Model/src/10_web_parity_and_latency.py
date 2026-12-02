"""Tahap 10 — Uji Paritas Prediksi 30 Input (FastAPI vs Model Langsung) & Benchmark Latensi 30 Request.

Jalankan dari root proyek:  python src/10_web_parity_and_latency.py
Keluaran :
  results/web_parity_30_inputs.csv
  results/web_parity_and_latency.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from common import load_config, p  # noqa: E402
from modeling import load_bundle  # noqa: E402
from preprocess import drop_invalid_rows, inverse_target  # noqa: E402


def main():
    cfg = load_config()
    pdir, mdir, rdir = cfg["paths"]["processed_dir"], cfg["paths"]["models_dir"], cfg["paths"]["results_dir"]
    model_path = p(f"{mdir}/best_lgbm.joblib")
    os.environ["APP_MODEL_PATH"] = str(model_path)

    bundle = load_bundle(model_path)
    pp, model = bundle["preprocessor"], bundle["model"]

    test_df = drop_invalid_rows(pd.read_csv(p(f"{pdir}/test.csv")))
    # Ambil 30 sampel representatif merata di 5 kecamatan & 5 kuantil harga (termasuk Kotalama jika ada)
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(test_df), size=30, replace=False)
    sample_df = test_df.iloc[sample_idx].reset_index(drop=True)

    # Cold start measurement (fresh state load + first /api/predict)
    from app.main import app, get_state  # noqa: E402
    get_state.cache_clear()
    client = TestClient(app)

    t_cold0 = time.perf_counter()
    r_cold = client.post("/api/predict", json={
        "kecamatan": str(sample_df.loc[0, "kecamatan"]),
        "kelurahan": str(sample_df.loc[0, "kelurahan"]),
        "luas_tanah_m2": float(sample_df.loc[0, "luas_tanah_m2"]),
        "luas_bangunan_m2": float(sample_df.loc[0, "luas_bangunan_m2"]),
        "jumlah_kamar_tidur": float(sample_df.loc[0, "jumlah_kamar_tidur"]) if pd.notna(sample_df.loc[0, "jumlah_kamar_tidur"]) else 3.0,
        "jumlah_kamar_mandi": float(sample_df.loc[0, "jumlah_kamar_mandi"]) if pd.notna(sample_df.loc[0, "jumlah_kamar_mandi"]) else 2.0,
    })
    cold_ms = (time.perf_counter() - t_cold0) * 1000.0
    assert r_cold.status_code == 200

    # 30-input parity + warm latency benchmark
    rows = []
    warm_latencies_ms = []
    for i, r in sample_df.iterrows():
        kt = float(r["jumlah_kamar_tidur"]) if pd.notna(r["jumlah_kamar_tidur"]) else 3.0
        km = float(r["jumlah_kamar_mandi"]) if pd.notna(r["jumlah_kamar_mandi"]) else 2.0
        payload = {
            "kecamatan": str(r["kecamatan"]),
            "kelurahan": str(r["kelurahan"]),
            "luas_tanah_m2": float(r["luas_tanah_m2"]),
            "luas_bangunan_m2": float(r["luas_bangunan_m2"]),
            "jumlah_kamar_tidur": kt,
            "jumlah_kamar_mandi": km,
        }

        # Direct notebook/pipeline prediction
        row_df = pd.DataFrame([{**payload, "njop_bumi_m2": np.nan, "njop_bangunan_m2": np.nan}])
        X = pp.transform(row_df)
        direct_rp = round(float(max(inverse_target(float(model.predict(X)[0])), 0.0)))

        # FastAPI prediction + warm latency
        t0 = time.perf_counter()
        resp = client.post("/api/predict", json=payload)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert resp.status_code == 200, f"Row {i} failed: {resp.text}"
        body = resp.json()
        api_rp = int(body["predicted_price_rp"])
        diff_rp = abs(api_rp - direct_rp)

        warm_latencies_ms.append(elapsed_ms)
        rows.append({
            "no": i + 1,
            "id_listing": int(r["id_listing"]),
            "kecamatan": payload["kecamatan"],
            "kelurahan": payload["kelurahan"],
            "luas_tanah_m2": payload["luas_tanah_m2"],
            "luas_bangunan_m2": payload["luas_bangunan_m2"],
            "kt": kt,
            "km": km,
            "direct_pred_rp": direct_rp,
            "api_pred_rp": api_rp,
            "abs_diff_rp": diff_rp,
            "latency_ms": round(elapsed_ms, 2),
        })

    parity_df = pd.DataFrame(rows)
    parity_df.to_csv(p(f"{rdir}/web_parity_30_inputs.csv"), index=False)

    lat_arr = np.array(warm_latencies_ms, dtype=float)
    summary = {
        "n_inputs": len(rows),
        "n_exact_match": int((parity_df["abs_diff_rp"] == 0).sum()),
        "max_abs_diff_rp": int(parity_df["abs_diff_rp"].max()),
        "cold_start_ms": round(cold_ms, 2),
        "warm_n_requests": len(warm_latencies_ms),
        "warm_mean_ms": round(float(lat_arr.mean()), 2),
        "warm_std_ms": round(float(lat_arr.std(ddof=1)), 2),
        "warm_median_ms": round(float(np.median(lat_arr)), 2),
        "warm_p95_ms": round(float(np.percentile(lat_arr, 95)), 2),
        "warm_min_ms": round(float(lat_arr.min()), 2),
        "warm_max_ms": round(float(lat_arr.max()), 2),
    }
    with open(p(f"{rdir}/web_parity_and_latency.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("== Hasil Uji Paritas 30 Input & Benchmark Latensi 30 Request ==")
    print(json.dumps(summary, indent=2))
    assert summary["max_abs_diff_rp"] == 0, "Paritas tidak nol!"


if __name__ == "__main__":
    main()
