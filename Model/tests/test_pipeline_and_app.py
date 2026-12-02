"""Tes otomatis untuk modul modeling, metrik, dan aplikasi web FastAPI."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from modeling import compute_metrics  # noqa: E402


def test_compute_metrics_perfect():
    y = np.array([500e6, 1000e6, 1500e6])
    m = compute_metrics(y, y)
    assert m["rmse_rp"] == pytest.approx(0.0)
    assert m["mae_rp"] == pytest.approx(0.0)
    assert m["mape_pct"] == pytest.approx(0.0)
    assert m["r2_rp"] == pytest.approx(1.0)
    assert m["rmse_log"] == pytest.approx(0.0)


def test_compute_metrics_clips_negative_pred():
    y_true = np.array([100e6, 200e6])
    y_pred = np.array([-50e6, 200e6])
    m = compute_metrics(y_true, y_pred)
    assert np.isfinite(m["rmse_log"])
    assert m["mae_rp"] == pytest.approx(50e6)


def test_fastapi_endpoints_with_saved_model():
    baseline_path = ROOT / "models" / "baseline_lgbm.joblib"
    if not baseline_path.exists():
        pytest.skip("models/baseline_lgbm.joblib belum dibuat")

    os.environ.setdefault("APP_MODEL_PATH", str(baseline_path))
    from app.main import app, get_state

    get_state.cache_clear()
    client = TestClient(app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_meta = client.get("/api/metadata")
    assert r_meta.status_code == 200
    meta = r_meta.json()
    assert "Lowokwaru" in meta["kecamatan_to_kelurahan"]

    r_pred = client.post("/api/predict", json={
        "kecamatan": "Lowokwaru",
        "kelurahan": "Tunggulwulung",
        "luas_tanah_m2": 120,
        "luas_bangunan_m2": 100,
        "jumlah_kamar_tidur": 3,
        "jumlah_kamar_mandi": 2,
    })
    assert r_pred.status_code == 200
    body = r_pred.json()
    assert body["predicted_price_rp"] > 0
    assert body["estimasi_harga"] == body["predicted_price_rp"]
    assert body["demo"] is False
    assert body["njop_bumi_m2_used"] is not None
    assert len(body["shap_contributions"]) == len(r_health.json()["features"])
    assert body["price_range"]["low_rp"] < body["estimasi_harga"] < body["price_range"]["high_rp"]
    assert len(body["consultant"]["id"]["paragraphs"]) == 3
    assert len(body["consultant"]["en"]["paragraphs"]) == 3
    assert len(body["comparables"]) == 3

    r_stats = client.get("/api/market-stats")
    assert r_stats.status_code == 200
    stats = r_stats.json()
    assert len(stats["kecamatan"]) == 5
    assert len(stats["kelurahan"]) == 57

    # Kotalama tanpa NJOP tetap berhasil diprediksi (D7)
    r_kotalama = client.post("/api/predict", json={
        "kecamatan": "Kedungkandang",
        "kelurahan": "Kotalama",
        "luas_tanah_m2": 90,
        "luas_bangunan_m2": 70,
        "jumlah_kamar_tidur": 2,
        "jumlah_kamar_mandi": 1,
    })
    assert r_kotalama.status_code == 200
    assert r_kotalama.json()["njop_bumi_m2_used"] is None

    # Kecamatan tidak valid -> 400
    r_bad = client.post("/api/predict", json={
        "kecamatan": "Jakarta Selatan",
        "kelurahan": "Kebayoran",
        "luas_tanah_m2": 100,
        "luas_bangunan_m2": 80,
        "jumlah_kamar_tidur": 2,
        "jumlah_kamar_mandi": 1,
    })
    assert r_bad.status_code == 400

    # Kasus negatif Black Box: luas tanah <= 0 -> 422
    r_zero_lt = client.post("/api/predict", json={
        "kecamatan": "Lowokwaru",
        "kelurahan": "Tunggulwulung",
        "luas_tanah_m2": 0,
        "luas_bangunan_m2": 80,
        "jumlah_kamar_tidur": 2,
        "jumlah_kamar_mandi": 1,
    })
    assert r_zero_lt.status_code == 422

    # Kasus negatif Black Box: luas bangunan negatif -> 422
    r_neg_lb = client.post("/api/predict", json={
        "kecamatan": "Lowokwaru",
        "kelurahan": "Tunggulwulung",
        "luas_tanah_m2": 100,
        "luas_bangunan_m2": -50,
        "jumlah_kamar_tidur": 2,
        "jumlah_kamar_mandi": 1,
    })
    assert r_neg_lb.status_code == 422

    # Kasus negatif Black Box: kolom wajib kosong -> 422
    r_empty = client.post("/api/predict", json={
        "kecamatan": "",
        "kelurahan": "Tunggulwulung",
        "luas_tanah_m2": 100,
        "luas_bangunan_m2": 80,
        "jumlah_kamar_tidur": 2,
        "jumlah_kamar_mandi": 1,
    })
    assert r_empty.status_code == 422

    # Verifikasi independensi rumah pembanding (tidak bergantung pada pred_rp)
    from app.consultant import find_comparables
    st = get_state()
    c_low = find_comparables(st["listings_df"], "Lowokwaru", "Tunggulwulung", 120, 100, 3, 2, pred_rp=100e6)
    c_high = find_comparables(st["listings_df"], "Lowokwaru", "Tunggulwulung", 120, 100, 3, 2, pred_rp=50_000e6)
    assert [c["id_listing"] for c in c_low] == [c["id_listing"] for c in c_high]
