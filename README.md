# Aksara — Aplikasi Web Prediksi Harga Penawaran Rumah Kota Malang

> **Nama:** Farand Febriansyah  
> **NRP:** 5027231084  
> **Program Studi:** S-1 Teknologi Informasi, FTEIC — Institut Teknologi Sepuluh Nopember (ITS) Surabaya  
> **Topik Tugas Akhir:** *Penerapan LightGBM Berbasis Optimasi Hyperparameter Bayesian untuk Prediksi Harga Penawaran Rumah di Kota Malang*

[![Live Website](https://img.shields.io/badge/Live%20Website-aksara--malang.vercel.app-6D4C3D?style=for-the-badge)](https://aksara-malang.vercel.app)
[![Live API](https://img.shields.io/badge/FastAPI%20Backend-aksara--api--sooty.vercel.app-2E7D32?style=for-the-badge)](https://aksara-api-sooty.vercel.app/api/health)
[![Next.js 14](https://img.shields.io/badge/Next.js-14-000000?style=for-the-badge&logo=next.js)](https://nextjs.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Python%203.13-009688?style=for-the-badge&logo=fastapi)](https://fastapi.tiangolo.com/)
[![LightGBM](https://img.shields.io/badge/Model-LightGBM%20%2B%20Bayesian%20Opt-1F4E79?style=for-the-badge)](https://lightgbm.readthedocs.io/)

---

## Tentang Aksara

**Aksara** adalah aplikasi web valuasi properti residensial berbasis *Machine Learning* untuk **Kota Malang** (mencakup seluruh **5 kecamatan dan 57 kelurahan**). Tidak sekadar menampilkan satu angka estimasi harga, Aksara dirancang dengan pendekatan *explainable valuation* yang memadukan model **LightGBM + Bayesian Optimization (Optuna TPE, 100 trial × 5 seed)**, data resmi **NJOP BAPENDA Kota Malang (2026)**, interpretabilitas **TreeSHAP lokal**, **rentang harga empiris OOF CV (80%)**, **Analisis Pasar Otomatis (berbasis aturan)**, serta **3 rumah pembanding independen** dari pasar.

---

## Fitur Utama Aplikasi Web Aksara

1. **Formulir Estimasi & Pilihan Berjenjang 57 Kelurahan** — Mendukung seluruh 5 kecamatan dan 57 kelurahan Kota Malang lengkap dengan pratinjau NJOP & median pasar otomatis serta 3 *Quick Fill Presets* (*Subsidi 60/36*, *Keluarga 120/90*, *Mewah 250/220*).
2. **Laporan Valuasi & Rentang Harga Empiris (80% OOF CV)** — Menampilkan estimasi harga titik, rentang harga empiris berbasis kuantil P10–P90 galat *out-of-fold* 5-Fold CV data latih (cakupan uji terukur **80,12%**, tanpa kebocoran data uji), harga per m² tanah, serta posisi harga terhadap median kelurahan dan kecamatan.
3. **Analisis Pasar Otomatis (Berbasis Aturan, ID/EN)** — Sintesis narasi 3 paragraf deterministik berbasis aturan yang merangkum profil wilayah, faktor pendorong harga TreeSHAP, rasio NJOP, dan acuan rentang pasar.
4. **Kartu Referensi NJOP BAPENDA & Grafik TreeSHAP Lokal** — Menampilkan NJOP Bumi/m² dan NJOP Bangunan/m² otomatis beserta kontribusi lokal tiap fitur (`pred_contrib=True` C++ LightGBM) dengan latensi hangat rata-rata **11,44 ms** (p95 **12,50 ms**).
5. **3 Rumah Pembanding Independen (*Comparable Listings*)** — Mencari 3 properti nyata paling mirip dari 10.239 listing data latih murni berdasarkan lokasi dan spesifikasi fisik (tanpa bergantung pada harga prediksi model).
6. **Perbandingan Skenario Berdampingan (*Side-by-Side Comparison*)** — Menyimpan hingga 3 skenario estimasi untuk membandingkan selisih harga antar kelurahan atau spesifikasi secara langsung, dilengkapi fitur **Salin Ringkasan** dan **Cetak / PDF**.
7. **Eksplorasi Peta Harga 5 Kecamatan & Direktori Cek NJOP 57 Kelurahan** — Visualisasi median harga per kecamatan serta tabel interaktif pencarian NJOP seluruh 57 kelurahan Kota Malang.

---

## Arsitektur Sistem

```text
Browser Pengguna (ID / EN)
        │
        ▼
┌─────────────────────────────────────────────┐
│  Frontend — Next.js 14 (Website/aksara)     │
│  • App Router + Tailwind CSS                │
│  • Proxy API: /api/predict, /api/market-stats│
│  • Deploy: https://aksara-malang.vercel.app │
└──────────────────────┬──────────────────────┘
                       │ HTTPS (BACKEND_URL)
                       ▼
┌─────────────────────────────────────────────┐
│  Backend — FastAPI Container (deploy/backend)│
│  • LightGBM + BO (models/best_bo_lgbm.joblib)│
│  • TreeSHAP C++ (pred_contrib=True)         │
│  • Konsultan Properti AI & Comparable Finder │
│  • Deploy: https://aksara-api-sooty.vercel.app│
└─────────────────────────────────────────────┘
```

---

## Ringkasan Kinerja Model & Evaluasi UAT

| Metrik Evaluasi | Hasil pada Data Uji (`N = 2.560`) |
| :--- | :--- |
| **Model Terpilih (berdasarkan CV-RMSE log terendah)** | LightGBM + Bayesian Optimization (Optuna TPE, 100 trial × 5 seed; seed produksi = 99) |
| **Dataset Unik** | 12.799 listing unik Pinhome.id Kota Malang (10.239 latih / 2.560 uji; 8 fitur final) |
| **R² (Skala Log)** | **0,8746** (rata-rata 5 seed: `0,8736 ± 0,0011`) |
| **RMSE (Skala Log)** | **0,3455** (rata-rata 5 seed: `0,3470 ± 0,0015`) |
| **MAE** | **Rp 622,87 Juta** (95% CI `[553,04; 699,68]` jt; rata-rata 5 seed: `Rp 624,41 ± 1,52 jt`) |
| **MAPE / Median APE** | **25,35%** / **16,97%** |
| **Cakupan Rentang Empiris OOF (P10–P90)** | **80,12%** pada data uji (target 80%) |
| **Pengujian Otomatis & Paritas Web** | **38 / 38 lulus** (`pytest`); paritas 30 input **0 Rp selisih**; latensi hangat **11,44 ms** (p95 **12,50 ms**) |
| **Evaluasi Awal UAT (`N = 5`, anonim R1–R5)** | **89,87%** (rata-rata Likert 4,49/5,00; evaluasi awal dengan sampel terbatas) |

---

## Struktur Folder Repository

```text
.
├── Website/aksara/        # Frontend Next.js 14 (UI editorial, Estimator, ValuationReport, MarketInsights)
├── deploy/backend/        # Paket produksi ramping FastAPI + Dockerfile.vercel (Python 3.13 + libgomp1)
├── Model/                 # Pipeline ML lengkap (EDA, preprocessing anti-leakage, tuning BO, SHAP, FastAPI, 38 pytest)
│   ├── app/               # FastAPI main.py & consultant.py
│   ├── src/               # Skrip 01_standardize.py s.d. 08_shap.py
│   ├── models/            # Artefak model .joblib (best_bo_lgbm.joblib)
│   ├── data/              # Dataset terproses & NJOP per kelurahan
│   ├── results/           # Tabel evaluasi & grafik EDA/SHAP/UAT
│   └── tests/             # Unit & integration tests (38 pytest)
└── README.md
```

---

## Menjalankan Secara Lokal

### 1. Backend FastAPI (`Model/`)
```bash
cd Model
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

### 2. Frontend Next.js (`Website/aksara/`)
```bash
cd Website/aksara
npm install
echo "BACKEND_URL=http://127.0.0.1:8000" > .env.local
npm run dev
```
Buka `http://localhost:3000` di browser.

---

## Deployment Otomatis via GitHub + Vercel

Repository ini dikonfigurasi sebagai *monorepo* untuk dua proyek Vercel yang terhubung langsung ke branch `main`:

| Proyek Vercel | Root Directory | Framework / Runtime | Environment Variable |
| :--- | :--- | :--- | :--- |
| **`aksara-api`** | `deploy/backend` | Container (`Dockerfile.vercel`, Python 3.13 + `libgomp1`) | — |
| **`aksara-malang`** | `Website/aksara` | Next.js 14 | `BACKEND_URL=https://aksara-api-sooty.vercel.app` |
