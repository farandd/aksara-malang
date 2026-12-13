<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./Website/aksara/public/logo-aksara-white.png" />
  <source media="(prefers-color-scheme: light)" srcset="./Website/aksara/public/logo-aksara.png" />
  <img alt="Aksara Logo" src="./Website/aksara/public/logo-aksara.png" height="92" />
</picture>

# AKSARA — Estimasi Harga Rumah Kota Malang

### *Presisi Nilai Properti, Kepastian Keputusan.*

**Penerapan LightGBM Berbasis Optimasi Hyperparameter Bayesian untuk Prediksi Harga Penawaran Rumah di Kota Malang**

**Farand Febriansyah** · NRP `5027231084`  
S-1 Teknologi Informasi, FTEIC — **Institut Teknologi Sepuluh Nopember (ITS) Surabaya**  
Dosen Pembimbing: **Irzal Ahmad Sabilla, S.Kom., M.Kom.**

<br />

[![Live Website](https://img.shields.io/badge/Live%20Website-aksara--malang.vercel.app-6D4C3D?style=for-the-badge)](https://aksara-malang.vercel.app)
[![Live API](https://img.shields.io/badge/FastAPI%20Backend-aksara--api--sooty.vercel.app-2E7D32?style=for-the-badge)](https://aksara-api-sooty.vercel.app/api/health)
[![Next.js 14](https://img.shields.io/badge/Next.js%2014-TypeScript-000000?style=for-the-badge&logo=next.js&logoColor=white)](https://nextjs.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Python%203.13-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LightGBM](https://img.shields.io/badge/Model-LightGBM%20%2B%20Bayesian%20Opt-1F4E79?style=for-the-badge)](https://lightgbm.readthedocs.io/)

<br />

[Tentang](#tentang-aksara) · [Fitur Utama](#fitur-utama) · [Cara Kerja](#cara-kerja-aksara) · [Hasil & Visualisasi](#hasil--visualisasi) · [Catatan Penting](#batasan--catatan-penting) · [Akses Aplikasi](#akses-aplikasi)

</div>

---

<table>
  <tr>
    <td align="center" width="25%">
      <h3>12.799</h3>
      <sub><b>Data Rumah Kota Malang</b><br />5 Kecamatan · 57 Kelurahan</sub>
    </td>
    <td align="center" width="25%">
      <h3>87,5%</h3>
      <sub><b>Kesesuaian Pola Harga</b><br />Berdasarkan Data Pasar & NJOP</sub>
    </td>
    <td align="center" width="25%">
      <h3>Instan</h3>
      <sub><b>Estimasi & Penjelasan</b><br />Dilengkapi Faktor Penentu Harga</sub>
    </td>
    <td align="center" width="25%">
      <h3>89,87%</h3>
      <sub><b>Kelayakan Pengguna</b><br />Kategori Sangat Layak (UAT)</sub>
    </td>
  </tr>
</table>

---

## Tentang Aksara

**Aksara** adalah aplikasi web estimasi harga penawaran rumah residensial berbasis data untuk seluruh wilayah **Kota Malang** (mencakup **5 kecamatan dan 57 kelurahan**). Aplikasi ini dirancang bagi **pemilik atau penjual rumah, calon pembeli, serta broker properti** agar penetapan harga jual maupun penilaian kewajaran harga beli tidak lagi bersifat subjektif.

Aksara dibangun di atas **12.799 data penawaran rumah berbangunan** dari **Pinhome.id** yang dipadukan dengan data resmi **Nilai Jual Objek Pajak (NJOP) Bapenda Kota Malang**. Alih-alih hanya menampilkan satu angka estimasi mentah, Aksara menyajikan penjelasan mengenai alasan di balik harga tersebut melalui faktor penentu harga, rentang harga wajar pasar, analisis pasar otomatis dwibahasa (Indonesia dan Inggris), serta contoh rumah pembanding nyata di pasar.

---

## Fitur Utama

<table>
  <tr>
    <td width="50%" valign="top">
      <h4>1. Estimasi 57 Kelurahan & Contoh Cepat</h4>
      Pemilihan berjenjang seluruh 5 kecamatan dan 57 kelurahan Kota Malang dilengkapi pratinjau otomatis NJOP kelurahan, median pasar setempat, serta 3 pilihan <i>Contoh Cepat</i> (Subsidi, Keluarga, Mewah).
    </td>
    <td width="50%" valign="top">
      <h4>2. Rentang Harga Wajar Pasar</h4>
      Menyajikan estimasi harga penawaran utama bersama rentang harga wajar empiris dan harga per m² tanah sebagai acuan awal bagi penjual maupun pembeli.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h4>3. Analisis Pasar Otomatis (ID / EN)</h4>
      Ringkasan naratif dwibahasa yang menguraikan karakter kawasan, posisi harga terhadap median kelurahan dan kecamatan, rasio harga terhadap NJOP, serta catatan acuan negosiasi.
    </td>
    <td width="50%" valign="top">
      <h4>4. Referensi NJOP & Faktor Penentu Harga</h4>
      Kartu referensi NJOP Bumi dan Bangunan Bapenda secara otomatis beserta grafik faktor yang mendorong harga naik maupun turun untuk spesifikasi rumah yang dimasukkan.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h4>5. Tiga Rumah Pembanding Nyata</h4>
      Menampilkan 3 listing rumah nyata di Kota Malang dengan spesifikasi fisik dan lokasi paling mendekati sebagai pembanding langsung dari pasar.
    </td>
    <td width="50%" valign="top">
      <h4>6. Bandingkan Skenario, Peta NJOP, & Cetak PDF</h4>
      Perbandingan hingga 3 skenario properti berdampingan, salin ringkasan untuk dibagikan, ekspor cetak/PDF, serta eksplorasi peta harga 5 kecamatan dan direktori NJOP 57 kelurahan.
    </td>
  </tr>
</table>

---

## Cara Kerja Aksara

```mermaid
flowchart LR
    A["1. Isi Spesifikasi Rumah<br/>Luas Tanah, Bangunan, Kamar & Lokasi"] --> B["2. Padukan dengan NJOP<br/>Data Nilai Lahan Resmi Bapenda"]
    B --> C["3. Estimasi Harga & Rentang<br/>Model LightGBM + Bayesian Opt"]
    C --> D["4. Laporan Valuasi Lengkap<br/>Analisis Pasar, Faktor Harga & Pembanding"]
```

---

## Hasil & Visualisasi

<table>
  <tr>
    <td align="center" width="50%">
      <img src="./Model/results/eda/07_persebaran_njop.png" alt="Persebaran NJOP Kota Malang" width="100%" />
      <sub><b>Peta NJOP Kota Malang:</b> Nilai lahan tertinggi berada di pusat kota (Klojen) dan paling terjangkau di wilayah timur (Kedungkandang), dengan rasio harga pasar median <b>1,69×</b> terhadap NJOP.</sub>
    </td>
    <td align="center" width="50%">
      <img src="./Model/results/shap/01_shap_bar.png" alt="Faktor Penentu Harga Rumah" width="100%" />
      <sub><b>Faktor Penentu Harga Utama:</b> Luas tanah (<b>36,65%</b>), luas bangunan (<b>32,23%</b>), jumlah kamar mandi (<b>13,28%</b>), dan kelurahan (<b>9,23%</b>).</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="./Model/results/evaluasi/02_aktual_vs_prediksi.png" alt="Sebaran Harga Aktual vs Prediksi" width="100%" />
      <sub><b>Kesesuaian Prediksi:</b> Model mengikuti pola harga pasar Kota Malang secara konsisten dari segmen terjangkau hingga menengah-atas.</sub>
    </td>
    <td align="center" width="50%">
      <img src="./Model/results/eval/07_hasil_uat_aksara.png" alt="Hasil Penilaian Pengguna" width="100%" />
      <sub><b>Penilaian Pengguna (UAT):</b> Memperoleh skor kelayakan <b>89,87% (Sangat Layak)</b> lintas peran calon pembeli, pekerja, mahasiswa, dan agen properti.</sub>
    </td>
  </tr>
</table>

---

## Batasan & Catatan Penting

> [!NOTE]
> - **Khusus Rumah Tinggal Berbangunan:** Aksara ditujukan khusus untuk properti rumah tinggal yang memiliki bangunan (`luas bangunan ≥ 1 m²`), bukan untuk lahan atau tanah kosong.
> - **Acuan Harga Penawaran:** Hasil estimasi merupakan referensi harga penawaran pasar (*Automated Valuation Model*), bukan laporan penilaian resmi dari pemerintah, bank, atau KJPP, serta bukan jaminan harga transaksi final.
> - **Faktor Mikro-Lokasi di Lapangan:** Faktor seperti posisi rumah pojok (*hook*), lebar akses jalan (*ROW*), kondisi fisik/renovasi bangunan, legalitas, dan zonasi tata ruang (**RTRW/RTRK**) Kota Malang perlu tetap dipertimbangkan secara terpisah.

---

## Akses Aplikasi

- **Aplikasi Web Aksara:** [https://aksara-malang.vercel.app](https://aksara-malang.vercel.app)
- **Status Layanan API:** [https://aksara-api-sooty.vercel.app/api/health](https://aksara-api-sooty.vercel.app/api/health)

### Menjalankan Secara Lokal

```bash
# Terminal 1 — Backend (FastAPI + Python 3.13)
cd Model
.venv/bin/uvicorn app.main:app --reload --port 8000

# Terminal 2 — Frontend (Next.js 14)
cd Website/aksara
npm run dev
```

Setelah kedua layanan aktif, aplikasi dapat dibuka melalui `http://localhost:3000`.

---

<div align="center">

<sub>Dikembangkan oleh <b>Farand Febriansyah (5027231084)</b> · Departemen Teknologi Informasi, FTEIC — Institut Teknologi Sepuluh Nopember (ITS) Surabaya</sub>

</div>
