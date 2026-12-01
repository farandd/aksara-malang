"""Tahap 01 — Standardisasi format listing + filter wilayah (kecamatan/kelurahan).

Jalankan dari root proyek:  python src/01_standardize.py
Masukan  : data/raw/data_mentah_rumah_malang.csv (atau sheet index 1 xlsx, lihat config)
Keluaran : data/interim/listing_standardized.csv, data/interim/log_jumlah_data.csv

Catatan anti-leakage: skrip ini hanya melakukan pembersihan per-baris (parsing teks,
normalisasi nama, filter wilayah). Tidak ada statistik yang dipelajari dari data/target,
sehingga aman dijalankan SEBELUM split.

Basis: 01_standardize.py versi awal (sudah diuji). Perubahan:
  * dipecah menjadi 01 (format + filter) dan 02 (NJOP + merge);
  * perbaikan bug parsing luas: "LT 1.000 m²" sebelumnya terbaca 1,0 m² (titik dianggap
    desimal). Sekarang titik = pemisah ribuan, koma = desimal (format Indonesia).
    Perbaikan ini tidak mengubah jumlah baris;
  * kolom `sumber` (domain situs) agar sumber lain bisa ditambahkan;
  * pemulihan kelurahan dari judul bisa dimatikan via config;
  * (D3) ekstraksi jumlah lantai dari judul, dengan flag `lantai_dari_judul`.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from common import StepLog, build_master, load_config, name_key, p

STAGE = "01_standardize"


# ---------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------
def parse_number_id(s) -> float:
    """Angka format Indonesia: titik = ribuan, koma = desimal. '1.000' -> 1000; '1,5' -> 1.5."""
    if pd.isna(s):
        return np.nan
    if isinstance(s, (int, float, np.integer, np.floating)):
        return float(s)
    m = re.search(r"\d[\d.,]*", str(s))
    if not m:
        return np.nan
    num = m.group(0).rstrip(".,").replace(".", "").replace(",", ".")
    try:
        return float(num)
    except ValueError:
        return np.nan


def parse_harga(s) -> float:
    """'Rp 100 Juta' -> 1e8; 'Rp 1,5 Miliar' -> 1.5e9."""
    m = re.match(r"Rp\s*([\d.,]+)\s*(Miliar|Juta)", str(s).strip(), flags=re.I)
    if not m:
        return np.nan
    mult = 1e9 if m.group(2).lower() == "miliar" else 1e6
    return parse_number_id(m.group(1)) * mult


LANTAI_PATTERNS = [
    re.compile(r"(?<![\d.,])([1-4])\s*(?:lt|lantai)\b", re.I),   # "2 lantai", "2LT"
    re.compile(r"\blantai\s*([1-4])(?![\d.,a-z²])", re.I),       # "lantai 2" (bukan "lantai 2KT")
]


def lantai_from_title(title) -> float:
    """Ambil jumlah lantai dari judul bila hanya ada satu nilai yang disebut."""
    if pd.isna(title):
        return np.nan
    hits = {int(m.group(1)) for pat in LANTAI_PATTERNS for m in pat.finditer(str(title))}
    return float(hits.pop()) if len(hits) == 1 else np.nan


def norm_kelurahan(s, alias: dict):
    """Rapikan artefak scraper: 'urahan X', '(...)', spasi/tanda baca -> kunci."""
    if pd.isna(s) or str(s).strip() == "":
        return np.nan
    s = re.sub(r"\(.*?\)", "", str(s))
    s = re.sub(r"^urahan\s+", "", s.strip(), flags=re.I)
    k = name_key(s)
    return alias.get(k, k) if k else np.nan


# ---------------------------------------------------------------------
def load_listing(cfg: dict) -> pd.DataFrame:
    if cfg["data"]["listing_source"] == "xlsx":
        return pd.read_excel(p(cfg["paths"]["raw_xlsx"]), sheet_name=cfg["data"]["listing_sheet_index"])
    # dtype=str agar '1.440' tidak dibaca pandas sebagai float 1.44
    return pd.read_csv(p(cfg["paths"]["raw_listing_csv"]), dtype=str, keep_default_na=True)


def standardize(cfg: dict, log: StepLog | None = None) -> pd.DataFrame:
    log = log or StepLog(STAGE)
    dcfg, scfg = cfg["data"], cfg["standardize"]
    master = build_master(cfg)

    d = load_listing(cfg)
    log("Raw listing", d)

    # 1) baris korup (kolom bergeser): kota/kecamatan berisi teks deskripsi
    d["kecamatan"] = (d["kecamatan"].astype(str)
                      .str.replace(r"^(amatan|Kecamatan)\s+", "", regex=True).str.strip())
    d = d[d["kota"].astype(str).str.strip().isin(dcfg["kota_valid"])
          & d["kecamatan"].isin(dcfg["kecamatan_valid"])].copy()
    log("Buang baris korup (kota/kecamatan tidak valid)", d)

    # 2) harga & luas -> numerik
    d["harga"] = d["harga_rp"].map(parse_harga)
    for c in ["luas_tanah_m2", "luas_bangunan_m2"]:
        d[c] = d[c].map(parse_number_id)
    for c in ["jumlah_kamar_tidur", "jumlah_kamar_mandi", "jumlah_lantai"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d[(d["harga"] > 0) & (d["luas_tanah_m2"] > 0) & (d["luas_bangunan_m2"] > 0)].copy()
    log("Harga & luas valid (> 0)", d)

    # 3) sumber listing (domain situs)
    d["sumber"] = d["url_listing"].astype(str).str.extract(r"https?://(?:www\.)?([^/]+)")[0]

    # 4) kelurahan: normalisasi lalu cocokkan ke master
    d["kelurahan_raw"] = d["kelurahan"]
    d["kel_key"] = d["kelurahan"].map(lambda s: norm_kelurahan(s, dcfg["kelurahan_alias"]))

    # 4b) pulihkan kelurahan kosong dari judul HANYA bila tepat satu nama kelurahan cocok
    d["kel_dipulihkan"] = False
    if scfg["recover_kelurahan_from_title"]:
        long_keys = [k for k in master if len(k) >= scfg["min_key_len_title_match"]]

        def from_title(t):
            k = name_key(t)
            hit = {x for x in long_keys if x in k}
            return hit.pop() if len(hit) == 1 else np.nan

        miss = d["kel_key"].isna()
        rec = d.loc[miss, "judul_listing"].map(from_title)
        d.loc[miss, "kel_key"] = rec
        d.loc[miss, "kel_dipulihkan"] = rec.notna()
        log("  (info) kelurahan dipulihkan dari judul", int(rec.notna().sum()))

    # 5) buang listing tanpa kelurahan / tidak dikenal / tidak konsisten
    d = d[d["kel_key"].notna()]
    log("Buang kelurahan kosong", d)
    d = d[d["kel_key"].isin(master)].copy()
    log("Buang kelurahan tidak dikenal (typo/di luar Kota Malang)", d)
    d["kelurahan"] = d["kel_key"].map(lambda k: master[k][0])
    d = d[d["kecamatan"] == d["kel_key"].map(lambda k: master[k][1])].copy()
    log("Buang kecamatan-kelurahan tidak konsisten", d)

    # 6) (D3) jumlah lantai dari judul — hanya mengisi nilai yang kosong
    d["lantai_dari_judul"] = False
    if scfg["extract_lantai_from_title"]:
        ext = d["judul_listing"].map(lantai_from_title)
        fill = d["jumlah_lantai"].isna() & ext.notna()
        d.loc[fill, "jumlah_lantai"] = ext[fill]
        d.loc[fill, "lantai_dari_judul"] = True

    d["id_listing"] = pd.to_numeric(d["id_listing"])
    return d.reset_index(drop=True)


COLS = ["id_listing", "sumber", "url_listing", "tanggal_pengambilan", "judul_listing",
        "kecamatan", "kelurahan", "kelurahan_raw", "kel_key", "kel_dipulihkan",
        "luas_tanah_m2", "luas_bangunan_m2", "jumlah_kamar_tidur", "jumlah_kamar_mandi",
        "jumlah_lantai", "lantai_dari_judul", "harga"]


def main():
    cfg = load_config()
    print(f"[{STAGE}] sumber listing = {cfg['data']['listing_source']}")
    log = StepLog(STAGE)
    d = standardize(cfg, log)
    out = p(f"{cfg['paths']['interim_dir']}/listing_standardized.csv")
    d[COLS].to_csv(out, index=False)
    log.save(p(f"{cfg['paths']['interim_dir']}/log_jumlah_data.csv"))

    print(f"\n  Kelurahan unik            : {d['kelurahan'].nunique()}")
    print(f"  Missing jumlah_lantai     : sebelum ekstraksi {d['jumlah_lantai'].isna().sum() + d['lantai_dari_judul'].sum():,}"
          f" -> sesudah {d['jumlah_lantai'].isna().sum():,} ({d['jumlah_lantai'].isna().mean():.1%})")
    print(f"  Lantai diisi dari judul   : {int(d['lantai_dari_judul'].sum()):,}")
    print(f"  Tersimpan: {out.relative_to(p('.').parent)}")


if __name__ == "__main__":
    main()
