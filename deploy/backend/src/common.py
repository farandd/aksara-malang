"""Utilitas bersama: konfigurasi, path, normalisasi nama wilayah, data NJOP, log jumlah data."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path | None = None) -> dict:
    """Baca config.yaml dari root proyek."""
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def p(rel: str) -> Path:
    """Path absolut dari path relatif root proyek; folder induk dibuat otomatis jika writable."""
    out = ROOT / rel
    if not out.parent.exists():
        try:
            out.parent.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
    return out


def name_key(s) -> str:
    """Kunci pencocokan nama: huruf kecil, tanpa spasi/tanda baca. 'Oro-oro Dowo' -> 'ororodowo'."""
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


# ---------------------------------------------------------------------
# NJOP
# ---------------------------------------------------------------------
def aggregate_njop(cfg: dict) -> pd.DataFrame:
    """Agregasi NJOP per kelurahan (median), dari sheet NJOP di file xlsx."""
    njop = pd.read_excel(p(cfg["paths"]["raw_xlsx"]), sheet_name=cfg["data"]["njop_sheet_index"])
    agg = (njop.groupby(["kecamatan", "kelurahan"], as_index=False)
               .agg(njop_bumi_m2=("njop_bumi_per_m2", "median"),
                    njop_bangunan_m2=("njop_bangunan_per_m2", "median"),
                    n_sampel_njop=("id_properti", "count"),
                    tahun_penilaian=("tahun_penilaian", "max")))
    agg["kel_key"] = agg["kelurahan"].map(name_key)
    return agg


def build_master(cfg: dict, agg: pd.DataFrame | None = None) -> dict:
    """Master kelurahan: kel_key -> (nama_kelurahan_baku, kecamatan).
    Sumber: kelurahan di data NJOP + kelurahan manual (Kotalama)."""
    agg = aggregate_njop(cfg) if agg is None else agg
    master = {r.kel_key: (r.kelurahan, r.kecamatan) for r in agg.itertuples()}
    for k, (kel, kec) in cfg["data"]["kelurahan_manual"].items():
        master.setdefault(k, (kel, kec))
    return master


# ---------------------------------------------------------------------
# Log jumlah data per tahap (untuk tabel Bab 4)
# ---------------------------------------------------------------------
class StepLog:
    def __init__(self, stage: str):
        self.stage, self.rows = stage, []

    def __call__(self, name: str, df_or_n) -> None:
        n = df_or_n if isinstance(df_or_n, (int, np.integer)) else len(df_or_n)
        self.rows.append({"skrip": self.stage, "tahap": name, "jumlah": int(n)})
        print(f"  {name:62s}{n:>8,}")

    def save(self, path: Path) -> None:
        """Simpan/perbarui log gabungan: baris milik skrip ini diganti, skrip lain dipertahankan."""
        new = pd.DataFrame(self.rows)
        if path.exists():
            old = pd.read_csv(path)
            new = pd.concat([old[old["skrip"] != self.stage], new], ignore_index=True)
        order = {s: i for i, s in enumerate(["01_standardize", "02_njop_merge", "03_dedup_split"])}
        new = new.sort_values("skrip", key=lambda s: s.map(order).fillna(99), kind="stable")
        new.to_csv(path, index=False)
