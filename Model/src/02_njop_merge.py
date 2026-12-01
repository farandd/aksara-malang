"""Tahap 02 — Agregasi NJOP per kelurahan (median) dan merge ke listing.

Jalankan dari root proyek:  python src/02_njop_merge.py
Masukan  : data/interim/listing_standardized.csv, sheet NJOP (index 0) di xlsx
Keluaran : data/interim/njop_per_kelurahan.csv, data/interim/listing_clean.csv

Agregasi NJOP berasal dari sumber eksternal (Bapenda), bukan dari data listing/target,
sehingga merge aman dilakukan sebelum split. Kotalama tidak ada di data NJOP -> NaN (D7).
"""
from __future__ import annotations

import pandas as pd

from common import StepLog, aggregate_njop, load_config, p

STAGE = "02_njop_merge"


def main():
    cfg = load_config()
    idir = cfg["paths"]["interim_dir"]
    log = StepLog(STAGE)

    agg = aggregate_njop(cfg)
    agg.to_csv(p(f"{idir}/njop_per_kelurahan.csv"), index=False)
    print(f"[{STAGE}] NJOP: {agg['kecamatan'].nunique()} kecamatan, {len(agg)} kelurahan, "
          f"tahun penilaian {sorted(agg['tahun_penilaian'].unique().tolist())}")

    d = pd.read_csv(p(f"{idir}/listing_standardized.csv"))
    log("Listing masuk tahap merge", d)
    n0 = len(d)
    d = d.merge(agg[["kel_key", "njop_bumi_m2", "njop_bangunan_m2"]], on="kel_key", how="left")
    assert len(d) == n0, "merge NJOP mengubah jumlah baris"
    log("Setelah merge NJOP (left join)", d)

    no_njop = d[d["njop_bumi_m2"].isna()]
    log("  (info) baris tanpa NJOP", no_njop)
    if len(no_njop):
        print("  Kelurahan tanpa NJOP:", no_njop.groupby(["kecamatan", "kelurahan"]).size().to_dict())

    d.to_csv(p(f"{idir}/listing_clean.csv"), index=False)
    log.save(p(f"{idir}/log_jumlah_data.csv"))
    print(f"  Tersimpan: {idir}/listing_clean.csv, {idir}/njop_per_kelurahan.csv")


if __name__ == "__main__":
    main()
