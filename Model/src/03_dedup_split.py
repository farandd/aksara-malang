"""Tahap 03 — Deduplikasi (sebelum split) + stratified split 80:20 + fold CV terkunci.

Jalankan dari root proyek:  python src/03_dedup_split.py
Masukan  : data/interim/listing_clean.csv
Keluaran :
  data/interim/listing_dedup.csv
  data/processed/train.csv, test.csv, split_indices.csv
  results/dedup_ringkasan.csv, dedup_grup_terbesar.csv, dedup_ukuran_grup.csv
  results/split_distribusi_kecamatan.csv, split_distribusi_kuantil_harga.csv,
  results/split_strata.csv, results/tabel_jumlah_data.csv

Urutan anti-leakage: dedup -> split. Bin kuantil harga untuk stratifikasi split hanya dipakai
sebagai label pembagian (tidak masuk model). Fold CV dibentuk dari data LATIH saja, dengan
bin kuantil yang dihitung ulang dari harga data latih, lalu disimpan agar identik untuk
seluruh eksperimen (baseline, BO, RS, semua seed).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from common import StepLog, load_config, p

STAGE = "03_dedup_split"


# ---------------------------------------------------------------------
# Dedup
# ---------------------------------------------------------------------
def deduplicate(d: pd.DataFrame, keys: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pertahankan satu entri per grup duplikat (id_listing terkecil). Kembalikan (data, info grup)."""
    d = d.sort_values("id_listing", kind="stable")
    grp = d.groupby(keys, dropna=False, sort=False)
    d = d.assign(ukuran_grup_dup=grp["id_listing"].transform("size"))
    groups = (grp.agg(n=("id_listing", "size"), id_dipertahankan=("id_listing", "min"),
                      contoh_judul=("judul_listing", "first"))
                 .reset_index().sort_values("n", ascending=False))
    out = d.drop_duplicates(subset=keys, keep="first").reset_index(drop=True)
    return out, groups


# ---------------------------------------------------------------------
# Strata: kecamatan x kuantil harga (bin kecil digabung ke tetangga)
# ---------------------------------------------------------------------
def make_strata(df: pd.DataFrame, n_bins: int, min_size: int) -> tuple[pd.Series, list[dict]]:
    bins = pd.qcut(df["harga"], q=n_bins, labels=False, duplicates="drop").astype(int)
    strata = pd.Series(index=df.index, dtype=object)
    merges = []
    for kec, idx in df.groupby("kecamatan").groups.items():
        b = bins.loc[idx]
        groups = [[k] for k in sorted(b.unique())]
        count = lambda g: int(b.isin(g).sum())
        while len(groups) > 1 and min(count(g) for g in groups) < min_size:
            i = min(range(len(groups)), key=lambda j: count(groups[j]))
            nbrs = [j for j in (i - 1, i + 1) if 0 <= j < len(groups)]
            j = min(nbrs, key=lambda k: count(groups[k]))
            merges.append({"kecamatan": kec, "bin_kecil": groups[i], "digabung_ke": groups[j],
                           "n_bin_kecil": count(groups[i])})
            groups[min(i, j)] = sorted(groups[i] + groups[j])
            del groups[max(i, j)]
        for g in groups:
            lab = f"{kec}|Q{'+'.join(str(x + 1) for x in g)}"
            strata.loc[b.index[b.isin(g)]] = lab
    return strata, merges


def dist_table(train: pd.DataFrame, test: pd.DataFrame, col: str) -> pd.DataFrame:
    t = pd.DataFrame({"n_train": train[col].value_counts(), "n_test": test[col].value_counts()}).fillna(0)
    t["n_total"] = t.n_train + t.n_test
    t["pct_train"] = 100 * t.n_train / t.n_train.sum()
    t["pct_test"] = 100 * t.n_test / t.n_test.sum()
    t["selisih_pp"] = t.pct_train - t.pct_test
    t["porsi_test_pct"] = 100 * t.n_test / t.n_total
    return t.round(2).rename_axis(col).reset_index()


def main():
    cfg = load_config()
    idir, pdir, rdir = (cfg["paths"][k] for k in ("interim_dir", "processed_dir", "results_dir"))
    keys, scfg = cfg["dedup"]["keys"], cfg["split"]
    log = StepLog(STAGE)

    d = pd.read_csv(p(f"{idir}/listing_clean.csv"))
    log("Listing bersih (masuk dedup)", d)

    # ---------- Dedup ----------
    url_dup = int(d["url_listing"].duplicated().sum())
    log("  (info) duplikat URL persis", url_dup)
    keys4 = ["harga", "luas_tanah_m2", "luas_bangunan_m2", "kelurahan"]
    n_dedup4 = len(d.drop_duplicates(subset=keys4))
    log("  (info) hasil jika dedup 4 kunci (harga, LT, LB, kelurahan)", n_dedup4)

    dd, groups = deduplicate(d, keys)
    log(f"Setelah dedup {len(keys)} kunci (+ kamar tidur & mandi)", dd)
    dup_groups = groups[groups.n > 1]
    largest = dup_groups.iloc[0] if len(dup_groups) else None

    pd.DataFrame([
        {"metrik": "baris_sebelum_dedup", "nilai": len(d)},
        {"metrik": "baris_sesudah_dedup", "nilai": len(dd)},
        {"metrik": "baris_dibuang", "nilai": len(d) - len(dd)},
        {"metrik": "persen_dibuang", "nilai": round(100 * (len(d) - len(dd)) / len(d), 2)},
        {"metrik": "jumlah_grup_duplikat (n>1)", "nilai": len(dup_groups)},
        {"metrik": "ukuran_grup_terbesar", "nilai": int(largest.n) if largest is not None else 1},
        {"metrik": "baris_sesudah_dedup_4_kunci (pembanding)", "nilai": n_dedup4},
        {"metrik": "duplikat_url_persis", "nilai": url_dup},
    ]).to_csv(p(f"{rdir}/dedup_ringkasan.csv"), index=False)
    dup_groups.head(20).to_csv(p(f"{rdir}/dedup_grup_terbesar.csv"), index=False)
    (groups.n.value_counts().sort_index().rename_axis("ukuran_grup").rename("jumlah_grup")
           .reset_index().to_csv(p(f"{rdir}/dedup_ukuran_grup.csv"), index=False))
    dd.to_csv(p(f"{idir}/listing_dedup.csv"), index=False)

    # ---------- Split 80:20 terstratifikasi ----------
    strata, merges = make_strata(dd, scfg["n_price_bins"], scfg["min_stratum_size"])
    dd["strata_split"] = strata
    dd["kuantil_harga"] = "Q" + (pd.qcut(dd["harga"], scfg["n_price_bins"], labels=False) + 1).astype(str)
    tr_idx, te_idx = train_test_split(dd.index, test_size=scfg["test_size"],
                                      random_state=scfg["seed"], stratify=dd["strata_split"])
    train, test = dd.loc[tr_idx].copy(), dd.loc[te_idx].copy()
    log("Data latih (80%)", train)
    log("Data uji (20%)", test)

    # ---------- Fold CV (hanya dari data latih) ----------
    fold_strata, fold_merges = make_strata(train, scfg["n_price_bins"], cfg["experiment"]["n_folds"] * 2)
    train["strata_cv"] = fold_strata
    skf = StratifiedKFold(n_splits=cfg["experiment"]["n_folds"], shuffle=True, random_state=scfg["seed"])
    train["fold"] = -1
    for f, (_, va) in enumerate(skf.split(train, train["strata_cv"])):
        train.iloc[va, train.columns.get_loc("fold")] = f
    test["fold"] = -1

    train = train.sort_values("id_listing").reset_index(drop=True)
    test = test.sort_values("id_listing").reset_index(drop=True)
    train.to_csv(p(f"{pdir}/train.csv"), index=False)
    test.to_csv(p(f"{pdir}/test.csv"), index=False)
    pd.concat([train.assign(set="train")[["id_listing", "set", "strata_split", "fold"]],
               test.assign(set="test")[["id_listing", "set", "strata_split", "fold"]]]
              ).sort_values("id_listing").to_csv(p(f"{pdir}/split_indices.csv"), index=False)

    # ---------- Bukti stratifikasi ----------
    tk = dist_table(train, test, "kecamatan")
    tq = dist_table(train, test, "kuantil_harga").sort_values("kuantil_harga")
    tk.to_csv(p(f"{rdir}/split_distribusi_kecamatan.csv"), index=False)
    tq.to_csv(p(f"{rdir}/split_distribusi_kuantil_harga.csv"), index=False)
    ts = dist_table(train, test, "strata_split").sort_values("strata_split")
    ts.to_csv(p(f"{rdir}/split_strata.csv"), index=False)
    pd.DataFrame(merges + [{**m, "catatan": "fold CV"} for m in fold_merges]).to_csv(
        p(f"{rdir}/split_strata_digabung.csv"), index=False)

    log.save(p(f"{idir}/log_jumlah_data.csv"))
    pd.read_csv(p(f"{idir}/log_jumlah_data.csv")).to_csv(p(f"{rdir}/tabel_jumlah_data.csv"), index=False)

    # ---------- Ringkasan konsol ----------
    pd.set_option("display.width", 160)
    print("\nGrup duplikat terbesar:")
    print(dup_groups.head(5).to_string(index=False))
    print(f"\nStrata split: {dd['strata_split'].nunique()} (bin digabung: {len(merges)})")
    print("\nDistribusi kecamatan:\n", tk.to_string(index=False))
    print("\nDistribusi kuantil harga:\n", tq.to_string(index=False))
    desc = pd.DataFrame({"train": train.harga.describe(), "test": test.harga.describe()})
    desc.loc[desc.index != "count"] /= 1e6
    print("\nStatistik harga (juta Rp; count = jumlah baris):\n", desc.round(1).to_string())
    print("\nUkuran fold CV (data latih):", train.fold.value_counts().sort_index().to_dict())
    print("Missing (%) data latih:\n", (train[["luas_tanah_m2", "luas_bangunan_m2", "jumlah_kamar_tidur",
          "jumlah_kamar_mandi", "jumlah_lantai", "njop_bumi_m2", "njop_bangunan_m2"]].isna().mean() * 100)
          .round(2).to_string())


if __name__ == "__main__":
    main()
