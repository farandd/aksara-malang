"""Tes tahap 01–03: parser, jumlah baris, deduplikasi, dan kebersihan split (tanpa kebocoran)."""
import numpy as np
import pandas as pd
import pytest

from conftest import ROOT

INTERIM = ROOT / "data/interim"
PROCESSED = ROOT / "data/processed"


# ---------------- Parser (01) ----------------
@pytest.mark.parametrize("s,expected", [
    ("Rp 100 Juta", 1e8), ("Rp 1,5 Miliar", 1.5e9), ("Rp 175,16 Juta", 175.16e6),
    ("Rp 50 Miliar", 5e10), ("harga nego", np.nan),
])
def test_parse_harga(std, s, expected):
    out = std.parse_harga(s)
    assert (np.isnan(out) and np.isnan(expected)) or out == pytest.approx(expected)


@pytest.mark.parametrize("s,expected", [
    ("LT 60 m²", 60), ("LT 1.000 m²", 1000), ("LB 1.500 m²", 1500), ("1.440", 1440),
    (126, 126), ("72", 72),
])
def test_parse_luas(std, s, expected):
    assert std.parse_number_id(s) == expected


@pytest.mark.parametrize("title,expected", [
    ("Dijual Rumah SHM 2LT 4 KT", 2), ("rumah 1 lantai 2kt 72m²", 1), ("rumah lantai 3 strategis", 3),
    ("rumah 1,5 lantai", np.nan), ("rumah 1 lantai dan 2 lantai", np.nan), ("rumah minimalis", np.nan),
])
def test_lantai_from_title(std, title, expected):
    out = std.lantai_from_title(title)
    assert (np.isnan(out) and np.isnan(expected)) or out == expected


# ---------------- Hasil tahap 01–02 ----------------
def test_listing_clean_18532_rows():
    d = pd.read_csv(INTERIM / "listing_clean.csv")
    assert len(d) == 18_532
    assert d["kelurahan"].nunique() == 57
    assert d["kecamatan"].notna().all() and d["kelurahan"].notna().all()
    assert (d[["harga", "luas_tanah_m2", "luas_bangunan_m2"]] > 0).all().all()
    # hanya Kotalama yang tidak punya NJOP (D7)
    assert set(d.loc[d["njop_bumi_m2"].isna(), "kelurahan"]) <= {"Kotalama"}


# ---------------- Dedup & split (03) ----------------
@pytest.fixture(scope="module")
def sets():
    return pd.read_csv(PROCESSED / "train.csv"), pd.read_csv(PROCESSED / "test.csv")


def test_no_id_overlap(sets):
    train, test = sets
    assert not set(train.id_listing) & set(test.id_listing)


def test_split_covers_dedup_exactly(sets):
    train, test = sets
    dd = pd.read_csv(INTERIM / "listing_dedup.csv")
    assert sorted(pd.concat([train, test]).id_listing) == sorted(dd.id_listing)
    assert abs(len(test) / len(dd) - 0.20) < 0.005


def test_no_duplicates_across_sets(sets):
    import yaml
    keys = yaml.safe_load(open(ROOT / "config.yaml"))["dedup"]["keys"]
    allrows = pd.concat(sets)
    assert not allrows.duplicated(subset=keys).any()


def test_stratification_balanced(sets):
    train, test = sets
    for col in ["kecamatan", "kuantil_harga"]:
        a = train[col].value_counts(normalize=True)
        b = test[col].value_counts(normalize=True)
        assert (a - b).abs().max() < 0.01, col


def test_folds_train_only(sets):
    train, test = sets
    assert set(train.fold) == {0, 1, 2, 3, 4}
    assert (test.fold == -1).all()


def test_dedup_keeps_min_id(split_mod):
    df = pd.DataFrame({"id_listing": [5, 2, 9], "judul_listing": list("abc"),
                       "harga": [1, 1, 2], "luas": [10, 10, 10]})
    out, _ = split_mod.deduplicate(df, ["harga", "luas"])
    assert sorted(out.id_listing) == [2, 9]
