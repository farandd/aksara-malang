"""Mesin analisis pasar otomatis (berbasis aturan), rumah pembanding independen, dan statistik pasar Kota Malang."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


KECAMATAN_PROFILES: dict[str, dict[str, str]] = {
    "Klojen": {
        "tag_id": "Pusat Kota, Bisnis & Heritage",
        "tag_en": "City Center, Commercial & Heritage",
        "desc_id": (
            "Klojen merupakan jantung pusat pemerintahan, komersial, dan kawasan heritage Kota Malang "
            "(sekitar Alun-Alun, Jalan Ijen, Stasiun Malang, dan pusat perbelanjaan utama). Ketersediaan "
            "lahan sangat terbatas sehingga nilai tanah dan harga propertinya menjadi yang tertinggi di Kota Malang."
        ),
        "desc_en": (
            "Klojen is the civic, commercial, and heritage core of Malang City (around Alun-Alun, Ijen Boulevard, "
            "Malang Station, and primary retail corridors). Scarce land supply drives the highest land values and "
            "asking prices across the city."
        ),
    },
    "Lowokwaru": {
        "tag_id": "Koridor Pendidikan & Kampus Utama",
        "tag_en": "Premier University & Lifestyle Corridor",
        "desc_id": (
            "Lowokwaru dikenal sebagai pusat kawasan pendidikan tinggi (UB, UM, UIN, Polinema) serta koridor "
            "komersial Soekarno-Hatta (Suhat). Permintaan hunian keluarga maupun rumah kost di wilayah ini "
            "sangat tinggi sehingga menjaga nilai properti tetap premium dan likuid."
        ),
        "desc_en": (
            "Lowokwaru anchors Malang's major university belt (UB, UM, UIN, Polinema) and the Soekarno-Hatta "
            "commercial corridor. Strong demand for both family homes and boarding houses keeps property values "
            "high and liquid."
        ),
    },
    "Blimbing": {
        "tag_id": "Koridor Utara & Akses Gerbang Tol",
        "tag_en": "Northern Gateway & Toll Access",
        "desc_id": (
            "Blimbing merupakan gerbang utara Kota Malang dengan akses strategis menuju Tol Singosari, "
            "Terminal Arjosari, jalur Bandara Abdulrachman Saleh, serta kawasan residensial mapan "
            "(seperti Araya dan koridor Ahmad Yani). Wilayah ini diminati karena keseimbangan aksesibilitas dan kenyamanan hunian."
        ),
        "desc_en": (
            "Blimbing forms Malang's northern gateway with strategic links to the Singosari Toll Gate, Arjosari "
            "Terminal, airport access, and established residential estates (including Araya and Ahmad Yani). "
            "It is favored for balancing connectivity with suburban livability."
        ),
    },
    "Sukun": {
        "tag_id": "Hunian Berkembang Barat Daya",
        "tag_en": "Established & Growing Southwest Residential",
        "desc_id": (
            "Sukun menawarkan lingkungan hunian yang relatif tenang di sisi barat daya Kota Malang, mencakup "
            "kawasan berkembang seperti Dieng, Tidar, dan koridor akses menuju Malang Selatan. Harga properti "
            "di kecamatan ini cenderung lebih kompetitif dengan variasi pilihan rumah keluarga yang luas."
        ),
        "desc_en": (
            "Sukun provides a quieter residential setting in southwest Malang, spanning desirable pockets such as "
            "Dieng and Tidar alongside southern commuter routes. Prices remain competitive with broad choices for "
            "family homes."
        ),
    },
    "Kedungkandang": {
        "tag_id": "Kawasan Timur & Akses Tol Madyopuro",
        "tag_en": "Eastern Growth Zone & Madyopuro Toll",
        "desc_id": (
            "Kedungkandang merupakan wilayah pengembangan baru di timur Kota Malang yang ditopang akses langsung "
            "Gerbang Tol Madyopuro dan kawasan perumahan terencana seperti Sawojajar. Wilayah ini menawarkan "
            "harga per meter persegi yang paling terjangkau dengan potensi apresiasi nilai jangka panjang."
        ),
        "desc_en": (
            "Kedungkandang is Malang's eastern expansion corridor supported by direct access to the Madyopuro Toll "
            "Gate and master-planned estates such as Sawojajar. It offers the most accessible entry prices per m² "
            "with strong long-term appreciation potential."
        ),
    },
}

KELURAHAN_HIGHLIGHTS: dict[str, dict[str, str]] = {
    "Oro-Oro Dowo": {
        "id": "Berada tepat di koridor premium pusat kota (sekitar Jl. Ijen dan Jl. Kawi) dengan prestise kawasan tinggi.",
        "en": "Located directly in the prime city-center corridor near Ijen Boulevard and Kawi Street.",
    },
    "Penanggungan": {
        "id": "Lokasi sangat strategis di tengah kota, berdekatan dengan pusat perbelanjaan (Matos) dan kawasan kampus utama.",
        "en": "Highly central location close to major shopping centers (Matos) and university districts.",
    },
    "Rampal Celaket": {
        "id": "Kawasan strategis pusat kota dengan akses cepat ke fasilitas kesehatan utama (RSSA) dan jalur protokol.",
        "en": "Strategic central neighborhood with immediate access to RSSA hospital and main city arterials.",
    },
    "Kauman": {
        "id": "Berada di sekitar Alun-Alun Kota Malang dan pusat perdagangan bersejarah dengan nilai lahan sangat tinggi.",
        "en": "Centered around Malang's historic Alun-Alun square and core retail district with top land values.",
    },
    "Klojen": {
        "id": "Kawasan inti pusat pemerintahan, dekat Stasiun Malang dan kawasan perkantoran utama.",
        "en": "Core civic district near Malang Station and major municipal offices.",
    },
    "Gading Kasri": {
        "id": "Kawasan hunian mapan di tepi Jl. Ijen yang dikenal tenang, asri, dan prestisius di tengah kota.",
        "en": "Prestigious, tree-lined residential pocket bordering Ijen Boulevard in the city center.",
    },
    "Mojolangu": {
        "id": "Meliputi koridor komersial populer Soekarno-Hatta (Suhat) dengan akses cepat ke kampus dan pusat kuliner.",
        "en": "Covers the sought-after Soekarno-Hatta (Suhat) lifestyle corridor with rapid access to universities.",
    },
    "Dinoyo": {
        "id": "Salah satu pusat aktivitas mahasiswa dan komersial di Malang Barat dengan permintaan hunian serta kost sangat kuat.",
        "en": "Major student and retail hub in western Malang with robust housing and boarding-house demand.",
    },
    "Sumbersari": {
        "id": "Berbatasan langsung dengan kampus Universitas Brawijaya (UB) dan UM, sangat diminati untuk hunian maupun investasi kost.",
        "en": "Directly adjacent to Brawijaya University (UB) and UM, prized for both residences and rental yield.",
    },
    "Ketawanggede": {
        "id": "Kawasan sangat dekat gerbang utama UB dengan tingkat hunian dan likuiditas properti yang tinggi.",
        "en": "Steps from Brawijaya University's main gates with high occupancy and strong property liquidity.",
    },
    "Tulusrejo": {
        "id": "Kawasan hunian mapan yang tenang namun tetap dekat dengan poros Soekarno-Hatta dan pusat kota.",
        "en": "Established quiet neighborhood close to both Soekarno-Hatta and central Malang.",
    },
    "Tunggulwulung": {
        "id": "Area residensial berkembang pesat di utara Lowokwaru dengan banyak klaster perumahan modern dan akses menuju Batu.",
        "en": "Fast-growing northern Lowokwaru residential area featuring modern gated clusters and access toward Batu.",
    },
    "Tasikmadu": {
        "id": "Kawasan pengembangan klaster modern di koridor Lowokwaru–Karangploso dengan lingkungan masih asri.",
        "en": "Expanding modern housing cluster zone along the Lowokwaru–Karangploso corridor.",
    },
    "Merjosari": {
        "id": "Dekat kawasan pendidikan Malang Barat (UIN, UB, Unisma) dengan beragam pilihan hunian keluarga dan kost.",
        "en": "Close to western Malang campuses (UIN, UB, Unisma) with diverse family homes and boarding properties.",
    },
    "Tlogomas": {
        "id": "Jalur penghubung strategis antara Kota Malang dan Kota Wisata Batu serta dekat Universitas Muhammadiyah Malang (UMM).",
        "en": "Key corridor linking Malang City and Batu near Muhammadiyah University of Malang (UMM).",
    },
    "Pandanwangi": {
        "id": "Mencakup kawasan perumahan terpadu skala besar (seperti Araya) dengan fasilitas mandiri dan akses tol utara.",
        "en": "Encompasses large master-planned estates (such as Araya) with self-contained amenities and northern toll access.",
    },
    "Purwantoro": {
        "id": "Kawasan hunian strategis di dekat jalur protokol Letjen Sutoyo dan pusat bisnis Blimbing–Klojen.",
        "en": "Well-connected residential district near Letjen Sutoyo arterial and the Blimbing–Klojen business zone.",
    },
    "Blimbing": {
        "id": "Berada di poros utama utara Kota Malang dengan akses mudah ke pusat perbelanjaan dan transportasi antar-kota.",
        "en": "Positioned along Malang's main northern arterial with convenient retail and transit connections.",
    },
    "Arjosari": {
        "id": "Dekat simpul transportasi Terminal Arjosari dan akses cepat menuju Gerbang Tol Singosari.",
        "en": "Close to Arjosari transit hub and rapid connections to the Singosari Toll Gate.",
    },
    "Sawojajar": {
        "id": "Perumahan terencana terbesar dan paling matang di timur Kota Malang dengan fasilitas lengkap dan akses langsung Tol Madyopuro.",
        "en": "Malang's largest mature planned estate in the east with complete amenities and direct Madyopuro Toll access.",
    },
    "Madyopuro": {
        "id": "Lokasi pintu keluar Tol Pandaan–Malang (Exit Madyopuro) yang mendorong pertumbuhan kawasan residensial dan komersial timur.",
        "en": "Home to the Madyopuro Toll Exit, driving residential and commercial growth across eastern Malang.",
    },
    "Lesanpuro": {
        "id": "Kawasan hunian berkembang yang bertetangga langsung dengan Sawojajar dengan harga yang relatif lebih bersahabat.",
        "en": "Growing residential neighborhood bordering Sawojajar with more accessible price points.",
    },
    "Buring": {
        "id": "Area pengembangan hunian baru di tenggara Kota Malang dengan banyak pilihan perumahan harga terjangkau.",
        "en": "Emerging southeastern housing zone offering diverse affordable residential developments.",
    },
    "Kotalama": {
        "id": "Kawasan permukiman padat yang dekat pusat kota dan jalur selatan; belum tercatat pada data NJOP Bapenda sehingga ditangani native oleh LightGBM.",
        "en": "Dense inner-south neighborhood near central Malang; absent from BAPENDA NJOP records and handled natively by LightGBM.",
    },
    "Pisang Candi": {
        "id": "Mencakup kawasan prestisius Dieng yang dikenal sebagai salah satu area hunian elite di sisi barat Kota Malang.",
        "en": "Includes the upscale Dieng enclave, one of western Malang's most sought-after residential areas.",
    },
    "Karangbesuki": {
        "id": "Meliputi kawasan Tidar dan Dieng Barat yang sejuk, hijau, dan diminati untuk rumah keluarga menengah-atas.",
        "en": "Covers the leafy Tidar and West Dieng hills, favored for upper-middle family homes.",
    },
    "Bandungrejosari": {
        "id": "Kawasan hunian strategis di jalur selatan Kota Malang dengan akses mudah ke kawasan pendidikan dan fasilitas umum Sukun.",
        "en": "Convenient southern residential area with easy access to Sukun's public amenities and commuter routes.",
    },
}

# Rentang harga empiris (target cakupan 80%) dikalibrasi murni dari galat log out-of-fold 5-Fold CV
# pada data latih (P10–P90, tanpa kebocoran data uji). Cakupan terukur pada data uji = 80,12%.
DEFAULT_OOF_BANDS = [
    {"max_rp": 550e6, "low_mult": 0.7449, "high_mult": 1.3403, "low_pct": 25.5, "high_pct": 34.0, "seg_id": "Terjangkau (Q1)", "seg_en": "Entry-Level (Q1)"},
    {"max_rp": 1050e6, "low_mult": 0.6977, "high_mult": 1.4443, "low_pct": 30.2, "high_pct": 44.4, "seg_id": "Menengah Bawah (Q2)", "seg_en": "Lower-Middle (Q2)"},
    {"max_rp": 1600e6, "low_mult": 0.7120, "high_mult": 1.4099, "low_pct": 28.8, "high_pct": 41.0, "seg_id": "Menengah (Q3)", "seg_en": "Mid-Market (Q3)"},
    {"max_rp": 2500e6, "low_mult": 0.6875, "high_mult": 1.4377, "low_pct": 31.3, "high_pct": 43.8, "seg_id": "Menengah Atas (Q4)", "seg_en": "Upper-Middle (Q4)"},
    {"max_rp": float("inf"), "low_mult": 0.6985, "high_mult": 1.7261, "low_pct": 30.2, "high_pct": 72.6, "seg_id": "Mewah / Premium (Q5)", "seg_en": "Luxury / Premium (Q5)"},
]
OOF_EMPIRICAL_TEST_COVERAGE_PCT = 80.12


def _load_oof_bands() -> tuple[list[dict[str, Any]], float]:
    cand = Path(__file__).resolve().parents[1] / "results" / "oof_price_intervals.json"
    if cand.exists():
        try:
            data = json.loads(cand.read_text(encoding="utf-8"))
            bands = []
            for b in data.get("bands", []):
                bands.append({
                    "max_rp": float("inf") if b.get("max_rp") is None else float(b["max_rp"]),
                    "low_mult": float(b["low_mult"]),
                    "high_mult": float(b["high_mult"]),
                    "low_pct": float(b["low_pct"]),
                    "high_pct": float(b["high_pct"]),
                    "seg_id": b["seg_id"],
                    "seg_en": b["seg_en"],
                })
            if bands:
                return bands, float(data.get("overall_test_coverage_pct", OOF_EMPIRICAL_TEST_COVERAGE_PCT))
        except Exception:
            pass
    return DEFAULT_OOF_BANDS, OOF_EMPIRICAL_TEST_COVERAGE_PCT

FEATURE_TEXT_ID = {
    "luas_tanah_m2": "luas tanah",
    "luas_bangunan_m2": "luas bangunan",
    "jumlah_kamar_tidur": "jumlah kamar tidur",
    "jumlah_kamar_mandi": "jumlah kamar mandi",
    "njop_bumi_m2": "nilai NJOP tanah kelurahan",
    "njop_bangunan_m2": "nilai NJOP bangunan",
    "kecamatan": "wilayah kecamatan",
    "kelurahan": "lokasi kelurahan",
}

FEATURE_TEXT_EN = {
    "luas_tanah_m2": "land area",
    "luas_bangunan_m2": "building area",
    "jumlah_kamar_tidur": "bedroom count",
    "jumlah_kamar_mandi": "bathroom count",
    "njop_bumi_m2": "village land NJOP",
    "njop_bangunan_m2": "building NJOP",
    "kecamatan": "district location",
    "kelurahan": "village neighborhood",
}


def fmt_rp_short(val: float, lang: str = "id") -> str:
    if val >= 1e9:
        num = f"{val / 1e9:,.2f}"
        if lang == "id":
            return f"Rp {num.replace(',', 'X').replace('.', ',').replace('X', '.')} Miliar"
        return f"IDR {num}B"
    if val >= 1e6:
        num = f"{val / 1e6:,.1f}"
        if lang == "id":
            return f"Rp {num.replace(',', 'X').replace('.', ',').replace('X', '.')} Juta"
        return f"IDR {num}M"
    return f"Rp {val:,.0f}".replace(",", ".") if lang == "id" else f"IDR {val:,.0f}"


def compute_price_range(pred_rp: float) -> dict[str, Any]:
    """Hitung rentang harga empiris (target cakupan 80%) dari kuantil P10–P90 galat log OOF CV data latih."""
    bands, test_cov = _load_oof_bands()
    band = bands[-1]
    for b in bands:
        if pred_rp <= b["max_rp"]:
            band = b
            break
    low_rp = round(max(pred_rp * band["low_mult"], 0.0) / 1e6) * 1e6
    high_rp = round((pred_rp * band["high_mult"]) / 1e6) * 1e6
    avg_margin = round((band["low_pct"] + band["high_pct"]) / 2.0, 1)
    return {
        "low_rp": int(low_rp),
        "high_rp": int(high_rp),
        "margin_pct": avg_margin,
        "low_pct": band["low_pct"],
        "high_pct": band["high_pct"],
        "coverage_target_pct": 80.0,
        "empirical_test_coverage_pct": test_cov,
        "calibration_method": "5-Fold OOF CV Log-Residual (P10–P90)",
        "segment_id": band["seg_id"],
        "segment_en": band["seg_en"],
    }


def build_market_stats(
    listings_df: pd.DataFrame,
    njop_lookup: dict[str, dict[str, Any]],
    kec_to_kel: dict[str, list[str]],
    meta: dict[str, Any],
) -> dict[str, Any]:
    """Bangun ringkasan statistik pasar per kecamatan dan per 57 kelurahan dari data latih bersih."""
    df = listings_df.copy()
    df["price_per_m2"] = df["harga"] / df["luas_tanah_m2"].replace(0, np.nan)

    city_median_price = float(df["harga"].median())
    city_median_ppm2 = float(df["price_per_m2"].median())
    njop_vals = [float(v["njop_bumi_m2"]) for v in njop_lookup.values() if v.get("njop_bumi_m2") is not None and not pd.isna(v.get("njop_bumi_m2"))]
    city_median_njop = float(np.median(njop_vals)) if njop_vals else 0.0

    kec_list = []
    kec_map: dict[str, dict[str, Any]] = {}
    for kec, sub in df.groupby("kecamatan"):
        prof = KECAMATAN_PROFILES.get(str(kec), {"tag_id": str(kec), "tag_en": str(kec), "desc_id": "", "desc_en": ""})
        med_njop = float(sub["njop_bumi_m2"].median()) if "njop_bumi_m2" in sub and sub["njop_bumi_m2"].notna().any() else None
        item = {
            "name": str(kec),
            "tag_id": prof["tag_id"],
            "tag_en": prof["tag_en"],
            "desc_id": prof["desc_id"],
            "desc_en": prof["desc_en"],
            "n_listings": int(len(sub)),
            "median_price_rp": round(float(sub["harga"].median())),
            "median_price_per_m2_rp": round(float(sub["price_per_m2"].median())),
            "median_njop_bumi_rp": None if med_njop is None else round(med_njop),
        }
        kec_list.append(item)
        kec_map[str(kec)] = item
    kec_list.sort(key=lambda x: x["median_price_rp"], reverse=True)

    kel_grouped = {
        str(k): {
            "n_listings": int(len(sub)),
            "median_price_rp": round(float(sub["harga"].median())),
            "median_price_per_m2_rp": round(float(sub["price_per_m2"].median())),
        }
        for k, sub in df.groupby("kelurahan")
    }

    kel_list = []
    kel_map: dict[str, dict[str, Any]] = {}
    for kec, kels in sorted(kec_to_kel.items()):
        for kel in kels:
            g = kel_grouped.get(kel, {"n_listings": 0, "median_price_rp": None, "median_price_per_m2_rp": None})
            nj = njop_lookup.get(kel, {})
            nb = nj.get("njop_bumi_m2")
            nbg = nj.get("njop_bangunan_m2")
            hl = KELURAHAN_HIGHLIGHTS.get(kel)
            item = {
                "name": kel,
                "kecamatan": kec,
                "n_listings": g["n_listings"],
                "median_price_rp": g["median_price_rp"],
                "median_price_per_m2_rp": g["median_price_per_m2_rp"],
                "njop_bumi_m2": None if nb is None or pd.isna(nb) else round(float(nb)),
                "njop_bangunan_m2": None if nbg is None or pd.isna(nbg) else round(float(nbg)),
                "highlight_id": hl["id"] if hl else None,
                "highlight_en": hl["en"] if hl else None,
            }
            kel_list.append(item)
            kel_map[kel] = item

    return {
        "overview": {
            "total_unique_listings": 12799,
            "train_listings": int(len(df)),
            "n_kecamatan": len(kec_list),
            "n_kelurahan": len(kel_list),
            "city_median_price_rp": round(city_median_price),
            "city_median_price_per_m2_rp": round(city_median_ppm2),
            "city_median_njop_bumi_rp": round(city_median_njop),
            "model_name": meta.get("model_name", "LightGBM + BO"),
            "test_metrics": meta.get("test_metrics", {}),
        },
        "kecamatan": kec_list,
        "kelurahan": kel_list,
        "_kec_map": kec_map,
        "_kel_map": kel_map,
    }


def find_comparables(
    listings_df: pd.DataFrame,
    kecamatan: str,
    kelurahan: str,
    luas_tanah_m2: float,
    luas_bangunan_m2: float,
    jumlah_kamar_tidur: float,
    jumlah_kamar_mandi: float,
    pred_rp: float | None = None,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Temukan top-k rumah pembanding nyata secara independen (hanya berdasarkan lokasi & spesifikasi fisik,
    tanpa menggunakan harga prediksi model agar tidak terjadi penalaran melingkar)."""
    if listings_df.empty:
        return []

    same_kel = listings_df[listings_df["kelurahan"] == kelurahan]
    pool = same_kel if len(same_kel) >= top_k else listings_df[listings_df["kecamatan"] == kecamatan]
    if pool.empty:
        pool = listings_df

    sub = pool.copy()
    d_lt = (np.log1p(sub["luas_tanah_m2"]) - np.log1p(luas_tanah_m2)) / 0.45
    d_lb = (np.log1p(sub["luas_bangunan_m2"]) - np.log1p(luas_bangunan_m2)) / 0.45
    d_kt = (sub["jumlah_kamar_tidur"].fillna(3.0) - jumlah_kamar_tidur) / 2.0
    d_km = (sub["jumlah_kamar_mandi"].fillna(2.0) - jumlah_kamar_mandi) / 2.0
    kel_bonus = np.where(sub["kelurahan"] == kelurahan, 0.0, 0.35)

    # Jarak kemiripan murni struktural + lokasi (independen terhadap pred_rp)
    sub["_dist"] = np.sqrt(1.4 * d_lt**2 + 1.4 * d_lb**2 + 0.4 * d_kt**2 + 0.5 * d_km**2) + kel_bonus
    top = sub.nsmallest(top_k, "_dist")

    out = []
    for r in top.itertuples():
        title = str(getattr(r, "judul_listing", "") or "").strip()
        if len(title) > 84:
            title = title[:81].rstrip() + "..."
        lt = float(r.luas_tanah_m2)
        harga = float(r.harga)
        out.append({
            "id_listing": int(r.id_listing),
            "title": title or f"Rumah di {r.kelurahan}, {r.kecamatan}",
            "kelurahan": str(r.kelurahan),
            "kecamatan": str(r.kecamatan),
            "luas_tanah_m2": round(lt, 1),
            "luas_bangunan_m2": round(float(r.luas_bangunan_m2), 1),
            "jumlah_kamar_tidur": None if pd.isna(r.jumlah_kamar_tidur) else int(round(float(r.jumlah_kamar_tidur))),
            "jumlah_kamar_mandi": None if pd.isna(r.jumlah_kamar_mandi) else int(round(float(r.jumlah_kamar_mandi))),
            "harga": round(harga),
            "price_per_m2_land_rp": round(harga / lt) if lt > 0 else 0,
            "same_kelurahan": str(r.kelurahan) == kelurahan,
        })
    return out


def build_consultant_analysis(
    kecamatan: str,
    kelurahan: str,
    luas_tanah_m2: float,
    luas_bangunan_m2: float,
    jumlah_kamar_tidur: float,
    jumlah_kamar_mandi: float,
    pred_rp: float,
    price_per_m2: float,
    njop_bumi: float | None,
    njop_bangunan: float | None,
    contributions: list[dict[str, Any]],
    market_stats: dict[str, Any],
    price_range: dict[str, Any],
) -> dict[str, Any]:
    """Susun narasi analisis bergaya konsultan properti (ID & EN) berbasis data & TreeSHAP."""
    kec_prof = KECAMATAN_PROFILES.get(kecamatan, {"tag_id": kecamatan, "tag_en": kecamatan, "desc_id": "", "desc_en": ""})
    kel_hl = KELURAHAN_HIGHLIGHTS.get(kelurahan)
    kec_stat = market_stats["_kec_map"].get(kecamatan, {})
    kel_stat = market_stats["_kel_map"].get(kelurahan, {})
    city_med_njop = float(market_stats["overview"]["city_median_njop_bumi_rp"] or 0.0)

    kel_med = kel_stat.get("median_price_rp")
    kec_med = kec_stat.get("median_price_rp")
    diff_kel = None if not kel_med else round(((pred_rp - kel_med) / kel_med) * 100.0, 1)
    diff_kec = None if not kec_med else round(((pred_rp - kec_med) / kec_med) * 100.0, 1)
    price_to_njop = None if not njop_bumi or njop_bumi <= 0 else round(price_per_m2 / njop_bumi, 2)

    # Klasifikasi kelas NJOP kelurahan terhadap median Kota Malang
    if njop_bumi is None:
        njop_tier_id = "Tanpa catatan NJOP (ditangani native LightGBM)"
        njop_tier_en = "No BAPENDA NJOP record (handled natively by LightGBM)"
    elif city_med_njop > 0 and njop_bumi >= city_med_njop * 1.25:
        njop_tier_id = "Zona NJOP Premium (di atas rata-rata Kota Malang)"
        njop_tier_en = "Premium NJOP Zone (above Malang City median)"
    elif city_med_njop > 0 and njop_bumi >= city_med_njop * 0.85:
        njop_tier_id = "Zona NJOP Menengah (sejalan rata-rata Kota Malang)"
        njop_tier_en = "Mid-Tier NJOP Zone (in line with Malang City median)"
    else:
        njop_tier_id = "Zona NJOP Terjangkau (di bawah rata-rata Kota Malang)"
        njop_tier_en = "Accessible NJOP Zone (below Malang City median)"

    # Identifikasi pendorong utama dari SHAP
    pos_feats = [c for c in contributions if c["shap_log"] > 0.02][:3]
    neg_feats = [c for c in contributions if c["shap_log"] < -0.02][:2]

    def join_feats(items: list[dict[str, Any]], lang: str) -> str:
        mapping = FEATURE_TEXT_ID if lang == "id" else FEATURE_TEXT_EN
        names = [f"{mapping.get(c['feature'], c['label'])} ({c['display_value']})" for c in items]
        if not names:
            return ""
        if len(names) == 1:
            return names[0]
        sep = " dan " if lang == "id" else " and "
        return ", ".join(names[:-1]) + sep + names[-1]

    # --- Narasi Bahasa Indonesia ---
    if diff_kel is not None:
        if diff_kel > 12:
            pos_id = f"sekitar {abs(diff_kel):.0f}% di atas median Kelurahan {kelurahan} ({fmt_rp_short(kel_med, 'id')})"
            pos_en = f"roughly {abs(diff_kel):.0f}% above the {kelurahan} median ({fmt_rp_short(kel_med, 'en')})"
        elif diff_kel < -12:
            pos_id = f"sekitar {abs(diff_kel):.0f}% di bawah median Kelurahan {kelurahan} ({fmt_rp_short(kel_med, 'id')})"
            pos_en = f"roughly {abs(diff_kel):.0f}% below the {kelurahan} median ({fmt_rp_short(kel_med, 'en')})"
        else:
            pos_id = f"sejalan dengan median pasar Kelurahan {kelurahan} ({fmt_rp_short(kel_med, 'id')})"
            pos_en = f"well aligned with the {kelurahan} neighborhood median ({fmt_rp_short(kel_med, 'en')})"
    elif kec_med:
        pos_id = f"dengan pembanding median Kecamatan {kecamatan} sebesar {fmt_rp_short(kec_med, 'id')}"
        pos_en = f"benchmarked against the {kecamatan} district median of {fmt_rp_short(kec_med, 'en')}"
    else:
        pos_id = f"di wilayah Kecamatan {kecamatan}"
        pos_en = f"within {kecamatan} District"

    headline_id = f"Segmen {price_range['segment_id']} — {pos_id[0].upper() + pos_id[1:]}."
    headline_en = f"{price_range['segment_en']} Segment — {pos_en[0].upper() + pos_en[1:]}."

    # Paragraf 1: Konteks lokasi & wilayah (jawaban langsung masukan dosen!)
    if kel_hl:
        p1_id = (
            f"Dari sisi lokasi, Kelurahan {kelurahan} ({kecamatan}) termasuk zona {kec_prof['tag_id']}. "
            f"{kel_hl['id']} Secara makro, {kec_prof['desc_id']}"
        )
        p1_en = (
            f"From a location standpoint, {kelurahan} ({kecamatan}) sits in the {kec_prof['tag_en']} zone. "
            f"{kel_hl['en']} More broadly, {kec_prof['desc_en']}"
        )
    else:
        p1_id = (
            f"Dari sisi lokasi, properti ini berada di Kelurahan {kelurahan}, Kecamatan {kecamatan} "
            f"({kec_prof['tag_id']}). {kec_prof['desc_id']}"
        )
        p1_en = (
            f"From a location standpoint, this property is situated in {kelurahan}, {kecamatan} District "
            f"({kec_prof['tag_en']}). {kec_prof['desc_en']}"
        )

    # Paragraf 2: Penjelasan pendorong harga (SHAP + NJOP)
    pos_txt_id = join_feats(pos_feats, "id")
    neg_txt_id = join_feats(neg_feats, "id")
    if pos_txt_id and neg_txt_id:
        p2_id = (
            f"Berdasarkan uraian TreeSHAP, nilai estimasi {fmt_rp_short(pred_rp, 'id')} "
            f"({fmt_rp_short(price_per_m2, 'id')}/m² tanah) terutama didorong naik oleh {pos_txt_id}, "
            f"sementara faktor penahan datang dari {neg_txt_id}."
        )
    elif pos_txt_id:
        p2_id = (
            f"Berdasarkan uraian TreeSHAP, tingginya estimasi {fmt_rp_short(pred_rp, 'id')} "
            f"({fmt_rp_short(price_per_m2, 'id')}/m² tanah) didorong kuat oleh {pos_txt_id}."
        )
    elif neg_txt_id:
        p2_id = (
            f"Berdasarkan uraian TreeSHAP, estimasi {fmt_rp_short(pred_rp, 'id')} "
            f"({fmt_rp_short(price_per_m2, 'id')}/m² tanah) berada di segmen lebih ekonomis terutama karena {neg_txt_id}."
        )
    else:
        p2_id = (
            f"Estimasi {fmt_rp_short(pred_rp, 'id')} ({fmt_rp_short(price_per_m2, 'id')}/m² tanah) "
            f"mencerminkan profil spesifikasi yang seimbang dengan rata-rata pasar Kota Malang."
        )

    if njop_bumi is not None and price_to_njop is not None:
        p2_id += (
            f" Kelurahan {kelurahan} masuk kategori {njop_tier_id.lower()} dengan NJOP bumi "
            f"{fmt_rp_short(njop_bumi, 'id')}/m² (rasio harga pasar terhadap NJOP tanah sekitar {price_to_njop:.2f}×)."
        )
    else:
        p2_id += (
            f" Untuk Kelurahan {kelurahan}, data NJOP Bapenda belum tersedia sehingga model LightGBM "
            f"menangani nilai kosong tersebut secara native berdasarkan pola historis wilayah sekitar."
        )

    pos_txt_en = join_feats(pos_feats, "en")
    neg_txt_en = join_feats(neg_feats, "en")
    if pos_txt_en and neg_txt_en:
        p2_en = (
            f"According to TreeSHAP attribution, the {fmt_rp_short(pred_rp, 'en')} estimate "
            f"({fmt_rp_short(price_per_m2, 'en')}/m² land) is lifted primarily by {pos_txt_en}, "
            f"partially offset by {neg_txt_en}."
        )
    elif pos_txt_en:
        p2_en = (
            f"According to TreeSHAP attribution, the {fmt_rp_short(pred_rp, 'en')} estimate "
            f"({fmt_rp_short(price_per_m2, 'en')}/m² land) is strongly supported by {pos_txt_en}."
        )
    elif neg_txt_en:
        p2_en = (
            f"According to TreeSHAP attribution, the {fmt_rp_short(pred_rp, 'en')} estimate "
            f"({fmt_rp_short(price_per_m2, 'en')}/m² land) reflects a more affordable tier mainly due to {neg_txt_en}."
        )
    else:
        p2_en = (
            f"The {fmt_rp_short(pred_rp, 'en')} estimate ({fmt_rp_short(price_per_m2, 'en')}/m² land) "
            f"aligns closely with the typical Malang City residential profile."
        )

    if njop_bumi is not None and price_to_njop is not None:
        p2_en += (
            f" {kelurahan} falls in the {njop_tier_en.lower()} with a BAPENDA land NJOP of "
            f"{fmt_rp_short(njop_bumi, 'en')}/m² (asking price to land NJOP ratio ~{price_to_njop:.2f}×)."
        )
    else:
        p2_en += (
            f" No official BAPENDA NJOP record is available for {kelurahan}, so LightGBM handles the missing value "
            f"natively using neighboring spatial patterns."
        )

    # Paragraf 3: Catatan acuan pasar berbasis rentang empiris OOF CV (P10-P90, bukan jaminan)
    p3_id = (
        f"Catatan Acuan Pasar: Dengan rentang harga empiris antara {fmt_rp_short(price_range['low_rp'], 'id')} "
        f"hingga {fmt_rp_short(price_range['high_rp'], 'id')} (-{price_range['low_pct']:.1f}% / +{price_range['high_pct']:.1f}%, "
        f"dikalibrasi dari kuantil P10–P90 galat out-of-fold CV segmen {price_range['segment_id']} dengan cakupan uji "
        f"{price_range['empirical_test_coverage_pct']:.1f}%), penjual dapat mempertimbangkan paruh atas rentang bila kondisi "
        f"bangunan terawat dan akses jalan memadai, sedangkan calon pembeli dapat menjadikan batas bawah–tengah sebagai acuan "
        f"negosiasi awal. Rentang ini bersifat indikatif berbasis harga penawaran, bukan penilaian resmi."
    )
    p3_en = (
        f"Market Reference Note: Within the empirical asking interval of {fmt_rp_short(price_range['low_rp'], 'en')} to "
        f"{fmt_rp_short(price_range['high_rp'], 'en')} (-{price_range['low_pct']:.1f}% / +{price_range['high_pct']:.1f}%, "
        f"calibrated from 5-fold out-of-fold CV P10–P90 log residuals for {price_range['segment_en']}, empirical test coverage "
        f"{price_range['empirical_test_coverage_pct']:.1f}%), sellers may position toward the upper half for well-maintained homes "
        f"with good road access, while buyers can benchmark initial offers near the lower-to-mid band. This interval is an empirical "
        f"asking-price reference rather than an official appraisal."
    )

    return {
        "id": {
            "headline": headline_id,
            "area_tag": kec_prof["tag_id"],
            "njop_tier": njop_tier_id,
            "paragraphs": [p1_id, p2_id, p3_id],
        },
        "en": {
            "headline": headline_en,
            "area_tag": kec_prof["tag_en"],
            "njop_tier": njop_tier_en,
            "paragraphs": [p1_en, p2_en, p3_en],
        },
        "positioning": {
            "kelurahan_median_rp": kel_med,
            "kecamatan_median_rp": kec_med,
            "kelurahan_listings_count": kel_stat.get("n_listings", 0),
            "diff_vs_kelurahan_pct": diff_kel,
            "diff_vs_kecamatan_pct": diff_kec,
            "price_to_njop_ratio": price_to_njop,
        },
    }
