export type Language = "id" | "en";

export interface PropertyInput {
  luas_tanah_m2: number;
  luas_bangunan_m2: number;
  jumlah_kamar_tidur: number;
  jumlah_kamar_mandi: number;
  kecamatan: string;
  kelurahan: string;
}

export interface ShapContribution {
  feature: string;
  label: string;
  display_value: string;
  shap_log: number;
}

export interface PriceRange {
  low_rp: number;
  high_rp: number;
  margin_pct: number;
  low_pct?: number;
  high_pct?: number;
  coverage_target_pct?: number;
  empirical_test_coverage_pct?: number;
  calibration_method?: string;
  segment_id: string;
  segment_en: string;
}

export interface ConsultantLocaleText {
  headline: string;
  area_tag: string;
  njop_tier: string;
  paragraphs: string[];
}

export interface ConsultantPositioning {
  kelurahan_median_rp: number | null;
  kecamatan_median_rp: number | null;
  kelurahan_listings_count: number;
  diff_vs_kelurahan_pct: number | null;
  diff_vs_kecamatan_pct: number | null;
  price_to_njop_ratio: number | null;
}

export interface ConsultantAnalysis {
  id: ConsultantLocaleText;
  en: ConsultantLocaleText;
  positioning: ConsultantPositioning;
}

export interface ComparableListing {
  id_listing: number;
  title: string;
  kelurahan: string;
  kecamatan: string;
  luas_tanah_m2: number;
  luas_bangunan_m2: number;
  jumlah_kamar_tidur: number | null;
  jumlah_kamar_mandi: number | null;
  harga: number;
  price_per_m2_land_rp: number;
  same_kelurahan: boolean;
}

export interface PredictResponse {
  estimasi_harga: number;
  demo?: boolean;
  predicted_price_rp?: number;
  predicted_price_formatted?: string;
  price_per_m2_land_rp?: number;
  njop_bumi_m2_used?: number | null;
  njop_bangunan_m2_used?: number | null;
  model_name?: string;
  price_range?: PriceRange;
  consultant?: ConsultantAnalysis;
  shap_contributions?: ShapContribution[];
  comparables?: ComparableListing[];
}

export interface ValuationBundle {
  id: string;
  timestamp: string;
  input: PropertyInput;
  result: PredictResponse;
}

export interface KecamatanStat {
  name: string;
  tag_id: string;
  tag_en: string;
  desc_id: string;
  desc_en: string;
  n_listings: number;
  median_price_rp: number;
  median_price_per_m2_rp: number;
  median_njop_bumi_rp: number | null;
}

export interface KelurahanStat {
  name: string;
  kecamatan: string;
  n_listings: number;
  median_price_rp: number | null;
  median_price_per_m2_rp: number | null;
  njop_bumi_m2: number | null;
  njop_bangunan_m2: number | null;
  highlight_id: string | null;
  highlight_en: string | null;
}

export interface MarketStatsResponse {
  offline?: boolean;
  overview: {
    total_unique_listings: number;
    train_listings: number;
    n_kecamatan: number;
    n_kelurahan: number;
    city_median_price_rp: number;
    city_median_price_per_m2_rp: number;
    city_median_njop_bumi_rp: number;
    model_name: string;
    test_metrics: Record<string, number>;
  } | null;
  kecamatan: KecamatanStat[];
  kelurahan: KelurahanStat[];
}

export const formatIDR = (n: number) => "Rp " + new Intl.NumberFormat("id-ID").format(Math.round(n));

export function formatShortIDR(n: number, lang: Language = "id"): string {
  if (n >= 1e9) {
    const num = (n / 1e9).toFixed(2);
    return lang === "id" ? `Rp ${num.replace(".", ",")} M` : `IDR ${num}B`;
  }
  if (n >= 1e6) {
    const num = (n / 1e6).toFixed(0);
    return lang === "id" ? `Rp ${num} jt` : `IDR ${num}M`;
  }
  return formatIDR(n);
}
