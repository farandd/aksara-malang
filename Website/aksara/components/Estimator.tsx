"use client";
import { useMemo, useState } from "react";
import { WILAYAH } from "@/lib/wilayah";
import {
  formatIDR,
  formatShortIDR,
  type KelurahanStat,
  type Language,
  type PropertyInput,
  type ValuationBundle,
} from "@/lib/types";

export type { Language };

const field =
  "w-full rounded-full border border-ink/15 bg-white/80 px-4 py-2.5 text-sm outline-none transition focus:border-ink/50";

interface Preset {
  labelId: string;
  labelEn: string;
  values: PropertyInput;
}

const PRESETS: Preset[] = [
  {
    labelId: "Subsidi 60/36",
    labelEn: "Compact 60/36",
    values: {
      luas_tanah_m2: 60,
      luas_bangunan_m2: 36,
      jumlah_kamar_tidur: 2,
      jumlah_kamar_mandi: 1,
      kecamatan: "Kedungkandang",
      kelurahan: "Buring",
    },
  },
  {
    labelId: "Keluarga 120/90",
    labelEn: "Family 120/90",
    values: {
      luas_tanah_m2: 120,
      luas_bangunan_m2: 90,
      jumlah_kamar_tidur: 3,
      jumlah_kamar_mandi: 2,
      kecamatan: "Lowokwaru",
      kelurahan: "Mojolangu",
    },
  },
  {
    labelId: "Mewah 250/220",
    labelEn: "Luxury 250/220",
    values: {
      luas_tanah_m2: 250,
      luas_bangunan_m2: 220,
      jumlah_kamar_tidur: 4,
      jumlah_kamar_mandi: 4,
      kecamatan: "Klojen",
      kelurahan: "Oro-Oro Dowo",
    },
  },
];

interface EstimatorProps {
  language: Language;
  kelurahanStats?: KelurahanStat[];
  onValuation?: (bundle: ValuationBundle) => void;
  onSaveCompare?: (bundle: ValuationBundle) => void;
  isSaved?: boolean;
}

export default function Estimator({
  language,
  kelurahanStats = [],
  onValuation,
  onSaveCompare,
  isSaved = false,
}: EstimatorProps) {
  const isEnglish = language === "en";
  const [lt, setLt] = useState("");
  const [lb, setLb] = useState("");
  const [kt, setKt] = useState("");
  const [km, setKm] = useState("");
  const [kec, setKec] = useState("");
  const [kel, setKel] = useState("");
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [latest, setLatest] = useState<ValuationBundle | null>(null);

  const selectedKelStat = useMemo(
    () => kelurahanStats.find((item) => item.name === kel && item.kecamatan === kec) ?? null,
    [kel, kec, kelurahanStats]
  );

  function applyPreset(preset: Preset) {
    setLt(String(preset.values.luas_tanah_m2));
    setLb(String(preset.values.luas_bangunan_m2));
    setKt(String(preset.values.jumlah_kamar_tidur));
    setKm(String(preset.values.jumlah_kamar_mandi));
    setKec(preset.values.kecamatan);
    setKel(preset.values.kelurahan);
    setErr(null);
  }

  async function onSubmit(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const input: PropertyInput = {
      luas_tanah_m2: Number(lt),
      luas_bangunan_m2: Number(lb),
      jumlah_kamar_tidur: Number(kt),
      jumlah_kamar_mandi: Number(km),
      kecamatan: kec,
      kelurahan: kel,
    };
    setLoading(true);
    setErr(null);
    try {
      const r = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(input),
      });
      const d = await r.json();
      const localizedErrors: Record<string, string> = {
        "Lengkapi semua kolom input.": "Please complete all fields.",
        "Layanan model belum dapat dihubungi.": "The valuation service is currently unavailable.",
      };
      if (!r.ok) {
        setErr(
          isEnglish
            ? localizedErrors[d.error] || d.error || "The estimate could not be processed."
            : d.error || "Estimasi gagal diproses."
        );
      } else {
        const bundle: ValuationBundle = {
          id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
          timestamp: new Date().toISOString(),
          input,
          result: d,
        };
        setLatest(bundle);
        onValuation?.(bundle);
      }
    } catch {
      setErr(isEnglish ? "Connection error. Please try again." : "Koneksi bermasalah. Coba lagi.");
    }
    setLoading(false);
  }

  const res = latest?.result;
  const consultantLocale = res?.consultant ? (isEnglish ? res.consultant.en : res.consultant.id) : null;

  return (
    <div className="mt-4">
      {/* Quick presets for fast demo */}
      <div className="flex flex-wrap items-center gap-1.5">
        <span className="text-[11px] uppercase tracking-wider text-ink/50">
          {isEnglish ? "Quick fill:" : "Contoh cepat:"}
        </span>
        {PRESETS.map((preset) => (
          <button
            key={preset.labelId}
            type="button"
            onClick={() => applyPreset(preset)}
            className="rounded-full border border-ink/15 bg-sand/70 px-3 py-1 text-[11px] text-ink/80 transition hover:border-clay hover:bg-clay hover:text-white"
          >
            {isEnglish ? preset.labelEn : preset.labelId}
          </button>
        ))}
      </div>

      <form onSubmit={onSubmit} className="mt-3.5 grid grid-cols-2 gap-2.5">
        <label className="text-xs text-ink/60">
          {isEnglish ? "Land area (m²)" : "Luas tanah (m²)"}
          <input
            name="luas_tanah_m2"
            type="number"
            min={1}
            step="any"
            required
            placeholder="120"
            value={lt}
            onChange={(e) => setLt(e.target.value)}
            className={field + " mt-1"}
          />
        </label>
        <label className="text-xs text-ink/60">
          {isEnglish ? "Building area (m²)" : "Luas bangunan (m²)"}
          <input
            name="luas_bangunan_m2"
            type="number"
            min={1}
            step="any"
            required
            placeholder="90"
            value={lb}
            onChange={(e) => setLb(e.target.value)}
            className={field + " mt-1"}
          />
        </label>
        <label className="text-xs text-ink/60">
          {isEnglish ? "Bedrooms" : "Kamar tidur"}
          <input
            name="jumlah_kamar_tidur"
            type="number"
            min={0}
            required
            placeholder="3"
            value={kt}
            onChange={(e) => setKt(e.target.value)}
            className={field + " mt-1"}
          />
        </label>
        <label className="text-xs text-ink/60">
          {isEnglish ? "Bathrooms" : "Kamar mandi"}
          <input
            name="jumlah_kamar_mandi"
            type="number"
            min={0}
            required
            placeholder="2"
            value={km}
            onChange={(e) => setKm(e.target.value)}
            className={field + " mt-1"}
          />
        </label>
        <label className="text-xs text-ink/60">
          {isEnglish ? "District" : "Kecamatan"}
          <select
            name="kecamatan"
            required
            value={kec}
            onChange={(e) => {
              setKec(e.target.value);
              setKel("");
            }}
            className={field + " mt-1"}
          >
            <option value="" disabled>
              {isEnglish ? "Select" : "Pilih"}
            </option>
            {Object.keys(WILAYAH).map((k) => (
              <option key={k} value={k}>
                {k}
              </option>
            ))}
          </select>
        </label>
        <label className="text-xs text-ink/60">
          {isEnglish ? "Village" : "Kelurahan"}
          <select
            name="kelurahan"
            required
            disabled={!kec}
            value={kel}
            onChange={(e) => setKel(e.target.value)}
            className={field + " mt-1 disabled:opacity-50"}
          >
            <option value="" disabled>
              {isEnglish ? "Select" : "Pilih"}
            </option>
            {(WILAYAH[kec] ?? []).map((k) => (
              <option key={k} value={k}>
                {k}
              </option>
            ))}
          </select>
        </label>

        {selectedKelStat && (
          <div className="col-span-2 flex flex-wrap items-center justify-between gap-2 rounded-2xl bg-sand/75 px-3.5 py-2 text-[11px] text-ink/75">
            <span>
              <strong className="font-medium text-ink">NJOP {selectedKelStat.name}:</strong>{" "}
              {selectedKelStat.njop_bumi_m2
                ? `${formatIDR(selectedKelStat.njop_bumi_m2)}/m²`
                : isEnglish
                ? "Native NaN (LightGBM)"
                : "Tanpa data NJOP (native LightGBM)"}
            </span>
            {selectedKelStat.median_price_rp && (
              <span className="text-ink/55">
                {isEnglish ? "Area median:" : "Median pasar:"}{" "}
                {formatShortIDR(selectedKelStat.median_price_rp, language)}
              </span>
            )}
          </div>
        )}

        <button
          disabled={loading}
          className="col-span-2 mt-1 rounded-full bg-ink px-6 py-3 text-sm font-medium tracking-wide text-white transition duration-300 hover:-translate-y-0.5 hover:bg-clay disabled:opacity-60"
        >
          {loading
            ? isEnglish
              ? "Analyzing property…"
              : "Menganalisis properti…"
            : isEnglish
            ? "Calculate estimate & consultant brief"
            : "Hitung estimasi & analisis konsultan"}
        </button>

        <div aria-live="polite" className="col-span-2 text-sm">
          {err && <p className="text-red-700">{err}</p>}
          {res && (
            <div className="rounded-2xl border border-clay/30 bg-clay/15 px-4 py-3.5">
              <div className="flex items-start justify-between gap-2">
                <div>
                  <p className="text-[11px] uppercase tracking-wider text-ink/60">
                    {isEnglish ? "Estimated asking price" : "Estimasi harga pasar penawaran"}
                  </p>
                  <p className="font-display text-3xl font-medium leading-tight text-ink">
                    {formatIDR(res.estimasi_harga)}
                  </p>
                </div>
                {res.model_name && (
                  <span className="shrink-0 rounded-full bg-ink px-2.5 py-1 text-[10px] font-medium text-white">
                    {res.model_name}
                  </span>
                )}
              </div>

              {res.price_range && (
                <p className="mt-1.5 text-xs text-ink/75">
                  <span className="text-ink/55">
                    {isEnglish ? "Empirical interval (80% OOF):" : "Rentang empiris (80% OOF):"}
                  </span>{" "}
                  <strong className="font-medium">
                    {formatShortIDR(res.price_range.low_rp, language)} –{" "}
                    {formatShortIDR(res.price_range.high_rp, language)}
                  </strong>
                  {res.price_per_m2_land_rp ? (
                    <span className="text-ink/60">
                      {" "}
                      · {formatShortIDR(res.price_per_m2_land_rp, language)}/m²
                    </span>
                  ) : null}
                </p>
              )}

              {consultantLocale && (
                <p className="mt-2 rounded-xl bg-white/75 px-3 py-2 text-xs leading-relaxed text-ink/85">
                  <span className="font-semibold text-clay">
                    {isEnglish ? "Market Summary:" : "Ringkasan Pasar:"}
                  </span>{" "}
                  {consultantLocale.headline}
                </p>
              )}

              {res.demo && (
                <p className="mt-1.5 text-xs text-ink/60">
                  {isEnglish
                    ? "Demo mode: illustrative figure; valuation model backend is not connected."
                    : "Mode demo: angka ilustrasi, backend model belum terhubung."}
                </p>
              )}

              {!res.demo && latest && (
                <div className="mt-3 flex flex-wrap items-center gap-2">
                  <a
                    href="#laporan-estimasi"
                    className="inline-flex items-center rounded-full bg-ink px-3.5 py-1.5 text-xs font-medium text-white transition hover:bg-clay"
                  >
                    {isEnglish ? "Read Market Analysis & SHAP ↓" : "Lihat Analisis Pasar & SHAP ↓"}
                  </a>
                  {onSaveCompare && (
                    <button
                      type="button"
                      onClick={() => onSaveCompare(latest)}
                      disabled={isSaved}
                      className="rounded-full border border-ink/25 bg-white/80 px-3.5 py-1.5 text-xs font-medium text-ink transition hover:border-ink hover:bg-white disabled:opacity-55"
                    >
                      {isSaved
                        ? isEnglish
                          ? "Saved to compare"
                          : "Tersimpan di bandingkan"
                        : isEnglish
                        ? "+ Compare"
                        : "+ Bandingkan"}
                    </button>
                  )}
                </div>
              )}
            </div>
          )}
        </div>
      </form>
    </div>
  );
}
