"use client";
import { useState } from "react";
import {
  formatIDR,
  formatShortIDR,
  type Language,
  type ValuationBundle,
} from "@/lib/types";

interface ValuationReportProps {
  language: Language;
  active: ValuationBundle | null;
  savedList: ValuationBundle[];
  onSaveCompare: (bundle: ValuationBundle) => void;
  onRemoveSaved: (id: string) => void;
  onSelectSaved: (bundle: ValuationBundle) => void;
}

const FEATURE_EN_LABELS: Record<string, string> = {
  luas_tanah_m2: "Land Area (m²)",
  luas_bangunan_m2: "Building Area (m²)",
  jumlah_kamar_tidur: "Bedrooms",
  jumlah_kamar_mandi: "Bathrooms",
  njop_bumi_m2: "Land NJOP / m²",
  njop_bangunan_m2: "Building NJOP / m²",
  kecamatan: "District",
  kelurahan: "Village",
};

export default function ValuationReport({
  language,
  active,
  savedList,
  onSaveCompare,
  onRemoveSaved,
  onSelectSaved,
}: ValuationReportProps) {
  const isEnglish = language === "en";
  const [copied, setCopied] = useState(false);

  if (!active && savedList.length === 0) return null;

  const res = active?.result;
  const input = active?.input;
  const consultant = res?.consultant ? (isEnglish ? res.consultant.en : res.consultant.id) : null;
  const pos = res?.consultant?.positioning;
  const shaps = res?.shap_contributions ?? [];
  const maxAbsShap = Math.max(...shaps.map((s) => Math.abs(s.shap_log)), 0.05);
  const comparables = res?.comparables ?? [];
  const isAlreadySaved = active ? savedList.some((item) => item.id === active.id) : false;

  async function handleCopySummary() {
    if (!active || !res || !input) return;
    const lines = [
      isEnglish ? "AKSARA — Malang Property Valuation Brief" : "AKSARA — Ringkasan Estimasi Harga Rumah Kota Malang",
      `${isEnglish ? "Location" : "Lokasi"}: ${input.kelurahan}, ${input.kecamatan}`,
      `${isEnglish ? "Specs" : "Spesifikasi"}: LT ${input.luas_tanah_m2} m² / LB ${input.luas_bangunan_m2} m² · ${input.jumlah_kamar_tidur} KT · ${input.jumlah_kamar_mandi} KM`,
      `${isEnglish ? "Estimated Asking Price" : "Estimasi Harga Penawaran"}: ${formatIDR(res.estimasi_harga)}`,
      res.price_range
        ? `${isEnglish ? "Fair Market Range" : "Rentang Wajar Pasar"}: ${formatIDR(res.price_range.low_rp)} – ${formatIDR(res.price_range.high_rp)}`
        : "",
      res.njop_bumi_m2_used
        ? `NJOP Bumi (${input.kelurahan}): ${formatIDR(res.njop_bumi_m2_used)}/m²`
        : "",
      consultant ? `\n${consultant.headline}\n${consultant.paragraphs.join("\n\n")}` : "",
    ].filter(Boolean);

    try {
      await navigator.clipboard.writeText(lines.join("\n"));
      setCopied(true);
      setTimeout(() => setCopied(false), 2500);
    } catch {
      // Clipboard blocked in non-HTTPS contexts
    }
  }

  return (
    <section
      id="laporan-estimasi"
      className="mx-auto max-w-[1280px] scroll-mt-24 px-5 pt-16 sm:px-8 lg:px-12"
    >
      {active && res && input && (
        <div className="print-card rounded-[2.5rem] border border-ink/10 bg-white p-6 shadow-xl shadow-ink/5 sm:p-10">
          {/* Header Bar */}
          <div className="flex flex-col justify-between gap-6 border-b border-ink/10 pb-7 lg:flex-row lg:items-end">
            <div>
              <div className="flex flex-wrap items-center gap-2 text-xs">
                <span className="rounded-full bg-ink px-3.5 py-1 text-white">
                  {isEnglish ? "Automated Valuation Report" : "Laporan Valuasi & Analisis Pasar"}
                </span>
                {consultant?.area_tag && (
                  <span className="rounded-full bg-clay/15 px-3.5 py-1 font-medium text-ink">
                    {consultant.area_tag}
                  </span>
                )}
                {res.price_range && (
                  <span className="rounded-full border border-ink/20 px-3.5 py-1 text-ink/75">
                    {isEnglish ? res.price_range.segment_en : res.price_range.segment_id}
                  </span>
                )}
              </div>

              <h2 className="mt-4 font-display text-4xl font-medium leading-tight text-ink sm:text-5xl">
                {input.kelurahan}, {input.kecamatan}
              </h2>
              <p className="mt-1.5 text-sm text-ink/65">
                LT {input.luas_tanah_m2} m² · LB {input.luas_bangunan_m2} m² ·{" "}
                {input.jumlah_kamar_tidur} {isEnglish ? "Bedrooms" : "Kamar Tidur"} ·{" "}
                {input.jumlah_kamar_mandi} {isEnglish ? "Bathrooms" : "Kamar Mandi"}
              </p>
            </div>

            <div className="flex flex-col items-start gap-3 lg:items-end">
              <div className="lg:text-right">
                <p className="text-xs uppercase tracking-wider text-ink/55">
                  {isEnglish ? "Estimated Asking Price" : "Estimasi Harga Penawaran"}
                </p>
                <p className="font-display text-4xl font-medium text-ink sm:text-5xl">
                  {formatIDR(res.estimasi_harga)}
                </p>
                {res.price_range && (
                  <p className="mt-1 text-xs text-ink/65">
                    {isEnglish ? "Empirical interval (80% OOF CV," : "Rentang harga empiris (80% OOF CV,"}{" "}
                    {res.price_range.low_pct !== undefined && res.price_range.high_pct !== undefined
                      ? `-${res.price_range.low_pct}% / +${res.price_range.high_pct}%`
                      : `±${res.price_range.margin_pct}%`}
                    ):{" "}
                    <strong className="font-medium text-ink">
                      {formatIDR(res.price_range.low_rp)} – {formatIDR(res.price_range.high_rp)}
                    </strong>
                  </p>
                )}
              </div>

              <div className="no-print flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={() => onSaveCompare(active)}
                  disabled={isAlreadySaved}
                  className="rounded-full bg-ink px-4 py-2 text-xs font-medium text-white transition hover:bg-clay disabled:opacity-50"
                >
                  {isAlreadySaved
                    ? isEnglish
                      ? "Saved to Compare"
                      : "Tersimpan di Bandingkan"
                    : isEnglish
                    ? "+ Save to Compare"
                    : "+ Simpan untuk Bandingkan"}
                </button>
                <button
                  type="button"
                  onClick={handleCopySummary}
                  className="rounded-full border border-ink/20 bg-sand/70 px-4 py-2 text-xs font-medium text-ink transition hover:border-ink"
                >
                  {copied
                    ? isEnglish
                      ? "Copied!"
                      : "Ringkasan Disalin!"
                    : isEnglish
                    ? "Copy Summary"
                    : "Salin Ringkasan"}
                </button>
                <button
                  type="button"
                  onClick={() => window.print()}
                  className="rounded-full border border-ink/20 bg-white px-4 py-2 text-xs font-medium text-ink transition hover:border-ink"
                >
                  {isEnglish ? "Print / PDF" : "Cetak / PDF"}
                </button>
              </div>
            </div>
          </div>

          {/* 2-Column Main Content: Consultant Narrative + SHAP & NJOP */}
          <div className="mt-8 grid gap-8 lg:grid-cols-[1.2fr_1fr]">
            {/* LEFT: Automated Rule-Based Market Analysis */}
            <div className="rounded-[2rem] bg-[#F8F5F1] p-6 sm:p-8">
              <div className="flex items-center justify-between gap-3">
                <div>
                  <h3 className="font-display text-3xl font-medium text-ink">
                    {isEnglish ? "Automated Market Analysis" : "Analisis Pasar Otomatis"}
                  </h3>
                  <p className="mt-0.5 text-[11px] text-ink/55">
                    {isEnglish
                      ? "Rule-based synthesis from LightGBM, NJOP Bapenda & TreeSHAP"
                      : "Sintesis berbasis aturan dari prediksi LightGBM, NJOP Bapenda & TreeSHAP"}
                  </p>
                </div>
                <span className="shrink-0 rounded-full bg-clay px-3 py-1 text-[11px] font-medium text-white">
                  Rule-Based
                </span>
              </div>

              {consultant && (
                <>
                  <p className="mt-3 text-base font-medium text-ink">{consultant.headline}</p>

                  {/* Positioning Metrics Strip */}
                  {pos && (
                    <div className="mt-5 grid grid-cols-2 gap-3 sm:grid-cols-3">
                      <div className="rounded-2xl bg-white p-3.5">
                        <p className="text-[11px] text-ink/55">
                          {isEnglish ? `vs ${input.kelurahan} Median` : `vs Median ${input.kelurahan}`}
                        </p>
                        <p className="mt-1 font-display text-2xl font-medium text-ink">
                          {pos.diff_vs_kelurahan_pct !== null
                            ? `${pos.diff_vs_kelurahan_pct > 0 ? "+" : ""}${pos.diff_vs_kelurahan_pct}%`
                            : "-"}
                        </p>
                        <p className="text-[11px] text-ink/55">
                          {pos.kelurahan_median_rp
                            ? formatShortIDR(pos.kelurahan_median_rp, language)
                            : isEnglish
                            ? "Limited data"
                            : "Data terbatas"}
                        </p>
                      </div>

                      <div className="rounded-2xl bg-white p-3.5">
                        <p className="text-[11px] text-ink/55">
                          {isEnglish ? `vs ${input.kecamatan} Median` : `vs Median ${input.kecamatan}`}
                        </p>
                        <p className="mt-1 font-display text-2xl font-medium text-ink">
                          {pos.diff_vs_kecamatan_pct !== null
                            ? `${pos.diff_vs_kecamatan_pct > 0 ? "+" : ""}${pos.diff_vs_kecamatan_pct}%`
                            : "-"}
                        </p>
                        <p className="text-[11px] text-ink/55">
                          {pos.kecamatan_median_rp
                            ? formatShortIDR(pos.kecamatan_median_rp, language)
                            : "-"}
                        </p>
                      </div>

                      <div className="col-span-2 rounded-2xl bg-white p-3.5 sm:col-span-1">
                        <p className="text-[11px] text-ink/55">
                          {isEnglish ? "Price / m² Land" : "Harga / m² Tanah"}
                        </p>
                        <p className="mt-1 font-display text-2xl font-medium text-ink">
                          {res.price_per_m2_land_rp
                            ? formatShortIDR(res.price_per_m2_land_rp, language)
                            : "-"}
                        </p>
                        <p className="text-[11px] text-ink/55">
                          {pos.price_to_njop_ratio
                            ? `${pos.price_to_njop_ratio}× NJOP`
                            : isEnglish
                            ? "No NJOP record"
                            : "Tanpa NJOP"}
                        </p>
                      </div>
                    </div>
                  )}

                  {/* Natural Consultant Paragraphs */}
                  <div className="mt-5 space-y-3.5 text-sm leading-relaxed text-ink/80">
                    {consultant.paragraphs.map((para, idx) => (
                      <p
                        key={idx}
                        className={
                          idx === 2
                            ? "rounded-2xl border border-clay/30 bg-clay/10 p-4 text-ink"
                            : ""
                        }
                      >
                        {para}
                      </p>
                    ))}
                  </div>
                </>
              )}
            </div>

            {/* RIGHT: TreeSHAP + Auto NJOP Breakdown */}
            <div className="flex flex-col gap-5">
              {/* Auto NJOP Card */}
              <div className="rounded-[2rem] bg-ink p-6 text-white">
                <div className="flex items-center justify-between gap-2">
                  <p className="text-xs uppercase tracking-wider text-peach">
                    {isEnglish ? "BAPENDA Tax Reference (Auto-Mapped)" : "Referensi NJOP BAPENDA (Otomatis)"}
                  </p>
                  <span className="rounded-full bg-white/15 px-2.5 py-0.5 text-[11px]">
                    {input.kelurahan}
                  </span>
                </div>
                <div className="mt-4 grid grid-cols-2 gap-4">
                  <div>
                    <p className="text-xs text-white/65">{isEnglish ? "Land NJOP / m²" : "NJOP Bumi / m²"}</p>
                    <p className="mt-1 font-display text-2xl font-medium">
                      {res.njop_bumi_m2_used != null
                        ? formatIDR(res.njop_bumi_m2_used)
                        : isEnglish
                        ? "Not listed (NaN)"
                        : "Belum tersedia"}
                    </p>
                  </div>
                  <div>
                    <p className="text-xs text-white/65">
                      {isEnglish ? "Building NJOP / m²" : "NJOP Bangunan / m²"}
                    </p>
                    <p className="mt-1 font-display text-2xl font-medium">
                      {res.njop_bangunan_m2_used != null
                        ? formatIDR(res.njop_bangunan_m2_used)
                        : isEnglish
                        ? "Not listed (NaN)"
                        : "Belum tersedia"}
                    </p>
                  </div>
                </div>
                {consultant?.njop_tier && (
                  <p className="mt-3 text-xs text-white/75">{consultant.njop_tier}</p>
                )}
              </div>

              {/* SHAP Factor Breakdown */}
              <div className="flex-1 rounded-[2rem] border border-ink/10 bg-[#F8F5F1] p-6">
                <div className="flex items-baseline justify-between gap-2">
                  <h3 className="font-display text-2xl font-medium text-ink">
                    {isEnglish ? "Price Drivers (TreeSHAP)" : "Faktor Penentu Harga (TreeSHAP)"}
                  </h3>
                  <span className="text-[11px] text-ink/55">
                    {isEnglish ? "log1p impact" : "dampak log1p"}
                  </span>
                </div>
                <p className="mt-1 text-xs text-ink/60">
                  {isEnglish
                    ? "Green lifts the price above Malang's baseline; amber-red pulls it lower."
                    : "Hijau mendorong harga naik di atas rata-rata Malang; merah menekan harga turun."}
                </p>

                <div className="mt-4 space-y-3">
                  {shaps.map((item) => {
                    const isPos = item.shap_log >= 0;
                    const widthPct = Math.max(4, Math.min(100, Math.round((Math.abs(item.shap_log) / maxAbsShap) * 100)));
                    const label = isEnglish ? FEATURE_EN_LABELS[item.feature] || item.label : item.label;
                    return (
                      <div key={item.feature} className="space-y-1">
                        <div className="flex items-baseline justify-between text-xs">
                          <span className="font-medium text-ink">
                            {label}{" "}
                            <span className="font-normal text-ink/55">({item.display_value})</span>
                          </span>
                          <span
                            className={`font-medium tabular-nums ${
                              isPos ? "text-emerald-700" : "text-rose-700"
                            }`}
                          >
                            {isPos ? "+" : ""}
                            {item.shap_log.toFixed(3)}
                          </span>
                        </div>
                        <div className="h-2 w-full overflow-hidden rounded-full bg-ink/10">
                          <div
                            className={`h-full rounded-full transition-all duration-500 ${
                              isPos ? "bg-emerald-600" : "bg-rose-600"
                            }`}
                            style={{ width: `${widthPct}%` }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>
          </div>

          {/* Comparable Real Listings */}
          {comparables.length > 0 && (
            <div className="mt-8 border-t border-ink/10 pt-7">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <div>
                  <h3 className="font-display text-3xl font-medium text-ink">
                    {isEnglish ? "Comparable Market Listings" : "Rumah Pembanding Serupa di Pasar"}
                  </h3>
                  <p className="text-xs text-ink/60">
                    {isEnglish
                      ? "Real Pinhome.id Malang City listings closest in area, room count, and location (selected independently from model price)."
                      : "Listing nyata Pinhome.id di Kota Malang dengan ukuran, jumlah kamar, dan lokasi paling mendekati (dipilih independen tanpa harga prediksi)."}
                  </p>
                </div>
              </div>

              <div className="mt-4 grid gap-4 md:grid-cols-3">
                {comparables.map((comp) => (
                  <div
                    key={comp.id_listing}
                    className="flex flex-col justify-between rounded-[1.75rem] border border-ink/10 bg-[#F8F5F1] p-5 transition hover:-translate-y-0.5 hover:border-clay/50"
                  >
                    <div>
                      <div className="flex items-center justify-between gap-2 text-[11px]">
                        <span className="rounded-full bg-white px-2.5 py-0.5 font-medium text-ink">
                          {comp.kelurahan}
                        </span>
                        <span className="text-ink/55">
                          {comp.same_kelurahan
                            ? isEnglish
                              ? "Same village"
                              : "Kelurahan sama"
                            : comp.kecamatan}
                        </span>
                      </div>
                      <p className="mt-3 line-clamp-2 text-sm font-medium leading-snug text-ink">
                        {comp.title}
                      </p>
                      <p className="mt-2 text-xs text-ink/65">
                        LT {comp.luas_tanah_m2} m² · LB {comp.luas_bangunan_m2} m²
                        {comp.jumlah_kamar_tidur != null ? ` · ${comp.jumlah_kamar_tidur} KT` : ""}
                        {comp.jumlah_kamar_mandi != null ? ` · ${comp.jumlah_kamar_mandi} KM` : ""}
                      </p>
                    </div>
                    <div className="mt-4 border-t border-ink/10 pt-3">
                      <p className="font-display text-2xl font-medium text-ink">
                        {formatIDR(comp.harga)}
                      </p>
                      <p className="text-[11px] text-ink/55">
                        {formatShortIDR(comp.price_per_m2_land_rp, language)}/m² {isEnglish ? "land" : "tanah"}
                      </p>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Scope & Micro-Location Footnote (also visible on Print/PDF) */}
          <p className="mt-7 border-t border-ink/10 pt-4 text-[11px] leading-relaxed text-ink/55">
            {isEnglish
              ? "Scope note: Aksara estimates asking prices for built residential houses (building area ≥ 1 m²) in Malang City based on Pinhome.id listings and Bapenda NJOP data. Unmodeled micro-location factors (corner-lot/hook position, road width/ROW, interior condition, and RTRW/RTRK spatial zoning) should be weighed alongside this automated benchmark."
              : "Catatan ruang lingkup: Aksara mengestimasi harga penawaran rumah residensial berbangunan (luas bangunan ≥ 1 m²) di Kota Malang berdasarkan data listing Pinhome.id dan NJOP Bapenda. Faktor mikro-lokasi di luar model (posisi rumah hook/pojok, lebar jalan/ROW, kondisi interior, dan zonasi tata ruang RTRW/RTRK) perlu dipertimbangkan secara terpisah."}
          </p>
        </div>
      )}

      {/* Saved Comparison Tray (Side-by-Side up to 3 properties) */}
      {savedList.length > 0 && (
        <div className="no-print mt-8 rounded-[2.25rem] border border-clay/35 bg-[#F8F5F1] p-6 sm:p-8">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <div>
              <h3 className="font-display text-3xl font-medium text-ink">
                {isEnglish ? "Side-by-Side Scenario Comparison" : "Perbandingan Skenario Properti"}
              </h3>
              <p className="text-xs text-ink/60">
                {isEnglish
                  ? "Compare up to 3 saved property estimates across different Malang neighborhoods."
                  : "Bandingkan hingga 3 estimasi rumah tersimpan di kelurahan atau spesifikasi berbeda."}
              </p>
            </div>
            <span className="rounded-full bg-clay/20 px-3 py-1 text-xs font-medium text-ink">
              {savedList.length} / 3 {isEnglish ? "saved" : "tersimpan"}
            </span>
          </div>

          <div className="mt-5 grid gap-4 md:grid-cols-3">
            {savedList.map((item) => {
              const isCurrent = active?.id === item.id;
              return (
                <div
                  key={item.id}
                  className={`rounded-[1.75rem] border p-5 transition ${
                    isCurrent
                      ? "border-clay bg-white shadow-md shadow-clay/10"
                      : "border-ink/10 bg-white/80"
                  }`}
                >
                  <div className="flex items-start justify-between gap-2">
                    <div>
                      <p className="font-medium text-ink">
                        {item.input.kelurahan}, {item.input.kecamatan}
                      </p>
                      <p className="text-xs text-ink/60">
                        LT {item.input.luas_tanah_m2} / LB {item.input.luas_bangunan_m2} m² ·{" "}
                        {item.input.jumlah_kamar_tidur} KT · {item.input.jumlah_kamar_mandi} KM
                      </p>
                    </div>
                    <button
                      type="button"
                      onClick={() => onRemoveSaved(item.id)}
                      aria-label={isEnglish ? "Remove" : "Hapus"}
                      className="rounded-full px-2 py-0.5 text-xs text-ink/45 transition hover:bg-ink/10 hover:text-ink"
                    >
                      ✕
                    </button>
                  </div>

                  <p className="mt-3 font-display text-3xl font-medium text-ink">
                    {formatIDR(item.result.estimasi_harga)}
                  </p>
                  <div className="mt-2 space-y-1 text-xs text-ink/65">
                    {item.result.price_per_m2_land_rp && (
                      <p>
                        {isEnglish ? "Price/m²:" : "Harga/m²:"}{" "}
                        <strong className="font-medium text-ink">
                          {formatShortIDR(item.result.price_per_m2_land_rp, language)}
                        </strong>
                      </p>
                    )}
                    <p>
                      NJOP Bumi:{" "}
                      <strong className="font-medium text-ink">
                        {item.result.njop_bumi_m2_used != null
                          ? formatShortIDR(item.result.njop_bumi_m2_used, language) + "/m²"
                          : "-"}
                      </strong>
                    </p>
                  </div>

                  {!isCurrent && (
                    <button
                      type="button"
                      onClick={() => onSelectSaved(item)}
                      className="mt-3 text-xs font-medium text-clay underline underline-offset-4 hover:text-ink"
                    >
                      {isEnglish ? "Open full report" : "Buka laporan lengkap"}
                    </button>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      )}
    </section>
  );
}
