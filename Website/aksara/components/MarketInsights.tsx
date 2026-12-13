"use client";
import { useMemo, useState } from "react";
import {
  formatIDR,
  formatShortIDR,
  type Language,
  type MarketStatsResponse,
} from "@/lib/types";

interface MarketInsightsProps {
  language: Language;
  stats: MarketStatsResponse | null;
}

export default function MarketInsights({ language, stats }: MarketInsightsProps) {
  const isEnglish = language === "en";
  const [selectedKec, setSelectedKec] = useState<string>("ALL");
  const [search, setSearch] = useState("");

  const kecamatanList = stats?.kecamatan ?? [];
  const kelurahanList = stats?.kelurahan ?? [];
  const overview = stats?.overview ?? null;

  const maxKecMedian = useMemo(
    () => Math.max(...kecamatanList.map((k) => k.median_price_rp), 1),
    [kecamatanList]
  );

  const filteredKelurahan = useMemo(() => {
    const q = search.trim().toLowerCase();
    return kelurahanList.filter((item) => {
      if (selectedKec !== "ALL" && item.kecamatan !== selectedKec) return false;
      if (q && !item.name.toLowerCase().includes(q) && !item.kecamatan.toLowerCase().includes(q)) {
        return false;
      }
      return true;
    });
  }, [kelurahanList, selectedKec, search]);

  if (!overview || kecamatanList.length === 0) {
    return null;
  }

  return (
    <section
      id="pasar"
      className="no-print mx-auto max-w-[1280px] scroll-mt-24 px-5 pb-24 sm:px-8 lg:px-12"
    >
      {/* Header + Model Transparency Strip */}
      <div className="flex flex-col justify-between gap-6 lg:flex-row lg:items-end">
        <div>
          <span className="inline-block rounded-full border border-ink/25 px-4 py-1 text-xs text-ink/75">
            {isEnglish ? "Malang Market & NJOP Explorer" : "Eksplorasi Pasar & Cek NJOP Kota Malang"}
          </span>
          <h2 className="mt-4 font-display text-4xl font-medium uppercase leading-none text-ink sm:text-5xl">
            {isEnglish ? "District & Village Benchmarks" : "Peta Harga & NJOP Wilayah"}
          </h2>
        </div>
        <p className="max-w-md text-sm leading-relaxed text-ink/65">
          {isEnglish
            ? "Explore median asking prices across 5 districts and official BAPENDA NJOP values across all 57 Malang City villages."
            : "Telusuri median harga penawaran pada 5 kecamatan serta nilai resmi NJOP BAPENDA untuk seluruh 57 kelurahan di Kota Malang."}
        </p>
      </div>

      {/* Model Transparency Metrics Strip */}
      <div className="mt-8 grid grid-cols-2 gap-4 lg:grid-cols-4">
        <div className="rounded-[1.75rem] bg-white p-5 shadow-sm">
          <p className="text-xs text-ink/55">{isEnglish ? "Unique Listings Trained" : "Dataset Listing Unik"}</p>
          <p className="mt-1 font-display text-3xl font-medium text-ink">
            {overview.total_unique_listings.toLocaleString("id-ID")}
          </p>
          <p className="mt-1 text-[11px] text-ink/55">
            {isEnglish ? "Deduplicated Pinhome.id data" : "Bersih & bebas duplikat (Pinhome.id)"}
          </p>
        </div>

        <div className="rounded-[1.75rem] bg-clay p-5 text-white shadow-sm">
          <p className="text-xs text-white/75">{isEnglish ? "Malang Coverage" : "Cakupan Wilayah"}</p>
          <p className="mt-1 font-display text-3xl font-medium">
            {overview.n_kecamatan} · {overview.n_kelurahan}
          </p>
          <p className="mt-1 text-[11px] text-white/80">
            {isEnglish ? "Districts · Villages" : "Kecamatan · Kelurahan"}
          </p>
        </div>

        <div className="rounded-[1.75rem] bg-white p-5 shadow-sm">
          <p className="text-xs text-ink/55">{isEnglish ? "Active Valuation Model" : "Model Valuasi Aktif"}</p>
          <p className="mt-1 font-display text-3xl font-medium text-ink">{overview.model_name}</p>
          <p className="mt-1 text-[11px] text-ink/55">
            R² Log: {overview.test_metrics?.r2_log ? overview.test_metrics.r2_log.toFixed(4).replace(".", ",") : "0,8746"} · MAPE: {overview.test_metrics?.mape_pct ? `${overview.test_metrics.mape_pct.toFixed(2).replace(".", ",")}%` : "25,35%"}
          </p>
        </div>

        <div className="rounded-[1.75rem] bg-clay p-5 text-white shadow-sm">
          <p className="text-xs text-white/75">{isEnglish ? "City Median Price" : "Median Harga Kota Malang"}</p>
          <p className="mt-1 font-display text-3xl font-medium">
            {formatShortIDR(overview.city_median_price_rp, language)}
          </p>
          <p className="mt-1 text-[11px] text-white/80">
            NJOP {isEnglish ? "Median:" : "Bumi:"} {formatShortIDR(overview.city_median_njop_bumi_rp, language)}/m²
          </p>
        </div>
      </div>

      {/* Interactive 5 Kecamatan + 57 Kelurahan Explorer */}
      <div className="mt-8 grid gap-6 lg:grid-cols-[1fr_1.35fr]">
        {/* Left: 5 Kecamatan interactive cards */}
        <div className="rounded-[2rem] bg-white p-6 shadow-sm">
          <div className="flex items-center justify-between gap-2">
            <h3 className="font-display text-2xl font-medium text-ink">
              {isEnglish ? "5 Malang Districts" : "5 Kecamatan Kota Malang"}
            </h3>
            {selectedKec !== "ALL" && (
              <button
                type="button"
                onClick={() => setSelectedKec("ALL")}
                className="text-xs font-medium text-clay underline underline-offset-4 hover:text-ink"
              >
                {isEnglish ? "Show all" : "Tampilkan semua"}
              </button>
            )}
          </div>
          <p className="mt-1 text-xs text-ink/55">
            {isEnglish ? "Click a district to filter its villages." : "Klik kecamatan untuk memfilter daftar kelurahan."}
          </p>

          <div className="mt-4 space-y-3">
            {kecamatanList.map((k) => {
              const active = selectedKec === k.name;
              const pct = Math.max(12, Math.round((k.median_price_rp / maxKecMedian) * 100));
              return (
                <button
                  key={k.name}
                  type="button"
                  onClick={() => setSelectedKec(active ? "ALL" : k.name)}
                  className={`w-full rounded-2xl border p-4 text-left transition ${
                    active
                      ? "border-clay bg-clay/15"
                      : "border-ink/10 bg-[#F8F5F1] hover:border-clay/50"
                  }`}
                >
                  <div className="flex items-baseline justify-between gap-2">
                    <div>
                      <span className="font-medium text-ink">{k.name}</span>
                      <span className="ml-2 text-[11px] text-clay">
                        {isEnglish ? k.tag_en : k.tag_id}
                      </span>
                    </div>
                    <span className="font-display text-xl font-medium text-ink">
                      {formatShortIDR(k.median_price_rp, language)}
                    </span>
                  </div>
                  <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-ink/10">
                    <div className="h-full rounded-full bg-clay" style={{ width: `${pct}%` }} />
                  </div>
                  <div className="mt-2 flex flex-wrap justify-between gap-2 text-[11px] text-ink/60">
                    <span>
                      {formatShortIDR(k.median_price_per_m2_rp, language)}/m² ·{" "}
                      {k.n_listings.toLocaleString("id-ID")} listing
                    </span>
                    <span>
                      NJOP:{" "}
                      {k.median_njop_bumi_rp
                        ? `${formatShortIDR(k.median_njop_bumi_rp, language)}/m²`
                        : "-"}
                    </span>
                  </div>
                </button>
              );
            })}
          </div>
        </div>

        {/* Right: Searchable 57 Kelurahan NJOP & Median Directory */}
        <div className="flex flex-col rounded-[2rem] bg-white p-6 shadow-sm">
          <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-center">
            <div>
              <h3 className="font-display text-2xl font-medium text-ink">
                {isEnglish ? "57 Villages NJOP Lookup" : "Direktori NJOP 57 Kelurahan"}
              </h3>
              <p className="text-xs text-ink/55">
                {selectedKec === "ALL"
                  ? isEnglish
                    ? `Showing ${filteredKelurahan.length} of 57 villages`
                    : `Menampilkan ${filteredKelurahan.length} dari 57 kelurahan`
                  : `${selectedKec} (${filteredKelurahan.length} ${isEnglish ? "villages" : "kelurahan"})`}
              </p>
            </div>
            <input
              type="search"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder={isEnglish ? "Search village..." : "Cari kelurahan..."}
              className="w-full rounded-full border border-ink/15 bg-[#F8F5F1] px-4 py-2 text-xs outline-none focus:border-ink/40 sm:w-56"
            />
          </div>

          <div className="relative mt-4 flex-1 max-lg:max-h-[460px] max-lg:overflow-y-auto lg:min-h-[430px]">
            <div className="pr-1 lg:absolute lg:inset-0 lg:overflow-y-auto">
              <table className="w-full border-collapse text-left text-xs">
                <thead className="sticky top-0 z-10 bg-white text-[11px] uppercase tracking-wider text-ink/50 shadow-[0_1px_0_rgba(46,33,28,0.1)]">
                  <tr>
                    <th className="bg-white py-2.5 pr-3 font-medium">{isEnglish ? "Village" : "Kelurahan"}</th>
                    <th className="bg-white py-2.5 pr-3 font-medium">{isEnglish ? "Land NJOP/m²" : "NJOP Bumi/m²"}</th>
                    <th className="bg-white py-2.5 pr-3 font-medium">{isEnglish ? "Bldg NJOP/m²" : "NJOP Bangunan"}</th>
                    <th className="bg-white py-2.5 text-right font-medium">{isEnglish ? "Median Price" : "Median Pasar"}</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-ink/10">
                  {filteredKelurahan.map((kel) => (
                    <tr key={`${kel.kecamatan}-${kel.name}`} className="hover:bg-[#F8F5F1]/80">
                      <td className="py-2.5 pr-3">
                        <p className="font-medium text-ink">{kel.name}</p>
                        <p className="text-[11px] text-ink/50">{kel.kecamatan}</p>
                      </td>
                      <td className="py-2.5 pr-3 tabular-nums text-ink/80">
                        {kel.njop_bumi_m2 != null ? (
                          formatIDR(kel.njop_bumi_m2)
                        ) : (
                          <span className="inline-block rounded-full bg-clay/15 px-2 py-0.5 text-[10px] font-medium text-clay">
                            NaN (Native LightGBM)
                          </span>
                        )}
                      </td>
                      <td className="py-2.5 pr-3 tabular-nums text-ink/70">
                        {kel.njop_bangunan_m2 != null ? formatIDR(kel.njop_bangunan_m2) : "-"}
                      </td>
                      <td className="py-2.5 text-right font-medium tabular-nums text-ink">
                        {kel.median_price_rp != null
                          ? formatShortIDR(kel.median_price_rp, language)
                          : "-"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
