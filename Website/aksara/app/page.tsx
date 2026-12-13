"use client";
import { useCallback, useEffect, useState } from "react";
import dynamic from "next/dynamic";
import Image from "next/image";
import Estimator, { type Language } from "@/components/Estimator";
import ValuationReport from "@/components/ValuationReport";
import MarketInsights from "@/components/MarketInsights";
import type { House3DSpecs } from "@/components/House3D";
import type { MarketStatsResponse, ValuationBundle } from "@/lib/types";

const House3D = dynamic(() => import("@/components/House3D"), {
  ssr: false,
  loading: () => (
    <div className="flex h-[420px] w-full items-center justify-center rounded-[2.25rem] border border-ink/10 bg-gradient-to-b from-[#ECE4DC] to-[#E6DBD0] sm:h-[500px] lg:h-[580px]">
      <div className="flex flex-col items-center gap-3 text-center">
        <div className="h-9 w-9 animate-spin rounded-full border-2 border-ink/20 border-t-clay" />
        <p className="text-xs tracking-wide text-ink/65">Memuat visualisasi rumah 3D…</p>
      </div>
    </div>
  ),
});

const btn =
  "inline-flex items-center justify-center rounded-full px-8 py-3 text-sm font-medium tracking-wide transition duration-300 hover:-translate-y-0.5";
const STORAGE_KEY = "aksara_saved_valuations_v1";

function Logo({ className = "h-12" }: { className?: string }) {
  return (
    <span className="inline-flex items-center">
      <Image
        src="/logo-aksara-white.png"
        alt="Aksara Malang Property Valuation"
        width={605}
        height={480}
        priority
        className={`${className} w-auto object-contain`}
      />
    </span>
  );
}

export default function Home() {
  const [language, setLanguage] = useState<Language>("id");
  const [marketStats, setMarketStats] = useState<MarketStatsResponse | null>(null);
  const [activeValuation, setActiveValuation] = useState<ValuationBundle | null>(null);
  const [savedValuations, setSavedValuations] = useState<ValuationBundle[]>([]);
  const [liveSpecs, setLiveSpecs] = useState<House3DSpecs>({
    luas_tanah_m2: 120,
    luas_bangunan_m2: 90,
    jumlah_kamar_tidur: 3,
    jumlah_kamar_mandi: 2,
    kecamatan: "Lowokwaru",
    kelurahan: "Mojolangu",
  });

  const handleSpecsChange = useCallback((next: House3DSpecs) => {
    setLiveSpecs(next);
  }, []);

  const isEnglish = language === "en";
  const links = isEnglish
    ? [
        ["Estimate", "#estimasi"],
        ["Methodology", "#metodologi"],
        ["Market & NJOP", "#pasar"],
        ["Data", "#data"],
        ["Disclaimer", "#catatan"],
      ]
    : [
        ["Estimasi", "#estimasi"],
        ["Metodologi", "#metodologi"],
        ["Pasar & NJOP", "#pasar"],
        ["Data", "#data"],
        ["Catatan", "#catatan"],
      ];

  useEffect(() => {
    document.documentElement.lang = language;
    document.title = isEnglish
      ? "Aksara | Malang Property Price Estimates"
      : "Aksara | Estimasi Harga Rumah Malang";
  }, [isEnglish, language]);

  useEffect(() => {
    fetch("/api/market-stats")
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (d && !d.offline) setMarketStats(d);
      })
      .catch(() => {});

    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (Array.isArray(parsed)) setSavedValuations(parsed.slice(0, 3));
      }
    } catch {
      // ignore storage errors
    }
  }, []);

  function handleSaveCompare(bundle: ValuationBundle) {
    setSavedValuations((prev) => {
      if (prev.some((p) => p.id === bundle.id)) return prev;
      const next = [bundle, ...prev].slice(0, 3);
      try {
        localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
      } catch {}
      return next;
    });
  }

  function handleRemoveSaved(id: string) {
    setSavedValuations((prev) => {
      const next = prev.filter((p) => p.id !== id);
      try {
        localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
      } catch {}
      return next;
    });
  }

  return (
    <main className="overflow-x-clip">
      {/* FLOATING GLASS HEADER */}
      <header
        className="no-print rise fixed inset-x-0 top-0 z-[100] px-4 pt-3 sm:px-6 lg:px-10"
        style={{ animationDelay: ".05s" }}
      >
        <div className="mx-auto flex max-w-[1320px] items-center justify-between rounded-full border border-white/15 bg-ink/80 px-5 py-2.5 text-white shadow-xl shadow-black/15 backdrop-blur-md sm:px-7">
          <a href="#" aria-label="Aksara beranda">
            <Logo className="h-10 sm:h-11" />
          </a>
          <nav className="hidden gap-8 text-sm md:flex">
            {links.map(([t, h]) => (
              <a
                key={t}
                href={h}
                className="text-white/85 transition hover:text-peach"
              >
                {t}
              </a>
            ))}
          </nav>
          <div className="flex items-center gap-3 text-sm">
            <div
              className="flex items-center rounded-full border border-white/15 bg-white/10 p-0.5"
              aria-label={isEnglish ? "Choose language" : "Pilih bahasa"}
            >
              {(["id", "en"] as const).map((option) => (
                <button
                  key={option}
                  type="button"
                  onClick={() => setLanguage(option)}
                  aria-pressed={language === option}
                  className={`rounded-full px-2.5 py-1 text-[11px] transition ${
                    language === option
                      ? "bg-white font-semibold text-ink"
                      : "text-white/75 hover:text-white"
                  }`}
                >
                  {option.toUpperCase()}
                </button>
              ))}
            </div>
            <a
              href="#estimasi"
              className="hidden rounded-full bg-peach px-4 py-2 text-xs font-medium text-ink transition hover:bg-white sm:inline-flex"
            >
              {isEnglish ? "Estimate Now" : "Mulai Estimasi"}
            </a>
          </div>
        </div>
      </header>

      {/* HERO + INTERACTIVE 3D VALUATION STUDIO */}
      <section className="no-print relative isolate overflow-hidden rounded-b-[3rem] pb-14 pt-28 text-white sm:pb-20 sm:pt-32">
        <Image
          src="/malang-night-2.jpg"
          alt="Balai Kota Malang pada malam hari"
          fill
          priority
          sizes="100vw"
          className="drift -z-20 scale-105 object-cover object-[50%_55%] blur-[6px]"
        />
        <div className="absolute inset-0 -z-10 bg-gradient-to-b from-[#10192A]/85 via-[#1C191B]/80 to-[#231916]/95" />
        <div className="absolute inset-0 -z-10 bg-[radial-gradient(circle_at_22%_18%,rgba(233,185,157,0.16),transparent_48%)]" />

        <div className="mx-auto max-w-[1320px] px-4 sm:px-6 lg:px-10">
          {/* Editorial Hero Top Row */}
          <div className="rise flex flex-col justify-between gap-6 pb-8 lg:flex-row lg:items-end" style={{ animationDelay: ".12s" }}>
            <div className="max-w-3xl">
              <div className="flex flex-wrap items-center gap-2 text-xs">
                <span className="rounded-full border border-peach/40 bg-peach/15 px-3.5 py-1 text-peach">
                  {isEnglish ? "Malang City · 5 Districts · 57 Villages" : "Kota Malang · 5 Kecamatan · 57 Kelurahan"}
                </span>
                <span className="rounded-full border border-white/20 bg-white/10 px-3.5 py-1 text-white/85">
                  LightGBM + Bayesian Opt · TreeSHAP
                </span>
              </div>
              <h1 className="mt-4 font-display text-[clamp(2.8rem,5.4vw,4.9rem)] font-medium leading-[0.96] tracking-tight">
                {isEnglish ? (
                  <>
                    Precise Property Valuation,{" "}
                    <span className="italic text-peach">Confident Decisions.</span>
                  </>
                ) : (
                  <>
                    Presisi Nilai Properti,{" "}
                    <span className="italic text-peach">Kepastian Keputusan.</span>
                  </>
                )}
              </h1>
              <p className="mt-3 max-w-2xl text-sm leading-relaxed text-white/75 sm:text-base">
                {isEnglish
                  ? "Data-driven house asking-price estimation for Malang City powered by 12,799 Pinhome.id listings and official Bapenda NJOP records — built for homeowners, buyers, and property brokers."
                  : "Estimasi harga penawaran rumah di Kota Malang berbasis 12.799 data pasar Pinhome.id dan NJOP resmi Bapenda — dirancang untuk pemilik/penjual rumah, calon pembeli, serta broker properti."}
              </p>
            </div>

            {/* Compact Trust Metrics */}
            <div className="grid grid-cols-3 gap-2.5 sm:gap-3 lg:shrink-0">
              {[
                ["12.799", isEnglish ? "Unique Listings" : "Listing Unik"],
                ["0,8746", isEnglish ? "Log R² Score" : "R² Skala Log"],
                ["89,87%", isEnglish ? "UAT Feasibility" : "Kelayakan UAT"],
              ].map(([val, lbl]) => (
                <div
                  key={lbl}
                  className="rounded-2xl border border-white/15 bg-white/10 px-3.5 py-2.5 text-center backdrop-blur-md sm:px-4"
                >
                  <p className="font-display text-2xl font-medium text-peach sm:text-3xl">{val}</p>
                  <p className="text-[11px] text-white/75">{lbl}</p>
                </div>
              ))}
            </div>
          </div>

          {/* 2-Column Interactive 3D Valuation Workbench */}
          <div
            id="estimasi"
            className="rise grid scroll-mt-24 items-stretch gap-5 lg:grid-cols-12"
            style={{ animationDelay: ".25s" }}
          >
            {/* LEFT: Live 3D Architectural House Showcase */}
            <div className="lg:col-span-7">
              <House3D
                language={language}
                specs={liveSpecs}
                result={activeValuation?.result ?? null}
              />
            </div>

            {/* RIGHT: Refined Estimator Control Card */}
            <div className="flex flex-col justify-between rounded-[2.25rem] border border-white/70 bg-[#FBF8F5]/95 p-6 text-ink shadow-2xl shadow-black/30 backdrop-blur-md sm:p-7 lg:col-span-5">
              <div>
                <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
                  <span className="rounded-full border border-ink/20 bg-white px-3 py-1 font-medium text-ink">
                    Malang · 57 Kel.
                  </span>
                  <span className="rounded-full border border-clay/35 bg-clay/10 px-3 py-1 font-medium text-ink">
                    {isEnglish ? "Built Homes Only" : "Rumah Berbangunan"}
                  </span>
                  <span className="rounded-full bg-ink px-3 py-1 font-medium text-white">
                    AVM + SHAP
                  </span>
                </div>

                <h2 className="mt-3.5 font-display text-3xl font-medium leading-tight text-ink sm:text-[2rem]">
                  {isEnglish ? "Estimate Your Home Value" : "Estimasi Harga Rumah Anda"}
                </h2>
                <p className="mt-1 text-xs leading-relaxed text-ink/60">
                  {isEnglish
                    ? "Enter house specifications and location to calculate an asking-price estimate with TreeSHAP and market comparables."
                    : "Masukkan spesifikasi dan lokasi rumah untuk menghitung estimasi harga penawaran lengkap dengan TreeSHAP dan pembanding pasar."}
                </p>

                <Estimator
                  language={language}
                  kelurahanStats={marketStats?.kelurahan ?? []}
                  onSpecsChange={handleSpecsChange}
                  onValuation={(bundle) => setActiveValuation(bundle)}
                  onSaveCompare={handleSaveCompare}
                  isSaved={
                    activeValuation
                      ? savedValuations.some((item) => item.id === activeValuation.id)
                      : false
                  }
                />
              </div>
            </div>
          </div>

          {/* Bottom Strip Highlights */}
          <div
            className="rise mt-8 grid divide-y divide-white/10 overflow-hidden rounded-[1.75rem] border border-white/10 bg-white/[0.06] backdrop-blur-md md:grid-cols-3 md:divide-x md:divide-y-0"
            style={{ animationDelay: ".38s" }}
          >
            {[
              [
                isEnglish ? "Bayesian-Optimized LightGBM" : "LightGBM + Optimasi Bayesian",
                isEnglish
                  ? "Tuned across 100 Optuna TPE trials × 5 random seeds on 12,799 unique Malang listings (log R² 0.8746; MedAPE 16.97%)."
                  : "Dioptimasi melalui 100 trial Optuna TPE × 5 seed pada 12.799 listing unik Kota Malang (R² log 0,8746; MedAPE 16,97%).",
              ],
              [
                isEnglish ? "Official Bapenda NJOP Fusion" : "Integrasi NJOP Resmi Bapenda",
                isEnglish
                  ? "Maps 56 Malang villages automatically to official tax values, with Kotalama handled natively by LightGBM."
                  : "Memetakan 56 kelurahan otomatis ke NJOP bumi & bangunan resmi, serta Kotalama secara native di LightGBM.",
              ],
              [
                isEnglish ? "Transparent Explainable Valuation" : "Valuasi Transparan & Terukur",
                isEnglish
                  ? "Every estimate includes an 80% empirical OOF price band, local TreeSHAP drivers, and 3 independent comparables."
                  : "Setiap hasil memuat rentang empiris 80% OOF, grafik TreeSHAP lokal, analisis pasar, & 3 rumah pembanding.",
              ],
            ].map(([title, desc], idx) => (
              <div
                key={title}
                className="flex items-start gap-3.5 px-5 py-5 transition hover:bg-white/[0.04] sm:px-6"
              >
                <span className="mt-0.5 inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-peach/15 font-display text-sm font-medium text-peach">
                  0{idx + 1}
                </span>
                <div>
                  <p className="text-sm font-medium tracking-wide text-white">{title}</p>
                  <p className="mt-1.5 text-xs leading-relaxed text-white/70">{desc}</p>
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* FULL VALUATION REPORT (Rule-Based Market Analysis + TreeSHAP + Comparables + Side-by-Side) */}
      <ValuationReport
        language={language}
        active={activeValuation}
        savedList={savedValuations}
        onSaveCompare={handleSaveCompare}
        onRemoveSaved={handleRemoveSaved}
        onSelectSaved={(bundle) => {
          setActiveValuation(bundle);
          setLiveSpecs({
            luas_tanah_m2: bundle.input.luas_tanah_m2,
            luas_bangunan_m2: bundle.input.luas_bangunan_m2,
            jumlah_kamar_tidur: bundle.input.jumlah_kamar_tidur,
            jumlah_kamar_mandi: bundle.input.jumlah_kamar_mandi,
            kecamatan: bundle.input.kecamatan,
            kelurahan: bundle.input.kelurahan,
          });
        }}
      />

      {/* METODOLOGI */}
      <section
        id="metodologi"
        className="no-print mx-auto max-w-[1280px] scroll-mt-24 px-5 py-24 sm:px-8 lg:px-12"
      >
        <div className="grid gap-10 lg:grid-cols-[1fr_2fr]">
          <div>
            <span className="inline-block rounded-full border border-ink/20 px-4 py-1 text-xs text-ink/70">
              {isEnglish ? "Valuation Workflow" : "Alur Kerja Valuasi"}
            </span>
            <h2 className="mt-4 font-display text-5xl font-medium uppercase leading-[.95] sm:text-6xl">
              {isEnglish ? (
                <>
                  How Aksara
                  <br />
                  calculates
                </>
              ) : (
                <>
                  Cara Aksara
                  <br />
                  menghitung
                </>
              )}
            </h2>
          </div>
          <div className="grid gap-5 sm:grid-cols-3">
            {(isEnglish
              ? [
                  [
                    "Enter house details",
                    "Land and building area (≥ 1 m², excluding vacant land), bedrooms, bathrooms, district, and 57 Malang villages.",
                  ],
                  [
                    "Enrich with Bapenda NJOP",
                    "The selected village is mapped to official land & building NJOP per m² (56 villages; Kotalama handled natively by LightGBM).",
                  ],
                  [
                    "Estimate & market analysis",
                    "Bayesian-optimized LightGBM estimates the asking price while TreeSHAP and rule-based market analysis explain why.",
                  ],
                ]
              : [
                  [
                    "Masukkan data rumah",
                    "Luas tanah & luas bangunan (≥ 1 m², khusus rumah berbangunan), kamar tidur, kamar mandi, dan 57 kelurahan Kota Malang.",
                  ],
                  [
                    "Padukan dengan NJOP",
                    "Kelurahan dipetakan otomatis ke nilai NJOP bumi & bangunan per m² Bapenda Kota Malang (56 kelurahan; Kotalama native LightGBM).",
                  ],
                  [
                    "Estimasi & analisis pasar",
                    "LightGBM + Bayesian Optimization menghitung harga, sementara TreeSHAP & analisis pasar berbasis aturan menjelaskan alasannya.",
                  ],
                ]
            ).map(([t, d], i) => (
              <div
                key={t}
                className={`rounded-[2rem] border p-6 shadow-sm transition duration-300 hover:-translate-y-1 ${
                  i === 1
                    ? "border-clay bg-clay text-white shadow-clay/20"
                    : "border-ink/10 bg-white text-ink"
                }`}
              >
                <span className="font-display text-4xl italic">0{i + 1}</span>
                <h3 className="mt-6 text-lg font-medium">{t}</h3>
                <p
                  className={`mt-2 text-sm leading-relaxed ${
                    i === 1 ? "text-white/85" : "text-ink/65"
                  }`}
                >
                  {d}
                </p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* INTERACTIVE MARKET & NJOP EXPLORER */}
      <MarketInsights language={language} stats={marketStats} />

      {/* DATA */}
      <section
        id="data"
        className="no-print mx-auto max-w-[1280px] scroll-mt-24 px-5 pb-24 sm:px-8 lg:px-12"
      >
        <div className="relative rounded-[2.5rem] bg-[#E7DED6] px-6 pb-8 pt-10 sm:px-10 sm:pt-14 lg:px-14 lg:pb-12">
          <h2 className="relative z-10 max-w-xl font-display text-4xl font-medium uppercase leading-none text-ink sm:text-6xl">
            {isEnglish
              ? "Built on Malang property market data"
              : "Dibangun dari data harga pasar Malang"}
          </h2>
          <div className="relative mt-5 lg:mt-0 lg:min-h-[470px]">
            <div className="relative z-10 -mt-2 rounded-[1.75rem] border border-white/70 bg-[#F8F5F1]/95 p-6 text-ink shadow-xl shadow-ink/15 backdrop-blur-md sm:p-8 lg:absolute lg:left-0 lg:top-16 lg:mt-0 lg:w-[44%] lg:p-9">
              {(isEnglish
                ? [
                    [
                      "Pinhome.id Listings",
                      "12,799 unique deduplicated built-house asking prices — chosen for complete district & village location precision.",
                    ],
                    [
                      "Bapenda Property Tax (NJOP)",
                      "Official land & building NJOP per m² across 56 villages (+1.97 pp full-model R²; up to -IDR 76.8M MAE without village labels).",
                    ],
                    [
                      "LightGBM + BO + TreeSHAP",
                      "Bayesian-optimized gradient boosting (log R² 0.8746; MAE IDR 622.87M) with instant local TreeSHAP explanations.",
                    ],
                  ]
                : [
                    [
                      "Listing Pinhome.id",
                      "12.799 harga penawaran rumah berbangunan unik (bebas duplikat) — dipilih karena kelengkapan lokasi hingga tingkat kelurahan.",
                    ],
                    [
                      "NJOP Bapenda Kota Malang",
                      "Nilai NJOP bumi & bangunan per m² untuk 56 kelurahan (+1,97 pp R² penuh; hingga -Rp 76,8 jt MAE tanpa atribut kelurahan).",
                    ],
                    [
                      "LightGBM + BO + TreeSHAP",
                      "Model LightGBM teroptimasi Bayesian (R² log 0,8746; MAE Rp 622,87 jt) dengan kontribusi TreeSHAP lokal instan.",
                    ],
                  ]
              ).map(([t, d]) => (
                <div
                  key={t}
                  className="border-t border-ink/15 py-4 first:border-t-0 first:pt-0 last:pb-0 sm:py-5"
                >
                  <h3 className="font-display text-2xl font-medium sm:text-3xl">{t}</h3>
                  <p className="mt-1.5 max-w-sm text-sm leading-relaxed text-ink/65">{d}</p>
                </div>
              ))}
            </div>
            <div className="relative -mx-4 mt-[-2.5rem] h-[360px] sm:h-[490px] lg:absolute lg:-top-[6rem] lg:right-[-10%] lg:mx-0 lg:mt-0 lg:h-[560px] lg:w-[80%]">
              <Image
                src="/house-popout.png"
                alt={
                  isEnglish
                    ? "Contemporary modern house"
                    : "Rumah modern dengan desain kontemporer"
                }
                fill
                sizes="(min-width: 1024px) 75vw, 100vw"
                className="object-contain object-top drop-shadow-[0_28px_24px_rgba(20,25,34,0.28)] transition duration-700 hover:-translate-y-2"
              />
            </div>
          </div>
        </div>
      </section>

      {/* DISCLAIMER & SCOPE */}
      <section
        id="catatan"
        className="mx-auto max-w-[1120px] scroll-mt-24 px-5 pb-24 sm:px-8 lg:px-12"
      >
        <div className="text-center">
          <span className="inline-block rounded-full border border-ink/20 px-4 py-1 text-xs text-ink/70">
            {isEnglish ? "Scope & Methodology Notice" : "Batasan Ruang Lingkup & Catatan Penting"}
          </span>
          <h2 className="mt-4 font-display text-4xl font-medium uppercase sm:text-5xl">
            {isEnglish ? "Important disclaimer" : "Catatan penting"}
          </h2>
          <p className="mx-auto mt-3 max-w-2xl text-sm leading-relaxed text-ink/70">
            {isEnglish
              ? "Aksara is designed as an objective, data-driven asking-price reference for homeowners, buyers, and property brokers in Malang City."
              : "Aksara dirancang sebagai acuan estimasi harga penawaran berbasis data bagi pemilik/penjual rumah, calon pembeli, serta broker properti di Kota Malang."}
          </p>
        </div>

        <div className="mt-8 grid gap-4 md:grid-cols-3">
          {(isEnglish
            ? [
                [
                  "Automated Valuation (AVM)",
                  "Outputs estimate market asking prices rather than closed transactions. Not an official appraisal report from a government agency, bank, or licensed appraiser (KJPP).",
                ],
                [
                  "Built Residential Houses Only",
                  "Trained exclusively on residential houses with buildings (building area ≥ 1 m²). Not intended for vacant land plots or pure commercial/industrial parcels.",
                ],
                [
                  "Unmodeled Micro-Location Factors",
                  "Micro-level factors such as corner-lot position (hook), road width (ROW), interior renovation condition, and official spatial zoning maps (RTRW/RTRK) are not modeled yet.",
                ],
              ]
            : [
                [
                  "Bukan Penilaian Resmi (AVM)",
                  "Hasil berupa estimasi harga penawaran pasar, bukan harga transaksi final, bukan laporan penilaian resmi dari pemerintah, bank, atau KJPP, serta bukan jaminan harga jual.",
                ],
                [
                  "Khusus Rumah Berbangunan",
                  "Model dilatih pada properti rumah tinggal berbangunan (luas bangunan ≥ 1 m²) dari Pinhome.id dan Bapenda Kota Malang, sehingga tidak diperuntukkan bagi tanah/lahan kosong.",
                ],
                [
                  "Faktor Mikro-Lokasi di Luar Model",
                  "Model belum memodelkan posisi rumah pojok (hook), lebar akses jalan (ROW), kondisi fisik interior bangunan, maupun zonasi tata ruang resmi (RTRW/RTRK) Kota Malang.",
                ],
              ]
          ).map(([title, desc], idx) => (
            <div
              key={title}
              className="rounded-[1.75rem] border border-ink/10 bg-white p-6 text-left shadow-sm"
            >
              <span className="inline-flex h-7 w-7 items-center justify-center rounded-full bg-clay/15 font-display text-sm font-medium text-clay">
                0{idx + 1}
              </span>
              <h3 className="mt-3.5 text-base font-medium text-ink">{title}</h3>
              <p className="mt-2 text-xs leading-relaxed text-ink/65">{desc}</p>
            </div>
          ))}
        </div>
      </section>

      {/* KONTAK + FOOTER */}
      <footer id="kontak" className="no-print bg-ink px-5 py-16 text-white sm:px-8">
        <div className="mx-auto flex max-w-[1280px] flex-col justify-between gap-10 md:flex-row md:items-end">
          <div>
            <Logo className="h-14" />
            <p className="mt-5 max-w-sm font-display text-3xl italic">
              {isEnglish
                ? "Precise Property Valuations, Confident Decisions."
                : "Presisi Nilai Properti, Kepastian Keputusan."}
            </p>
            <p className="mt-4 text-xs text-white/55">
              {isEnglish
                ? "Final Project · Department of Information Technology, ITS Surabaya — Farand Febriansyah"
                : "Tugas Akhir · Departemen Teknologi Informasi, ITS Surabaya — Farand Febriansyah"}
            </p>
          </div>
          <div className="text-sm text-white/70">
            <a href="#estimasi" className={`mb-6 bg-white text-ink hover:bg-peach ${btn}`}>
              {isEnglish ? "Get an estimate" : "Mulai estimasi"}
            </a>
            <p>
              {isEnglish
                ? "Malang City, East Java · 5 Districts · 57 Villages"
                : "Kota Malang, Jawa Timur · 5 Kecamatan · 57 Kelurahan"}
            </p>
            <p className="mt-1">
              © {new Date().getFullYear()} Aksara.{" "}
              {isEnglish ? "All rights reserved." : "Seluruh hak dilindungi."}
            </p>
          </div>
        </div>
      </footer>
    </main>
  );
}
