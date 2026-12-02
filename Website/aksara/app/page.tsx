"use client";
import { useEffect, useState } from "react";
import Image from "next/image";
import Estimator, { type Language } from "@/components/Estimator";
import ValuationReport from "@/components/ValuationReport";
import MarketInsights from "@/components/MarketInsights";
import type { MarketStatsResponse, ValuationBundle } from "@/lib/types";

const btn =
  "inline-flex items-center rounded-full px-9 py-3.5 text-sm font-medium tracking-wide transition duration-300 hover:-translate-y-0.5";
const STORAGE_KEY = "aksara_saved_valuations_v1";

function Logo({ className = "h-14" }: { className?: string }) {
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
    <main>
      <header
        className="no-print rise fixed inset-x-0 top-0 z-[100] rounded-b-[3rem] border-b border-white/15 bg-ink/75 px-5 py-3 text-white shadow-lg shadow-black/10 backdrop-blur-sm sm:px-8 lg:px-12"
        style={{ animationDelay: ".1s" }}
      >
        <div className="mx-auto flex max-w-[1280px] items-center justify-between">
          <a href="#" aria-label="Aksara beranda">
            <Logo className="h-12 sm:h-14" />
          </a>
          <nav className="hidden gap-10 text-sm md:flex">
            {links.map(([t, h]) => (
              <a key={t} href={h} className="opacity-90 transition hover:text-peach hover:opacity-100">
                {t}
              </a>
            ))}
          </nav>
          <div className="flex items-center gap-5 text-sm">
            <div
              className="flex items-center gap-1"
              aria-label={isEnglish ? "Choose language" : "Pilih bahasa"}
            >
              {(["id", "en"] as const).map((option) => (
                <button
                  key={option}
                  type="button"
                  onClick={() => setLanguage(option)}
                  aria-pressed={language === option}
                  className={`rounded-full px-2 py-1 text-xs transition hover:text-peach ${
                    language === option ? "font-semibold text-white" : "text-white/60"
                  }`}
                >
                  {option.toUpperCase()}
                </button>
              ))}
            </div>
            <span className="hidden h-5 w-px bg-white/40 sm:block" />
            <a href="#kontak" className="underline underline-offset-4 transition hover:text-peach">
              {isEnglish ? "CONTACT US" : "HUBUNGI KAMI"}
            </a>
          </div>
        </div>
      </header>

      {/* HERO */}
      <section className="no-print relative isolate min-h-screen overflow-hidden rounded-b-[3rem] text-white">
        <Image
          src="/malang-night-2.jpg"
          alt="Balai Kota Malang pada malam hari"
          fill
          priority
          sizes="100vw"
          className="drift -z-20 scale-105 blur-[7px] object-cover object-[50%_60%]"
        />
        <div className="absolute inset-0 -z-10 bg-gradient-to-b from-[#0d1b33]/70 via-[#14213a]/35 to-[#1c120f]/90" />
        <div className="absolute inset-0 -z-10 bg-gradient-to-r from-[#0d1b33]/60 via-transparent to-transparent" />

        <div className="mx-auto flex min-h-screen max-w-[1280px] flex-col px-5 pb-6 pt-24 sm:px-8 sm:pt-28 lg:px-12">
          <div className="grid flex-1 items-center gap-10 py-12 lg:grid-cols-[1fr_minmax(0,540px)] lg:gap-6">
            <div className="text-center md:-translate-x-12 lg:-translate-x-16">
              <h1 className="rise uppercase leading-[.86]" style={{ animationDelay: ".25s" }}>
                <span className="block font-sans text-[clamp(2.6rem,6vw,5.8rem)] font-light tracking-[.08em]">
                  {isEnglish ? "Precise" : "Presisi"}
                </span>
                <span className="block font-display text-[clamp(4rem,8vw,7.5rem)] font-medium tracking-tight">
                  {isEnglish ? "Property" : "Nilai"}
                </span>
                <span className="block font-sans text-[clamp(2.6rem,6vw,5.8rem)] font-light tracking-[.08em]">
                  {isEnglish ? "Valuation" : "Properti"}
                </span>
              </h1>
              <p className="rise mt-6 text-lg font-light" style={{ animationDelay: ".45s" }}>
                {isEnglish
                  ? "/ Data-driven Property Value Transparency /"
                  : "/ Transparansi Nilai Properti Berbasis Data /"}
              </p>
              <a
                href="#estimasi"
                className={`rise mx-auto mt-8 bg-ink text-white hover:bg-clay ${btn}`}
                style={{ animationDelay: ".6s" }}
              >
                {isEnglish ? "GET STARTED" : "MULAI"}
              </a>
            </div>

            <div
              id="estimasi"
              className="rise scroll-mt-6 rounded-[2.5rem] bg-white/95 p-6 text-ink shadow-2xl shadow-black/30 backdrop-blur sm:p-8"
              style={{ animationDelay: ".5s" }}
            >
              <div className="flex flex-wrap gap-2 text-xs">
                <span className="rounded-full border border-ink/30 px-4 py-1.5">Malang · 57 Kel.</span>
                <span className="rounded-full border border-ink/30 px-4 py-1.5">
                  {isEnglish ? "Market Analysis" : "Analisis Pasar"}
                </span>
                <span className="rounded-full bg-ink px-4 py-1.5 text-white">AVM + SHAP</span>
              </div>
              <h2 className="mt-4 text-2xl font-light leading-tight">
                {isEnglish ? (
                  <>
                    Home price estimates
                    <br />
                    based on real market data
                  </>
                ) : (
                  <>
                    Estimasi harga rumah
                    <br />
                    dari data pasar nyata
                  </>
                )}
              </h2>
              <p className="mt-1 text-sm text-ink/55">
                {isEnglish
                  ? "With rule-based market analysis, TreeSHAP breakdown, and independent comparable listings."
                  : "Lengkap dengan analisis pasar otomatis, faktor TreeSHAP, dan rumah pembanding independen."}
              </p>
              <Estimator
                language={language}
                kelurahanStats={marketStats?.kelurahan ?? []}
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

          <div
            className="rise grid items-end gap-8 pb-4 md:grid-cols-[minmax(0,330px)_auto_1fr] md:gap-12"
            style={{ animationDelay: ".8s" }}
          >
            <div className="group flex items-center justify-between gap-4 rounded-[2rem] bg-clay p-6 transition duration-300 hover:-translate-y-1">
              <div>
                <p className="text-xl font-light leading-snug">
                  {isEnglish ? (
                    <>
                      Up-to-date
                      <br />
                      market data!
                    </>
                  ) : (
                    <>
                      Data pasar
                      <br />
                      terkini!
                    </>
                  )}
                </p>
                <p className="mt-6 text-xs text-white/70">
                  {isEnglish
                    ? "Live listings & BAPENDA property tax data."
                    : "Listing Pasar Real & NJOP BAPENDA."}
                </p>
              </div>
              <svg
                viewBox="0 0 80 80"
                className="h-20 w-20 shrink-0 transition duration-500 group-hover:rotate-6"
                fill="none"
                stroke="#F4E4DA"
                strokeWidth="2"
                aria-hidden
              >
                <path d="M10 28 40 14l30 14-30 14z" fill="#E9B99D" />
                <path d="M10 40l30 14 30-14M10 52l30 14 30-14" />
              </svg>
            </div>
            <div className="text-center md:-translate-y-10 md:text-left">
              <p className="font-display text-5xl italic">
                8<span className="text-3xl">+</span>
              </p>
              <p className="text-sm text-white/80">
                {isEnglish ? "physical & NJOP features" : "fitur fisik, lokasi & NJOP"}
              </p>
            </div>
            <div className="md:-translate-y-10 md:justify-self-end md:text-left">
              <p className="max-w-md text-2xl font-light uppercase leading-snug tracking-wide sm:text-3xl">
                {isEnglish
                  ? "We combine market data & local property tax values"
                  : "Kami padukan data pasar & NJOP wilayah"}
              </p>
              <a
                href="#pasar"
                className="mt-4 inline-block text-xs underline underline-offset-4 transition hover:text-peach"
              >
                {isEnglish ? "EXPLORE MARKET & NJOP" : "EKSPLORASI PASAR & NJOP"}
              </a>
            </div>
          </div>
        </div>
      </section>

      {/* FULL VALUATION REPORT (Consultant Narrative + TreeSHAP + Comparables + Side-by-Side Compare) */}
      <ValuationReport
        language={language}
        active={activeValuation}
        savedList={savedValuations}
        onSaveCompare={handleSaveCompare}
        onRemoveSaved={handleRemoveSaved}
        onSelectSaved={(bundle) => setActiveValuation(bundle)}
      />

      {/* METODOLOGI */}
      <section
        id="metodologi"
        className="no-print mx-auto max-w-[1280px] scroll-mt-4 px-5 py-24 sm:px-8 lg:px-12"
      >
        <div className="grid gap-10 lg:grid-cols-[1fr_2fr]">
          <h2 className="font-display text-5xl font-medium uppercase leading-[.95] sm:text-6xl">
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
          <div className="grid gap-5 sm:grid-cols-3">
            {(isEnglish
              ? [
                  [
                    "Enter property details",
                    "Land and building area, bedrooms, bathrooms, district, and village across 57 Malang neighborhoods.",
                  ],
                  [
                    "Enrich with BAPENDA NJOP",
                    "The selected village is automatically mapped to its official land and building NJOP per m².",
                  ],
                  [
                    "Estimate & explain",
                    "Bayesian-optimized LightGBM estimates the asking price while TreeSHAP and Aksara's consultant explain why.",
                  ],
                ]
              : [
                  [
                    "Masukkan data rumah",
                    "Luas tanah, luas bangunan, kamar tidur, kamar mandi, kecamatan, dan 57 kelurahan Kota Malang.",
                  ],
                  [
                    "Padukan dengan NJOP",
                    "Kelurahan dipetakan otomatis ke nilai NJOP bumi & bangunan per m² dari data BAPENDA Kota Malang.",
                  ],
                  [
                    "Estimasi & konsultasi",
                    "LightGBM + Bayesian Optimization menghitung harga, sementara TreeSHAP & konsultan menjelaskan alasannya.",
                  ],
                ]
            ).map(([t, d], i) => (
              <div
                key={t}
                className={`rounded-[2rem] p-6 transition duration-300 hover:-translate-y-1 ${
                  i === 1 ? "bg-clay text-white" : "bg-white"
                }`}
              >
                <span className="font-display text-4xl italic">{i + 1}</span>
                <h3 className="mt-6 text-lg font-medium">{t}</h3>
                <p
                  className={`mt-2 text-sm leading-relaxed ${
                    i === 1 ? "text-white/80" : "text-ink/65"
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
        className="no-print mx-auto max-w-[1280px] scroll-mt-4 px-5 pb-24 sm:px-8 lg:px-12"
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
                    ["Pinhome Listings", "12,799 unique deduplicated asking prices used as the prediction target."],
                    ["BAPENDA Property Tax", "Local land & building NJOP per m² across 57 Malang villages (+2.75% R² gain)."],
                    ["LightGBM + BO + SHAP", "Bayesian-optimized gradient boosting with real-time local TreeSHAP explanations."],
                  ]
                : [
                    ["Listing Pinhome", "12.799 harga penawaran unik (bebas duplikat) sebagai target prediksi."],
                    ["NJOP BAPENDA", "Nilai NJOP bumi & bangunan per m² untuk 57 kelurahan (+2,75% peningkatan R²)."],
                    ["LightGBM + BO + SHAP", "Model teroptimasi Bayesian dengan penjelasan kontribusi fitur TreeSHAP."],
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

      {/* DISCLAIMER */}
      <section
        id="catatan"
        className="mx-auto max-w-[900px] scroll-mt-4 px-5 pb-24 text-center sm:px-8"
      >
        <h2 className="font-display text-4xl font-medium uppercase sm:text-5xl">
          {isEnglish ? "Important disclaimer" : "Catatan penting"}
        </h2>
        <p className="mx-auto mt-5 max-w-2xl text-sm leading-relaxed text-ink/70">
          {isEnglish
            ? "Aksara provides an Automated Valuation Model (AVM) estimate of asking prices. This is not an official appraisal report from a government agency or bank, and does not guarantee a transaction price."
            : "Hasil keluaran Aksara adalah Automated Valuation Model (AVM) berupa estimasi harga pasar penawaran. Hasil ini bukan laporan penilaian resmi (official appraisal report) dari pemerintah atau bank, dan bukan jaminan harga transaksi."}
        </p>
      </section>

      {/* KONTAK + FOOTER */}
      <footer id="kontak" className="no-print bg-ink px-5 py-16 text-white sm:px-8">
        <div className="mx-auto flex max-w-[1280px] flex-col justify-between gap-10 md:flex-row md:items-end">
          <div>
            <Logo className="h-16" />
            <p className="mt-6 max-w-sm font-display text-3xl italic">
              {isEnglish
                ? "Precise Property Valuations, Confident Decisions."
                : "Presisi Nilai Properti, Kepastian Keputusan."}
            </p>
          </div>
          <div className="text-sm text-white/70">
            <a href="#estimasi" className={`mb-6 bg-white text-ink hover:bg-peach ${btn}`}>
              {isEnglish ? "Get an estimate" : "Mulai estimasi"}
            </a>
            <p>{isEnglish ? "Malang, East Java" : "Malang, Jawa Timur"}</p>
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
