import { NextResponse } from "next/server";

const FIELDS = ["luas_tanah_m2", "luas_bangunan_m2", "jumlah_kamar_tidur", "jumlah_kamar_mandi", "kecamatan", "kelurahan"] as const;

export async function POST(req: Request) {
  const body = await req.json().catch(() => null);
  if (!body || FIELDS.some((f) => body[f] === undefined || body[f] === "")) {
    return NextResponse.json({ error: "Lengkapi semua kolom input." }, { status: 400 });
  }
  if (Number(body.luas_tanah_m2) <= 0) {
    return NextResponse.json({ error: "Luas tanah harus lebih dari 0 m²." }, { status: 400 });
  }
  if (Number(body.luas_bangunan_m2) <= 0) {
    return NextResponse.json(
      { error: "Luas bangunan minimal 1 m² — Aksara khusus memprediksi rumah berbangunan (bukan tanah kosong)." },
      { status: 400 }
    );
  }
  // Hanya 6 fitur artefak training yang diteruskan ke backend (LightGBM pipeline).
  const payload = Object.fromEntries(FIELDS.map((f) => [f, body[f]]));

  const backendUrl = process.env.BACKEND_URL?.replace(/\/+$/, "");
  if (backendUrl) {
    try {
      const r = await fetch(`${backendUrl}/api/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: AbortSignal.timeout(25000),
      });
      const data = await r.json().catch(() => null);
      if (!r.ok) {
        const msg =
          typeof data?.detail === "string"
            ? data.detail
            : typeof data?.error === "string"
            ? data.error
            : "Estimasi gagal diproses.";
        return NextResponse.json({ error: msg }, { status: r.status });
      }
      return NextResponse.json(data, { status: r.status });
    } catch {
      return NextResponse.json({ error: "Layanan model belum dapat dihubungi." }, { status: 502 });
    }
  }

  // MODE DEMO (tanpa BACKEND_URL): angka ilustrasi, BUKAN keluaran model.
  const rate: Record<string, number> = { Klojen: 9e6, Lowokwaru: 7e6, Blimbing: 6e6, Sukun: 5e6, Kedungkandang: 4.5e6 };
  const p = payload as Record<string, any>;
  const est = p.luas_tanah_m2 * (rate[p.kecamatan] ?? 5e6) + p.luas_bangunan_m2 * 4e6 + p.jumlah_kamar_tidur * 15e6 + p.jumlah_kamar_mandi * 10e6;
  return NextResponse.json({ estimasi_harga: Math.round(est / 1e6) * 1e6, demo: true });
}
