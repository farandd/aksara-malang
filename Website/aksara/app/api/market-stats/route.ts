import { NextResponse } from "next/server";

export async function GET() {
  const backendUrl = process.env.BACKEND_URL?.replace(/\/+$/, "");
  if (backendUrl) {
    try {
      const r = await fetch(`${backendUrl}/api/market-stats`, {
        cache: "no-store",
        signal: AbortSignal.timeout(25000),
      });
      if (r.ok) {
        return NextResponse.json(await r.json());
      }
    } catch {
      // Fallback below when backend is unreachable
    }
  }
  return NextResponse.json({ offline: true, overview: null, kecamatan: [], kelurahan: [] }, { status: 200 });
}
