import type { Metadata } from "next";
import { Cormorant, Jost } from "next/font/google";
import "./globals.css";

const display = Cormorant({ subsets: ["latin"], weight: ["400", "500", "600"], style: ["normal", "italic"], variable: "--font-display" });
const sans = Jost({ subsets: ["latin"], weight: ["300", "400", "500"], variable: "--font-sans" });

export const metadata: Metadata = {
  title: "Aksara | Estimasi Harga Rumah Malang",
  description: "Presisi Nilai Properti, Kepastian Keputusan. Estimasi harga pasar penawaran rumah di Malang berbasis LightGBM.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="id" className={`${display.variable} ${sans.variable}`}>
      <body>{children}</body>
    </html>
  );
}
