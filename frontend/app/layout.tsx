import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import "./globals.css";
import TopNav from "./components/TopNav";

const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
});

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
});

export const metadata: Metadata = {
  title: "Aurum — Geospatial AI Crop Yield Forecasting",
  description:
    "Multi-source geospatial AI pipeline for county-level corn yield forecasts across IA · NE · WI · MO · CO. Land use segmentation, original Sagemaker forecasts, and the new Phase 2-D.1.e hybrid model with frozen Prithvi-EO + per-state routing.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html
      lang="en"
      className={`${geistSans.variable} ${geistMono.variable} h-full antialiased`}
    >
      <head>
        <script
          // Apply theme before paint to avoid a flash. Default = light to
          // match the original Aurum look; shared with the static frontend
          // via the same `theme` localStorage key.
          dangerouslySetInnerHTML={{
            __html:
              "try{var t=localStorage.getItem('theme')||'light';" +
              "document.documentElement.setAttribute('data-theme',t);}catch(e){}",
          }}
        />
      </head>
      <body className="min-h-full flex flex-col bg-gray-50 text-gray-900">
        <TopNav />
        <div className="flex-1">{children}</div>
      </body>
    </html>
  );
}
