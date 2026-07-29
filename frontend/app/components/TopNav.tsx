"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import ThemeToggle from "./ThemeToggle";

type Tab = {
  href: string;
  label: string;
  sublabel: string;
  accent: string;     // tailwind text-* class for the active dot
  match: (path: string) => boolean;
};

const TABS: Tab[] = [
  {
    href: "/",
    label: "Overview",
    sublabel: "Project + methodology",
    accent: "bg-emerald-500",
    match: (p) => p === "/",
  },
  {
    href: "/land-use",
    label: "Land Use",
    sublabel: "Satellite segmentation",
    accent: "bg-sky-500",
    match: (p) => p.startsWith("/land-use"),
  },
  {
    href: "/predictions",
    label: "Yield Forecast",
    sublabel: "Original Sagemaker pipeline",
    accent: "bg-green-500",
    match: (p) => p.startsWith("/predictions"),
  },
  {
    href: "/updated-forecast",
    label: "Updated Forecast",
    sublabel: "Hybrid · Prithvi + per-state routing",
    accent: "bg-violet-500",
    match: (p) => p.startsWith("/updated-forecast"),
  },
];

export default function TopNav() {
  const pathname = usePathname() || "/";

  return (
    <header className="bg-white border-b border-gray-200 sticky top-0 z-30">
      <div className="max-w-7xl mx-auto px-6 py-3 flex items-center gap-6">
        {/* Brand */}
        <Link href="/" className="flex items-baseline gap-2 shrink-0 hover:opacity-80 transition-opacity">
          <span className="text-lg font-black tracking-tight text-gray-900">Aurum</span>
          <span className="hidden md:inline text-[11px] text-gray-400">
            Geospatial AI Crop Yield Forecasting
          </span>
        </Link>

        {/* Tabs */}
        <nav className="flex-1 flex items-center gap-1 overflow-x-auto" aria-label="Primary">
          {TABS.map((t) => {
            const active = t.match(pathname);
            return (
              <Link
                key={t.href}
                href={t.href}
                aria-current={active ? "page" : undefined}
                className={`relative px-3 py-2 rounded-lg text-xs font-semibold transition-colors flex items-center gap-2 whitespace-nowrap ${
                  active
                    ? "text-gray-900 bg-gray-100"
                    : "text-gray-500 hover:text-gray-800 hover:bg-gray-50"
                }`}
                title={t.sublabel}
              >
                <span className={`inline-block w-1.5 h-1.5 rounded-full ${active ? t.accent : "bg-gray-300"}`} />
                <span>{t.label}</span>
              </Link>
            );
          })}
        </nav>

        <div className="shrink-0">
          <ThemeToggle />
        </div>
      </div>

      {/* Sub-nav band: short tagline of the active tab — keeps users grounded */}
      <div className="border-t border-gray-100 bg-gray-50/50">
        <div className="max-w-7xl mx-auto px-6 py-1.5 flex items-center gap-2 text-[11px] text-gray-500">
          {TABS.map((t) =>
            t.match(pathname) ? (
              <span key={t.href} className="flex items-center gap-2">
                <span className={`inline-block w-1 h-1 rounded-full ${t.accent}`} />
                <span className="font-medium text-gray-700">{t.label}</span>
                <span className="text-gray-300">·</span>
                <span>{t.sublabel}</span>
              </span>
            ) : null
          )}
        </div>
      </div>
    </header>
  );
}