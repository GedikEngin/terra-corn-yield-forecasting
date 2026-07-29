"use client";

import { useEffect, useState } from "react";

const TERRA_URL = "http://localhost:8000/ui/";

export default function LandUsePage() {
  // The v1 Terra app lives on port 8000. Cross-origin iframe display works
  // (Terra doesn't set X-Frame-Options); we still probe /health so we can
  // show a clear "backend offline" state if the user hasn't started uvicorn.
  const [status, setStatus] = useState<"checking" | "online" | "offline">("checking");

  useEffect(() => {
    let cancelled = false;
    const probe = async () => {
      try {
        const res = await fetch("http://localhost:8000/health", { mode: "cors" });
        if (cancelled) return;
        setStatus(res.ok ? "online" : "offline");
      } catch {
        if (!cancelled) setStatus("offline");
      }
    };
    probe();
    const id = setInterval(probe, 30_000);
    return () => { cancelled = true; clearInterval(id); };
  }, []);

  return (
    <main className="max-w-7xl mx-auto px-6 py-8 space-y-6">
      {/* Hero — sky-themed (distinct from green forecast / violet hybrid) */}
      <div className="rounded-xl bg-gradient-to-br from-sky-900 via-blue-800 to-cyan-900 text-white p-8 relative overflow-hidden">
        <div
          className="absolute inset-0 opacity-[0.04] pointer-events-none"
          style={{
            backgroundImage:
              "repeating-linear-gradient(45deg, #fff 0, #fff 1px, transparent 0, transparent 50%)",
            backgroundSize: "20px 20px",
          }}
        />
        <p className="text-xs font-bold uppercase tracking-widest text-sky-300 mb-2">
          Phase 1 · Land Use & Sustainability
        </p>
        <h2 className="text-3xl font-black mb-2">
          Satellite Land-Cover Segmentation + GHG Analysis
        </h2>
        <p className="text-sky-200 text-sm max-w-2xl">
          Upload a satellite image (LoveDA-style 1024×1024 tiles work best). A fine-tuned
          SegFormer-B1 classifies every pixel into 7 land-cover classes; an emissions
          factor table grounded in IPCC AR6 / EPA / EDGAR sources turns the percentages
          into a tCO₂e estimate; Claude Haiku 4.5 narrates the result with inline citations.
        </p>

        <div className="flex flex-wrap gap-2 mt-4">
          {["SegFormer-B1", "LoveDA fine-tune", "IPCC AR6", "Claude Haiku 4.5"].map((tag) => (
            <span
              key={tag}
              className="bg-white/10 border border-white/20 text-white/90 text-xs px-2.5 py-1 rounded-full"
            >
              {tag}
            </span>
          ))}
        </div>

        <div className="mt-5 flex flex-wrap items-center gap-3 text-[11px]">
          <span
            className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 font-medium ${
              status === "online"
                ? "bg-white/15 border border-white/30 text-white"
                : status === "offline"
                ? "bg-red-500/30 border border-red-300/40 text-red-100"
                : "bg-white/10 border border-white/20 text-white/80"
            }`}
          >
            <span className="relative flex h-2 w-2">
              {status === "online" ? (
                <>
                  <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-300 opacity-75" />
                  <span className="relative inline-flex rounded-full h-2 w-2 bg-emerald-400" />
                </>
              ) : status === "offline" ? (
                <span className="relative inline-flex rounded-full h-2 w-2 bg-red-400" />
              ) : (
                <span className="relative inline-flex rounded-full h-2 w-2 bg-gray-300" />
              )}
            </span>
            {status === "online"
              ? "FastAPI backend reachable on :8000"
              : status === "offline"
              ? "Backend offline — start with ./launch.sh"
              : "Probing :8000…"}
          </span>
          <a
            href={TERRA_URL}
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1.5 rounded-full px-3 py-1 bg-white/15 border border-white/30 hover:bg-white/25 transition-colors"
          >
            Open in new tab ↗
          </a>
        </div>
      </div>

      {/* Quick-explainer cards (3-up) */}
      <div className="grid sm:grid-cols-3 gap-3">
        {[
          {
            title: "Measurement",
            body:
              "SegFormer-B1 fine-tuned on LoveDA. ~300 ms per 1024² tile on RTX 4070 Ti SUPER. Pixel counts only — no opinions.",
            color: "border-sky-200",
          },
          {
            title: "Grounding",
            body:
              "Each emissions factor cites IPCC AR6 / EPA / EIA / JRC / EDGAR. Both annual flux (tCO₂e/ha/yr) and embodied stock (tCO₂e/ha) per class.",
            color: "border-emerald-200",
          },
          {
            title: "Reasoning",
            body:
              "Claude Haiku 4.5 with 4 tools: composition, emissions, simulate intervention, mitigation ranker. Narrates over measurements; never invents numbers.",
            color: "border-violet-200",
          },
        ].map((c) => (
          <div
            key={c.title}
            className={`bg-white rounded-xl shadow-sm p-4 border ${c.color}`}
          >
            <p className="text-[10px] font-bold uppercase tracking-widest text-gray-400">
              {c.title}
            </p>
            <p className="text-xs text-gray-700 mt-1.5 leading-relaxed">{c.body}</p>
          </div>
        ))}
      </div>

      {/* Embedded v1 Terra app */}
      <div className="bg-white rounded-xl shadow-sm overflow-hidden border border-gray-200">
        <div className="px-5 py-3 border-b border-gray-100 flex items-center justify-between">
          <div>
            <h3 className="text-sm font-semibold text-gray-900">Terra · Land-Use Analyzer</h3>
            <p className="text-[11px] text-gray-400">Embedded from FastAPI :8000/ui/</p>
          </div>
          <a
            href={TERRA_URL}
            target="_blank"
            rel="noreferrer"
            className="text-[11px] text-sky-700 hover:text-sky-900 font-medium"
          >
            Open standalone ↗
          </a>
        </div>
        {status === "offline" ? (
          <div className="p-12 text-center">
            <p className="text-sm font-medium text-gray-700 mb-2">
              FastAPI backend isn&apos;t responding on <code className="font-mono text-xs bg-gray-100 px-1.5 py-0.5 rounded">localhost:8000</code>.
            </p>
            <p className="text-xs text-gray-500 mb-4">
              Run <code className="font-mono bg-gray-100 px-1.5 py-0.5 rounded">./launch.sh</code> from the repo root, or start it directly:
            </p>
            <pre className="inline-block text-left text-[11px] bg-gray-900 text-gray-100 px-4 py-3 rounded-lg leading-relaxed">
{`uvicorn backend.main:app \\
  --app-dir . --host 0.0.0.0 --port 8000`}
            </pre>
          </div>
        ) : (
          <iframe
            title="Terra Land-Use Analyzer"
            src={TERRA_URL}
            className="w-full"
            style={{ height: "75vh", border: 0 }}
          />
        )}
      </div>

      <footer className="text-center text-[10px] text-gray-400 pb-8">
        Aurum · Phase 1 · Vision pipeline at <code>backend/</code> + <code>frontend/</code> ·
        SegFormer-B1 checkpoint at <code>model/segformer-b1-run1/best.pt</code>
      </footer>
    </main>
  );
}