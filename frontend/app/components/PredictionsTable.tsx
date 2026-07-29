"use client";

import { useState, useMemo } from "react";
import { predictions2025, STATE_COLORS, STATES } from "../lib/data";

// USDA NASS 2025 county-level finals (Path 3 of the model-vs-USDA comparison).
// JSON keyed by 5-digit FIPS. When NASS hasn't published yet (typically true
// before May–June following the crop year), `_meta.status` is
// "pending_usda_publication" and the per-county block is empty.
// eslint-disable-next-line @typescript-eslint/no-explicit-any
let usdaCounty: Record<string, any> = { _meta: { status: "missing" } };
try {
  // eslint-disable-next-line @typescript-eslint/no-require-imports
  usdaCounty = require("../lib/nass_2025_county_finals.json");
} catch { /* file missing, fall through to "missing" status */ }

const USDA_AVAILABLE: boolean =
  (usdaCounty?._meta?.status === "available") &&
  (Number(usdaCounty?._meta?.n_counties) > 0);

const INITIAL_ROWS = 10;
const ALL = "All";

const sorted = [...predictions2025].sort((a, b) => b.predicted - a.predicted);

export default function PredictionsTable() {
  const [expanded, setExpanded]     = useState(false);
  const [stateFilter, setStateFilter] = useState(ALL);
  const [query, setQuery]           = useState("");

  const filtered = useMemo(() => {
    let rows = sorted;
    if (stateFilter !== ALL) rows = rows.filter((r) => r.state === stateFilter);
    if (query.trim()) {
      const q = query.toLowerCase();
      rows = rows.filter((r) => r.county.toLowerCase().includes(q));
    }
    return rows;
  }, [stateFilter, query]);

  const visible = expanded ? filtered : filtered.slice(0, INITIAL_ROWS);

  return (
    <div className="bg-white rounded-xl shadow-sm p-5">
      {/* Header */}
      <div className="flex items-center justify-between mb-1">
        <h2 className="text-base font-semibold text-gray-900">2025 Yield Predictions — County Level</h2>
        <span className="text-xs text-gray-400 font-mono">{filtered.length} counties</span>
      </div>
      <p className="text-xs text-gray-400 mb-4">
        Predicted corn yield with 90% CI · XGBoost model8 · sorted by forecast
      </p>

      {/* USDA county-level data status pill */}
      {!USDA_AVAILABLE && (
        <div className="mb-4 flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2">
          <span className="mt-0.5 inline-block w-1.5 h-1.5 rounded-full bg-amber-500 shrink-0" />
          <div className="text-[11px] text-amber-800 leading-snug">
            <span className="font-semibold">USDA county finals for 2025 not yet published.</span>{" "}
            NASS QuickStats currently returns no county records for 2025 corn yields. USDA typically
            releases county-level final estimates in <span className="font-semibold">May–June 2026</span>.
            Re-run <code className="bg-amber-100 px-1 rounded">scripts/nass_2025_county_finals.py</code> after
            publication and the table below will gain a &ldquo;USDA 2025&rdquo; column with model deltas.
          </div>
        </div>
      )}

      {/* Filters row */}
      <div className="flex flex-wrap items-center gap-2 mb-4">
        {/* State tabs */}
        <div className="flex flex-wrap gap-1">
          {[ALL, ...STATES].map((s) => (
            <button
              key={s}
              onClick={() => { setStateFilter(s); setExpanded(false); }}
              className={`px-2.5 py-1 rounded-lg text-[11px] font-semibold border transition-all ${
                stateFilter === s
                  ? "text-white border-transparent"
                  : "bg-white text-gray-500 border-gray-200 hover:border-gray-300"
              }`}
              style={stateFilter === s && s !== ALL
                ? { background: STATE_COLORS[s], borderColor: STATE_COLORS[s] }
                : stateFilter === s
                ? { background: "#374151", borderColor: "#374151" }
                : {}}
            >
              {s}
            </button>
          ))}
        </div>

        {/* Search */}
        <input
          type="text"
          placeholder="Search county…"
          value={query}
          onChange={(e) => { setQuery(e.target.value); setExpanded(false); }}
          className="ml-auto text-xs border border-gray-200 rounded-lg px-3 py-1.5 outline-none focus:border-gray-400 w-36"
        />
      </div>

      <div className="overflow-x-auto">
        <table className="w-full text-xs">
          <thead>
            <tr className="border-b border-gray-100">
              <th className="text-left pb-2 pr-3 font-semibold text-gray-400 uppercase tracking-wider">#</th>
              <th className="text-left pb-2 pr-3 font-semibold text-gray-400 uppercase tracking-wider">County</th>
              <th className="text-left pb-2 pr-3 font-semibold text-gray-400 uppercase tracking-wider">State</th>
              <th className="text-right pb-2 pr-3 font-semibold text-gray-400 uppercase tracking-wider">Predicted</th>
              <th className="text-right pb-2 pr-3 font-semibold text-gray-400 uppercase tracking-wider">90% CI</th>
              {USDA_AVAILABLE && (
                <>
                  <th className="text-right pb-2 pr-3 font-semibold text-amber-600 uppercase tracking-wider">USDA 2025</th>
                  <th className="text-right pb-2 pr-3 font-semibold text-amber-600 uppercase tracking-wider">Δ</th>
                </>
              )}
              <th className="text-right pb-2 font-semibold text-gray-400 uppercase tracking-wider">Trend</th>
            </tr>
          </thead>
          <tbody>
            {visible.map((row, i) => {
              const usda = USDA_AVAILABLE ? usdaCounty[row.fips]?.yield ?? null : null;
              const delta = usda !== null ? Math.round(row.predicted - usda) : null;
              return (
                <tr key={row.fips} className="border-b border-gray-50 hover:bg-gray-50 transition-colors">
                  <td className="py-1.5 pr-3 text-gray-300 font-mono">{i + 1}</td>
                  <td className="py-1.5 pr-3 font-medium text-gray-900">{row.county}</td>
                  <td className="py-1.5 pr-3">
                    <span
                      className="inline-block px-2 py-0.5 rounded-full text-[10px] font-medium text-white"
                      style={{ background: STATE_COLORS[row.state] }}
                    >
                      {row.state}
                    </span>
                  </td>
                  <td className="py-1.5 pr-3 text-right font-bold text-gray-900">{row.predicted} bu/ac</td>
                  <td className="py-1.5 pr-3 text-right text-gray-400">{row.ci_low}–{row.ci_high}</td>
                  {USDA_AVAILABLE && (
                    <>
                      <td className="py-1.5 pr-3 text-right text-amber-600 font-mono">
                        {usda !== null ? `${usda}` : "—"}
                      </td>
                      <td className={`py-1.5 pr-3 text-right font-mono ${
                        delta === null ? "text-gray-300"
                          : Math.abs(delta) <= 10 ? "text-green-600"
                          : Math.abs(delta) <= 25 ? "text-amber-600"
                          : "text-red-500"
                      }`}>
                        {delta === null ? "—" : `${delta > 0 ? "+" : ""}${delta}`}
                      </td>
                    </>
                  )}
                  <td className="py-1.5 text-right">
                    {row.trend === "up"
                      ? <span className="text-green-600 font-semibold">↑ Rising</span>
                      : <span className="text-gray-400">— Stable</span>}
                  </td>
                </tr>
              );
            })}
            {visible.length === 0 && (
              <tr>
                <td colSpan={USDA_AVAILABLE ? 8 : 6} className="py-8 text-center text-gray-400">No counties match.</td>
              </tr>
            )}
          </tbody>
        </table>
      </div>

      {filtered.length > INITIAL_ROWS && (
        <button
          onClick={() => setExpanded((v) => !v)}
          className="mt-3 w-full text-xs text-gray-500 hover:text-gray-700 border border-gray-200 rounded-lg py-2 transition-colors hover:bg-gray-50"
        >
          {expanded ? "Show less ↑" : `Show all ${filtered.length} counties ↓`}
        </button>
      )}
    </div>
  );
}
