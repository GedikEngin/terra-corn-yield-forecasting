"use client";

import { useState } from "react";
import {
  ComposedChart,
  Area,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
} from "recharts";
import { coneData, analogYears, STATE_COLORS, STATES } from "../lib/data";

// USDA NASS 2025 monthly state forecasts + January final (pulled by
// scripts/nass_2025_state_forecasts.py). Per state: array of
// {stage, usda} for stages where NASS published. Oct 1 is intentionally
// missing — NASS doesn't publish an October corn forecast (their
// schedule is Aug → Sep → Nov → Final).
// eslint-disable-next-line @typescript-eslint/no-explicit-any
let usda2025: Record<string, any> = {};
try {
  // eslint-disable-next-line @typescript-eslint/no-require-imports
  usda2025 = require("../lib/nass_2025_state_forecasts.json");
} catch { /* no USDA data on disk yet */ }

const CustomTooltip = ({ active, payload, label }: {
  active?: boolean;
  payload?: { name: string; value: number | number[] }[];
  label?: string;
}) => {
  if (!active || !payload?.length) return null;
  const predicted = payload.find((p) => p.name === "Predicted")?.value as number | undefined;
  const upper = payload.find((p) => p.name === "90% CI Upper")?.value as number | undefined;
  const lower = payload.find((p) => p.name === "90% CI Lower")?.value as number | undefined;
  const usda = payload.find((p) => p.name === "USDA NASS")?.value as number | undefined;
  return (
    <div className="bg-white border border-gray-200 rounded-xl shadow-lg p-4 text-sm min-w-[220px]">
      <p className="font-bold text-gray-900 mb-2">{label}</p>
      {predicted !== undefined && (
        <p className="text-gray-900 font-semibold">
          Model: <span className="text-green-700">{predicted} bu/ac</span>
        </p>
      )}
      {usda !== undefined && (
        <p className="text-gray-900 font-semibold">
          USDA NASS: <span className="text-amber-600">{usda} bu/ac</span>
        </p>
      )}
      {predicted !== undefined && usda !== undefined && (
        <p className="text-gray-500 text-xs mt-1">
          Δ vs USDA: <span className={predicted >= usda ? "text-green-600 font-mono" : "text-red-500 font-mono"}>
            {predicted >= usda ? "+" : ""}{Math.round(predicted - usda)} bu/ac
          </span>
        </p>
      )}
      {upper !== undefined && lower !== undefined && (
        <p className="text-gray-500 mt-1">p10–p90 cone: {lower} – {upper} bu/ac</p>
      )}
      {upper !== undefined && lower !== undefined && (
        <p className="text-gray-400 text-xs mt-1">Uncertainty: ±{Math.round((upper - lower) / 2)} bu/ac</p>
      )}
    </div>
  );
};

export default function ConeOfUncertainty() {
  const [selectedState, setSelectedState] = useState("Iowa");
  const color = STATE_COLORS[selectedState];
  const data = coneData[selectedState];
  const analogs = analogYears[selectedState];

  // USDA overlay points for this state (may be incomplete — NASS skips Oct).
  const usdaPoints: { stage: string; usda: number }[] = usda2025[selectedState] || [];
  const usdaByStage: Record<string, number> = {};
  usdaPoints.forEach((p) => { usdaByStage[p.stage] = p.usda; });
  const hasUSDA = usdaPoints.length > 0;

  // Build chart data with separate upper/lower for the area band
  const chartData = data.map((d) => ({
    stage: d.stage,
    predicted: d.predicted,
    band: [d.lower, d.upper] as [number, number],
    upper: d.upper,
    lower: d.lower,
    analogHigh: d.analog_range[1],
    analogLow: d.analog_range[0],
    // null where USDA didn't publish (e.g. Oct 1) — recharts will draw a
    // gap in the line at that stage rather than interpolating.
    usda: usdaByStage[d.stage] ?? null,
  }));

  const finalPredicted = data[data.length - 1].predicted;
  const finalUpper = data[data.length - 1].upper;
  const finalLower = data[data.length - 1].lower;
  const finalUSDA = usdaByStage["Final"] ?? null;
  const finalDelta = finalUSDA !== null ? finalPredicted - finalUSDA : null;

  return (
    <div className="bg-white rounded-xl shadow-sm p-6">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-start sm:justify-between gap-4 mb-6">
        <div>
          <h2 className="text-lg font-semibold text-gray-900">
            2025 Yield Forecast — Cone of Uncertainty
            {hasUSDA && (
              <span className="ml-2 text-[10px] font-bold uppercase tracking-widest bg-amber-50 text-amber-700 border border-amber-200 px-1.5 py-0.5 rounded-full align-middle">
                USDA overlay
              </span>
            )}
          </h2>
          <p className="text-sm text-gray-500 mt-0.5">
            p10/p50/p90 from K-NN analog-year retrieval (K=10){hasUSDA ? " · dashed line = USDA NASS published forecasts" : ""}
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          {STATES.map((s) => (
            <button
              key={s}
              onClick={() => setSelectedState(s)}
              className={`px-3 py-1.5 rounded-lg text-xs font-semibold border transition-all ${
                selectedState === s
                  ? "text-white border-transparent shadow-sm"
                  : "bg-white text-gray-600 border-gray-200 hover:border-gray-300"
              }`}
              style={selectedState === s ? { background: STATE_COLORS[s], borderColor: STATE_COLORS[s] } : {}}
            >
              {s}
            </button>
          ))}
        </div>
      </div>

      {/* Chart */}
      <ResponsiveContainer width="100%" height={300}>
        <ComposedChart data={chartData} margin={{ top: 8, right: 24, left: 0, bottom: 8 }}>
          <defs>
            <linearGradient id={`cone-${selectedState}`} x1="0" y1="0" x2="1" y2="0">
              <stop offset="0%" stopColor={color} stopOpacity={0.25} />
              <stop offset="100%" stopColor={color} stopOpacity={0.08} />
            </linearGradient>
          </defs>
          <CartesianGrid strokeDasharray="3 3" stroke="#f0f0f0" />
          <XAxis dataKey="stage" tick={{ fontSize: 12, fontWeight: 600 }} />
          <YAxis
            domain={["auto", "auto"]}
            tickFormatter={(v) => `${v}`}
            tick={{ fontSize: 11 }}
            label={{ value: "bu/acre", angle: -90, position: "insideLeft", offset: 10, style: { fontSize: 11, fill: "#9ca3af" } }}
          />
          <Tooltip content={<CustomTooltip />} />

          {/* Analog year outer range */}
          <Area
            type="monotone"
            dataKey="analogHigh"
            stroke="none"
            fill="#f3f4f6"
            fillOpacity={1}
            legendType="none"
            name="Analog range high"
          />
          <Area
            type="monotone"
            dataKey="analogLow"
            stroke="none"
            fill="#ffffff"
            fillOpacity={1}
            legendType="none"
            name="Analog range low"
          />

          {/* 90% CI cone */}
          <Area
            type="monotone"
            dataKey="upper"
            stroke="none"
            fill={`url(#cone-${selectedState})`}
            fillOpacity={1}
            legendType="square"
            name="90% CI Upper"
          />
          <Area
            type="monotone"
            dataKey="lower"
            stroke="none"
            fill="#ffffff"
            fillOpacity={1}
            legendType="square"
            name="90% CI Lower"
          />

          {/* Center forecast line */}
          <Line
            type="monotone"
            dataKey="predicted"
            stroke={color}
            strokeWidth={3}
            dot={{ r: 6, fill: color, stroke: "#fff", strokeWidth: 2 }}
            activeDot={{ r: 8 }}
            name="Predicted"
          />

          {/* USDA NASS published series — dashed amber line, gaps where NASS
              didn't publish (e.g. Oct 1) */}
          {hasUSDA && (
            <Line
              type="monotone"
              dataKey="usda"
              stroke="#d97706"
              strokeWidth={2}
              strokeDasharray="6 4"
              dot={{ r: 4, fill: "#d97706", stroke: "#fff", strokeWidth: 2 }}
              activeDot={{ r: 6 }}
              connectNulls={false}
              name="USDA NASS"
            />
          )}
        </ComposedChart>
      </ResponsiveContainer>

      {/* Legend strip */}
      <div className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] text-gray-500">
        <span className="flex items-center gap-1.5">
          <span className="w-4 h-0.5 rounded" style={{ background: color }} />
          <span>Model forecast (p50)</span>
        </span>
        <span className="flex items-center gap-1.5">
          <span className="w-4 h-2 rounded opacity-30" style={{ background: color }} />
          <span>p10–p90 cone</span>
        </span>
        <span className="flex items-center gap-1.5">
          <span className="w-4 h-2 rounded bg-gray-100" />
          <span>Analog year envelope</span>
        </span>
        {hasUSDA && (
          <span className="flex items-center gap-1.5">
            <span
              className="w-4 h-0"
              style={{ borderTop: "2px dashed #d97706" }}
            />
            <span>USDA NASS published</span>
          </span>
        )}
      </div>

      {/* Bottom summary */}
      <div className="mt-5 grid grid-cols-2 sm:grid-cols-4 gap-3">
        {data.map((d, i) => {
          const stageLabels = ["Early Grain Fill", "Late Grain Fill / Dough", "Maturity / Early Harvest", "End of Season"];
          const uncertainty = Math.round((d.upper - d.lower) / 2);
          return (
            <div
              key={d.stage}
              className="rounded-lg border border-gray-100 bg-gray-50 p-3 text-center"
            >
              <p className="text-[10px] font-bold uppercase tracking-widest text-gray-400">{d.stage}</p>
              <p className="text-xl font-bold mt-1" style={{ color }}>{d.predicted}</p>
              <p className="text-[10px] text-gray-500">bu/acre</p>
              <p className="text-[10px] text-gray-400 mt-1">±{uncertainty} uncertainty</p>
              <p className="text-[10px] text-gray-400 leading-tight mt-0.5">{stageLabels[i]}</p>
            </div>
          );
        })}
      </div>

      {/* Analog years */}
      <div className="mt-4 flex flex-wrap items-center gap-2 text-xs text-gray-500">
        <span className="font-semibold text-gray-700">Analog years used:</span>
        {analogs.map((yr) => (
          <span key={yr} className="bg-gray-100 rounded px-2 py-0.5 font-mono">{yr}</span>
        ))}
        <span className="text-gray-400 ml-1">— K-NN matched on GDD, NDVI, VPD &amp; drought severity</span>
      </div>

      {/* Final forecast callout — model + USDA + delta when both exist */}
      <div
        className="mt-4 rounded-lg p-4 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3"
        style={{ background: `${color}12`, border: `1px solid ${color}30` }}
      >
        <div>
          <p className="text-xs font-semibold uppercase tracking-widest" style={{ color }}>
            {selectedState} — End of Season 2025
          </p>
          <p className="text-2xl font-bold text-gray-900 mt-0.5">
            {finalPredicted} <span className="text-base font-normal text-gray-500">bu/ac model</span>
          </p>
          {finalUSDA !== null && (
            <p className="text-sm text-gray-600 mt-0.5">
              <span className="text-amber-600 font-semibold">{finalUSDA}</span>{" "}
              <span className="text-gray-500">bu/ac USDA NASS final</span>
              {finalDelta !== null && (
                <span className={`ml-2 font-mono text-xs ${finalDelta >= 0 ? "text-green-600" : "text-red-500"}`}>
                  Δ {finalDelta >= 0 ? "+" : ""}{Math.round(finalDelta)}
                </span>
              )}
            </p>
          )}
        </div>
        <div className="text-right">
          <p className="text-xs text-gray-500">p10–p90 analog range</p>
          <p className="text-lg font-bold text-gray-700">{finalLower} – {finalUpper}</p>
          {finalDelta !== null && (
            <p className="text-[11px] text-gray-400 mt-0.5">
              {Math.abs(finalDelta) <= (finalUpper - finalLower) / 2
                ? "USDA inside the model's p10–p90 cone ✓"
                : "USDA outside the cone — model miscalibrated for this state"}
            </p>
          )}
        </div>
      </div>
    </div>
  );
}
