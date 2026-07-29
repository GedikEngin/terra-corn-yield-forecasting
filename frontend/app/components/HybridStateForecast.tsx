"use client";

import {
  STATES,
  STATE_COLORS,
  stateForecasts2024,
  routingRule,
} from "../lib/hybridData";

export default function HybridStateForecast() {
  const forecasts = STATES.map((s) => stateForecasts2024[s]).filter(Boolean);
  if (!forecasts.length) return null;
  const prithvi = new Set(routingRule.prithviStates);

  return (
    <div className="bg-white rounded-xl shadow-sm p-5">
      <div className="flex items-center justify-between mb-4 flex-wrap gap-2">
        <div>
          <h2 className="text-base font-semibold text-gray-900">2024 Holdout — Hybrid Model State Forecasts</h2>
          <p className="text-xs text-gray-400 mt-0.5">
            Per-state routing · Prithvi-aware (Row B) for {[...prithvi].join(", ")} · engineered (Row A) elsewhere
          </p>
        </div>
        <span className="text-[10px] font-bold uppercase tracking-widest bg-violet-100 text-violet-700 px-2.5 py-1 rounded-full">
          Hybrid · Out-of-sample
        </span>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-5 gap-3">
        {forecasts.map((f) => {
          const color = STATE_COLORS[f.state];
          const stateAlpha = ({
            Iowa: "IA", Nebraska: "NE", Wisconsin: "WI",
            Missouri: "MO", Colorado: "CO",
          } as Record<string, string>)[f.state];
          const isPrithvi = prithvi.has(stateAlpha);
          const up = f.delta >= 0;
          return (
            <div
              key={f.state}
              className="rounded-xl border p-4 flex flex-col gap-1"
              style={{ borderColor: `${color}40`, background: `${color}08` }}
            >
              {/* State name + model badge */}
              <div className="flex items-center justify-between">
                <span className="text-xs font-bold" style={{ color }}>{f.state}</span>
                <span
                  className={`text-[9px] font-bold px-1.5 py-0.5 rounded-full uppercase tracking-wider ${
                    isPrithvi
                      ? "bg-violet-100 text-violet-700"
                      : "bg-gray-100 text-gray-600"
                  }`}
                  title={isPrithvi ? "Row B (Prithvi-aware)" : "Row A (engineered)"}
                >
                  {f.model}
                </span>
              </div>

              {/* Big prediction */}
              <p className="text-3xl font-black text-gray-900 leading-none mt-1">
                {f.predicted}
                <span className="text-sm font-normal text-gray-400 ml-1">bu/ac</span>
              </p>

              {/* vs actual */}
              <p className="text-[11px] text-gray-400">
                Actual 2024: <span className="font-semibold text-gray-600">{f.usda2024 || "—"}</span>
                {f.usda2024 ? (
                  <span className={`ml-2 font-mono ${up ? "text-green-600" : "text-red-500"}`}>
                    {up ? "+" : ""}{f.delta}
                  </span>
                ) : null}
              </p>

              {/* Sub-model preds */}
              {f.rowAForecast != null && f.rowBForecast != null ? (
                <p className="text-[10px] text-gray-400 mt-0.5">
                  Row A {f.rowAForecast} · Row B {f.rowBForecast}
                </p>
              ) : null}

              <div className="border-t mt-2 pt-2" style={{ borderColor: `${color}30` }}>
                <p className="text-[10px] text-gray-500 leading-tight">
                  <span className="font-semibold text-gray-700">Top county:</span> {f.topCounty}
                </p>
                <p className="text-[10px] text-gray-500">{f.topYield} bu/ac predicted</p>
                <p className="text-[10px] text-gray-400 mt-1">
                  {f.countyCount} counties · {f.risingCounties} above actual
                </p>
                {f.rmseEOS != null ? (
                  <p className="text-[10px] text-gray-400 mt-1">
                    EOS RMSE — hybrid <span className="font-mono text-gray-600">{f.rmseEOS}</span>
                    {" · "}
                    Row A <span className="font-mono text-gray-600">{f.rmseRowA}</span>
                  </p>
                ) : null}
              </div>
            </div>
          );
        })}
      </div>

      <p className="text-[10px] text-gray-400 mt-3 text-center">
        Hybrid uses Row B (Ridge probe on 1024-D Prithvi + engineered) for {[...prithvi].join(", ")};
        Row A (engineered only) for the others. 2024 yields were withheld from training.
      </p>
    </div>
  );
}