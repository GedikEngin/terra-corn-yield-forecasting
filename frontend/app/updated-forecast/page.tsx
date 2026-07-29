import HybridStateForecast from "../components/HybridStateForecast";
import HybridPredictionsTable from "../components/HybridPredictionsTable";
import {
  dataStats,
  modelPerformance,
  stageValidation,
  routingRule,
  isHybridLive,
  STATES,
  STATE_COLORS,
  stateForecasts2024,
} from "../lib/hybridData";

export default function UpdatedForecastPage() {
  const forecasts = STATES.map((s) => stateForecasts2024[s]).filter(Boolean);
  const totalCounties = dataStats?.counties ?? forecasts.reduce((s, f) => s + f.countyCount, 0);
  const avgForecast = forecasts.length
    ? Math.round(forecasts.reduce((s, f) => s + f.predicted, 0) / forecasts.length)
    : 0;

  return (
    <main className="max-w-6xl mx-auto px-6 py-8 space-y-6">
      {/* Status pill — top-right */}
      <div className="flex justify-end">
        <span className={`inline-flex items-center gap-1.5 text-xs font-medium rounded-full px-3 py-1 border ${
          isHybridLive
            ? "text-violet-700 bg-violet-50 border-violet-200"
            : "text-gray-500 bg-gray-50 border-gray-200"
        }`}>
          <span className="relative flex h-2 w-2">
            {isHybridLive ? (
              <>
                <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-violet-400 opacity-75" />
                <span className="relative inline-flex rounded-full h-2 w-2 bg-violet-500" />
              </>
            ) : (
              <span className="w-1.5 h-1.5 rounded-full bg-gray-400 inline-block" />
            )}
          </span>
          {isHybridLive ? "Hybrid Model · D.1 Gate PASS" : "Hybrid offline"}
        </span>
      </div>

      {/* Hero — purple-gradient (distinct from the green of /predictions) */}
        <div className="rounded-xl bg-gradient-to-br from-violet-900 via-indigo-800 to-purple-900 text-white p-8 relative overflow-hidden">
          {/* Subtle grid overlay */}
          <div
            className="absolute inset-0 opacity-[0.04] pointer-events-none"
            style={{
              backgroundImage: "repeating-linear-gradient(45deg, #fff 0, #fff 1px, transparent 0, transparent 50%)",
              backgroundSize: "20px 20px",
            }}
          />
          <p className="text-xs font-bold uppercase tracking-widest text-violet-300 mb-2">Phase 2-D.1 · Hybrid Production Model</p>
          <h2 className="text-3xl font-black mb-2">2024 Holdout — Out-of-Sample Predictions</h2>
          <p className="text-violet-200 text-sm max-w-2xl">
            Per-state routing across two regressors. Iowa &amp; Colorado pull from a Ridge linear probe
            over the 1024-D Prithvi-EO-2.0-300M embedding (foundation-model linear probe + XGBoost).
            Missouri, Nebraska, Wisconsin use the engineered baseline. The hybrid was trained on
            2013–2022, validated on 2023, and the 2024 yields shown below were never seen during training.
          </p>

          <div className="flex flex-wrap gap-4 mt-6">
            {[
              { label: "Counties forecast", value: totalCounties },
              { label: "States covered", value: 5 },
              { label: "5-state avg", value: `${avgForecast} bu/ac` },
              { label: "EOS RMSE (val 2023)", value: dataStats ? `${dataStats.modelEOSRMSE.toFixed(2)}` : "—" },
              { label: "Lift vs canonical Row A", value: dataStats ? `+${dataStats.liftVsCanonical.toFixed(2)}%` : "—" },
              { label: "Holdout year", value: dataStats?.holdoutYear ?? "—" },
            ].map((s) => (
              <div key={s.label} className="bg-white/10 border border-white/20 rounded-xl px-4 py-3 text-center min-w-[110px]">
                <p className="text-xl font-black text-white">{s.value}</p>
                <p className="text-violet-300 text-xs mt-0.5">{s.label}</p>
              </div>
            ))}
          </div>

          <div className="mt-5 inline-flex items-center gap-2 text-[11px] text-violet-200 bg-white/10 border border-white/20 rounded-full px-3 py-1.5">
            <span className="w-1.5 h-1.5 rounded-full bg-violet-300" />
            Routing rule: <span className="font-mono text-white">{routingRule.rule || "—"}</span>
          </div>
        </div>

        {/* Per-state cards */}
        <HybridStateForecast />

        {/* Model performance comparison (Row A / Row B / Hybrid / canonical) */}
        <div className="bg-white rounded-xl shadow-sm p-5">
          <h2 className="text-base font-semibold text-gray-900 mb-1">Model Comparison — Val 2023 EOS</h2>
          <p className="text-xs text-gray-400 mb-4">RMSE in bu/acre (lower = better) · Hybrid is the production model</p>
          <div className="space-y-2.5">
            {modelPerformance.map((m) => {
              const max = Math.max(...modelPerformance.map((x) => x.rmse));
              const pct = (m.rmse / max) * 100;
              const isHybrid = m.model.startsWith("HYBRID");
              return (
                <div key={m.model}>
                  <div className="flex justify-between items-end mb-0.5">
                    <span className={`text-xs ${isHybrid ? "font-bold text-violet-700" : "font-semibold text-gray-700"}`}>
                      {m.model.replace("\n", " · ")}
                    </span>
                    <span className={`text-xs font-mono ${isHybrid ? "text-violet-700 font-bold" : "text-gray-500"}`}>
                      {m.rmse.toFixed(2)} bu/ac
                    </span>
                  </div>
                  <div className="h-3 bg-gray-100 rounded-full overflow-hidden">
                    <div
                      className="h-full rounded-full"
                      style={{
                        width: `${pct}%`,
                        background: isHybrid
                          ? "linear-gradient(90deg, #6d28d9, #7c3aed)"
                          : "#9ca3af",
                      }}
                    />
                  </div>
                  <p className="text-[10px] text-gray-400 mt-0.5">{m.label}</p>
                </div>
              );
            })}
          </div>
        </div>

        {/* Per-stage validation table */}
        {stageValidation.length > 0 && (
          <div className="bg-white rounded-xl shadow-sm p-5">
            <h2 className="text-base font-semibold text-gray-900 mb-1">Per-Forecast-Date Validation</h2>
            <p className="text-xs text-gray-400 mb-4">Val 2023 RMSE per stage · n_train, n_val are county-level rows</p>
            <div className="overflow-x-auto">
              <table className="w-full text-xs">
                <thead>
                  <tr className="border-b border-gray-100">
                    <th className="text-left pb-2 pr-3 font-semibold text-gray-400 uppercase tracking-wider">Stage</th>
                    <th className="text-right pb-2 pr-3 font-semibold text-gray-400 uppercase tracking-wider">Hybrid</th>
                    <th className="text-right pb-2 pr-3 font-semibold text-gray-400 uppercase tracking-wider">Row A</th>
                    <th className="text-right pb-2 pr-3 font-semibold text-gray-400 uppercase tracking-wider">Row B</th>
                    <th className="text-right pb-2 pr-3 font-semibold text-gray-400 uppercase tracking-wider">n_train</th>
                    <th className="text-right pb-2 font-semibold text-gray-400 uppercase tracking-wider">n_val</th>
                  </tr>
                </thead>
                <tbody>
                  {stageValidation.map((s) => (
                    <tr key={s.stage} className="border-b border-gray-50">
                      <td className="py-1.5 pr-3 font-medium text-gray-900">{s.stage}</td>
                      <td className="py-1.5 pr-3 text-right font-bold text-violet-700 font-mono">{s.rmse.toFixed(2)}</td>
                      <td className="py-1.5 pr-3 text-right text-gray-500 font-mono">{s.rmseRowA.toFixed(2)}</td>
                      <td className="py-1.5 pr-3 text-right text-gray-500 font-mono">{s.rmseRowB.toFixed(2)}</td>
                      <td className="py-1.5 pr-3 text-right text-gray-400 font-mono">{s.n_train.toLocaleString()}</td>
                      <td className="py-1.5 text-right text-gray-400 font-mono">{s.n_val}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {/* Per-state lift bar chart (hybrid vs Row A on 2024 holdout, per state) */}
        <div className="bg-white rounded-xl shadow-sm p-5">
          <h2 className="text-base font-semibold text-gray-900 mb-1">Hybrid Predictions vs Actual — 2024</h2>
          <p className="text-xs text-gray-400 mb-5">State-mean predicted vs USDA NASS final estimate · bu/acre</p>
          <div className="space-y-3">
            {forecasts.sort((a, b) => b.predicted - a.predicted).map((f) => {
              const color = STATE_COLORS[f.state];
              const maxVal = 230;
              const predPct = (f.predicted / maxVal) * 100;
              const actualPct = ((f.usda2024 || 0) / maxVal) * 100;
              const delta = f.delta;
              return (
                <div key={f.state}>
                  <div className="flex items-center justify-between mb-1 text-xs">
                    <span className="font-semibold text-gray-700">{f.state}</span>
                    <span className={`font-mono font-bold ${delta >= 0 ? "text-green-600" : "text-red-500"}`}>
                      {delta >= 0 ? "+" : ""}{delta} bu/ac vs actual
                    </span>
                  </div>
                  <div className="flex gap-1.5 items-center">
                    <div className="flex-1 h-4 bg-gray-100 rounded-full overflow-hidden relative">
                      <div className="h-full rounded-full" style={{ width: `${predPct}%`, background: color, opacity: 0.85 }} />
                      <span className="absolute right-2 top-0 bottom-0 flex items-center text-[10px] font-bold text-gray-600">
                        {f.predicted}
                      </span>
                    </div>
                  </div>
                  <div className="flex gap-1.5 items-center mt-0.5">
                    <div className="flex-1 h-2 bg-gray-100 rounded-full overflow-hidden relative">
                      <div className="h-full rounded-full bg-gray-300" style={{ width: `${actualPct}%` }} />
                    </div>
                  </div>
                  <div className="flex justify-between text-[9px] text-gray-400 mt-0.5 px-0.5">
                    <span>Hybrid prediction ({f.model})</span>
                    <span>USDA 2024: {f.usda2024 || "—"}</span>
                  </div>
                </div>
              );
            })}
          </div>
          <div className="flex gap-4 mt-4 text-[10px] text-gray-400">
            <div className="flex items-center gap-1.5">
              <div className="w-3 h-2 rounded bg-violet-700 opacity-85" /> Hybrid prediction
            </div>
            <div className="flex items-center gap-1.5">
              <div className="w-3 h-2 rounded bg-gray-300" /> USDA 2024 Actual
            </div>
          </div>
        </div>

        {/* County-level predictions table */}
        <HybridPredictionsTable />

        {/* Methodology notes */}
        <div className="bg-white rounded-xl shadow-sm p-5">
          <h2 className="text-base font-semibold text-gray-900 mb-1">How the Hybrid Model Works</h2>
          <p className="text-xs text-gray-400 mb-4">A frozen-feature-extractor pipeline with per-state routing</p>
          <ol className="space-y-2.5 text-xs text-gray-600 list-decimal pl-5">
            <li>
              <span className="font-semibold text-gray-800">CDL corn masks</span> — annual binary corn rasters
              (5 states × 12 years, 2013–2024) sourced from USDA CropScape and reprojected to EPSG:5070 / 30 m.
              Annual masks avoid corn-soy rotation contamination.
            </li>
            <li>
              <span className="font-semibold text-gray-800">HLS chips on /mnt/d/</span> — 43,724 corn-richest
              224×224 chips extracted from cap=48 cleanest cloud-cover granules per (state, year, phase).
              Stored on a 1.9 TB external SSD; ~1.4 TB cumulative download.
            </li>
            <li>
              <span className="font-semibold text-gray-800">Prithvi-EO-2.0-300M-TL frozen embedding</span> — 1024-D
              mean-pooled feature vector per (county, year, forecast_date), 14,560 rows total.
            </li>
            <li>
              <span className="font-semibold text-gray-800">Ridge linear probe</span> — α=10.0, fit on
              chip-bearing 2013–2022 rows. Compresses the 1024-D embedding into a single yield-prediction scalar
              that XGBoost consumes alongside engineered features. <em>Every Prithvi dim contributes via the linear weights.</em>
            </li>
            <li>
              <span className="font-semibold text-gray-800">Per-state routing</span> — at predict time, route by
              <code className="px-1 py-0.5 mx-1 bg-violet-50 text-violet-700 rounded">state_alpha</code>:
              CO &amp; IA → Row B (engineered + Ridge probe); MO, NE, WI → Row A (engineered only).
              Selected from the cap=48 ablation breakdown — Prithvi adds noise where corn fraction is uniform across years.
            </li>
            <li>
              <span className="font-semibold text-gray-800">Gate result</span> — hybrid val 2023 EOS RMSE
              {" "}<span className="font-mono text-violet-700">{dataStats?.modelEOSRMSE.toFixed(2)}</span>, vs canonical Row A
              {" "}<span className="font-mono">19.95</span> = <span className="font-bold text-violet-700">+{dataStats?.liftVsCanonical.toFixed(2)}%</span> lift.
              Threshold +5%; <span className="font-bold text-violet-700">{dataStats?.gateVerdict}</span>.
            </li>
          </ol>
        </div>

        <footer className="text-center text-[10px] text-gray-400 pb-8">
          Aurum · Phase 2-D.1.e · Hybrid bundle at <code>models/forecast_d1_hybrid/</code> · 2024 holdout · Generated by{" "}
          <code>scripts/gen_hybrid_results.py</code>
        </footer>
    </main>
  );
}