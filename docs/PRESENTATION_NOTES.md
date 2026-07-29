# NASA Presentation — Speaker Notes
*Corn Yield Forecasting with Prithvi-EO-2.0 + HLS*
*USDA Hackathon 2026 April — v2 pipeline*

> **Format:** ~8 slides, ~10 minutes including questions. Each slide below has a
> headline (use as the slide title) and bullet-form speaker notes (what to say,
> not what to put on the slide). Numbers are pulled from
> `docs/PHASE2_DECISIONS_LOG.md` and `docs/PHASE2_CURRENT_STATE.md` as of
> 2026-04-28, Phase 2-D.1.e closure. Live frontend is at
> `http://localhost:3000/updated-forecast` after `./launch.sh`.

---

## Slide 1 — TL;DR

**Headline:** A county-level corn-yield forecasting pipeline for 5 US states, 4 in-season
forecast dates, with an analog-derived uncertainty cone — Phase D.1 gate **PASSED** using
Prithvi-EO-2.0-300M-TL as a frozen feature extractor over NASA HLS imagery.

**Say:**
- The project is built against the CSU Geospatial AI Crop Yield Forecasting brief.
  Five corn states (IA, CO, WI, MO, NE), 2005–2024, forecast dates locked at Aug 1 /
  Sep 1 / Oct 1 / end-of-season.
- The brief names **Prithvi** as the foundation model. We integrated it as a frozen
  feature extractor over HLS L30/S30 chips, masked to per-pixel corn using annual CDL.
- Headline number: **hybrid model 18.65 bu/acre EOS RMSE on val 2023, +6.50% over the
  engineered-only baseline** (gate threshold was +5%).
- The system is end-to-end live: FastAPI backend + Next.js Aurum frontend, runnable
  with one command. The 2024 holdout dashboard at `/updated-forecast` shows the
  per-state hybrid predictions against actual NASS reports.

---

## Slide 2 — The Problem & Why It's Hard

**Headline:** State-level yield reports lag the growing season by weeks. The brief asks
for in-season county forecasts with calibrated uncertainty.

**Say:**
- USDA NASS publishes the authoritative state corn-yield numbers post-harvest, plus
  in-season WAOB/WASDE estimates. We're targeting forecasts **4–8 weeks earlier**
  than the official cadence, at **county granularity**, with an honest uncertainty
  band — not just a number.
- Core difficulty: at August 1, the corn crop is mid-grain-fill. Weather between then
  and harvest can swing yield 10–15%. The model needs to encode (a) what *has*
  happened, (b) what *typically* happens given conditions like this, and (c) the
  spread of plausible outcomes.
- Brief defines "cone of uncertainty" explicitly as **analog-year retrieval** —
  pulling historical seasons whose trajectory through the same forecast date
  resembled the current season, and reporting the percentile band over their
  observed final yields. Not quantile regression, not Bayesian intervals.
  Interpretability is the deliverable, not a side effect.

---

## Slide 3 — Architecture: Three Deliberately-Separated Pillars

**Headline:** Measurement, Forecast, Narrative — each independently auditable.

**Say:**
- **Pillar 1 — Measurement.** Six independent data sources, each behind a separate
  `*_pull.py` (raw acquisition) / `*_features.py` (engineering) split. Results join
  on `(GEOID, year, forecast_date)` into a 25,872-row master table.
- **Pillar 2 — Forecast.** Two side-by-side outputs:
  - **Point estimate** — XGBoost gradient-boosted trees, one per forecast date.
  - **Uncertainty cone** — K-NN over a standardized retrieval embedding, percentile
    band over the analog yields. Same training data, but two different views.
- **Pillar 3 — Narrative.** Claude Haiku 4.5 with four tools — `get_forecast_summary`,
  `get_analog_years`, `get_drivers`, `compare_to_history`. The LLM **presents**
  measured outputs and cites analog years; it never invents a number.
- **Why this matters:** when something looks wrong, we can localize the blame.
  A bad point estimate doesn't poison the cone. A bad narrative doesn't poison the
  numbers. Three separable failure surfaces.

---

## Slide 4 — Data Ingredients (NASA assets bolded)

**Headline:** Six tabular sources + one foundation model. 25,872 × 48 master table at
98.1% coverage.

**Say:**
- **NASA HLS L30/S30** — the imagery layer Prithvi was pretrained on. Pulled
  via earthaccess + CMR; granule-level cloud filter at 70%; cap=48 granules per
  (state, year, phase) window. **43,724 positive chips, ~1.4 TB total bandwidth,
  covering 95% of (GEOID, year, forecast_date) triples** in the D.1 window.
- **NASA MODIS NDVI** (MOD13Q1) — corn-masked via CDL inside Earth Engine. Currently
  retained as a feature for the analog-retrieval cone but **stripped from the
  XGBoost regressor** after SHAP showed it leaking late-season info into August
  forecasts (more on this in Slide 7).
- **NASA / IBM Prithvi-EO-2.0-300M-TL** — frozen feature extractor, mean-pooled
  to a 1024-D embedding per (GEOID, year, forecast_date). TL variant = temporal +
  location embeddings, which we feed lat/lon + acquisition date into.
- **USDA NASS QuickStats** — corn-for-grain yields, 6,837 county-year rows.
- **USDA NRCS gSSURGO** — Valu1 table aggregated to county (NCCPI3-corn, AWS,
  SOC, root-zone, droughty index).
- **gridMET** — daily weather, derived GDD F50/C86, EDD hours >86/90°F (single-sine
  integral), VPD by phenology phase, cumulative precip, dry-spell, solar radiation.
- **US Drought Monitor (USDM)** — weekly state-level severity percentages, broadcast
  to GEOIDs at feature time.
- **USDA CDL** — 60 annual binary corn masks (5 states × 2013–2024) for HLS chip
  masking. Annual masks chosen specifically to avoid corn-soy rotation contamination.

---

## Slide 5 — The Cone of Uncertainty: Analog-Year Retrieval

**Headline:** A K-NN search over standardized weather + soil + drought features
returns the 5 most-similar historical (county, year) pairs. The cone is the
percentile band over their observed yields.

**Say:**
- The retrieval embedding is a small, hand-curated set:
  `[gdd_cum_f50_c86, prcp_cum_mm, d2plus, ndvi_gs_mean_to_date, irrigated_share,
  aws0_100]`. Standardized z-scores over the training window.
- For a query at `(GEOID, 2025, Sep 1)`, we find K=5 historical
  `(GEOID_h, year_h, Sep 1)` rows in the same county, exclude year 2025 entirely
  to prevent leakage, and report the (10th, 50th, 90th) percentile of those 5
  observed final yields as the cone.
- **Phase B gate result:** 80% cone coverage on 2023+2024 backtest landed in the
  [70%, 90%] target band. The cone is honestly calibrated — neither absurdly wide
  nor falsely confident.
- **Why this works as a story:** the cone is *traceable*. We can point at the
  actual three or four prior years driving the current band. The Claude agent
  names them in the narrative. That's much more defensible to a stakeholder than
  a credible interval from a black box.

---

## Slide 6 — Prithvi-EO-2.0 Integration & Headline Result

**Headline:** Frozen 300M Prithvi + Ridge linear probe + per-state hybrid routing →
**+6.50% RMSE lift, gate PASS**. Prithvi helps in IA and CO; the engineered baseline
wins in MO, NE, WI.

**Say:**
- **What we did:**
  - 224×224 corn-richest chip per (county, granule); T=3 phenology chips
    (vegetative / silking / grain-fill) per `(GEOID, year, forecast_date)`.
  - Pass through Prithvi-EO-2.0-300M-TL encoder, mean-pool over patches and time
    → one 1024-D embedding per query.
  - **Ridge regression with α=10** over all 1024 dims produces a single scalar
    `ridge_pred`. This is the foundation-model **linear probe** pattern — the
    field-standard way to evaluate frozen embeddings.
  - XGBoost regressor consumes the 35 engineered features + 4 QC columns
    + `ridge_pred`. One model per forecast date.
- **The journey** — three things we tried, in order:
  | Approach | EOS RMSE | Lift vs baseline | Verdict |
  |---|---:|---:|---|
  | Engineered-only (Row A) | 19.95 | — | baseline |
  | Raw 1024-D Prithvi → XGB | 19.92 | +0.15% | FAIL — trees can't soft-attend over 1024 dims |
  | PCA-32 → XGB | 20.39 | −2.21% | FAIL |
  | Ridge probe → XGB | 19.42 | +2.67% | best single model, below +5% gate |
  | **Hybrid (per-state routing)** | **18.65** | **+6.50%** | **PASS** |
- **Per-state breakdown** is the key finding: Prithvi *helps* in Iowa (+8.1%) and
  Colorado (+3.0%), *hurts* in Nebraska (−6.4%), Missouri (−4.3%), Wisconsin (−7.9%).
  Mechanical routing: `{IA, CO} → Prithvi-aware Row B`; `{MO, NE, WI} → engineered`.
- **Why per-state:** Nebraska's corn fraction is uniform 14–16% across all years,
  so the Prithvi embedding doesn't differentiate years and the regressor learns
  noise. Wisconsin's "corn" pixels include silage (CDL class 1 doesn't separate
  silage from grain) while the target is grain only. The hybrid is honest about
  where the foundation model adds value and where it doesn't.

---

## Slide 7 — What We Learned: Methodology Honesty

**Headline:** Three findings worth sharing — caught by instrumentation, not luck.

**Say:**
- **The NDVI leakage discovery.** First Phase C bundle showed +60% lift on val.
  SHAP attribution revealed `ndvi_peak` (peak growing-season NDVI) dominating
  predictions across all four forecast dates — including August 1, where peak
  NDVI hadn't physically happened yet. We had documented the caveat in the data
  dictionary, but the model exploited it anyway. **Lesson: written caveats are
  necessary but not sufficient. Pair them with SHAP-on-first-bundle as a
  hard checkpoint.** All 5 MODIS NDVI columns were stripped from the regressor;
  +46.7% lift after stripping is the honest number we report.
- **Effective dimensionality of frozen Prithvi.** First PC of the 1024-D mean-pool
  embedding captures 55% of variance. PCA-32 preserves 95.4%, PCA-64 preserves
  97.4%. The frozen 300M-TL representation has lower effective dimensionality than
  the nominal 1024 implies — consistent with the foundation-model literature on
  linear-probe collapse. **Implication for NASA:** mean-pooling discards a lot
  of what Prithvi knows. If we revisit this for D.2 (fine-tune), the gains
  probably live in the spatial-attention pooling, not in adding more engineered
  features alongside.
- **HLS pull engineering reality.** A silent `earthaccess.download()` stall on
  one of four parallel shards consumed 6.5 hours of wall time before manual
  intervention. The download loop had no timeout. **Fix:** wrap downloads in a
  90-second per-granule watchdog. ~5 lines. Documented as a carry-forward for
  any future scaled HLS pull.

---

## Slide 8 — Status & What's Next

**Headline:** Phases A–D.1 shipped. Phases E (backend endpoints), F (agent narration),
G (holdout evaluation + ablation) are the remaining critical path.

**Say:**
- **Shipped:**
  - Phase A — 6 data pipelines → master table (25,872 × 48, 98.1% coverage)
  - Phase B — analog-retrieval cone, calibrated within target band
  - Phase C — XGBoost regressors, +46.7% lift at EOS
  - Phase D.1.a — 60 annual CDL corn masks (5 states × 12 years)
  - Phase D.1.b–d — HLS pull + Prithvi inference (43,724 chips, 95% coverage)
  - Phase D.1.e — Hybrid model gate PASS at +6.50%
  - Frontend Aurum app (Next.js) — `/predictions` (engineered model) and
    `/updated-forecast` (hybrid D.1 model) pages live
- **Remaining critical path:**
  - **Phase E** — `/forecast/{state}` REST endpoint exposing
    `{point, cone, analog_years, top_drivers}` as JSON; wire to
    `HybridD1Bundle.predict_state_aggregated()` (which still needs writing —
    `forecast/aggregate.py` exists but consumes a single bundle, not the
    hybrid routing rule).
  - **Phase F** — Claude Haiku agent tools for forecast narration. v1's agent
    infrastructure (`agent/base.py`, `agent/claude.py`) carries over; only new
    tool schemas need to be added.
  - **Phase G** — Holdout evaluation on 2024 (never seen during training).
    Final ablation table. The 2023 val number is the *gate* metric; the 2024
    number is the *production evidence*.
- **Stretch goal — Phase D.2:** Prithvi end-to-end fine-tune with a regression
  head. Not unlocked by D.1.e because the gate already passed via frozen-extractor
  + routing. Open question whether the gains there would live in attention
  pooling rather than fine-tuning the whole encoder.
- **One known limitation to disclose:** Wisconsin chips encode silage signal
  mixed with grain signal because CDL class 1 doesn't disambiguate. Fix would
  require re-pulling with a mask that excludes CDL class 24 (Corn for Silage),
  ~30 GB additional pull. Out of scope for D.1 closure; candidate for a
  targeted top-up if WI accuracy becomes a stakeholder concern.

---

## Slide 9 (optional / Q&A backstop) — Repo Pointer

**Headline:** Everything is in `~/dev/USDAhackathon2026April/`. One command to launch.

**Say:**
- `./launch.sh` brings up both services:
  - FastAPI backend at `:8000` (v1 land-use UI + future `/forecast/*` endpoints)
  - Next.js Aurum frontend at `:3000` (`/predictions` engineered model,
    `/updated-forecast` hybrid D.1 model)
- Documentation source-of-truth order: `PHASE2_PROJECT_PLAN.md` (vision) →
  `PHASE2_PHASE_PLAN.md` (phase breakdown with go/no-go gates) →
  `PHASE2_DECISIONS_LOG.md` (append-only chronological record — the actual
  source of truth) → `PHASE2_CURRENT_STATE.md` (what's in the repo right now).
- When the docs and the decisions log disagree, the decisions log wins.

---

## Anticipated questions

- **"Why frozen Prithvi and not fine-tuned?"** — Frozen + linear probe is the
  field-standard way to evaluate what a foundation model brings to a downstream
  task without confounding it with extra training data. Once we knew where it
  helped (IA, CO) and where it didn't (NE, MO, WI), spending compute on
  fine-tuning would have been premature. Phase D.2 is on the table specifically
  for the states where the frozen embedding leaves signal on the table.
- **"How would you scale this to all corn-producing counties / CONUS?"** — The
  per-source pull scripts are county-keyed and parameterized on state list; the
  bottleneck is HLS bandwidth (extrapolating cap=48: ~6 TB for CONUS corn belt
  at the current scope). The HLS pipeline has a process-and-delete granule loop
  so steady-state disk is bounded under 5 GB regardless of pull size — that
  part scales cleanly.
- **"Why not use Prithvi-EO-2.0-600M-TL?"** — 6× the compute for ~2–3% expected
  lift on GEO-bench. Wouldn't fit comfortably in the 12 GB VRAM we have on the
  laptop variant of the 5070 Ti. Kept as a fallback; one-line
  `BACKBONE_REGISTRY.build(...)` swap if needed.
- **"Why XGBoost instead of a deep tabular model?"** — Tabular data with
  ~25k rows and ~40 features is XGBoost's sweet spot. The win-criterion is
  RMSE on a small holdout, not benchmark novelty. A TabPFN or deep tabular
  model would be defensible but doesn't move the bottleneck — the bottleneck is
  remote-sensing feature quality, which is what D.1 addressed.
- **"What's the API budget?"** — v1 spent ~$0.25 of a $10 cap. v2 narrative
  spend will be similar (~$0.02 per Haiku-narrated forecast). Compute for HLS
  download and Prithvi inference is local, outside the API budget.
