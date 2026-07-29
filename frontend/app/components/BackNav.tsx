"use client";

import { useEffect, useState } from "react";

const DEFAULT_BACK = "http://localhost:8000/ui";

function resolveBackBase(): string {
  if (typeof window === "undefined") return DEFAULT_BACK;
  const params = new URLSearchParams(window.location.search);
  const fromQuery = params.get("back");
  if (fromQuery) {
    try { localStorage.setItem("back_url", fromQuery); } catch {}
    return fromQuery.replace(/\/$/, "");
  }
  try {
    const fromLs = localStorage.getItem("back_url");
    if (fromLs) return fromLs.replace(/\/$/, "");
  } catch {}
  return DEFAULT_BACK;
}

// Two pill buttons that send the user back to the static frontend's
// Land Use and Yield Forecast tabs (sibling to the "Alternate Model"
// tab that brought them here).
export default function BackNav() {
  const [base, setBase] = useState<string | null>(null);
  useEffect(() => { setBase(resolveBackBase()); }, []);

  // Fall back to "#" pre-hydration so the markup matches SSR.
  const landuseHref  = base ? `${base}/#landuse`  : "#";
  const forecastHref = base ? `${base}/#forecast` : "#";

  const cls =
    "hidden sm:inline-flex items-center gap-1.5 text-xs font-semibold " +
    "rounded-full px-3 py-1 border transition-colors";

  return (
    <div className="flex items-center gap-2">
      <a
        href={landuseHref}
        className={`${cls} text-emerald-700 bg-emerald-50 border-emerald-200 hover:bg-emerald-100`}
        title="Back to Land Use & GHG Analysis"
      >
        ← Land Use
      </a>
      <a
        href={forecastHref}
        className={`${cls} text-green-700 bg-green-50 border-green-200 hover:bg-green-100`}
        title="Back to Yield Forecast"
      >
        ← Yield Forecast
      </a>
    </div>
  );
}
