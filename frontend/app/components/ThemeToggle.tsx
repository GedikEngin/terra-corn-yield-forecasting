"use client";

import { useEffect, useState } from "react";

type Mode = "light" | "dark";

export default function ThemeToggle() {
  // null on SSR so we render a non-active state until the client picks up
  // whatever the pre-paint script in layout.tsx already applied.
  const [mode, setMode] = useState<Mode | null>(null);

  useEffect(() => {
    const cur = (document.documentElement.getAttribute("data-theme") as Mode) || "light";
    setMode(cur);
  }, []);

  function set(next: Mode) {
    document.documentElement.setAttribute("data-theme", next);
    try { localStorage.setItem("theme", next); } catch {}
    setMode(next);
  }

  const isLight = mode === "light";
  const isDark  = mode === "dark";

  // Match the static site: pill, two icon buttons, active half filled with
  // the current accent. Uses CSS variables that flip with the theme so it
  // looks right on both backgrounds.
  return (
    <div
      role="group"
      aria-label="Theme"
      className="inline-flex items-center p-[3px] rounded-full border"
      style={{
        background: "var(--card)",
        borderColor: "var(--border)",
      }}
    >
      <button
        type="button"
        aria-label="Light mode"
        title="Light mode"
        onClick={() => set("light")}
        className="w-[26px] h-[22px] inline-flex items-center justify-center rounded-full transition-colors"
        style={{
          background: isLight ? "var(--primary)" : "transparent",
          color: isLight ? "var(--primary-foreground)" : "var(--muted-foreground)",
        }}
      >
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
          <circle cx="12" cy="12" r="4" />
          <path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M4.93 19.07l1.41-1.41M17.66 6.34l1.41-1.41" />
        </svg>
      </button>
      <button
        type="button"
        aria-label="Dark mode"
        title="Dark mode"
        onClick={() => set("dark")}
        className="w-[26px] h-[22px] inline-flex items-center justify-center rounded-full transition-colors"
        style={{
          background: isDark ? "var(--primary)" : "transparent",
          color: isDark ? "var(--primary-foreground)" : "var(--muted-foreground)",
        }}
      >
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
          <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z" />
        </svg>
      </button>
    </div>
  );
}
