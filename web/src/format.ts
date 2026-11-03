// Display formatting. Every helper returns DASH for a missing value, so tables never show "null" or "NaN".
import type { Interval } from "./api.ts";

export const DASH = "—";
const MINUS = "−";

const missing = (n: number | null | undefined): n is null | undefined => n === null || n === undefined || !Number.isFinite(n);

/** Swap the ASCII hyphen for a typographic minus so signed columns line up. */
const signed = (text: string) => text.replace(/^-/, MINUS);

export function fmtInt(n: number | null | undefined): string {
  if (missing(n)) return DASH;
  return signed(Math.round(n).toLocaleString("en-US"));
}

/** 12_345 -> "12.3k", 1_234_567 -> "1.23M"; below 10k the exact integer. */
export function fmtTokens(n: number | null | undefined): string {
  if (missing(n)) return DASH;
  const abs = Math.abs(n);
  if (abs < 10_000) return fmtInt(n);
  const short = abs < 1_000_000 ? `${(n / 1000).toFixed(1)}k` : `${(n / 1_000_000).toFixed(2)}M`;
  return signed(short.replace(/\.0+(?=[kM])/, ""));
}

/** A 0–1 rate as a percentage: 0.8333 -> "83%" (or "83.3%" with digits = 1). */
export function fmtPct(rate: number | null | undefined, digits = 0): string {
  if (missing(rate)) return DASH;
  return signed(`${(rate * 100).toFixed(digits)}%`);
}

/** A difference of two 0–1 rates in percentage points, always signed: 0.125 -> "+12.5 pts". */
export function fmtPts(delta: number | null | undefined, digits = 1): string {
  if (missing(delta)) return DASH;
  const value = (delta * 100).toFixed(digits);
  if (Number(value) === 0) return `${(0).toFixed(digits)} pts`;
  return delta > 0 ? `+${value} pts` : signed(`${value} pts`);
}

/** An interval of 0–1 rates as percentages: "[71%, 88%]"; signed points when `points` is set. */
export function fmtInterval(ci: Interval | null | undefined, points = false): string {
  if (!ci || missing(ci.low) || missing(ci.high)) return DASH;
  if (points) {
    const p = (x: number) => fmtPts(x).replace(" pts", "");
    return `[${p(ci.low)}, ${p(ci.high)}]`;
  }
  return `[${fmtPct(ci.low)}, ${fmtPct(ci.high)}]`;
}

/** Whether an interval excludes zero, i.e. the difference is distinguishable from no difference. */
export function excludesZero(ci: Interval): boolean {
  return ci.low > 0 || ci.high < 0;
}

/** multi / single ratios: 2.437 -> "2.44×". */
export function fmtRatio(r: number | null | undefined): string {
  if (missing(r)) return DASH;
  const digits = r >= 100 ? 0 : r >= 10 ? 1 : 2;
  return `${r.toFixed(digits)}×`;
}

/** US dollars, with enough decimals for per-answer costs that are fractions of a cent. */
export function fmtUsd(n: number | null | undefined): string {
  if (missing(n)) return DASH;
  if (n === 0) return "$0";
  const digits = n >= 100 ? 0 : n >= 1 ? 2 : n >= 0.01 ? 3 : 4;
  return `$${n.toFixed(digits)}`;
}

/** Seconds: 0.4 -> "400 ms", 12.34 -> "12.3 s", 95 -> "1 m 35 s". */
export function fmtSeconds(s: number | null | undefined): string {
  if (missing(s)) return DASH;
  if (s < 1) return `${Math.round(s * 1000)} ms`;
  if (s < 60) return `${s.toFixed(s < 10 ? 2 : 1)} s`;
  const m = Math.floor(s / 60);
  return `${m} m ${Math.round(s - m * 60)} s`;
}

export function fmtMs(ms: number | null | undefined): string {
  if (missing(ms)) return DASH;
  return ms < 1000 ? `${ms < 10 ? ms.toFixed(1) : Math.round(ms)} ms` : fmtSeconds(ms / 1000);
}

export function fmtBytes(n: number | null | undefined): string {
  if (missing(n)) return DASH;
  if (n < 1024) return `${n} B`;
  const units = ["KB", "MB", "GB"];
  let value = n / 1024;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit += 1;
  }
  return `${value.toFixed(value < 10 ? 1 : 0)} ${units[unit]}`;
}

const dateTime = new Intl.DateTimeFormat("en-GB", {
  day: "numeric",
  month: "short",
  year: "numeric",
  hour: "2-digit",
  minute: "2-digit",
});
const dateOnly = new Intl.DateTimeFormat("en-GB", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });

export function fmtDateTime(iso: string | null | undefined): string {
  if (!iso) return DASH;
  const t = Date.parse(iso);
  return Number.isNaN(t) ? iso : dateTime.format(t);
}

/** A calendar date ("2025-04-01") without shifting it through the local time zone. */
export function fmtDate(isoDate: string | null | undefined): string {
  if (!isoDate) return DASH;
  const t = Date.parse(`${isoDate.slice(0, 10)}T00:00:00Z`);
  return Number.isNaN(t) ? isoDate : dateOnly.format(t);
}

export function shortHash(hash: string, length = 12): string {
  return hash.length > length ? `${hash.slice(0, length)}…` : hash;
}

/** The host of a URL, without "www.", for compact link text. */
export function hostOf(url: string): string {
  try {
    return new URL(url).host.replace(/^www\./, "");
  } catch {
    return url;
  }
}

export function plural(n: number, word: string): string {
  return `${fmtInt(n)} ${word}${n === 1 ? "" : "s"}`;
}
