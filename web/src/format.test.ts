import { describe, expect, it } from "vitest";
import {
  DASH,
  excludesZero,
  fmtBytes,
  fmtDate,
  fmtInt,
  fmtInterval,
  fmtMs,
  fmtPct,
  fmtPts,
  fmtRatio,
  fmtSeconds,
  fmtTokens,
  fmtUsd,
  hostOf,
  plural,
  shortHash,
} from "./format.ts";

describe("number formatting", () => {
  it("shows a dash for missing values", () => {
    for (const fmt of [fmtInt, fmtTokens, fmtPct, fmtPts, fmtRatio, fmtUsd, fmtSeconds, fmtMs, fmtBytes]) {
      expect(fmt(null)).toBe(DASH);
      expect(fmt(Number.NaN)).toBe(DASH);
    }
    expect(fmtInterval(null)).toBe(DASH);
  });

  it("formats integers and tokens", () => {
    expect(fmtInt(12345.4)).toBe("12,345");
    expect(fmtInt(-3)).toBe("−3");
    expect(fmtTokens(9_999)).toBe("9,999");
    expect(fmtTokens(12_345)).toBe("12.3k");
    expect(fmtTokens(1_234_567)).toBe("1.23M");
    expect(fmtTokens(200_000)).toBe("200k");
    expect(fmtTokens(3_000_000)).toBe("3M");
  });

  it("formats rates, deltas and intervals", () => {
    expect(fmtPct(0.8333)).toBe("83%");
    expect(fmtPct(0.8333, 1)).toBe("83.3%");
    expect(fmtPts(0.125)).toBe("+12.5 pts");
    expect(fmtPts(-0.2)).toBe("−20.0 pts");
    expect(fmtPts(0.00001)).toBe("0.0 pts");
    expect(fmtInterval({ low: 0.71, high: 0.884 })).toBe("[71%, 88%]");
    expect(fmtInterval({ low: -0.031, high: 0.185 }, true)).toBe("[−3.1, +18.5]");
  });

  it("knows when an interval excludes zero", () => {
    expect(excludesZero({ low: 0.01, high: 0.3 })).toBe(true);
    expect(excludesZero({ low: -0.3, high: -0.01 })).toBe(true);
    expect(excludesZero({ low: -0.1, high: 0.2 })).toBe(false);
  });

  it("formats ratios and money", () => {
    expect(fmtRatio(2.437)).toBe("2.44×");
    expect(fmtRatio(14.2)).toBe("14.2×");
    expect(fmtRatio(150)).toBe("150×");
    expect(fmtUsd(0)).toBe("$0");
    expect(fmtUsd(0.00042)).toBe("$0.0004");
    expect(fmtUsd(0.0712)).toBe("$0.071");
    expect(fmtUsd(3.5)).toBe("$3.50");
  });

  it("formats durations and sizes", () => {
    expect(fmtSeconds(0.4)).toBe("400 ms");
    expect(fmtSeconds(3.456)).toBe("3.46 s");
    expect(fmtSeconds(12.34)).toBe("12.3 s");
    expect(fmtSeconds(95)).toBe("1 m 35 s");
    expect(fmtMs(4.25)).toBe("4.3 ms");
    expect(fmtMs(250)).toBe("250 ms");
    expect(fmtMs(2500)).toBe("2.50 s");
    expect(fmtBytes(512)).toBe("512 B");
    expect(fmtBytes(1536)).toBe("1.5 KB");
    expect(fmtBytes(25 * 1024 * 1024)).toBe("25 MB");
  });
});

describe("text formatting", () => {
  it("keeps calendar dates on their day", () => {
    expect(fmtDate("2025-04-01")).toBe("1 Apr 2025");
    expect(fmtDate(null)).toBe(DASH);
  });

  it("shortens hashes and URLs", () => {
    expect(shortHash("a".repeat(64))).toBe(`${"a".repeat(12)}…`);
    expect(shortHash("abc")).toBe("abc");
    expect(hostOf("https://www.sebi.gov.in/legal/x.html")).toBe("sebi.gov.in");
    expect(hostOf("not a url")).toBe("not a url");
  });

  it("pluralises", () => {
    expect(plural(1, "claim")).toBe("1 claim");
    expect(plural(0, "claim")).toBe("0 claims");
    expect(plural(1200, "hit")).toBe("1,200 hits");
  });
});
