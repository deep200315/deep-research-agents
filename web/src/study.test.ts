import { describe, expect, it } from "vitest";
import { deltaDomain, outcome, pivotScores, sliceRows } from "./study.ts";
import { questions, scores, studyReport } from "./testing/fixtures.ts";

describe("slice rows", () => {
  it("joins arms to comparisons in slice order and skips slices with no data", () => {
    const rows = sliceRows(studyReport);
    expect(rows.map((r) => r.slice)).toEqual(["all", "independent", "strong"]);
    const all = rows[0];
    expect([all?.single?.accuracy, all?.multi?.accuracy, all?.comparison?.accuracy_delta]).toEqual([0.5, 0.7, 0.2]);
  });
});

describe("delta axis", () => {
  it("is symmetric, fits every interval and rounds up to 10 points", () => {
    expect(deltaDomain(studyReport.comparisons.map((c) => c.accuracy_delta_ci))).toBe(0.7);
    expect(deltaDomain([{ low: -0.02, high: 0.03 }])).toBe(0.1);
    expect(deltaDomain([{ low: -0.2, high: 0.2 }])).toBe(0.2);
    expect(deltaDomain([{ low: -1.4, high: 0 }])).toBe(1);
    expect(deltaDomain([])).toBe(0.1);
  });
});

describe("per-question scores", () => {
  it("pivots to one row per question with both arms, joined to the question text", () => {
    const rows = pivotScores(scores, questions);
    expect(rows.map((r) => [r.questionId, r.single?.judge.label ?? null, r.multi?.judge.label ?? null])).toEqual([
      ["q001", "incorrect", "correct"],
      ["q002", "correct", "incorrect"],
      ["q003", "correct", null],
    ]);
    expect(rows[0]?.question).toBe("Compare the KYC update periods for each risk category.");
    expect(rows[1]?.question).toBeNull();
  });

  it("filters by dependency", () => {
    expect(pivotScores(scores, questions, "strong").map((r) => r.questionId)).toEqual(["q002"]);
    expect(pivotScores(scores, questions, "partial").map((r) => r.questionId)).toEqual(["q003"]);
  });

  it("names the paired winner", () => {
    expect(pivotScores(scores).map(outcome)).toEqual(["multi", "single", null]);
  });
});
