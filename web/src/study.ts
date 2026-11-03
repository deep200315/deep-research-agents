// Shapes a study report for its tables: arms joined to the paired comparison per dependency slice,
// and per-question scores pivoted to one row per question with both arms side by side.
import {
  SLICES,
  type ArmSummary,
  type Comparison,
  type Dependency,
  type Interval,
  type Mode,
  type QuestionScore,
  type Slice,
  type StudyQuestion,
  type StudyReport,
} from "./api.ts";

export interface SliceRow {
  slice: Slice;
  comparison: Comparison | null;
  single: ArmSummary | null;
  multi: ArmSummary | null;
}

/** One row per slice that has data, in the order all, independent, partial, strong. */
export function sliceRows(report: Pick<StudyReport, "arms" | "comparisons">): SliceRow[] {
  const arm = (mode: Mode, slice: Slice) => report.arms.find((a) => a.mode === mode && a.slice === slice) ?? null;
  return SLICES.map((slice) => ({
    slice,
    comparison: report.comparisons.find((c) => c.slice === slice) ?? null,
    single: arm("single", slice),
    multi: arm("multi", slice),
  })).filter((row) => row.comparison || row.single || row.multi);
}

/** A symmetric axis around zero that fits every interval, rounded up to the next 10 points (at least ±10). */
export function deltaDomain(intervals: readonly Interval[]): number {
  const extent = Math.max(0.1, ...intervals.flatMap((ci) => [Math.abs(ci.low), Math.abs(ci.high)]));
  return Math.min(1, Math.ceil(extent * 10 - 1e-9) / 10);
}

export interface QuestionRow {
  questionId: string;
  dependency: Dependency;
  question: string | null;
  single: QuestionScore | null;
  multi: QuestionScore | null;
}

/** One row per question with the single and multi scores side by side, sorted by question id. */
export function pivotScores(
  scores: readonly QuestionScore[],
  questions: readonly StudyQuestion[] = [],
  dependency: Dependency | "all" = "all",
): QuestionRow[] {
  const text = new Map(questions.map((q) => [q.id, q.question]));
  const rows = new Map<string, QuestionRow>();
  for (const score of scores) {
    if (dependency !== "all" && score.dependency !== dependency) continue;
    const row = rows.get(score.question_id) ?? {
      questionId: score.question_id,
      dependency: score.dependency,
      question: text.get(score.question_id) ?? null,
      single: null,
      multi: null,
    };
    row[score.mode] = score;
    rows.set(score.question_id, row);
  }
  return [...rows.values()].sort((a, b) => a.questionId.localeCompare(b.questionId));
}

/** Paired outcome for one question: who got it right. */
export function outcome(row: Pick<QuestionRow, "single" | "multi">): "multi" | "single" | "tie" | null {
  if (!row.single || !row.multi) return null;
  const s = row.single.judge.label === "correct";
  const m = row.multi.judge.label === "correct";
  if (m && !s) return "multi";
  if (s && !m) return "single";
  return "tie";
}
