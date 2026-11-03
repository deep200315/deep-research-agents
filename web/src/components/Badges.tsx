import type { JudgeLabel, Mode, Verdict } from "../api.ts";
import type { LaneStatus } from "../live.ts";

export function FakeBadge({ title = "Answers come from the deterministic fake model, not a real one" }: { title?: string }) {
  return (
    <span className="badge badge-fake" title={title}>
      fake model
    </span>
  );
}

export function ModeBadge({ mode }: { mode: Mode }) {
  return <span className={`badge badge-mode-${mode}`}>{mode === "multi" ? "multi-agent" : "single agent"}</span>;
}

export function VerdictBadge({ verdict }: { verdict: Verdict | null }) {
  if (verdict === null) return <span className="badge badge-pending">checking</span>;
  return <span className={`badge badge-${verdict}`}>{verdict}</span>;
}

export function JudgeBadge({ label }: { label: JudgeLabel }) {
  const verdict = label === "correct" ? "supported" : label === "partial" ? "partial" : "unsupported";
  return <span className={`badge badge-${verdict}`}>{label}</span>;
}

export function StatusPill({ status }: { status: LaneStatus }) {
  return (
    <span className={`pill pill-${status}`}>
      <span className="pill-dot" aria-hidden="true" />
      {status}
    </span>
  );
}
