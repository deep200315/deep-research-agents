// Folds the research event stream into what the screens draw: the plan, one lane per subagent,
// the drafted claims with their citation verdicts, and the final result. Pure, so the live run
// (Ask page) and a stored run (Runs detail) render through the same state.
import type {
  Budget,
  Citation,
  Claim,
  ClaimCheck,
  Mode,
  ResearchEvent,
  ResearchPlan,
  ResearchResult,
  SubagentReport,
  ToolCalled,
} from "./api.ts";
import { plural } from "./format.ts";

export type Phase = "idle" | "connecting" | "planning" | "researching" | "checking" | "finished" | "failed";

export type LaneStatus = "planned" | "running" | "done" | "failed";

export interface Lane {
  /** unique per lane: the same subtask id can come back in a later planning round */
  key: string;
  /** "single" or a subtask id such as "s2" */
  agent: string;
  round: number | null;
  objective: string;
  queries: string[];
  status: LaneStatus;
  calls: ToolCalled[];
  report: SubagentReport | null;
}

export interface LiveState {
  phase: Phase;
  runId: string | null;
  question: string;
  mode: Mode | null;
  budget: Budget | null;
  /** seconds since the run started, from the latest event */
  t: number;
  plans: ResearchPlan[];
  lanes: Lane[];
  leadCalls: ToolCalled[];
  citationCalls: ToolCalled[];
  draft: Claim[];
  checks: ClaimCheck[];
  /** claims the citation agent checked that were not in the draft (kept so nothing is hidden) */
  extraClaims: Claim[];
  result: ResearchResult | null;
  error: string | null;
}

export type LiveAction =
  | { type: "start"; question: string; mode: Mode }
  | { type: "event"; event: ResearchEvent }
  | { type: "connection_error"; message: string }
  | { type: "stop" };

export const initialLive: LiveState = {
  phase: "idle",
  runId: null,
  question: "",
  mode: null,
  budget: null,
  t: 0,
  plans: [],
  lanes: [],
  leadCalls: [],
  citationCalls: [],
  draft: [],
  checks: [],
  extraClaims: [],
  result: null,
  error: null,
};

const isActive = (phase: Phase) => phase !== "idle" && phase !== "finished" && phase !== "failed";

export function isRunning(state: LiveState): boolean {
  return isActive(state.phase);
}

/** The newest lane for an agent: tool calls and reports name the subtask id but not the round. */
function lastLaneIndex(lanes: Lane[], agent: string): number {
  for (let i = lanes.length - 1; i >= 0; i -= 1) if (lanes[i]?.agent === agent) return i;
  return -1;
}

function newLane(agent: string, round: number | null, objective: string, queries: string[], status: LaneStatus): Lane {
  return { key: `${round ?? 0}:${agent}`, agent, round, objective, queries, status, calls: [], report: null };
}

function updateLane(lanes: Lane[], index: number, patch: (lane: Lane) => Lane): Lane[] {
  return lanes.map((lane, i) => (i === index ? patch(lane) : lane));
}

function applyEvent(state: LiveState, event: ResearchEvent): LiveState {
  const s: LiveState = { ...state, runId: event.run_id, t: Math.max(state.t, event.t) };
  switch (event.kind) {
    case "run_started":
      return {
        ...s,
        phase: event.mode === "multi" ? "planning" : "researching",
        question: event.question,
        mode: event.mode,
        budget: event.budget,
      };
    case "plan": {
      const { plan } = event;
      const lanes = [...s.lanes];
      for (const sub of plan.subtasks) {
        if (!lanes.some((l) => l.agent === sub.id && l.round === plan.round)) {
          lanes.push(newLane(sub.id, plan.round, sub.objective, sub.queries, "planned"));
        }
      }
      return { ...s, phase: "researching", plans: [...s.plans, plan], lanes };
    }
    case "subagent_started": {
      const { subtask, round } = event;
      const i = s.lanes.findIndex((l) => l.agent === subtask.id && l.round === round);
      const lanes =
        i === -1
          ? [...s.lanes, newLane(subtask.id, round, subtask.objective, subtask.queries, "running")]
          : updateLane(s.lanes, i, (l) => ({ ...l, objective: subtask.objective, queries: subtask.queries, status: "running" }));
      return { ...s, phase: "researching", lanes };
    }
    case "tool_call": {
      if (event.agent === "lead") return { ...s, leadCalls: [...s.leadCalls, event] };
      if (event.agent === "citation") return { ...s, citationCalls: [...s.citationCalls, event] };
      const i = lastLaneIndex(s.lanes, event.agent);
      if (i === -1) {
        const objective = event.agent === "single" ? s.question : "";
        const lane = newLane(event.agent, null, objective, [], "running");
        return { ...s, lanes: [...s.lanes, { ...lane, calls: [event] }] };
      }
      return { ...s, lanes: updateLane(s.lanes, i, (l) => ({ ...l, calls: [...l.calls, event] })) };
    }
    case "subagent_finished": {
      const { report } = event;
      const status: LaneStatus = report.error ? "failed" : "done";
      const i = lastLaneIndex(s.lanes, report.subtask_id);
      const lanes =
        i === -1
          ? [...s.lanes, { ...newLane(report.subtask_id, null, report.objective, [], status), report }]
          : updateLane(s.lanes, i, (l) => ({ ...l, status, report }));
      return { ...s, lanes };
    }
    case "answer_drafted":
      return { ...s, phase: "checking", draft: event.claims };
    case "claim_checked": {
      const inDraft = s.draft.some((c) => c.id === event.claim.id);
      const known = inDraft || s.extraClaims.some((c) => c.id === event.claim.id);
      return {
        ...s,
        phase: "checking",
        checks: [...s.checks.filter((c) => c.claim_id !== event.check.claim_id), event.check],
        extraClaims: known ? s.extraClaims : [...s.extraClaims, event.claim],
      };
    }
    case "run_finished": {
      const { result } = event;
      const lanes = s.lanes.map((l) => (l.status === "running" || l.status === "planned" ? { ...l, status: "done" as const } : l));
      return {
        ...s,
        phase: "finished",
        lanes,
        result,
        question: result.question,
        mode: result.mode,
        budget: result.budget,
        error: result.error,
      };
    }
    case "run_failed": {
      const lanes = s.lanes.map((l) => (l.status === "running" ? { ...l, status: "failed" as const } : l));
      return { ...s, phase: "failed", lanes, error: event.error };
    }
  }
}

export function liveReducer(state: LiveState, action: LiveAction): LiveState {
  switch (action.type) {
    case "start":
      return { ...initialLive, phase: "connecting", question: action.question, mode: action.mode };
    case "event":
      return applyEvent(state, action.event);
    case "connection_error":
      return isActive(state.phase) ? { ...state, phase: "failed", error: action.message } : state;
    case "stop":
      return isActive(state.phase) ? { ...state, phase: "failed", error: "Stopped before the run finished." } : state;
  }
}

/** Rebuild the live state of a stored run from its saved events. */
export function foldEvents(events: readonly ResearchEvent[]): LiveState {
  return events.reduce(applyEvent, initialLive);
}

/** A stored run: the state rebuilt from its saved events, with the saved result filling in whatever the events lack. */
export function storedRunState(result: ResearchResult, events: readonly ResearchEvent[]): LiveState {
  const s = foldEvents(events);
  const lanes =
    s.lanes.length > 0
      ? s.lanes
      : result.reports.map((report) => ({
          ...newLane(report.subtask_id, null, report.objective, [], report.error ? "failed" : "done"),
          report,
        }));
  return {
    ...s,
    phase: result.error ? "failed" : "finished",
    runId: result.run_id,
    question: result.question,
    mode: result.mode,
    budget: result.budget,
    t: Math.max(s.t, result.latency_s),
    plans: s.plans.length > 0 ? s.plans : result.plans,
    lanes,
    draft: s.draft.length > 0 ? s.draft : result.draft_claims,
    checks: s.checks.length > 0 ? s.checks : result.checks,
    result,
    error: result.error ?? s.error,
  };
}

export interface ClaimRow {
  claim: Claim;
  check: ClaimCheck | null;
  /** unsupported claims are dropped from the rendered answer */
  dropped: boolean;
}

/** Drafted claims in order (plus any checked claim missing from the draft), each with its verdict if it has one yet. */
export function claimRows(draft: readonly Claim[], extra: readonly Claim[], checks: readonly ClaimCheck[]): ClaimRow[] {
  const byClaim = new Map(checks.map((c) => [c.claim_id, c]));
  return [...draft, ...extra].map((claim) => {
    const check = byClaim.get(claim.id) ?? null;
    return { claim, check, dropped: check?.verdict === "unsupported" };
  });
}

export interface NumberedSource {
  n: number;
  citation: Citation;
}

export interface NumberedClaim {
  claim: Claim;
  refs: number[];
}

/**
 * Number the cited chunks in order of first use, the same way the server renders `ResearchResult.answer`,
 * so "[2]" in the text and source 2 in the list always agree.
 */
export function numberCitations(claims: readonly Claim[]): { claims: NumberedClaim[]; sources: NumberedSource[] } {
  const numbers = new Map<string, number>();
  const sources: NumberedSource[] = [];
  const numbered = claims.map((claim) => {
    const refs: number[] = [];
    for (const citation of claim.citations) {
      let n = numbers.get(citation.chunk_id);
      if (n === undefined) {
        n = numbers.size + 1;
        numbers.set(citation.chunk_id, n);
        sources.push({ n, citation });
      } else if (!sources[n - 1]?.citation.quote && citation.quote) {
        sources[n - 1] = { n, citation };
      }
      if (!refs.includes(n)) refs.push(n);
    }
    return { claim, refs };
  });
  return { claims: numbered, sources };
}

/** One line per event for the timeline. */
export function describeEvent(event: ResearchEvent): string {
  switch (event.kind) {
    case "run_started":
      return `${event.mode === "multi" ? "Multi-agent" : "Single-agent"} run started`;
    case "plan":
      return `Plan round ${event.plan.round}: ${plural(event.plan.subtasks.length, "subtask")}`;
    case "subagent_started":
      return `${event.subtask.id} started: ${event.subtask.objective}`;
    case "tool_call":
      return `${event.agent} · ${event.tool}("${event.query}") → ${plural(event.hits, "hit")}`;
    case "subagent_finished":
      return event.report.error
        ? `${event.report.subtask_id} failed: ${event.report.error}`
        : `${event.report.subtask_id} finished with ${plural(event.report.claims.length, "claim")}`;
    case "answer_drafted":
      return `Answer drafted: ${plural(event.claims.length, "claim")}`;
    case "claim_checked":
      return `${event.check.claim_id} ${event.check.verdict}`;
    case "run_finished":
      return `Run finished: ${plural(event.result.claims.length, "claim")} kept`;
    case "run_failed":
      return `Run failed: ${event.error}`;
  }
}
