// Types mirror app.schemas (corpus.py, research.py, study.py, trace.py, api.py) as FastAPI serialises them.
// Rates (accuracy, recall, precision, *_rate) are 0–1; *_s are seconds; *_ms milliseconds; *_usd US dollars.
// Datetimes are ISO 8601 strings, dates are YYYY-MM-DD. Optional Pydantic fields arrive as null, not missing.
import { queryOptions } from "@tanstack/react-query";

// ---- corpus.py

export type Publisher = "rbi" | "sebi" | "other";
export type DocKind =
  | "circular"
  | "master_direction"
  | "master_circular"
  | "regulation"
  | "annual_report"
  | "filing"
  | "other";

export interface DocumentRecord {
  doc_id: string;
  url: string;
  publisher: Publisher;
  kind: DocKind;
  title: string;
  issued_on: string | null;
  reference: string | null;
  fetched_at: string;
  sha256: string;
  bytes: number;
  content_type: string;
  raw_path: string;
  text_path: string;
  text_chars: number;
  /** false for hosts whose terms forbid deep links (RBI): show the URL as plain text */
  link_allowed: boolean;
}

/** how a passage was retrieved; "read" is a direct chunk read rather than a search */
export type HitSource = "vector" | "graph" | "search" | "read";

/** One retrieved passage. Not returned by any endpoint yet; kept so this module mirrors the schemas. */
export interface SearchHit {
  chunk_id: string;
  doc_id: string;
  title: string;
  url: string;
  text: string;
  score: number;
  via: HitSource;
  link_allowed: boolean;
}

export interface CorpusStats {
  documents: number;
  chunks: number;
  bytes: number;
  by_publisher: Partial<Record<Publisher, number>>;
}

// ---- research.py

export type Mode = "single" | "multi";
export type Verdict = "supported" | "partial" | "unsupported";

export interface Budget {
  max_requests: number;
  max_tool_calls: number;
  max_tokens: number;
}

export interface Usage {
  requests: number;
  tool_calls: number;
  input_tokens: number;
  output_tokens: number;
  cost_usd: number;
  /** computed field: input_tokens + output_tokens */
  total_tokens: number;
}

export interface SubTask {
  id: string;
  objective: string;
  queries: string[];
}

export interface ResearchPlan {
  round: number;
  rationale: string;
  subtasks: SubTask[];
}

export interface Citation {
  chunk_id: string;
  doc_id: string;
  title: string;
  url: string;
  /** the supporting span, copied from the chunk text; may be empty */
  quote: string;
  /** false for hosts whose terms forbid deep links (RBI): show the URL as plain text */
  link_allowed: boolean;
}

export interface Claim {
  id: string;
  text: string;
  citations: Citation[];
}

export interface SubagentReport {
  subtask_id: string;
  objective: string;
  summary: string;
  claims: Claim[];
  usage: Usage;
  latency_s: number;
  error: string | null;
}

export interface ClaimCheck {
  claim_id: string;
  verdict: Verdict;
  chunk_ids: string[];
  reason: string;
}

export interface ResearchResult {
  run_id: string;
  question: string;
  mode: Mode;
  model: string;
  fake: boolean;
  trace_id: string | null;
  plans: ResearchPlan[];
  reports: SubagentReport[];
  /** before the citation check */
  draft_claims: Claim[];
  /** kept after the citation check */
  claims: Claim[];
  checks: ClaimCheck[];
  usage: Usage;
  latency_s: number;
  budget: Budget;
  budget_exhausted: boolean;
  started_at: string;
  finished_at: string;
  error: string | null;
  /** computed field: kept claims in order, each followed by its [n] citation markers */
  answer: string;
  /** computed field */
  cited_chunk_ids: string[];
  /** computed field: share of checks that are "supported"; null when nothing was checked */
  supported_rate: number | null;
}

export interface ResearchRequest {
  question: string;
  mode: Mode;
}

export interface ResearchRunSummary {
  run_id: string;
  question: string;
  mode: Mode;
  fake: boolean;
  created_at: string;
  latency_s: number;
  total_tokens: number;
  claims: number;
  supported_rate: number | null;
  error: string | null;
}

// Live events, streamed as server-sent events while a run is in progress. `t` is seconds since the run started.

interface EventBase {
  run_id: string;
  t: number;
}

export interface RunStarted extends EventBase {
  kind: "run_started";
  question: string;
  mode: Mode;
  budget: Budget;
}

export interface PlanMade extends EventBase {
  kind: "plan";
  plan: ResearchPlan;
}

export interface SubagentStarted extends EventBase {
  kind: "subagent_started";
  round: number;
  subtask: SubTask;
}

export interface ToolCalled extends EventBase {
  kind: "tool_call";
  /** "lead", "single", "citation" or a subtask id such as "s2" */
  agent: string;
  tool: string;
  query: string;
  hits: number;
}

export interface SubagentFinished extends EventBase {
  kind: "subagent_finished";
  report: SubagentReport;
}

export interface AnswerDrafted extends EventBase {
  kind: "answer_drafted";
  claims: Claim[];
}

export interface ClaimChecked extends EventBase {
  kind: "claim_checked";
  claim: Claim;
  check: ClaimCheck;
}

export interface RunFinished extends EventBase {
  kind: "run_finished";
  result: ResearchResult;
}

export interface RunFailed extends EventBase {
  kind: "run_failed";
  error: string;
}

export type ResearchEvent =
  | RunStarted
  | PlanMade
  | SubagentStarted
  | ToolCalled
  | SubagentFinished
  | AnswerDrafted
  | ClaimChecked
  | RunFinished
  | RunFailed;

export type ResearchEventKind = ResearchEvent["kind"];

export const RESEARCH_EVENT_KINDS: readonly ResearchEventKind[] = [
  "run_started",
  "plan",
  "subagent_started",
  "tool_call",
  "subagent_finished",
  "answer_drafted",
  "claim_checked",
  "run_finished",
  "run_failed",
];

// ---- trace.py

export type AttrValue = string | boolean | number | string[] | boolean[] | number[];

export interface SpanRecord {
  trace_id: string;
  span_id: string;
  parent_id: string | null;
  name: string;
  start: string;
  end: string;
  duration_ms: number;
  status: "unset" | "ok" | "error";
  attributes: Record<string, AttrValue>;
}

// ---- study.py

export type Dependency = "independent" | "partial" | "strong";
export type JudgeLabel = "correct" | "partial" | "incorrect";
export type Slice = "all" | Dependency;

export const DEPENDENCIES: readonly Dependency[] = ["independent", "partial", "strong"];
export const SLICES: readonly Slice[] = ["all", ...DEPENDENCIES];

export interface GoldFact {
  statement: string;
  any_of: string[];
}

export interface GoldSource {
  doc_id: string;
  /** verbatim words; null where the publisher's terms forbid copies (RBI): see paraphrase */
  passage: string | null;
  paraphrase: string | null;
  section: string | null;
  url: string | null;
  start: number | null;
  end: number | null;
  sha256: string | null;
}

export interface StudyQuestion {
  id: string;
  question: string;
  dependency: Dependency;
  topic: string;
  subquestions: string[];
  gold_answer: string;
  facts: GoldFact[];
  sources: GoldSource[];
}

export interface JudgeVerdict {
  label: JudgeLabel;
  reason: string;
  /** true when the verdict came from the rule-based fake judge */
  fake: boolean;
}

export interface QuestionScore {
  question_id: string;
  mode: Mode;
  dependency: Dependency;
  fact_recall: number;
  facts_hit: string[];
  judge: JudgeVerdict;
  /** null when nothing was cited */
  citation_precision: number | null;
  citation_recall: number;
  cited: number;
  supported_rate: number | null;
  usage: Usage;
  latency_s: number;
  run_id: string;
  error: string | null;
}

export interface Interval {
  low: number;
  high: number;
}

export interface ArmSummary {
  mode: Mode;
  slice: Slice;
  n: number;
  /** judge "correct" rate */
  accuracy: number;
  /** 95% bootstrap interval */
  accuracy_ci: Interval;
  fact_recall: number;
  citation_precision: number | null;
  citation_recall: number;
  tokens_mean: number;
  cost_usd_mean: number;
  latency_s_mean: number;
  latency_s_p95: number;
  errors: number;
}

export interface Comparison {
  slice: Slice;
  n: number;
  /** multi correct, single not */
  multi_wins: number;
  /** single correct, multi not */
  single_wins: number;
  ties: number;
  /** multi − single, on the 0–1 accuracy scale */
  accuracy_delta: number;
  /** 95% paired bootstrap interval */
  accuracy_delta_ci: Interval;
  /** (multi − single) / single; null when single is 0 */
  relative_accuracy_change: number | null;
  /** multi / single mean total tokens */
  token_ratio: number | null;
  cost_ratio: number | null;
  latency_ratio: number | null;
}

export interface QuestionOutcome {
  question_id: string;
  dependency: Dependency;
  question: string;
  single: JudgeLabel;
  multi: JudgeLabel;
  single_tokens: number;
  multi_tokens: number;
}

export interface StudyReport {
  run_id: string;
  name: string;
  created_at: string;
  /** true: produced with the fake LLM, so the numbers test the pipeline, not models */
  fake: boolean;
  model: string;
  judge_model: string;
  questions: number;
  arms: ArmSummary[];
  comparisons: Comparison[];
  multi_wins: QuestionOutcome[];
  multi_losses: QuestionOutcome[];
}

export interface StudyRunSummary {
  run_id: string;
  name: string;
  created_at: string;
  status: "running" | "done" | "failed";
  fake: boolean;
  model: string;
  questions: number;
  error: string | null;
}

// ---- api.py

export interface Health {
  status: "ok";
  fake: boolean;
}

export interface BudgetStatus {
  provider: "fake" | "openai";
  model: string;
  fake: boolean;
  hard_limit: number;
  calls_used: number;
  stopped_reason: string | null;
}

export interface CorpusOverview {
  stats: CorpusStats;
  documents: DocumentRecord[];
}

export interface ResearchRunDetail {
  result: ResearchResult;
  events: ResearchEvent[];
}

// ---- HTTP

export class ApiError extends Error {
  readonly status: number;
  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function getJson<T>(path: string): Promise<T> {
  const res = await fetch(path, { headers: { Accept: "application/json" } });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body: unknown = await res.json();
      if (body && typeof body === "object" && "detail" in body && typeof body.detail === "string") {
        detail = body.detail;
      }
    } catch {
      // body was not JSON; keep the status text
    }
    throw new ApiError(res.status, `${res.status} ${detail}`.trim());
  }
  return (await res.json()) as T;
}

const enc = encodeURIComponent;

export const healthQuery = queryOptions({
  queryKey: ["health"],
  queryFn: () => getJson<Health>("/api/v1/health"),
});

export const budgetQuery = queryOptions({
  queryKey: ["budget"],
  queryFn: () => getJson<BudgetStatus>("/api/v1/budget"),
});

export const corpusQuery = queryOptions({
  queryKey: ["corpus"],
  queryFn: () => getJson<CorpusOverview>("/api/v1/corpus"),
});

export const researchRunsQuery = queryOptions({
  queryKey: ["research"],
  queryFn: () => getJson<ResearchRunSummary[]>("/api/v1/research?limit=50"),
});

export const researchRunQuery = (runId: string) =>
  queryOptions({
    queryKey: ["research", runId],
    queryFn: () => getJson<ResearchRunDetail>(`/api/v1/research/${enc(runId)}`),
  });

export const researchSpansQuery = (runId: string) =>
  queryOptions({
    queryKey: ["research", runId, "spans"],
    queryFn: () => getJson<SpanRecord[]>(`/api/v1/research/${enc(runId)}/spans`),
  });

export const studyQuestionsQuery = queryOptions({
  queryKey: ["study", "questions"],
  queryFn: () => getJson<StudyQuestion[]>("/api/v1/study/questions"),
  staleTime: Infinity,
});

export const studyRunsQuery = queryOptions({
  queryKey: ["study", "runs"],
  queryFn: () => getJson<StudyRunSummary[]>("/api/v1/study/runs"),
});

export const studyReportQuery = (runId: string) =>
  queryOptions({
    queryKey: ["study", "runs", runId],
    queryFn: () => getJson<StudyReport>(`/api/v1/study/runs/${enc(runId)}`),
  });

export const studyScoresQuery = (runId: string) =>
  queryOptions({
    queryKey: ["study", "runs", runId, "scores"],
    queryFn: () => getJson<QuestionScore[]>(`/api/v1/study/runs/${enc(runId)}/scores`),
  });

export interface StreamHandlers {
  onEvent: (event: ResearchEvent) => void;
  /** the connection failed before run_finished / run_failed arrived */
  onError: (message: string) => void;
}

/**
 * Start a research run and follow its server-sent events. Returns a function that closes the stream.
 *
 * The stream is closed after run_finished / run_failed and on any connection error: EventSource would
 * otherwise reconnect, and reconnecting to this endpoint starts a new run.
 */
export function streamResearch(request: ResearchRequest, handlers: StreamHandlers): () => void {
  const params = new URLSearchParams({ question: request.question, mode: request.mode });
  const source = new EventSource(`/api/v1/research/stream?${params.toString()}`);
  let closed = false;
  const close = () => {
    closed = true;
    source.close();
  };
  for (const kind of RESEARCH_EVENT_KINDS) {
    source.addEventListener(kind, (message: MessageEvent<string>) => {
      if (closed) return;
      let event: ResearchEvent;
      try {
        event = JSON.parse(message.data) as ResearchEvent;
      } catch {
        close();
        handlers.onError(`The server sent a malformed "${kind}" event.`);
        return;
      }
      if (event.kind === "run_finished" || event.kind === "run_failed") close();
      handlers.onEvent(event);
    });
  }
  source.addEventListener("error", () => {
    if (closed) return;
    close();
    handlers.onError("Lost the connection to the research stream.");
  });
  return close;
}
