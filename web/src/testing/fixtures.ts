// Fixture data for the unit tests, typed from api.ts so a schema change breaks the tests at compile time.
import type {
  ArmSummary,
  Budget,
  Citation,
  Claim,
  Comparison,
  QuestionScore,
  ResearchEvent,
  ResearchResult,
  SpanRecord,
  StudyQuestion,
  StudyReport,
  Usage,
} from "../api.ts";

const RUN = "r-multi-1";
export const budget: Budget = { max_requests: 40, max_tool_calls: 60, max_tokens: 200_000 };

const usage = (input: number, output: number, requests = 1, toolCalls = 0): Usage => ({
  requests,
  tool_calls: toolCalls,
  input_tokens: input,
  output_tokens: output,
  cost_usd: 0,
  total_tokens: input + output,
});

const kycCitation: Citation = {
  chunk_id: "rbi-kyc-md-2016#0042",
  doc_id: "rbi-kyc-md-2016",
  title: "Master Direction - Know Your Customer (KYC) Direction, 2016",
  url: "https://rbi.org.in/Scripts/BS_ViewMasDirections.aspx?id=11566",
  quote: "at least once in every two years for high risk customers",
  link_allowed: false,
};
const sebiCitation: Citation = {
  chunk_id: "sebi-kra-2023#0007",
  doc_id: "sebi-kra-2023",
  title: "SEBI circular on KYC Registration Agencies",
  url: "https://www.sebi.gov.in/legal/circulars/kra.html",
  quote: "",
  link_allowed: true,
};

export const claimA: Claim = {
  id: "c1",
  text: "Banks must update KYC at least once every two years for high-risk customers.",
  citations: [kycCitation],
};
export const claimB: Claim = {
  id: "c2",
  text: "Medium-risk customers are updated once every eight years.",
  citations: [kycCitation, { ...kycCitation, quote: "" }],
};
export const claimC: Claim = {
  id: "c3",
  text: "KRAs must validate records within ten days.",
  citations: [sebiCitation, { ...kycCitation, quote: "duplicate" }],
};

export const multiResult: ResearchResult = {
  run_id: RUN,
  question: "How often must banks update KYC for high-risk customers?",
  mode: "multi",
  model: "fake-llm",
  fake: true,
  trace_id: "trace-0af76519",
  plans: [],
  reports: [],
  draft_claims: [claimA, claimB, claimC],
  claims: [claimA, claimC],
  checks: [],
  usage: usage(5200, 900, 7, 4),
  latency_s: 3.4,
  budget,
  budget_exhausted: false,
  started_at: "2026-11-03T10:00:00Z",
  finished_at: "2026-11-03T10:00:03.4Z",
  error: null,
  answer: "",
  cited_chunk_ids: [],
  supported_rate: 0.67,
};

export const multiEvents: ResearchEvent[] = [
  { kind: "run_started", run_id: RUN, t: 0, question: multiResult.question, mode: "multi", budget },
  {
    kind: "plan",
    run_id: RUN,
    t: 0.4,
    plan: {
      round: 1,
      rationale: "Split by regulator.",
      subtasks: [
        { id: "s1", objective: "RBI periodic KYC update rules", queries: ["periodic updation KYC high risk"] },
        { id: "s2", objective: "SEBI KRA obligations", queries: ["KRA validation timeline"] },
      ],
    },
  },
  { kind: "tool_call", run_id: RUN, t: 0.45, agent: "lead", tool: "search", query: "KYC overview", hits: 3 },
  {
    kind: "subagent_started",
    run_id: RUN,
    t: 0.5,
    round: 1,
    subtask: { id: "s1", objective: "RBI periodic KYC update rules", queries: ["periodic updation KYC high risk"] },
  },
  {
    kind: "subagent_started",
    run_id: RUN,
    t: 0.5,
    round: 1,
    subtask: { id: "s2", objective: "SEBI KRA obligations", queries: ["KRA validation timeline"] },
  },
  { kind: "tool_call", run_id: RUN, t: 0.7, agent: "s1", tool: "search", query: "periodic updation", hits: 5 },
  { kind: "tool_call", run_id: RUN, t: 0.8, agent: "s2", tool: "graph", query: "KRA", hits: 1 },
  {
    kind: "subagent_finished",
    run_id: RUN,
    t: 1.5,
    report: {
      subtask_id: "s1",
      objective: "RBI periodic KYC update rules",
      summary: "Two, eight and ten years by risk.",
      claims: [claimA, claimB],
      usage: usage(1200, 300, 2, 1),
      latency_s: 1.0,
      error: null,
    },
  },
  {
    kind: "subagent_finished",
    run_id: RUN,
    t: 1.6,
    report: {
      subtask_id: "s2",
      objective: "SEBI KRA obligations",
      summary: "",
      claims: [],
      usage: usage(800, 0, 1, 1),
      latency_s: 1.1,
      error: "tool budget exhausted",
    },
  },
  { kind: "answer_drafted", run_id: RUN, t: 2.0, claims: [claimA, claimB, claimC] },
  {
    kind: "claim_checked",
    run_id: RUN,
    t: 2.5,
    claim: claimA,
    check: { claim_id: "c1", verdict: "supported", chunk_ids: [kycCitation.chunk_id], reason: "Quoted." },
  },
  {
    kind: "claim_checked",
    run_id: RUN,
    t: 2.8,
    claim: claimB,
    check: { claim_id: "c2", verdict: "unsupported", chunk_ids: [kycCitation.chunk_id], reason: "Says ten." },
  },
  { kind: "tool_call", run_id: RUN, t: 2.9, agent: "citation", tool: "read_chunk", query: "sebi-kra-2023#0007", hits: 1 },
  {
    kind: "claim_checked",
    run_id: RUN,
    t: 3.1,
    claim: claimC,
    check: { claim_id: "c3", verdict: "partial", chunk_ids: [sebiCitation.chunk_id], reason: "Timeline differs." },
  },
  { kind: "run_finished", run_id: RUN, t: 3.4, result: multiResult },
];

const SINGLE = "r-single-1";
export const singleEvents: ResearchEvent[] = [
  { kind: "run_started", run_id: SINGLE, t: 0, question: "What is the CRR?", mode: "single", budget },
  { kind: "tool_call", run_id: SINGLE, t: 0.2, agent: "single", tool: "search", query: "cash reserve ratio", hits: 4 },
  { kind: "tool_call", run_id: SINGLE, t: 0.6, agent: "single", tool: "search", query: "CRR notification", hits: 2 },
  { kind: "run_failed", run_id: SINGLE, t: 0.9, error: "hard limit reached" },
];

const span = (
  id: string,
  parent: string | null,
  name: string,
  startMs: number,
  durationMs: number,
  attributes: SpanRecord["attributes"] = {},
): SpanRecord => ({
  trace_id: multiResult.trace_id ?? "",
  span_id: id,
  parent_id: parent,
  name,
  start: new Date(Date.UTC(2026, 10, 3, 10, 0, 0, startMs)).toISOString(),
  end: new Date(Date.UTC(2026, 10, 3, 10, 0, 0, startMs + durationMs)).toISOString(),
  duration_ms: durationMs,
  status: "ok",
  attributes,
});

// Deliberately out of order: the tree must not depend on export order.
export const spans: SpanRecord[] = [
  span("c2", "b1", "execute_tool search", 700, 40, { "gen_ai.tool.name": "search" }),
  span("b2", "a1", "invoke_agent s2", 510, 1100),
  span("a1", null, "invoke_agent lead", 0, 3400),
  span("c1", "b1", "chat fake-llm", 520, 150, { "gen_ai.usage.input_tokens": 1200, "gen_ai.usage.output_tokens": 300 }),
  span("b1", "a1", "invoke_agent s1", 500, 1000),
  span("x1", "missing-parent", "execute_tool graph", 800, 30),
];

const arm = (mode: "single" | "multi", slice: ArmSummary["slice"], accuracy: number, tokens: number): ArmSummary => ({
  mode,
  slice,
  n: 10,
  accuracy,
  accuracy_ci: { low: accuracy - 0.2, high: accuracy + 0.15 },
  fact_recall: accuracy,
  citation_precision: null,
  citation_recall: 0.5,
  tokens_mean: tokens,
  cost_usd_mean: 0,
  latency_s_mean: 2,
  latency_s_p95: 4,
  errors: 0,
});

const comparison = (slice: Comparison["slice"], delta: number, low: number, high: number): Comparison => ({
  slice,
  n: 10,
  multi_wins: 3,
  single_wins: 1,
  ties: 6,
  accuracy_delta: delta,
  accuracy_delta_ci: { low, high },
  relative_accuracy_change: 0.4,
  token_ratio: 3.1,
  cost_ratio: null,
  latency_ratio: 1.4,
});

export const studyReport: StudyReport = {
  run_id: "st-1",
  name: "fake-full",
  created_at: "2026-11-03T09:00:00Z",
  fake: true,
  model: "fake-llm",
  judge_model: "fake-judge",
  questions: 30,
  // "partial" is missing on purpose, and arms arrive in arbitrary order.
  arms: [
    arm("multi", "strong", 0.4, 9000),
    arm("single", "all", 0.5, 3000),
    arm("multi", "all", 0.7, 9300),
    arm("single", "independent", 0.4, 2900),
    arm("multi", "independent", 0.8, 9100),
    arm("single", "strong", 0.6, 3100),
  ],
  comparisons: [comparison("strong", -0.2, -0.43, 0.05), comparison("all", 0.2, 0.02, 0.37), comparison("independent", 0.4, 0.1, 0.62)],
  multi_wins: [],
  multi_losses: [],
};

const score = (questionId: string, mode: "single" | "multi", dependency: QuestionScore["dependency"], label: QuestionScore["judge"]["label"]): QuestionScore => ({
  question_id: questionId,
  mode,
  dependency,
  fact_recall: label === "correct" ? 1 : 0.5,
  facts_hit: [],
  judge: { label, reason: "", fake: true },
  citation_precision: null,
  citation_recall: 0,
  cited: 0,
  supported_rate: null,
  usage: usage(100, 20),
  latency_s: 1,
  run_id: `${questionId}-${mode}`,
  error: null,
});

export const scores: QuestionScore[] = [
  score("q002", "multi", "strong", "incorrect"),
  score("q001", "single", "independent", "incorrect"),
  score("q001", "multi", "independent", "correct"),
  score("q002", "single", "strong", "correct"),
  score("q003", "single", "partial", "correct"),
];

export const questions: StudyQuestion[] = [
  {
    id: "q001",
    question: "Compare the KYC update periods for each risk category.",
    dependency: "independent",
    topic: "kyc",
    subquestions: ["high", "medium", "low"],
    gold_answer: "",
    facts: [{ statement: "two years", any_of: ["two years"] }],
    sources: [
      {
        doc_id: "rbi-kyc-md-2016",
        passage: null,
        paraphrase: "High-risk customers' KYC is renewed at least every two years.",
        section: "Para 38",
        url: "https://www.rbi.org.in/Scripts/BS_ViewMasDirections.aspx?id=11566",
        start: 1200,
        end: 1256,
        sha256: "a".repeat(64),
      },
    ],
  },
];
