import { describe, expect, it } from "vitest";
import {
  claimRows,
  describeEvent,
  foldEvents,
  initialLive,
  isRunning,
  liveReducer,
  numberCitations,
  storedRunState,
} from "./live.ts";
import { claimA, claimB, claimC, multiEvents, multiResult, singleEvents } from "./testing/fixtures.ts";

describe("event stream reducer", () => {
  it("builds one lane per planned subtask with its own tool calls and report", () => {
    const state = foldEvents(multiEvents);
    expect(state.phase).toBe("finished");
    expect(state.runId).toBe("r-multi-1");
    expect(state.t).toBe(3.4);
    expect(state.plans).toHaveLength(1);
    expect(state.lanes.map((l) => [l.agent, l.status])).toEqual([
      ["s1", "done"],
      ["s2", "failed"],
    ]);
    expect(state.lanes[0]?.calls.map((c) => c.query)).toEqual(["periodic updation"]);
    expect(state.lanes[0]?.report?.claims).toHaveLength(2);
    expect(state.lanes[1]?.report?.error).toBe("tool budget exhausted");
    expect(state.leadCalls).toHaveLength(1);
    expect(state.citationCalls).toHaveLength(1);
    expect(state.result).toBe(multiResult);
  });

  it("records verdicts as they arrive", () => {
    const upToFirstCheck = multiEvents.slice(0, multiEvents.findIndex((e) => e.kind === "claim_checked") + 1);
    const state = foldEvents(upToFirstCheck);
    expect(state.phase).toBe("checking");
    expect(isRunning(state)).toBe(true);
    expect(claimRows(state.draft, state.extraClaims, state.checks).map((r) => r.check?.verdict ?? null)).toEqual([
      "supported",
      null,
      null,
    ]);
  });

  it("puts single-agent tool calls in one lane and marks it failed on run_failed", () => {
    const state = foldEvents(singleEvents);
    expect(state.mode).toBe("single");
    expect(state.plans).toEqual([]);
    expect(state.lanes).toHaveLength(1);
    expect(state.lanes[0]?.agent).toBe("single");
    expect(state.lanes[0]?.objective).toBe("What is the CRR?");
    expect(state.lanes[0]?.calls).toHaveLength(2);
    expect(state.lanes[0]?.status).toBe("failed");
    expect(state.phase).toBe("failed");
    expect(state.error).toBe("hard limit reached");
  });

  it("opens a new lane when a later round reuses a subtask id", () => {
    const round2 = {
      kind: "subagent_started" as const,
      run_id: "r-multi-1",
      t: 2,
      round: 2,
      subtask: { id: "s1", objective: "Follow-up", queries: ["q"] },
    };
    const call = { kind: "tool_call" as const, run_id: "r-multi-1", t: 2.1, agent: "s1", tool: "search", query: "follow", hits: 0 };
    const state = foldEvents([...multiEvents.slice(0, 8), round2, call]);
    const s1 = state.lanes.filter((l) => l.agent === "s1");
    expect(s1.map((l) => [l.round, l.status])).toEqual([
      [1, "done"],
      [2, "running"],
    ]);
    expect(s1[1]?.calls.map((c) => c.query)).toEqual(["follow"]);
    expect(new Set(state.lanes.map((l) => l.key)).size).toBe(state.lanes.length);
  });

  it("resets on start and fails an open run on a connection error, but not a finished one", () => {
    const started = liveReducer(foldEvents(multiEvents), { type: "start", question: "Q?", mode: "single" });
    expect(started).toEqual({ ...initialLive, phase: "connecting", question: "Q?", mode: "single" });
    const lost = liveReducer(started, { type: "connection_error", message: "gone" });
    expect(lost.phase).toBe("failed");
    expect(lost.error).toBe("gone");
    const finished = foldEvents(multiEvents);
    expect(liveReducer(finished, { type: "connection_error", message: "gone" })).toBe(finished);
  });
});

describe("stored runs", () => {
  it("matches the live state when the events are complete", () => {
    const stored = storedRunState(multiResult, multiEvents);
    const live = foldEvents(multiEvents);
    expect(stored.lanes).toEqual(live.lanes);
    expect(stored.checks).toEqual(live.checks);
    expect(stored.phase).toBe("finished");
  });

  it("falls back to the saved result when there are no events", () => {
    const report = { subtask_id: "s1", objective: "o", summary: "", claims: [], usage: multiResult.usage, latency_s: 1, error: "boom" };
    const stored = storedRunState({ ...multiResult, reports: [report], error: "partial failure" }, []);
    expect(stored.draft).toEqual(multiResult.draft_claims);
    expect(stored.lanes.map((l) => [l.agent, l.status])).toEqual([["s1", "failed"]]);
    expect(stored.phase).toBe("failed");
    expect(stored.error).toBe("partial failure");
    expect(stored.t).toBe(3.4);
  });
});

describe("claims and citations", () => {
  it("marks unsupported claims as dropped and appends checked claims missing from the draft", () => {
    const rows = claimRows(
      [claimA, claimB],
      [claimC],
      [
        { claim_id: "c2", verdict: "unsupported", chunk_ids: [], reason: "" },
        { claim_id: "c1", verdict: "supported", chunk_ids: [], reason: "" },
      ],
    );
    expect(rows.map((r) => [r.claim.id, r.check?.verdict ?? null, r.dropped])).toEqual([
      ["c1", "supported", false],
      ["c2", "unsupported", true],
      ["c3", null, false],
    ]);
  });

  it("numbers chunks in order of first use, like the server's rendered answer", () => {
    const { claims, sources } = numberCitations([claimA, claimB, claimC]);
    // claimB cites the same chunk twice; claimC cites a new chunk then claimA's chunk again.
    expect(claims.map((c) => c.refs)).toEqual([[1], [1], [2, 1]]);
    expect(sources.map((s) => [s.n, s.citation.chunk_id])).toEqual([
      [1, "rbi-kyc-md-2016#0042"],
      [2, "sebi-kra-2023#0007"],
    ]);
    // The first non-empty quote for a chunk is kept.
    expect(sources[0]?.citation.quote).toBe("at least once in every two years for high risk customers");
  });

  it("describes every event kind in one line", () => {
    const lines = multiEvents.map(describeEvent);
    expect(lines[0]).toBe("Multi-agent run started");
    expect(lines[1]).toBe("Plan round 1: 2 subtasks");
    expect(lines).toContain('s1 · search("periodic updation") → 5 hits');
    expect(lines).toContain("s2 failed: tool budget exhausted");
    expect(lines.at(-1)).toBe("Run finished: 2 claims kept");
    expect(describeEvent({ kind: "run_failed", run_id: "r", t: 1, error: "hard limit reached" })).toBe(
      "Run failed: hard limit reached",
    );
  });
});
