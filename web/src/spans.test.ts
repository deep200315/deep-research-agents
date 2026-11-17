import { describe, expect, it } from "vitest";
import { buildSpanTree, spanKind, trajectory, waterfall } from "./spans.ts";
import { spans } from "./testing/fixtures.ts";

describe("span tree", () => {
  it("nests by parent_id, orders siblings by start, and keeps orphans as roots", () => {
    const roots = buildSpanTree(spans);
    expect(roots.map((r) => r.span.span_id)).toEqual(["a1", "x1"]);
    const lead = roots[0];
    expect(lead?.children.map((c) => c.span.span_id)).toEqual(["b1", "b2"]);
    const s1 = lead?.children.find((c) => c.span.span_id === "b1");
    expect(s1?.children.map((c) => c.span.span_id)).toEqual(["c1", "c2"]);
  });

  it("classifies spans by their GenAI operation name", () => {
    expect(spanKind("chat gpt-4.1-mini")).toBe("chat");
    expect(spanKind("execute_tool search")).toBe("tool");
    expect(spanKind("invoke_agent lead")).toBe("agent");
    expect(spanKind("citation check")).toBe("other");
  });
});

describe("waterfall", () => {
  it("lays rows out depth-first with offsets from the earliest start", () => {
    const { rows, totalMs } = waterfall(spans);
    expect(rows.map((r) => [r.span.span_id, r.depth, r.offsetMs])).toEqual([
      ["a1", 0, 0],
      ["b1", 1, 500],
      ["c1", 2, 520],
      ["c2", 2, 700],
      ["b2", 1, 510],
      ["x1", 0, 800],
    ]);
    expect(totalMs).toBe(3400);
  });

  it("reads token counts on chat spans and the tool name on tool spans", () => {
    const { rows } = waterfall(spans);
    const chat = rows.find((r) => r.span.span_id === "c1");
    expect([chat?.inputTokens, chat?.outputTokens, chat?.tool]).toEqual([
      1200,
      300,
      null,
    ]);
    const tool = rows.find((r) => r.span.span_id === "c2");
    expect([tool?.tool, tool?.inputTokens]).toEqual(["search", null]);
    // No gen_ai.tool.name attribute: fall back to the span name.
    expect(rows.find((r) => r.span.span_id === "x1")?.tool).toBe("graph");
  });

  it("is empty for no spans", () => {
    expect(waterfall([])).toEqual({ rows: [], totalMs: 0 });
  });
});

describe("trajectory", () => {
  it("lists tool calls in order with the chunk ids they returned", () => {
    const tool = (id: string, start: string, result: string) => ({
      trace_id: "t",
      span_id: id,
      parent_id: null,
      name: "execute_tool web_search",
      start,
      end: start,
      duration_ms: 5,
      status: "unset" as const,
      attributes: {
        "gen_ai.tool.name": "web_search",
        "gen_ai.tool.call.arguments": '{"query":"q"}',
        "gen_ai.tool.call.result": result,
      },
    });
    const steps = trajectory([
      tool("b", "2026-01-01T00:00:02Z", '[{"chunk_id":"doc#0002"}]'),
      tool(
        "a",
        "2026-01-01T00:00:01Z",
        '[{"chunk_id":"doc#0001"},{"chunk_id":"doc#0003"}]',
      ),
    ]);
    expect(steps.map((s) => s.chunks)).toEqual([
      ["doc#0001", "doc#0003"],
      ["doc#0002"],
    ]);
    expect(steps.map((s) => s.n)).toEqual([1, 2]);
  });
});
