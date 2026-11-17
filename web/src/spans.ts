// Turns exported OpenTelemetry spans into waterfall rows: nested by parent_id, positioned by start time.
import type { AttrValue, SpanRecord } from "./api.ts";

export interface SpanNode {
  span: SpanRecord;
  children: SpanNode[];
}

export type SpanKind = "agent" | "chat" | "tool" | "other";

export interface SpanRow {
  span: SpanRecord;
  depth: number;
  kind: SpanKind;
  /** milliseconds from the earliest span's start */
  offsetMs: number;
  inputTokens: number | null;
  outputTokens: number | null;
  tool: string | null;
}

export interface Waterfall {
  rows: SpanRow[];
  totalMs: number;
}

const startMs = (span: SpanRecord) => Date.parse(span.start);

/** Nest spans by parent_id. A span whose parent is not in the list becomes a root. Siblings are in start order. */
export function buildSpanTree(spans: readonly SpanRecord[]): SpanNode[] {
  const nodes = new Map<string, SpanNode>(
    spans.map((span) => [span.span_id, { span, children: [] }]),
  );
  const roots: SpanNode[] = [];
  for (const node of nodes.values()) {
    const parent = node.span.parent_id
      ? nodes.get(node.span.parent_id)
      : undefined;
    if (parent) parent.children.push(node);
    else roots.push(node);
  }
  const byStart = (a: SpanNode, b: SpanNode) =>
    startMs(a.span) - startMs(b.span);
  const sortDeep = (list: SpanNode[]) => {
    list.sort(byStart);
    for (const node of list) sortDeep(node.children);
  };
  sortDeep(roots);
  return roots;
}

export function spanKind(name: string): SpanKind {
  if (name.startsWith("chat")) return "chat";
  if (name.startsWith("execute_tool")) return "tool";
  if (name.startsWith("invoke_agent")) return "agent";
  return "other";
}

const asNumber = (value: AttrValue | undefined) =>
  typeof value === "number" ? value : null;

/** The tool name from `gen_ai.tool.name`, else from the span name "execute_tool <name>". */
function toolName(span: SpanRecord): string | null {
  const attr = span.attributes["gen_ai.tool.name"];
  if (typeof attr === "string") return attr;
  const rest = span.name.slice("execute_tool".length).trim();
  return rest || null;
}

export function waterfall(spans: readonly SpanRecord[]): Waterfall {
  if (spans.length === 0) return { rows: [], totalMs: 0 };
  const t0 = Math.min(...spans.map(startMs));
  const rows: SpanRow[] = [];
  const visit = (node: SpanNode, depth: number) => {
    const { span } = node;
    const kind = spanKind(span.name);
    rows.push({
      span,
      depth,
      kind,
      offsetMs: startMs(span) - t0,
      inputTokens:
        kind === "chat"
          ? asNumber(span.attributes["gen_ai.usage.input_tokens"])
          : null,
      outputTokens:
        kind === "chat"
          ? asNumber(span.attributes["gen_ai.usage.output_tokens"])
          : null,
      tool: kind === "tool" ? toolName(span) : null,
    });
    for (const child of node.children) visit(child, depth + 1);
  };
  for (const root of buildSpanTree(spans)) visit(root, 0);
  const totalMs = Math.max(...rows.map((r) => r.offsetMs + r.span.duration_ms));
  return { rows, totalMs };
}

export interface TrajectoryStep {
  /** 1-based, in start order */
  n: number;
  tool: string;
  args: string;
  /** chunk ids a search or read returned; empty for other tools */
  chunks: string[];
  /** the first lines of the tool's result, as text */
  preview: string;
  durationMs: number;
}

const attrText = (value: AttrValue | undefined) =>
  typeof value === "string" ? value : "";

/** The tool calls of a run in the order they happened, from its execute_tool spans. */
export function trajectory(spans: readonly SpanRecord[]): TrajectoryStep[] {
  return spans
    .filter((s) => spanKind(s.name) === "tool")
    .sort((a, b) => startMs(a) - startMs(b))
    .map((span, i) => {
      const result = attrText(span.attributes["gen_ai.tool.call.result"]);
      const chunks = [...result.matchAll(/"chunk_id":\s*"([^"]+)"/g)].map(
        (m) => m[1] ?? "",
      );
      return {
        n: i + 1,
        tool: toolName(span) ?? "tool",
        args: attrText(span.attributes["gen_ai.tool.call.arguments"]),
        chunks,
        preview: result.slice(0, 600),
        durationMs: span.duration_ms,
      };
    });
}
