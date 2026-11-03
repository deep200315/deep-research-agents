import { useQuery } from "@tanstack/react-query";
import { researchSpansQuery } from "../api.ts";
import { fmtInt, fmtMs } from "../format.ts";
import { waterfall, type SpanRow } from "../spans.ts";
import { Loading } from "./States.tsx";

function SpanDetail({ row }: { row: SpanRow }) {
  if (row.kind === "chat" && (row.inputTokens !== null || row.outputTokens !== null))
    return (
      <span className="span-attr num">
        {fmtInt(row.inputTokens)} in · {fmtInt(row.outputTokens)} out
      </span>
    );
  // The tool name is usually already in the span name ("execute_tool search"); show it only when it is not.
  if (row.kind === "tool" && row.tool && !row.span.name.endsWith(row.tool))
    return <span className="span-attr">{row.tool}</span>;
  return null;
}

export function SpanWaterfall({ runId, traceId }: { runId: string; traceId: string | null }) {
  const spans = useQuery(researchSpansQuery(runId));
  const body = () => {
    if (spans.isPending) return <Loading what="spans" />;
    if (spans.isError) return <p className="alert alert-error">Could not load spans: {spans.error.message}</p>;
    const { rows, totalMs } = waterfall(spans.data);
    if (rows.length === 0)
      return <p className="muted">No spans were exported for this run{traceId ? ` (trace ${traceId})` : ""}.</p>;
    const pct = (ms: number) => (totalMs > 0 ? (ms / totalMs) * 100 : 0);
    return (
      <div className="waterfall" role="table" aria-label="Spans">
        <div className="wf-row wf-axis" role="row">
          <span role="columnheader">Span</span>
          <span role="columnheader" className="wf-scale num">
            <span>0</span>
            <span>{fmtMs(totalMs / 2)}</span>
            <span>{fmtMs(totalMs)}</span>
          </span>
          <span role="columnheader" className="num">
            Duration
          </span>
        </div>
        {rows.map((row) => (
          <div key={row.span.span_id} className={`wf-row wf-${row.kind}`} role="row">
            <span role="cell" className="wf-label" style={{ paddingLeft: `${row.depth * 14}px` }} title={row.span.name}>
              <span className="wf-name">{row.span.name}</span>
              <SpanDetail row={row} />
            </span>
            <span role="cell" className="wf-track">
              <span
                className={`wf-bar${row.span.status === "error" ? " wf-error" : ""}`}
                style={{ left: `${pct(row.offsetMs)}%`, width: `max(2px, ${pct(row.span.duration_ms)}%)` }}
                title={`${row.span.name}: starts at ${fmtMs(row.offsetMs)}, lasts ${fmtMs(row.span.duration_ms)}`}
              />
            </span>
            <span role="cell" className="wf-dur num">
              {fmtMs(row.span.duration_ms)}
            </span>
          </div>
        ))}
      </div>
    );
  };
  return (
    <section className="panel">
      <h2 className="panel-title">
        Span waterfall
        {spans.data && spans.data.length > 0 && <span className="panel-count num">{spans.data.length} spans</span>}
      </h2>
      <div className="wf-legend small muted">
        <span className="key key-agent">agent</span>
        <span className="key key-chat">model call</span>
        <span className="key key-tool">tool</span>
        <span className="key key-error">error</span>
      </div>
      {body()}
    </section>
  );
}
