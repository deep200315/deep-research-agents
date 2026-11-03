import { useQuery } from "@tanstack/react-query";
import { Link, useParams } from "@tanstack/react-router";
import { researchRunQuery } from "../api.ts";
import { RunView } from "../components/Research.tsx";
import { ErrorState, Loading } from "../components/States.tsx";
import { EventTimeline } from "../components/Timeline.tsx";
import { SpanWaterfall } from "../components/Waterfall.tsx";
import { fmtDateTime } from "../format.ts";
import { storedRunState } from "../live.ts";

export function RunDetailPage() {
  const { runId } = useParams({ from: "/runs/$runId" });
  const run = useQuery(researchRunQuery(runId));
  if (run.isPending) return <Loading what="run" />;
  if (run.isError) return <ErrorState error={run.error} onRetry={() => void run.refetch()} />;
  const { result, events } = run.data;
  const state = storedRunState(result, events);
  return (
    <>
      <div className="page-head">
        <p className="crumbs">
          <Link to="/runs">Runs</Link> / <code>{result.run_id}</code>
        </p>
        <h1 className="question-title">{result.question}</h1>
        <p className="muted small">
          {fmtDateTime(result.started_at)} · {result.model}
          {result.trace_id && (
            <>
              {" "}
              · trace <code>{result.trace_id}</code>
            </>
          )}
        </p>
      </div>
      <RunView state={state} fake={result.fake} live={false} />
      <SpanWaterfall runId={result.run_id} traceId={result.trace_id} />
      <EventTimeline events={events} />
    </>
  );
}
