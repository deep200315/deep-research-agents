import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { researchSpansQuery } from "../api.ts";
import { fmtMs } from "../format.ts";
import { trajectory } from "../spans.ts";
import { Loading } from "./States.tsx";

function Steps({ runId }: { runId: string }) {
  const spans = useQuery(researchSpansQuery(runId));
  if (spans.isPending) return <Loading what="trajectory" />;
  if (spans.isError)
    return (
      <p className="alert alert-error">
        Could not load the trajectory: {spans.error.message}
      </p>
    );
  const steps = trajectory(spans.data);
  if (steps.length === 0)
    return (
      <p className="muted small">No tool calls were recorded for this run.</p>
    );
  return (
    <ol className="traj-steps">
      {steps.map((s) => (
        <li key={s.n} className="traj-step">
          <p className="traj-head">
            <code>{s.tool}</code>
            <span className="muted small num">{fmtMs(s.durationMs)}</span>
          </p>
          <p className="traj-args small">{s.args}</p>
          {s.chunks.length > 0 ? (
            <p className="small">
              returned{" "}
              {s.chunks.map((c) => (
                <code key={c} className="traj-chunk">
                  {c}
                </code>
              ))}
            </p>
          ) : (
            <p className="traj-preview small muted">{s.preview}</p>
          )}
        </li>
      ))}
    </ol>
  );
}

/** A dropdown listing every tool call the agent made; the spans load only when it is opened. */
export function Trajectory({ runId, label }: { runId: string; label: string }) {
  const [opened, setOpened] = useState(false);
  return (
    <details
      className="traj"
      onToggle={(e) => e.currentTarget.open && setOpened(true)}
    >
      <summary>{label}: trajectory</summary>
      {opened && <Steps runId={runId} />}
    </details>
  );
}
