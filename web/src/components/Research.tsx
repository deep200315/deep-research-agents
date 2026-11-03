// The views of one research run, shared by the live run (Ask) and a stored run (Runs detail).
import { Link } from "@tanstack/react-router";
import type { Budget, ResearchPlan, ResearchResult, ToolCalled } from "../api.ts";
import { fmtInt, fmtPct, fmtSeconds, fmtTokens, fmtUsd, hostOf, plural } from "../format.ts";
import { claimRows, isRunning, numberCitations, type Lane, type LiveState } from "../live.ts";
import { FakeBadge, ModeBadge, StatusPill, VerdictBadge } from "./Badges.tsx";
import { SourceLink } from "./SourceLink.tsx";

const STEPS_MULTI = ["Plan", "Research", "Check citations", "Answer"] as const;
const STEPS_SINGLE = ["Research", "Check citations", "Answer"] as const;

/** Index of the step the run is on: derived from what has arrived, so a stored run lands on the same step. */
function currentStep(state: LiveState): number {
  const multi = state.mode !== "single";
  const offset = multi ? 1 : 0;
  if (state.result) return offset + 2;
  if (state.draft.length > 0) return offset + 1;
  if (multi && state.plans.length === 0) return 0;
  return offset;
}

function PhaseSteps({ state }: { state: LiveState }) {
  const steps = state.mode === "single" ? STEPS_SINGLE : STEPS_MULTI;
  const at = currentStep(state);
  const failed = state.phase === "failed";
  const done = state.phase === "finished";
  return (
    <ol className="steps" aria-label="Run progress">
      {steps.map((label, i) => {
        const status =
          i < at || (done && i === at) ? "done" : i === at ? (failed ? "failed" : "active") : "todo";
        return (
          <li key={label} className={`step step-${status}`} aria-current={status === "active" ? "step" : undefined}>
            {label}
          </li>
        );
      })}
    </ol>
  );
}

export function RunHeader({ state, fake, live }: { state: LiveState; fake: boolean; live: boolean }) {
  const running = isRunning(state);
  return (
    <section className="run-head" aria-live="polite">
      <div className="run-head-row">
        <PhaseSteps state={state} />
        <div className="run-meta">
          {state.mode && <ModeBadge mode={state.mode} />}
          {fake && <FakeBadge />}
          <span className="num" title="Seconds since the run started">
            {running && state.phase === "connecting" ? "connecting…" : fmtSeconds(state.t)}
          </span>
          {state.runId && live && state.phase === "finished" && (
            <Link to="/runs/$runId" params={{ runId: state.runId }}>
              Open run
            </Link>
          )}
        </div>
      </div>
      {state.error && (
        <p className="alert alert-error" role="alert">
          {state.error}
        </p>
      )}
      {state.result?.budget_exhausted && (
        <p className="alert alert-warn">The per-answer budget ran out before the run could finish everything it planned.</p>
      )}
    </section>
  );
}

function CallList({ calls, empty }: { calls: readonly ToolCalled[]; empty: string }) {
  if (calls.length === 0) return <p className="muted small">{empty}</p>;
  return (
    <ol className="calls">
      {calls.map((call, i) => (
        <li key={i} className="call">
          <span className="call-tool">{call.tool}</span>
          <span className="call-query" title={call.query}>
            {call.query}
          </span>
          <span className="call-hits num" title="Passages returned">
            {plural(call.hits, "hit")}
          </span>
          <span className="call-t num">{call.t.toFixed(1)}s</span>
        </li>
      ))}
    </ol>
  );
}

export function PlanView({ plans, leadCalls }: { plans: readonly ResearchPlan[]; leadCalls: readonly ToolCalled[] }) {
  return (
    <section className="panel">
      <h2 className="panel-title">Plan</h2>
      {plans.length === 0 ? (
        <p className="muted">The lead agent is planning…</p>
      ) : (
        plans.map((plan) => (
          <div key={plan.round} className="plan">
            <p className="plan-head">
              <span className="eyebrow">Round {plan.round}</span> {plan.rationale}
            </p>
            <ol className="plan-subtasks">
              {plan.subtasks.map((sub) => (
                <li key={sub.id}>
                  <span className="lane-id">{sub.id}</span>
                  <span>{sub.objective}</span>
                  <span className="queries">
                    {sub.queries.map((q) => (
                      <code key={q}>{q}</code>
                    ))}
                  </span>
                </li>
              ))}
            </ol>
          </div>
        ))
      )}
      {leadCalls.length > 0 && (
        <details className="lead-calls">
          <summary>Lead agent tool calls ({leadCalls.length})</summary>
          <CallList calls={leadCalls} empty="" />
        </details>
      )}
    </section>
  );
}

function LaneCard({ lane }: { lane: Lane }) {
  const { report } = lane;
  return (
    <article className={`lane lane-${lane.status}`} aria-label={`Agent ${lane.agent}`}>
      <header className="lane-head">
        <span className="lane-id">{lane.agent}</span>
        {lane.round !== null && lane.round > 1 && <span className="muted small">round {lane.round}</span>}
        <StatusPill status={lane.status} />
      </header>
      {lane.objective && <p className="lane-objective">{lane.objective}</p>}
      <CallList
        calls={lane.calls}
        empty={lane.status === "planned" ? "Not started yet." : lane.status === "running" ? "Waiting for the first tool call…" : "No tool calls."}
      />
      {report && (
        <footer className="lane-report">
          {report.error && <p className="alert alert-error small">{report.error}</p>}
          {report.summary && <p className="small">{report.summary}</p>}
          {report.claims.length > 0 && (
            <ul className="lane-claims">
              {report.claims.map((c) => (
                <li key={c.id}>{c.text}</li>
              ))}
            </ul>
          )}
          <p className="lane-stats num">
            <span>{plural(report.claims.length, "claim")}</span>
            <span>{fmtTokens(report.usage.total_tokens)} tok</span>
            <span>{plural(report.usage.tool_calls, "tool call")}</span>
            <span>{fmtSeconds(report.latency_s)}</span>
          </p>
        </footer>
      )}
    </article>
  );
}

export function Lanes({ state }: { state: LiveState }) {
  const single = state.mode === "single";
  return (
    <section className="panel">
      <h2 className="panel-title">
        {single ? "Agent" : "Subagents"}
        {!single && state.lanes.length > 0 && <span className="panel-count">{state.lanes.length}</span>}
      </h2>
      {state.lanes.length === 0 ? (
        <p className="muted">{isRunning(state) ? "No agent has started yet." : "No agent activity was recorded."}</p>
      ) : (
        <div className={single ? "lanes lanes-single" : "lanes"}>
          {state.lanes.map((lane) => (
            <LaneCard key={lane.key} lane={lane} />
          ))}
        </div>
      )}
    </section>
  );
}

export function ClaimChecks({ state }: { state: LiveState }) {
  const rows = claimRows(state.draft, state.extraClaims, state.checks);
  if (rows.length === 0) return null;
  const checked = rows.filter((r) => r.check).length;
  const dropped = rows.filter((r) => r.dropped).length;
  return (
    <section className="panel">
      <h2 className="panel-title">
        Claims and citation check
        <span className="panel-count num">
          {checked} / {rows.length} checked{dropped > 0 && ` · ${dropped} dropped`}
        </span>
      </h2>
      <ol className="claims">
        {rows.map(({ claim, check, dropped: isDropped }) => (
          <li key={claim.id} className={isDropped ? "claim claim-dropped" : "claim"}>
            <span className="claim-id">{claim.id}</span>
            <VerdictBadge verdict={check?.verdict ?? null} />
            <div className="claim-body">
              <p className="claim-text">
                {isDropped ? <del>{claim.text}</del> : claim.text}
                {isDropped && <span className="dropped-label">dropped</span>}
              </p>
              {check?.reason && <p className="claim-reason">{check.reason}</p>}
              <p className="claim-cites">
                {[...new Map(claim.citations.map((c) => [c.chunk_id, c])).values()].map((c) => (
                  <code key={c.chunk_id} title={c.title}>
                    {c.chunk_id}
                  </code>
                ))}
              </p>
            </div>
          </li>
        ))}
      </ol>
      {state.citationCalls.length > 0 && (
        <details className="lead-calls">
          <summary>Citation agent tool calls ({state.citationCalls.length})</summary>
          <CallList calls={state.citationCalls} empty="" />
        </details>
      )}
    </section>
  );
}

export function AnswerView({ result }: { result: ResearchResult }) {
  const { claims, sources } = numberCitations(result.claims);
  const anchor = (n: number) => `src-${result.run_id}-${n}`;
  return (
    <section className="panel panel-answer">
      <h2 className="panel-title">Answer</h2>
      {claims.length === 0 ? (
        <p className="muted">No claim survived the citation check, so there is no answer to show.</p>
      ) : (
        <p className="answer-text">
          {claims.map(({ claim, refs }) => (
            <span key={claim.id}>
              {claim.text}
              {refs.map((n) => (
                <a key={n} className="ref" href={`#${anchor(n)}`} aria-label={`Source ${n}`}>
                  [{n}]
                </a>
              ))}{" "}
            </span>
          ))}
        </p>
      )}
      {sources.length > 0 && (
        <>
          <h3 className="subhead">Sources</h3>
          <ol className="sources">
            {sources.map(({ n, citation }) => (
              <li key={n} id={anchor(n)} className="source">
                <span className="source-n num">{n}</span>
                <div className="source-body">
                  <SourceLink url={citation.url} linkAllowed={citation.link_allowed}>
                    {citation.title}
                  </SourceLink>
                  <span className="muted small">
                    {" "}
                    {citation.link_allowed ? hostOf(citation.url) : citation.url} ·{" "}
                    <code>{citation.chunk_id}</code>
                  </span>
                  {citation.quote && <blockquote className="quote">{citation.quote}</blockquote>}
                </div>
              </li>
            ))}
          </ol>
        </>
      )}
    </section>
  );
}

export function UsageView({ result, budget }: { result: ResearchResult; budget: Budget }) {
  const u = result.usage;
  const stats: [string, string, string?][] = [
    ["Tokens in", fmtInt(u.input_tokens)],
    ["Tokens out", fmtInt(u.output_tokens)],
    ["Total tokens", fmtInt(u.total_tokens), `of ${fmtTokens(budget.max_tokens)}`],
    ["Requests", fmtInt(u.requests), `of ${fmtInt(budget.max_requests)}`],
    ["Tool calls", fmtInt(u.tool_calls), `of ${fmtInt(budget.max_tool_calls)}`],
    ["Latency", fmtSeconds(result.latency_s)],
    ["Cost", fmtUsd(u.cost_usd)],
    ["Supported", fmtPct(result.supported_rate), "of checked claims"],
  ];
  return (
    <section className="panel">
      <h2 className="panel-title">
        Usage <span className="panel-count">{result.model}</span>
      </h2>
      <dl className="stats">
        {stats.map(([label, value, note]) => (
          <div key={label} className="stat">
            <dt>{label}</dt>
            <dd className="num">{value}</dd>
            {note && <dd className="stat-note">{note}</dd>}
          </div>
        ))}
      </dl>
    </section>
  );
}

/**
 * Everything about one run. Live, the panels follow the order things happen, so new content arrives below
 * what is being read; a stored run leads with its answer.
 */
export function RunView({ state, fake, live }: { state: LiveState; fake: boolean; live: boolean }) {
  const answer = state.result && <AnswerView result={state.result} />;
  return (
    <div className="run">
      <RunHeader state={state} fake={fake} live={live} />
      {!live && answer}
      {state.mode !== "single" && <PlanView plans={state.plans} leadCalls={state.leadCalls} />}
      <Lanes state={state} />
      <ClaimChecks state={state} />
      {live && answer}
      {state.result && <UsageView result={state.result} budget={state.result.budget} />}
    </div>
  );
}
