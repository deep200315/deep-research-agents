import { useQuery } from "@tanstack/react-query";
import { Link, useParams } from "@tanstack/react-router";
import { Fragment, useState } from "react";
import {
  DEPENDENCIES,
  studyQuestionsQuery,
  studyReportQuery,
  studyScoresQuery,
  type ArmSummary,
  type Dependency,
  type Interval,
  type QuestionOutcome,
  type QuestionScore,
  type Slice,
  type StudyReport,
} from "../api.ts";
import { JudgeBadge } from "../components/Badges.tsx";
import { ErrorState, Loading } from "../components/States.tsx";
import { Trajectory } from "../components/Trajectory.tsx";
import {
  excludesZero,
  fmtDateTime,
  fmtInt,
  fmtInterval,
  fmtPct,
  fmtPts,
  fmtRatio,
  fmtSeconds,
  fmtTokens,
  fmtUsd,
} from "../format.ts";
import { deltaDomain, outcome, pivotScores, sliceRows } from "../study.ts";

const SLICE_LABEL: Record<Slice, string> = {
  all: "All questions",
  independent: "Independent",
  partial: "Partial",
  strong: "Strong",
};

const SLICE_HINT: Record<Slice, string> = {
  all: "Every question in the study",
  independent: "Subtasks can all run at once (breadth)",
  partial: "Some subtasks need another subtask's answer first",
  strong: "A chain: each step needs the previous step's answer",
};

function FakeBanner() {
  return (
    <div className="banner-fake" role="note">
      <strong>
        Fake LLM: these numbers check the pipeline; they are not findings.
      </strong>
      <span>
        This study ran on the deterministic fake model and judge, so the
        accuracy, token and cost figures only show that every stage ran and was
        scored.
      </span>
    </div>
  );
}

function DeltaPlot({
  delta,
  ci,
  domain,
}: {
  delta: number;
  ci: Interval;
  domain: number;
}) {
  const width = 132;
  const height = 18;
  const pad = 5;
  const x = (v: number) =>
    pad + ((v + domain) / (2 * domain)) * (width - 2 * pad);
  return (
    <svg
      className={excludesZero(ci) ? "delta-plot delta-sig" : "delta-plot"}
      width={width}
      height={height}
      viewBox={`0 0 ${width} ${height}`}
      aria-hidden="true"
    >
      <line className="dp-zero" x1={x(0)} x2={x(0)} y1={1} y2={height - 1} />
      <line
        className="dp-ci"
        x1={x(ci.low)}
        x2={x(ci.high)}
        y1={height / 2}
        y2={height / 2}
      />
      <circle className="dp-point" cx={x(delta)} cy={height / 2} r={3.5} />
    </svg>
  );
}

function ComparisonTable({ report }: { report: StudyReport }) {
  const rows = sliceRows(report);
  const domain = deltaDomain(
    report.comparisons.map((c) => c.accuracy_delta_ci),
  );
  return (
    <section className="panel">
      <h2 className="panel-title">
        Multi-agent vs single agent, by subtask dependency
      </h2>
      <p className="muted small panel-lead">
        Paired on the same questions. Δ is multi − single accuracy in percentage
        points, with a 95% paired bootstrap interval; a filled point means the
        interval excludes zero. Ratios are multi ÷ single means.
      </p>
      <div className="table-wrap">
        <table className="table">
          <thead>
            <tr>
              <th>Slice</th>
              <th className="num">n</th>
              <th className="num">Single</th>
              <th className="num">Multi</th>
              <th className="num">Δ accuracy</th>
              <th className="num">95% interval</th>
              <th aria-label="Interval plot">
                <span className="plot-axis">
                  <span className="num">
                    {fmtPts(-domain, 0).replace(" pts", "")}
                  </span>
                  <span>0</span>
                  <span className="num">
                    {fmtPts(domain, 0).replace(" pts", "")}
                  </span>
                </span>
              </th>
              <th className="num" title="Multi correct, single not">
                Multi wins
              </th>
              <th className="num" title="Single correct, multi not">
                Single wins
              </th>
              <th className="num">Ties</th>
              <th className="num">Tokens ×</th>
              <th className="num">Cost ×</th>
              <th className="num">Latency ×</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(({ slice, comparison: c, single, multi }) => (
              <tr
                key={slice}
                className={slice === "all" ? "row-total" : undefined}
              >
                <th scope="row" title={SLICE_HINT[slice]}>
                  {slice === "all" ? (
                    SLICE_LABEL[slice]
                  ) : (
                    <span className={`dep dep-${slice}`}>
                      {SLICE_LABEL[slice]}
                    </span>
                  )}
                </th>
                <td className="num">{fmtInt(c?.n ?? single?.n ?? multi?.n)}</td>
                <td className="num">{fmtPct(single?.accuracy)}</td>
                <td className="num">{fmtPct(multi?.accuracy)}</td>
                <td
                  className={`num strong ${c ? (c.accuracy_delta > 0 ? "text-good" : c.accuracy_delta < 0 ? "text-bad" : "") : ""}`}
                >
                  {fmtPts(c?.accuracy_delta)}
                </td>
                <td className="num muted">
                  {fmtInterval(c?.accuracy_delta_ci, true)}
                </td>
                <td className="plot-cell">
                  {c && (
                    <DeltaPlot
                      delta={c.accuracy_delta}
                      ci={c.accuracy_delta_ci}
                      domain={domain}
                    />
                  )}
                </td>
                <td className="num">{fmtInt(c?.multi_wins)}</td>
                <td className="num">{fmtInt(c?.single_wins)}</td>
                <td className="num">{fmtInt(c?.ties)}</td>
                <td className="num">{fmtRatio(c?.token_ratio)}</td>
                <td className="num">{fmtRatio(c?.cost_ratio)}</td>
                <td className="num">{fmtRatio(c?.latency_ratio)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function ArmRow({
  arm,
  first,
  span,
}: {
  arm: ArmSummary;
  first: boolean;
  span: number;
}) {
  return (
    <tr className={first ? "group-start" : undefined}>
      {first && (
        <th scope="rowgroup" rowSpan={span} className="nowrap">
          {SLICE_LABEL[arm.slice]}
        </th>
      )}
      <td className="nowrap">
        {arm.mode === "multi" ? "Multi-agent" : "Single agent"}
      </td>
      <td className="num">{fmtInt(arm.n)}</td>
      <td className="num strong">{fmtPct(arm.accuracy)}</td>
      <td className="num muted">{fmtInterval(arm.accuracy_ci)}</td>
      <td className="num">{fmtPct(arm.fact_recall)}</td>
      <td className="num">{fmtPct(arm.citation_precision)}</td>
      <td className="num">{fmtPct(arm.citation_recall)}</td>
      <td className="num">{fmtTokens(arm.tokens_mean)}</td>
      <td className="num">{fmtUsd(arm.cost_usd_mean)}</td>
      <td className="num">{fmtSeconds(arm.latency_s_mean)}</td>
      <td className="num">{fmtSeconds(arm.latency_s_p95)}</td>
      <td className={arm.errors > 0 ? "num text-bad" : "num"}>
        {fmtInt(arm.errors)}
      </td>
    </tr>
  );
}

function ArmsTable({ report }: { report: StudyReport }) {
  const groups = sliceRows(report).map((row) =>
    [row.single, row.multi].filter((a): a is ArmSummary => a !== null),
  );
  return (
    <section className="panel">
      <h2 className="panel-title">Arms</h2>
      <div className="table-wrap">
        <table className="table">
          <thead>
            <tr>
              <th>Slice</th>
              <th>Arm</th>
              <th className="num">n</th>
              <th className="num">Accuracy</th>
              <th className="num">95% interval</th>
              <th className="num">Fact recall</th>
              <th className="num">Cit. precision</th>
              <th className="num">Cit. recall</th>
              <th className="num">Tokens (mean)</th>
              <th className="num">Cost (mean)</th>
              <th className="num">Latency (mean)</th>
              <th className="num">Latency (p95)</th>
              <th className="num">Errors</th>
            </tr>
          </thead>
          {groups.map((arms) => (
            <tbody key={arms[0]?.slice}>
              {arms.map((arm, i) => (
                <ArmRow
                  key={arm.mode}
                  arm={arm}
                  first={i === 0}
                  span={arms.length}
                />
              ))}
            </tbody>
          ))}
        </table>
      </div>
    </section>
  );
}

function OutcomeList({
  title,
  items,
  empty,
}: {
  title: string;
  items: readonly QuestionOutcome[];
  empty: string;
}) {
  return (
    <section className="panel">
      <h2 className="panel-title">
        {title} <span className="panel-count num">{items.length}</span>
      </h2>
      {items.length === 0 ? (
        <p className="muted">{empty}</p>
      ) : (
        <ol className="outcomes">
          {items.map((o) => (
            <li key={o.question_id} className="outcome">
              <p className="outcome-head">
                <code>{o.question_id}</code>
                <span className={`dep dep-${o.dependency}`}>
                  {o.dependency}
                </span>
                <span className="outcome-labels">
                  single <JudgeBadge label={o.single} /> multi{" "}
                  <JudgeBadge label={o.multi} />
                </span>
              </p>
              <p className="outcome-question">{o.question}</p>
              <p className="muted small num">
                {fmtTokens(o.single_tokens)} → {fmtTokens(o.multi_tokens)}{" "}
                tokens
                {o.single_tokens > 0 &&
                  ` (${fmtRatio(o.multi_tokens / o.single_tokens)})`}
              </p>
            </li>
          ))}
        </ol>
      )}
    </section>
  );
}

function ArmCells({ score }: { score: QuestionScore | null }) {
  if (!score)
    return (
      <td colSpan={4} className="muted arm-start">
        not scored
      </td>
    );
  return (
    <>
      <td className="arm-start">
        <Link
          to="/runs/$runId"
          params={{ runId: score.run_id }}
          title={score.judge.reason || "Open the run"}
        >
          <JudgeBadge label={score.judge.label} />
        </Link>
        {score.error && (
          <span className="badge badge-unsupported" title={score.error}>
            error
          </span>
        )}
      </td>
      <td className="num">{fmtPct(score.fact_recall)}</td>
      <td className="num nowrap" title="Citation precision / recall">
        {fmtPct(score.citation_precision)} / {fmtPct(score.citation_recall)}
      </td>
      <td className="num">{fmtTokens(score.usage.total_tokens)}</td>
    </>
  );
}

function ScoresTable({ runId }: { runId: string }) {
  const [filter, setFilter] = useState<Dependency | "all">("all");
  const scores = useQuery(studyScoresQuery(runId));
  const questions = useQuery(studyQuestionsQuery);
  const body = () => {
    if (scores.isPending) return <Loading what="scores" />;
    if (scores.isError)
      return (
        <ErrorState
          error={scores.error}
          onRetry={() => void scores.refetch()}
        />
      );
    const all = pivotScores(scores.data, questions.data ?? []);
    const rows =
      filter === "all"
        ? all
        : pivotScores(scores.data, questions.data ?? [], filter);
    const count = (d: Dependency | "all") =>
      (d === "all" ? all : all.filter((r) => r.dependency === d)).length;
    return (
      <>
        <div
          className="segmented"
          role="radiogroup"
          aria-label="Filter by dependency"
        >
          {(["all", ...DEPENDENCIES] as const).map((d) => (
            <button
              key={d}
              type="button"
              role="radio"
              aria-checked={filter === d}
              className={filter === d ? "seg seg-on" : "seg"}
              onClick={() => setFilter(d)}
            >
              {d === "all" ? "All" : SLICE_LABEL[d]}
              <span className="seg-count num">{count(d)}</span>
            </button>
          ))}
        </div>
        {rows.length === 0 ? (
          <p className="muted">
            No scored questions
            {filter === "all" ? "" : ` with ${filter} dependency`}.
          </p>
        ) : (
          <div className="table-wrap">
            <table className="table table-compact scores">
              <thead>
                <tr>
                  <th rowSpan={2}>Question</th>
                  <th rowSpan={2}>Dependency</th>
                  <th colSpan={4} className="arm-start">
                    Single agent
                  </th>
                  <th colSpan={4} className="arm-start">
                    Multi-agent
                  </th>
                  <th rowSpan={2}>Winner</th>
                </tr>
                <tr>
                  {[0, 1].map((i) => (
                    <SubHeads key={i} />
                  ))}
                </tr>
              </thead>
              <tbody>
                {rows.map((row) => {
                  const winner = outcome(row);
                  return (
                    <Fragment key={row.questionId}>
                      <tr>
                        <td className="cell-question">
                          <code>{row.questionId}</code> {row.question ?? ""}
                        </td>
                        <td>
                          <span className={`dep dep-${row.dependency}`}>
                            {row.dependency}
                          </span>
                        </td>
                        <ArmCells score={row.single} />
                        <ArmCells score={row.multi} />
                        <td
                          className={
                            winner === "multi"
                              ? "text-good"
                              : winner === "single"
                                ? "text-bad"
                                : "muted"
                          }
                        >
                          {winner ?? "—"}
                        </td>
                      </tr>
                      <tr className="row-traj">
                        <td colSpan={11}>
                          {row.single && (
                            <Trajectory
                              runId={row.single.run_id}
                              label="Single agent"
                            />
                          )}
                          {row.multi && (
                            <Trajectory
                              runId={row.multi.run_id}
                              label="Multi-agent"
                            />
                          )}
                        </td>
                      </tr>
                    </Fragment>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </>
    );
  };
  return (
    <section className="panel">
      <h2 className="panel-title">Per-question scores</h2>
      {body()}
    </section>
  );
}

function SubHeads() {
  return (
    <>
      <th className="arm-start">Judge</th>
      <th className="num">Recall</th>
      <th className="num">Cit. P / R</th>
      <th className="num">Tokens</th>
    </>
  );
}

export function StudyReportPage() {
  const { runId } = useParams({ from: "/study/$runId" });
  const report = useQuery(studyReportQuery(runId));
  if (report.isPending) return <Loading what="study report" />;
  if (report.isError)
    return (
      <ErrorState error={report.error} onRetry={() => void report.refetch()} />
    );
  const r = report.data;
  return (
    <>
      <div className="page-head">
        <p className="crumbs">
          <Link to="/study">Study</Link> / <code>{r.run_id}</code>
        </p>
        <h1>{r.name}</h1>
        <p className="muted small">
          {fmtDateTime(r.created_at)} · {fmtInt(r.questions)} questions · model{" "}
          <code>{r.model}</code> · judge <code>{r.judge_model}</code>
        </p>
      </div>
      {r.fake && <FakeBanner />}
      <ComparisonTable report={r} />
      <div className="two-col">
        <OutcomeList
          title="Where multi-agent won"
          items={r.multi_wins}
          empty="No question where only multi-agent was correct."
        />
        <OutcomeList
          title="Where multi-agent lost"
          items={r.multi_losses}
          empty="No question where only the single agent was correct."
        />
      </div>
      <ArmsTable report={r} />
      <ScoresTable runId={r.run_id} />
    </>
  );
}
