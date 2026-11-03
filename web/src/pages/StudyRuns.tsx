import { useQuery } from "@tanstack/react-query";
import { Link } from "@tanstack/react-router";
import { studyRunsQuery } from "../api.ts";
import { FakeBadge } from "../components/Badges.tsx";
import { Empty, ErrorState, Loading } from "../components/States.tsx";
import { fmtDateTime, fmtInt } from "../format.ts";

export function StudyRunsPage() {
  const runs = useQuery({
    ...studyRunsQuery,
    // Follow a running study until it is done.
    refetchInterval: (query) => (query.state.data?.some((r) => r.status === "running") ? 5_000 : false),
  });
  return (
    <>
      <div className="page-head">
        <h1>Study</h1>
        <p className="muted">
          Single agent vs multi-agent on the same questions and the same budget, split by how much each question's
          subtasks depend on each other.
        </p>
      </div>
      {runs.isPending ? (
        <Loading what="study runs" />
      ) : runs.isError ? (
        <ErrorState error={runs.error} onRetry={() => void runs.refetch()} />
      ) : runs.data.length === 0 ? (
        <Empty title="No study runs yet">
          <p className="state-detail">Run the study with the fake model (it checks the pipeline end to end):</p>
          <pre className="command">make study</pre>
          <p className="state-detail">Then reload this page.</p>
        </Empty>
      ) : (
        <div className="table-wrap">
          <table className="table">
            <thead>
              <tr>
                <th>Name</th>
                <th>Created</th>
                <th>Status</th>
                <th>Model</th>
                <th className="num">Questions</th>
              </tr>
            </thead>
            <tbody>
              {runs.data.map((run) => (
                <tr key={run.run_id}>
                  <td className="cell-question">
                    {run.status === "done" ? (
                      <Link to="/study/$runId" params={{ runId: run.run_id }}>
                        {run.name}
                      </Link>
                    ) : (
                      <span>{run.name}</span>
                    )}
                    {run.fake && <FakeBadge title="Produced with the fake model: these numbers check the pipeline" />}
                  </td>
                  <td className="nowrap muted">{fmtDateTime(run.created_at)}</td>
                  <td>
                    <span className={`pill pill-${run.status}`} title={run.error ?? undefined}>
                      <span className="pill-dot" aria-hidden="true" />
                      {run.status}
                    </span>
                    {run.error && <span className="small text-bad"> {run.error}</span>}
                  </td>
                  <td>
                    <code>{run.model}</code>
                  </td>
                  <td className="num">{fmtInt(run.questions)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </>
  );
}
