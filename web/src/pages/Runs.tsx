import { useQuery } from "@tanstack/react-query";
import { Link } from "@tanstack/react-router";
import { researchRunsQuery } from "../api.ts";
import { FakeBadge, ModeBadge } from "../components/Badges.tsx";
import { Empty, ErrorState, Loading } from "../components/States.tsx";
import { fmtDateTime, fmtInt, fmtPct, fmtSeconds, fmtTokens } from "../format.ts";

export function RunsPage() {
  const runs = useQuery(researchRunsQuery);
  return (
    <>
      <div className="page-head">
        <h1>Runs</h1>
        <p className="muted">The latest 50 questions asked here or from the CLI. Study runs are under Study.</p>
      </div>
      {runs.isPending ? (
        <Loading what="runs" />
      ) : runs.isError ? (
        <ErrorState error={runs.error} onRetry={() => void runs.refetch()} />
      ) : runs.data.length === 0 ? (
        <Empty title="No runs yet">
          <p className="state-detail">
            Ask a question on the <Link to="/">Ask</Link> page, or from the command line:
          </p>
          <pre className="command">make ask Q="What is the periodicity of updating KYC for high-risk customers?"</pre>
        </Empty>
      ) : (
        <div className="table-wrap">
          <table className="table">
            <thead>
              <tr>
                <th>Started</th>
                <th>Question</th>
                <th>Mode</th>
                <th className="num">Claims</th>
                <th className="num">Supported</th>
                <th className="num">Tokens</th>
                <th className="num">Latency</th>
              </tr>
            </thead>
            <tbody>
              {runs.data.map((run) => (
                <tr key={run.run_id}>
                  <td className="nowrap muted">{fmtDateTime(run.created_at)}</td>
                  <td className="cell-question">
                    <Link to="/runs/$runId" params={{ runId: run.run_id }}>
                      {run.question}
                    </Link>
                    {run.fake && <FakeBadge />}
                    {run.error && (
                      <span className="badge badge-unsupported" title={run.error}>
                        error
                      </span>
                    )}
                  </td>
                  <td>
                    <ModeBadge mode={run.mode} />
                  </td>
                  <td className="num">{fmtInt(run.claims)}</td>
                  <td className="num">{fmtPct(run.supported_rate)}</td>
                  <td className="num">{fmtTokens(run.total_tokens)}</td>
                  <td className="num">{fmtSeconds(run.latency_s)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </>
  );
}
