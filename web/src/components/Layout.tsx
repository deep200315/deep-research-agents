import { useQuery } from "@tanstack/react-query";
import { Link, Outlet } from "@tanstack/react-router";
import { budgetQuery } from "../api.ts";
import { fmtInt } from "../format.ts";
import { FakeBadge } from "./Badges.tsx";

function BudgetStatusView() {
  const budget = useQuery({ ...budgetQuery, refetchInterval: 15_000 });
  if (budget.isPending) return <span className="budget">Model budget …</span>;
  if (budget.isError)
    return (
      <span className="budget budget-down" title={budget.error.message}>
        <span className="status-dot" aria-hidden="true" />
        API unreachable
      </span>
    );
  const b = budget.data;
  const stopped = b.stopped_reason !== null;
  const atLimit = !b.fake && b.calls_used >= b.hard_limit;
  const title = stopped
    ? `Model calls stopped: ${b.stopped_reason ?? ""}`
    : atLimit
      ? "The hard limit on real model calls is used up"
      : "Real model calls used against the hard limit";
  return (
    <div className={`budget${stopped || atLimit ? " budget-warn" : ""}`} title={title}>
      {b.fake && <FakeBadge />}
      <span className="budget-model">
        {b.provider} · {b.model}
      </span>
      <span className="budget-calls">
        {fmtInt(b.calls_used)} / {fmtInt(b.hard_limit)} calls
      </span>
      {stopped && <span className="budget-stopped">stopped</span>}
    </div>
  );
}

export function Layout() {
  return (
    <>
      <header className="site-header">
        <div className="site-header-inner">
          <Link to="/" className="brand">
            Deep Research
            <span className="brand-sub">RBI · SEBI</span>
          </Link>
          <nav className="nav" aria-label="Main">
            <Link to="/" activeOptions={{ exact: true }} activeProps={{ className: "active" }}>
              Ask
            </Link>
            <Link to="/runs" activeProps={{ className: "active" }}>
              Runs
            </Link>
            <Link to="/study" activeProps={{ className: "active" }}>
              Study
            </Link>
            <Link to="/corpus" activeProps={{ className: "active" }}>
              Corpus
            </Link>
          </nav>
          <BudgetStatusView />
        </div>
      </header>
      <main className="page">
        <Outlet />
      </main>
    </>
  );
}

export function NotFound() {
  return (
    <div className="state">
      <p className="state-title">Page not found</p>
      <p className="state-detail">
        <Link to="/">Back to Ask</Link>
      </p>
    </div>
  );
}
