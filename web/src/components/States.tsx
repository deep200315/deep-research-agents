import type { ReactNode } from "react";
import { ApiError } from "../api.ts";

export function Loading({ what }: { what: string }) {
  return (
    <p className="state" role="status" aria-live="polite">
      Loading {what}…
    </p>
  );
}

export function ErrorState({ error, onRetry }: { error: Error; onRetry?: () => void }) {
  const notFound = error instanceof ApiError && error.status === 404;
  const offline = !(error instanceof ApiError) || error.status >= 500;
  return (
    <div className="state state-error" role="alert">
      <p className="state-title">{notFound ? "Not found" : "Could not load data"}</p>
      <p className="state-detail">{error.message}</p>
      {offline && (
        <p className="state-detail">
          Is the API running on port 8006? Start it with <code>make run</code>.
        </p>
      )}
      {onRetry && !notFound && (
        <button type="button" className="button" onClick={onRetry}>
          Retry
        </button>
      )}
    </div>
  );
}

export function Empty({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="state">
      <p className="state-title">{title}</p>
      {children}
    </div>
  );
}
