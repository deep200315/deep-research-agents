import { createRootRoute, createRoute, createRouter } from "@tanstack/react-router";
import { Layout, NotFound } from "./components/Layout.tsx";
import { AskPage } from "./pages/Ask.tsx";
import { CorpusPage } from "./pages/Corpus.tsx";
import { RunDetailPage } from "./pages/RunDetail.tsx";
import { RunsPage } from "./pages/Runs.tsx";
import { StudyReportPage } from "./pages/StudyReport.tsx";
import { StudyRunsPage } from "./pages/StudyRuns.tsx";

const rootRoute = createRootRoute({ component: Layout, notFoundComponent: NotFound });

const askRoute = createRoute({ getParentRoute: () => rootRoute, path: "/", component: AskPage });
const runsRoute = createRoute({ getParentRoute: () => rootRoute, path: "/runs", component: RunsPage });
const runDetailRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/runs/$runId",
  component: RunDetailPage,
});
const studyRunsRoute = createRoute({ getParentRoute: () => rootRoute, path: "/study", component: StudyRunsPage });
const studyReportRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/study/$runId",
  component: StudyReportPage,
});
const corpusRoute = createRoute({ getParentRoute: () => rootRoute, path: "/corpus", component: CorpusPage });

export const router = createRouter({
  routeTree: rootRoute.addChildren([askRoute, runsRoute, runDetailRoute, studyRunsRoute, studyReportRoute, corpusRoute]),
  defaultPreload: "intent",
  scrollRestoration: true,
});

declare module "@tanstack/react-router" {
  interface Register {
    router: typeof router;
  }
}
