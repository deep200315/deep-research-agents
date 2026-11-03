import { useQueryClient } from "@tanstack/react-query";
import { useCallback, useEffect, useReducer, useRef } from "react";
import { budgetQuery, researchRunsQuery, streamResearch, type ResearchRequest } from "./api.ts";
import { initialLive, liveReducer } from "./live.ts";

/** Runs one research question at a time and folds its live events into lane state. */
export function useResearchStream() {
  const [state, dispatch] = useReducer(liveReducer, initialLive);
  const closeRef = useRef<(() => void) | null>(null);
  const queryClient = useQueryClient();

  const start = useCallback(
    (request: ResearchRequest) => {
      closeRef.current?.();
      dispatch({ type: "start", question: request.question, mode: request.mode });
      closeRef.current = streamResearch(request, {
        onEvent: (event) => {
          dispatch({ type: "event", event });
          if (event.kind === "run_finished" || event.kind === "run_failed") {
            void queryClient.invalidateQueries({ queryKey: researchRunsQuery.queryKey });
            void queryClient.invalidateQueries({ queryKey: budgetQuery.queryKey });
          }
        },
        onError: (message) => dispatch({ type: "connection_error", message }),
      });
    },
    [queryClient],
  );

  const stop = useCallback(() => {
    closeRef.current?.();
    closeRef.current = null;
    dispatch({ type: "stop" });
  }, []);

  useEffect(() => () => closeRef.current?.(), []);

  return { state, start, stop };
}
