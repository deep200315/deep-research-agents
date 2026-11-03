import { useQuery } from "@tanstack/react-query";
import { useState, type FormEvent, type KeyboardEvent } from "react";
import { budgetQuery, DEPENDENCIES, studyQuestionsQuery, type Dependency, type Mode } from "../api.ts";
import { RunView } from "../components/Research.tsx";
import { isRunning } from "../live.ts";
import { useResearchStream } from "../useResearchStream.ts";

const MIN_CHARS = 5;
const MAX_CHARS = 1000;

const FALLBACK_SAMPLES: { question: string; dependency: Dependency | null }[] = [
  { question: "What is the periodicity of updating KYC for high-risk customers?", dependency: null },
];

const MODES: { mode: Mode; label: string; hint: string }[] = [
  { mode: "multi", label: "Multi-agent", hint: "A lead agent plans, 3–5 subagents research in parallel, a citation agent checks every claim." },
  { mode: "single", label: "Single agent", hint: "One agent researches and answers on the same budget; the citation agent still checks every claim." },
];

/** Two study questions per dependency level, so the samples show breadth as well as chains. */
function useSamples() {
  const questions = useQuery(studyQuestionsQuery);
  if (!questions.data || questions.data.length === 0) return FALLBACK_SAMPLES;
  return DEPENDENCIES.flatMap((dep) =>
    questions.data
      .filter((q) => q.dependency === dep)
      .slice(0, 2)
      .map((q) => ({ question: q.question, dependency: dep })),
  );
}

export function AskPage() {
  const [question, setQuestion] = useState("");
  const [mode, setMode] = useState<Mode>("multi");
  const { state, start, stop } = useResearchStream();
  const budget = useQuery(budgetQuery);
  const samples = useSamples();
  const running = isRunning(state);
  const trimmed = question.trim();
  const valid = trimmed.length >= MIN_CHARS && trimmed.length <= MAX_CHARS;

  const submit = (e?: FormEvent) => {
    e?.preventDefault();
    if (valid && !running) start({ question: trimmed, mode });
  };
  const onKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) submit();
  };

  return (
    <>
      <form className="ask" onSubmit={submit}>
        <label htmlFor="question" className="ask-label">
          Research question
        </label>
        <textarea
          id="question"
          className="ask-input"
          rows={3}
          maxLength={MAX_CHARS}
          placeholder="Ask about RBI or SEBI rules, e.g. what changed in a master direction and what it requires of banks"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={onKeyDown}
          disabled={running}
        />
        <div className="ask-row">
          <div className="segmented" role="radiogroup" aria-label="Mode">
            {MODES.map((m) => (
              <button
                key={m.mode}
                type="button"
                role="radio"
                aria-checked={mode === m.mode}
                className={mode === m.mode ? "seg seg-on" : "seg"}
                onClick={() => setMode(m.mode)}
                disabled={running}
                title={m.hint}
              >
                {m.label}
              </button>
            ))}
          </div>
          <span className="ask-hint muted small">{MODES.find((m) => m.mode === mode)?.hint}</span>
          <span className="ask-actions">
            <span className={`num small ${trimmed.length > 0 && !valid ? "text-bad" : "muted"}`}>
              {trimmed.length}/{MAX_CHARS}
            </span>
            {running ? (
              <button type="button" className="button" onClick={stop}>
                Stop
              </button>
            ) : (
              <button type="submit" className="button button-primary" disabled={!valid} title="Run (⌘/Ctrl + Enter)">
                Run research
              </button>
            )}
          </span>
        </div>
        <div className="samples">
          <span className="eyebrow">Try</span>
          {samples.map((s) => (
            <button
              key={s.question}
              type="button"
              className="sample"
              onClick={() => setQuestion(s.question)}
              disabled={running}
            >
              {s.dependency && <span className={`dep dep-${s.dependency}`}>{s.dependency}</span>}
              {s.question}
            </button>
          ))}
        </div>
      </form>
      {state.phase === "idle" ? (
        <p className="muted intro">
          Answers are built from claims. Each claim cites passages from the RBI/SEBI corpus; the citation agent checks
          every claim against its passages and drops the unsupported ones.
        </p>
      ) : (
        <RunView state={state} fake={state.result?.fake ?? budget.data?.fake ?? false} live />
      )}
    </>
  );
}
