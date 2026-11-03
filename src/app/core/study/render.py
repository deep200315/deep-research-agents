"""Markdown for `report.md`: the comparison by dependency, both arms, and the win and loss lists."""

from app.schemas.study import Interval, QuestionOutcome, StudyReport

FAKE_BANNER = (
    "> **Produced with the fake LLM: these numbers check the pipeline; they are not findings.**"
)


def _cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|")


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _pct_ci(value: float, ci: Interval) -> str:
    return f"{value * 100:.1f}% [{ci.low * 100:.1f}, {ci.high * 100:.1f}]"


def _pts(value: float, ci: Interval) -> str:
    return f"{value * 100:+.1f} pts [{ci.low * 100:+.1f}, {ci.high * 100:+.1f}]"


def _x(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}x"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return lines


def _outcomes(outcomes: list[QuestionOutcome]) -> list[str]:
    if not outcomes:
        return ["None."]
    return _table(
        ["id", "dependency", "question", "single", "multi", "single tokens", "multi tokens"],
        [
            [
                o.question_id,
                o.dependency.value,
                _cell(o.question),
                o.single,
                o.multi,
                f"{o.single_tokens:,}",
                f"{o.multi_tokens:,}",
            ]
            for o in outcomes
        ],
    )


def render_markdown(report: StudyReport) -> str:
    lines: list[str] = []
    if report.fake:
        lines += [FAKE_BANNER, ""]
    lines += [
        f"# Study: {_cell(report.name)}",
        "",
        f"- Run: `{report.run_id}`, {report.created_at.isoformat(timespec='seconds')}",
        f"- Model: `{report.model}`; judge: `{report.judge_model}`",
        f"- Questions: {report.questions}",
        "",
        "## Multi-agent vs single-agent, by dependency",
        "",
        "Paired over the questions both arms answered. A win means one arm's answer was judged "
        "correct and the other's was not. Accuracy delta is multi minus single, with a 95% paired "
        "bootstrap interval. Ratios are multi / single means.",
        "",
    ]
    if report.comparisons:
        lines += _table(
            [
                "slice",
                "n",
                "multi wins",
                "single wins",
                "ties",
                "accuracy delta",
                "relative change",
                "token ratio",
                "cost ratio",
                "latency ratio",
            ],
            [
                [
                    str(c.slice),
                    str(c.n),
                    str(c.multi_wins),
                    str(c.single_wins),
                    str(c.ties),
                    _pts(c.accuracy_delta, c.accuracy_delta_ci),
                    _pct(c.relative_accuracy_change),
                    _x(c.token_ratio),
                    _x(c.cost_ratio),
                    _x(c.latency_ratio),
                ]
                for c in report.comparisons
            ],
        )
    else:
        lines.append("No paired questions: the run did not include both arms.")
    # No model prices configured (DRA_MODEL_PRICES): cost is unknown, not zero.
    priced = any(a.cost_usd_mean > 0 for a in report.arms)
    lines += [
        "",
        "## Arms",
        "",
        "Accuracy is the share judged correct, with a 95% bootstrap interval."
        + ("" if priced else " Cost is unpriced: no model prices were configured."),
        "",
    ]
    lines += _table(
        [
            "arm",
            "slice",
            "n",
            "accuracy",
            "fact recall",
            "citation precision",
            "citation recall",
            "tokens (mean)",
            "cost USD (mean)",
            "latency s (mean)",
            "latency s (p95)",
            "errors",
        ],
        [
            [
                a.mode.value,
                str(a.slice),
                str(a.n),
                _pct_ci(a.accuracy, a.accuracy_ci),
                _pct(a.fact_recall),
                _pct(a.citation_precision),
                _pct(a.citation_recall),
                f"{a.tokens_mean:,.0f}",
                f"{a.cost_usd_mean:.4f}" if priced else "unpriced",
                f"{a.latency_s_mean:.2f}",
                f"{a.latency_s_p95:.2f}",
                str(a.errors),
            ]
            for a in report.arms
        ],
    )
    lines += ["", "## Where multi-agent wins", ""]
    lines += _outcomes(report.multi_wins)
    lines += ["", "## Where multi-agent loses", ""]
    lines += _outcomes(report.multi_losses)
    return "\n".join(lines) + "\n"
