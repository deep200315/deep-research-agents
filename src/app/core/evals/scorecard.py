"""The results table of EVALS.md, generated from a committed study (ENGINEERING.md §13).

Every number comes from the committed runlog records through the study's own metric code; the eval
gate checks that EVALS.md holds exactly this table, so the scorecard cannot drift from the data.
"""

from collections.abc import Callable, Sequence
from pathlib import Path
from statistics import fmean

from app.config import ROOT
from app.core.evals.gate import Committed, load_committed, rescore, scores_of
from app.core.study.metrics import bootstrap_ci, paired_bootstrap_ci, paired_ratio_ci
from app.schemas.study import Interval, QuestionScore

BEGIN, END = "<!-- scorecard:begin -->", "<!-- scorecard:end -->"
SLICES = ("independent", "partial", "strong", "all")


def _pct(value: float, ci: Interval) -> str:
    return f"{value * 100:.1f}% [{ci.low * 100:.1f}, {ci.high * 100:.1f}]"


def _pts(value: float, ci: Interval) -> str:
    return f"{value * 100:+.1f} pts [{ci.low * 100:+.1f}, {ci.high * 100:+.1f}]"


def _num(value: float, ci: Interval, unit: str) -> str:
    digits = 0 if value >= 100 else 1
    return f"{value:,.{digits}f}{unit} [{ci.low:,.{digits}f}, {ci.high:,.{digits}f}]"


def _ratio(value: float, ci: Interval | None) -> str:
    return f"{value:.2f}x" + (f" [{ci.low:.2f}, {ci.high:.2f}]" if ci else "")


Value = Callable[[QuestionScore], float | None]


def _paired(scores: Sequence[QuestionScore], value: Value) -> tuple[list[float], list[float]]:
    single = {s.question_id: value(s) for s in scores if s.mode.value == "single"}
    multi = {s.question_id: value(s) for s in scores if s.mode.value == "multi"}
    keys = sorted(k for k in single.keys() & multi.keys() if None not in (single[k], multi[k]))
    return [float(single[k]) for k in keys], [float(multi[k]) for k in keys]  # type: ignore[arg-type]


def _arm(scores: Sequence[QuestionScore], mode: str, value: Value) -> list[float]:
    return [float(v) for s in scores if s.mode.value == mode and (v := value(s)) is not None]


def table(run_id: str, root: Path = ROOT) -> str:
    committed: Committed = load_committed(run_id, root)
    _, report = rescore(run_id, root)
    scores = scores_of(committed)
    short = run_id[:8]
    rows: list[list[str]] = []
    arms = {(a.mode.value, str(a.slice)): a for a in report.arms}
    comparisons = {str(c.slice): c for c in report.comparisons}
    for i, slice_ in enumerate(SLICES, 1):
        s, m, c = arms[("single", slice_)], arms[("multi", slice_)], comparisons[slice_]
        rows.append(
            [
                f"A{i}",
                "Answer accuracy (judge: correct)",
                slice_,
                str(c.n),
                _pct(s.accuracy, s.accuracy_ci),
                _pct(m.accuracy, m.accuracy_ci),
                _pts(c.accuracy_delta, c.accuracy_delta_ci),
                short,
            ]
        )

    def rate_row(row_id: str, name: str, value: Value) -> list[str]:
        single, multi = _paired(scores, value)
        s_all, m_all = _arm(scores, "single", value), _arm(scores, "multi", value)
        n = f"{len(s_all)} / {len(m_all)}" + (
            f" ({len(single)} paired)" if len(single) not in (len(s_all), len(m_all)) else ""
        )
        return [
            row_id,
            name,
            "all",
            n,
            _pct(fmean(s_all), bootstrap_ci(s_all)),
            _pct(fmean(m_all), bootstrap_ci(m_all)),
            _pts(fmean(multi) - fmean(single), paired_bootstrap_ci(multi, single)),
            short,
        ]

    def ratio_row(row_id: str, name: str, value: Value, unit: str) -> list[str]:
        single, multi = _paired(scores, value)
        ratio = fmean(multi) / fmean(single)
        return [
            row_id,
            name,
            "all",
            str(len(single)),
            _num(fmean(single), bootstrap_ci(single), unit),
            _num(fmean(multi), bootstrap_ci(multi), unit),
            "multi / single " + _ratio(ratio, paired_ratio_ci(multi, single)),
            short,
        ]

    rows.append(
        rate_row("S1", "Citation precision (answers that cited)", lambda s: s.citation_precision)
    )
    rows.append(rate_row("S2", "Citation recall", lambda s: s.citation_recall))
    rows.append(rate_row("S3", "Supported-claim rate (citation agent)", lambda s: s.supported_rate))
    rows.append(rate_row("S4", "Fact recall (no model)", lambda s: s.fact_recall))
    budget = {(i.item_id, i.arm): bool(i.metrics.get("budget_exhausted")) for i in committed.items}
    rows.append(
        rate_row(
            "S5",
            "Budget exhausted (share of answers)",
            lambda s: float(budget[(s.question_id, s.mode.value)]),
        )
    )
    rows.append(ratio_row("S6", "Tokens per answer, research", lambda s: s.usage.total_tokens, ""))
    rows.append(ratio_row("S7", "Answer latency", lambda s: s.latency_s, " s"))
    header = [
        "ID",
        "Metric",
        "Questions",
        "n",
        "Single (95% CI)",
        "Multi (95% CI)",
        "Multi vs single (95% CI)",
        "Run",
    ]
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def embedded(evals_md: Path) -> str | None:
    """The table between the scorecard markers in EVALS.md, or None if they are missing."""
    text = evals_md.read_text(encoding="utf-8")
    if BEGIN not in text or END not in text:
        return None
    return text.split(BEGIN, 1)[1].split(END, 1)[0].strip()
