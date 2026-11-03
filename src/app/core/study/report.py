"""Builds the arm-vs-arm study report from per-answer scores.

Every slice ("all" and each dependency level) gets one `ArmSummary` per mode and, when both modes
ran, one paired `Comparison` over the questions both arms have a score for. Failed answers stay
in: they count as not correct, and `errors` says how many there were.
"""

from collections.abc import Sequence
from datetime import datetime
from statistics import fmean
from typing import Literal

from app.core.study.metrics import bootstrap_ci, paired_bootstrap_ci, quantile
from app.schemas.research import Mode
from app.schemas.study import (
    ArmSummary,
    Comparison,
    Dependency,
    QuestionOutcome,
    QuestionScore,
    StudyQuestion,
    StudyReport,
)

Slice = Literal["all"] | Dependency
SLICES: list[Slice] = ["all", *Dependency]


def _in_slice(score: QuestionScore, slice_: Slice) -> bool:
    return slice_ == "all" or score.dependency == slice_


def _ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def arm_summary(mode: Mode, slice_: Slice, scores: Sequence[QuestionScore]) -> ArmSummary:
    correct = [float(s.correct) for s in scores]
    precisions = [s.citation_precision for s in scores if s.citation_precision is not None]
    latencies = [s.latency_s for s in scores]
    return ArmSummary(
        mode=mode,
        slice=slice_,
        n=len(scores),
        accuracy=fmean(correct),
        accuracy_ci=bootstrap_ci(correct),
        fact_recall=fmean(s.fact_recall for s in scores),
        citation_precision=fmean(precisions) if precisions else None,
        citation_recall=fmean(s.citation_recall for s in scores),
        tokens_mean=fmean(s.usage.total_tokens for s in scores),
        cost_usd_mean=fmean(s.usage.cost_usd for s in scores),
        latency_s_mean=fmean(latencies),
        latency_s_p95=quantile(latencies, 0.95),
        errors=sum(1 for s in scores if s.error),
    )


def compare(slice_: Slice, pairs: Sequence[tuple[QuestionScore, QuestionScore]]) -> Comparison:
    """Multi vs single over (single, multi) score pairs for the same questions."""
    single = [float(s.correct) for s, _ in pairs]
    multi = [float(m.correct) for _, m in pairs]
    multi_wins = sum(1 for s, m in pairs if m.correct and not s.correct)
    single_wins = sum(1 for s, m in pairs if s.correct and not m.correct)
    single_acc, multi_acc = fmean(single), fmean(multi)
    return Comparison(
        slice=slice_,
        n=len(pairs),
        multi_wins=multi_wins,
        single_wins=single_wins,
        ties=len(pairs) - multi_wins - single_wins,
        accuracy_delta=multi_acc - single_acc,
        accuracy_delta_ci=paired_bootstrap_ci(multi, single),
        relative_accuracy_change=_ratio(multi_acc - single_acc, single_acc),
        token_ratio=_ratio(
            fmean(m.usage.total_tokens for _, m in pairs),
            fmean(s.usage.total_tokens for s, _ in pairs),
        ),
        cost_ratio=_ratio(
            fmean(m.usage.cost_usd for _, m in pairs), fmean(s.usage.cost_usd for s, _ in pairs)
        ),
        latency_ratio=_ratio(
            fmean(m.latency_s for _, m in pairs), fmean(s.latency_s for s, _ in pairs)
        ),
    )


def _outcome(
    single: QuestionScore, multi: QuestionScore, question: StudyQuestion
) -> QuestionOutcome:
    return QuestionOutcome(
        question_id=question.id,
        dependency=question.dependency,
        question=question.question,
        single=single.judge.label,
        multi=multi.judge.label,
        single_tokens=single.usage.total_tokens,
        multi_tokens=multi.usage.total_tokens,
    )


def build_report(
    scores: Sequence[QuestionScore],
    questions: Sequence[StudyQuestion],
    *,
    run_id: str,
    name: str,
    created_at: datetime,
    fake: bool,
    model: str,
    judge_model: str,
) -> StudyReport:
    ordered = sorted(scores, key=lambda s: (s.question_id, s.mode.value))
    arms = [
        arm_summary(mode, slice_, chosen)
        for mode in Mode
        for slice_ in SLICES
        if (chosen := [s for s in ordered if s.mode == mode and _in_slice(s, slice_)])
    ]
    single = {s.question_id: s for s in ordered if s.mode == Mode.SINGLE}
    multi = {s.question_id: s for s in ordered if s.mode == Mode.MULTI}
    pairs = [(single[qid], multi[qid]) for qid in sorted(single.keys() & multi.keys())]
    comparisons = [
        compare(slice_, paired)
        for slice_ in SLICES
        if (paired := [p for p in pairs if _in_slice(p[0], slice_)])
    ]
    by_id = {q.id: q for q in questions}
    return StudyReport(
        run_id=run_id,
        name=name,
        created_at=created_at,
        fake=fake,
        model=model,
        judge_model=judge_model,
        questions=len({s.question_id for s in ordered}),
        arms=arms,
        comparisons=comparisons,
        multi_wins=[
            _outcome(s, m, by_id[s.question_id]) for s, m in pairs if m.correct and not s.correct
        ],
        multi_losses=[
            _outcome(s, m, by_id[s.question_id]) for s, m in pairs if s.correct and not m.correct
        ],
    )
