from datetime import UTC, datetime
from pathlib import Path

import pytest

from app.core.run_store import RunStore
from app.core.study.importer import import_study
from app.core.study.report import build_report
from app.core.study_service import StudyRunFile
from app.db.session import Database
from app.schemas.research import Budget, Mode, Usage
from app.schemas.study import Dependency, JudgeVerdict, QuestionScore, StudyRunConfig
from tests.test_run_store import _result

pytestmark = pytest.mark.integration


def _write_run(run_dir: Path, *, finished: bool) -> None:
    run_dir.mkdir(parents=True)
    config = StudyRunConfig(
        name="gpu", budget=Budget(max_requests=24, max_tool_calls=12, max_tokens=50_000)
    )
    created = datetime.now(UTC)
    run = StudyRunFile(
        run_id="s9", created_at=created, fake=False, model="m", judge_model="j", config=config
    )
    (run_dir / "config.json").write_text(run.model_dump_json())
    answer = _result("r9")
    (run_dir / "answers.jsonl").write_text(answer.model_dump_json() + "\n")
    scores = [
        QuestionScore(
            question_id="q001",
            mode=mode,
            dependency=Dependency.INDEPENDENT,
            fact_recall=1.0,
            facts_hit=["two years"],
            judge=JudgeVerdict(label="correct", reason="ok", fake=False),
            citation_precision=1.0,
            citation_recall=1.0,
            cited=1,
            supported_rate=1.0,
            usage=Usage(requests=3, input_tokens=100, output_tokens=10),
            latency_s=1.0,
            run_id="r9",
        )
        for mode in (Mode.SINGLE, Mode.MULTI)
    ]
    (run_dir / "scores.jsonl").write_text("".join(s.model_dump_json() + "\n" for s in scores))
    if finished:
        report = build_report(
            scores,
            [],
            run_id="s9",
            name="gpu",
            created_at=created,
            fake=False,
            model="m",
            judge_model="j",
        )
        (run_dir / "report.json").write_text(report.model_dump_json())


@pytest.mark.parametrize("finished", [True, False])
def test_import_loads_a_run_once(tmp_path: Path, finished: bool) -> None:
    _write_run(tmp_path / "run", finished=finished)
    store = RunStore(Database(f"sqlite:///{tmp_path}/t.db"))
    assert import_study(store, tmp_path / "run") == "s9"
    [summary] = store.list_studies()
    assert summary.status == ("done" if finished else "failed")
    assert len(store.get_scores("s9")) == 2
    assert store.get_research("r9") is not None
    assert (store.get_report("s9") is not None) == finished
    with pytest.raises(ValueError, match="already imported"):
        import_study(store, tmp_path / "run")
