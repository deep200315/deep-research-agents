"""Loads a study run written elsewhere (a GPU box, another machine) into the local database."""

from pathlib import Path

from app.core.run_store import RunStore
from app.core.study_service import StudyRunFile
from app.schemas.research import ResearchResult
from app.schemas.study import QuestionScore, StudyReport


def import_study(store: RunStore, run_dir: Path) -> str:
    """Import `config.json`, `answers.jsonl`, `scores.jsonl` and `report.json` (if the run
    finished). Returns the run id; refuses a run that is already in the database."""
    run = StudyRunFile.model_validate_json((run_dir / "config.json").read_text())
    if any(s.run_id == run.run_id for s in store.list_studies()):
        raise ValueError(f"study run {run.run_id} is already imported")
    answers = [
        ResearchResult.model_validate_json(line)
        for line in (run_dir / "answers.jsonl").read_text().splitlines()
        if line
    ]
    scores = [
        QuestionScore.model_validate_json(line)
        for line in (run_dir / "scores.jsonl").read_text().splitlines()
        if line
    ]
    report_path = run_dir / "report.json"
    report = (
        StudyReport.model_validate_json(report_path.read_text()) if report_path.exists() else None
    )
    store.start_study(run.run_id, run.config, fake=run.fake, model=run.model)
    for answer in answers:
        store.save_research(answer, study_run_id=run.run_id)
    for score in scores:
        store.save_score(run.run_id, score)
    store.finish_study(
        run.run_id, report, error=None if report else "stopped early: no report.json"
    )
    return run.run_id
