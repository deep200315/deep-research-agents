from fastapi import APIRouter, HTTPException

from app.api.deps import ServicesDep
from app.core.study.questions import load_questions
from app.schemas.study import QuestionScore, StudyQuestion, StudyReport, StudyRunSummary

router = APIRouter(prefix="/study", tags=["study"])


@router.get("/questions")
def questions(services: ServicesDep) -> list[StudyQuestion]:
    return load_questions(services.settings.questions_dir)


@router.get("/runs")
def runs(services: ServicesDep) -> list[StudyRunSummary]:
    return services.runs.list_studies()


@router.get("/runs/{run_id}")
def report(run_id: str, services: ServicesDep) -> StudyReport:
    found = services.runs.get_report(run_id)
    if found is None:
        raise HTTPException(404, f"no finished study run {run_id}")
    return found


@router.get("/runs/{run_id}/scores")
def scores(run_id: str, services: ServicesDep) -> list[QuestionScore]:
    return services.runs.get_scores(run_id)
