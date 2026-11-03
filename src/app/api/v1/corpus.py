from fastapi import APIRouter

from app.api.deps import ServicesDep
from app.schemas.api import CorpusOverview

router = APIRouter(prefix="/corpus", tags=["corpus"])


@router.get("")
def overview(services: ServicesDep) -> CorpusOverview:
    return CorpusOverview(stats=services.corpus.stats(), documents=services.corpus.documents())
