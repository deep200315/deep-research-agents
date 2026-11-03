from fastapi import APIRouter

from app.api.deps import ServicesDep
from app.schemas.api import BudgetStatus, Health

router = APIRouter(tags=["system"])


@router.get("/health")
def health(services: ServicesDep) -> Health:
    return Health(fake=services.models.fake)


@router.get("/budget")
def budget(services: ServicesDep) -> BudgetStatus:
    return services.budget_status()
