from fastapi import APIRouter

from app.api.v1 import corpus, research, study, system

api_router = APIRouter(prefix="/api/v1")
for module in (system, corpus, research, study):
    api_router.include_router(module.router)
