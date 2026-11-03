"""App factory: the API under /api/v1 and, when built, the dashboard at /."""

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.router import api_router
from app.config import ROOT, Settings, get_settings
from app.core.services import Services, build_services

WEB_DIST = ROOT / "web" / "dist"


def create_app(settings: Settings | None = None, services: Services | None = None) -> FastAPI:
    settings = settings or get_settings()
    app = FastAPI(title="Deep Research", version="0.1.0")
    app.state.services = services or build_services(settings)
    app.include_router(api_router)
    if WEB_DIST.is_dir():
        _serve_dashboard(app, WEB_DIST)
    return app


def _serve_dashboard(app: FastAPI, dist: Path) -> None:
    app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str) -> FileResponse:
        # Client-side routes (/runs/..., /study/...) all load the same page.
        if path.startswith("api/"):
            raise HTTPException(404)
        file = dist / path
        if path and file.is_file() and dist in file.resolve().parents:
            return FileResponse(file)
        return FileResponse(dist / "index.html")
