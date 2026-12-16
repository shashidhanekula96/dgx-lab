"""FastAPI application factory for the DGX Lab control plane (loopback-only)."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from dgx_lab import __version__
from dgx_lab.api.routes import router
from dgx_lab.ports import API_PORT, UI_PORT


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def create_app(*, serve_frontend: bool = True) -> FastAPI:
    app = FastAPI(
        title="DGX Lab",
        description="Local benchmark, eval and fine-tuning lab for open LLMs",
        version=__version__,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            f"http://{host}:{port}" for host in ("127.0.0.1", "localhost") for port in {API_PORT, UI_PORT}
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router, prefix="/api")

    if not serve_frontend:
        return app

    web_dist = repo_root() / "web" / "dist"
    assets = web_dist / "assets"
    index = web_dist / "index.html"

    if assets.exists():
        app.mount("/assets", StaticFiles(directory=assets), name="assets")

    if index.exists():

        @app.get("/")
        def spa_index() -> FileResponse:
            return FileResponse(index)

        @app.get("/{full_path:path}")
        def spa_fallback(full_path: str) -> FileResponse:
            if full_path == "api" or full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="not found")
            candidate = web_dist / full_path
            if full_path and candidate.exists() and candidate.is_file():
                return FileResponse(candidate)
            return FileResponse(index)

    return app


app = create_app()
