"""FastAPI entrypoint for the TVG-Qwen3VL Web Visualization System."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.database.session import init_db
from backend.routers import experiments, health, tvg, video


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


def configure_app(app: FastAPI) -> FastAPI:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(health.router)
    app.include_router(video.router)
    app.include_router(tvg.router)
    app.include_router(experiments.router)

    @app.get("/")
    def root():
        return {"name": "TVG-Qwen3VL API", "docs": "/docs", "health": "/api/health"}

    return app


app = FastAPI(
    title="TVG-Qwen3VL API",
    description="Fine-grained Temporal Video Grounding backend powered by Qwen3-VL-2B-Instruct.",
    version="1.0.0",
    lifespan=lifespan,
)
configure_app(app)
