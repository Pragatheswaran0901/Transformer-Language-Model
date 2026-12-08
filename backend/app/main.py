"""FastAPI application entrypoint for Transformer Intelligence Studio."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import create_api_router
from app.config import ensure_directories
from app.core.trainer import TrainingManager


def create_app(storage_base_dir: Optional[Path] = None) -> FastAPI:
    ensure_directories()
    training_manager = TrainingManager(base_dir=storage_base_dir)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        ensure_directories()
        yield

    app = FastAPI(
        title="Transformer Intelligence Studio API",
        description="Self-Attention Based Next-Token Prediction & Language Modeling Platform",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(create_api_router(training_manager, base_dir=storage_base_dir))
    return app


app = create_app()
