"""Ponto de entrada do backend da Capri: cria a aplicação FastAPI."""

from fastapi import FastAPI

from app.api.health import router as health_router
from app.config import settings


def create_app() -> FastAPI:
    """Monta a aplicação e registra as rotas."""
    app = FastAPI(title=settings.app_name, version=settings.app_version)
    app.include_router(health_router)
    return app


app = create_app()