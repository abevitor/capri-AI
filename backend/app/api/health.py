"""Rota de verificação: confirma que o backend está no ar."""

from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel

from app.config import settings

router = APIRouter(tags=["sistema"])


class HealthResponse(BaseModel):
    """Formato da resposta de GET /health."""

    status: Literal["ok"]
    app: str
    version: str


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Retorna o estado do backend."""
    return HealthResponse(
        status="ok",
        app=settings.app_name,
        version=settings.app_version,
    )