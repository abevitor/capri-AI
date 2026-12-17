"""Rota de verificação: confirma que o backend e a LLM estão prontos."""

from typing import Annotated, Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from app.api.dependencies import get_llm_engine
from app.config import settings
from app.llm.engine import LLMEngine, LLMStatus

router = APIRouter(tags=["sistema"])


class HealthResponse(BaseModel):
    """Formato da resposta de GET /health."""

    status: Literal["ok"]
    app: str
    version: str
    llm: LLMStatus


@router.get("/health", response_model=HealthResponse)
def health(engine: Annotated[LLMEngine, Depends(get_llm_engine)]) -> HealthResponse:
    """Retorna o estado do backend e da LLM."""
    return HealthResponse(
        status="ok",
        app=settings.app_name,
        version=settings.app_version,
        llm=engine.status(),
    )