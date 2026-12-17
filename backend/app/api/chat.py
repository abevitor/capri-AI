"""Rota de conversa: recebe uma mensagem e devolve a resposta da Capri."""

from typing import Annotated

from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict, Field

from app.api.dependencies import get_llm_engine
from app.llm.engine import ChatMessage, GenerationResult, LLMEngine
from app.llm.prompts import CAPRI_SYSTEM_PROMPT

router = APIRouter(tags=["conversa"])


class ChatRequest(BaseModel):
    """Formato do corpo de POST /chat."""

    model_config = ConfigDict(str_strip_whitespace=True)

    message: str = Field(min_length=1, max_length=4000)
    enable_thinking: bool = False


@router.post("/chat", response_model=GenerationResult)
def chat(
    request: ChatRequest,
    engine: Annotated[LLMEngine, Depends(get_llm_engine)],
) -> GenerationResult:
    """Gera a resposta da Capri para uma única mensagem (sem histórico ainda)."""
    return engine.generate(
        messages=[ChatMessage(role="user", content=request.message)],
        system_prompt=CAPRI_SYSTEM_PROMPT,
        enable_thinking=request.enable_thinking,
    )