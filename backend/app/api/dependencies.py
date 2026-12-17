"""Dependências compartilhadas entre as rotas da API."""

from fastapi import Request

from app.llm.engine import LLMEngine


def get_llm_engine(request: Request) -> LLMEngine:
    """Entrega a instância da LLM criada na inicialização do servidor."""
    engine: LLMEngine = request.app.state.llm
    return engine