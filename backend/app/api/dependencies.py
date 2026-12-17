"""Dependências compartilhadas entre as rotas da API."""

from fastapi import Request

from app.conversations.store import InMemoryConversationStore
from app.llm.engine import LLMEngine


def get_llm_engine(request: Request) -> LLMEngine:
    """Entrega a instância da LLM criada na inicialização do servidor."""
    engine: LLMEngine = request.app.state.llm
    return engine


def get_conversation_store(request: Request) -> InMemoryConversationStore:
    """Entrega o armazenamento de conversas criado na inicialização do servidor."""
    store: InMemoryConversationStore = request.app.state.conversations
    return store