"""Ponto de entrada do backend da Capri: cria a aplicação FastAPI."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.chat import router as chat_router
from app.api.health import router as health_router
from app.config import settings
from app.conversations.store import InMemoryConversationStore
from app.llm.engine import LLMEngine
from app.security.policy import build_path_guard
from app.tools.catalog import build_tool_registry

logger = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Prepara segurança e ferramentas, carrega a LLM ao iniciar e a libera ao desligar."""
    # Antes do modelo: um erro de configuração aparece em 1 s, não depois de 20 s.
    path_guard = build_path_guard(settings)
    logger.info(
        "Acesso a arquivos: %d raiz(es), %d área(s) protegida(s).",
        len(path_guard.roots),
        len(path_guard.protected_directories),
    )
    app.state.path_guard = path_guard

    tools = build_tool_registry()
    logger.info("Ferramentas registradas: %s.", ", ".join(tools.names))
    app.state.tools = tools

    engine = LLMEngine(settings)
    logger.info("Carregando a LLM %s ...", settings.llm_model_id)
    engine.load()
    logger.info("LLM pronta em %.1f s.", engine.status().load_seconds or 0.0)
    app.state.llm = engine
    app.state.conversations = InMemoryConversationStore()
    try:
        yield
    finally:
        engine.unload()
        logger.info("LLM descarregada.")


def create_app() -> FastAPI:
    """Monta a aplicação e registra as rotas."""
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        lifespan=lifespan,
    )
    app.include_router(health_router)
    app.include_router(chat_router)
    return app


app = create_app()