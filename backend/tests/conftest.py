"""Peças compartilhadas pelos testes: uma LLM falsa e o cliente HTTP de testes."""

from collections.abc import Iterator, Sequence

import pytest
from fastapi.testclient import TestClient

from app.api.dependencies import get_conversation_store, get_llm_engine
from app.conversations.store import InMemoryConversationStore
from app.llm.engine import ChatMessage, ContextOverflowError, GenerationResult, LLMStatus
from app.main import create_app


class FakeEngine:
    """Substitui a LLM nos testes: responde na hora, sem GPU, e registra o que recebeu."""

    def __init__(self) -> None:
        self.last_messages: list[ChatMessage] = []
        self.last_system_prompt: str = ""
        self.overflow: bool = False

    def status(self) -> LLMStatus:
        return LLMStatus(
            loaded=True,
            name="fake",
            revision="fake",
            device="cpu",
            dtype="bfloat16",
            load_seconds=0.0,
            vram_gib=None,
        )

    def fit_to_context(
        self,
        messages: Sequence[ChatMessage],
        system_prompt: str,
        enable_thinking: bool,
    ) -> list[ChatMessage]:
        if self.overflow:
            raise ContextOverflowError("A mensagem é longa demais para o contexto disponível.")
        return list(messages)

    def generate(
        self,
        messages: Sequence[ChatMessage],
        system_prompt: str,
        enable_thinking: bool,
    ) -> GenerationResult:
        self.last_messages = list(messages)
        self.last_system_prompt = system_prompt
        return GenerationResult(
            answer=f"resposta {len(messages)}",
            reasoning="pensando" if enable_thinking else None,
            truncated=False,
            prompt_tokens=10,
            new_tokens=2,
            seconds=0.01,
            tokens_per_second=200.0,
        )


@pytest.fixture
def fake_engine() -> FakeEngine:
    return FakeEngine()


@pytest.fixture
def store() -> InMemoryConversationStore:
    return InMemoryConversationStore()


@pytest.fixture
def client(fake_engine: FakeEngine, store: InMemoryConversationStore) -> Iterator[TestClient]:
    app = create_app()
    app.dependency_overrides[get_llm_engine] = lambda: fake_engine
    app.dependency_overrides[get_conversation_store] = lambda: store
    # Sem "with": o lifespan (que carrega o modelo real) não é executado.
    yield TestClient(app)