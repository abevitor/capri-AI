"""Testes das rotas HTTP com a LLM falsa."""

import pytest
from fastapi.testclient import TestClient

from app.conversations.store import InMemoryConversationStore
from app.llm.prompts import with_language_reminder
from tests.conftest import FakeEngine


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["llm"]["loaded"] is True


def test_chat_creates_conversation(client: TestClient, store: InMemoryConversationStore) -> None:
    response = client.post("/chat", json={"message": "Oi"})
    assert response.status_code == 200
    body = response.json()
    assert body["language"] == "pt-BR"
    assert body["context_messages"] == 1
    saved = store.get_messages(body["conversation_id"])
    assert saved is not None
    assert [m.role for m in saved] == ["user", "assistant"]


def test_chat_sends_history_to_model(client: TestClient, fake_engine: FakeEngine) -> None:
    first = client.post("/chat", json={"message": "Meu nome é Ana."}).json()
    second = client.post(
        "/chat",
        json={"message": "Qual é o meu nome?", "conversation_id": first["conversation_id"]},
    ).json()
    assert second["context_messages"] == 3
    assert fake_engine.last_messages[0].content == "Meu nome é Ana."


def test_language_reminder_goes_only_to_model(
    client: TestClient, fake_engine: FakeEngine, store: InMemoryConversationStore
) -> None:
    body = client.post("/chat", json={"message": "What is my name?", "language": "en"}).json()
    assert fake_engine.last_system_prompt.startswith("You are Capri")
    # O modelo recebe a mensagem com o lembrete, seja qual for o texto dele...
    assert fake_engine.last_messages[-1].content == with_language_reminder("What is my name?", "en")
    # ...mas o histórico guarda a mensagem original.
    saved = store.get_messages(body["conversation_id"])
    assert saved is not None
    assert saved[0].content == "What is my name?"


def test_reasoning_is_returned_but_not_saved(
    client: TestClient, store: InMemoryConversationStore
) -> None:
    body = client.post("/chat", json={"message": "Oi", "enable_thinking": True}).json()
    assert body["reasoning"] == "pensando"
    saved = store.get_messages(body["conversation_id"])
    assert saved is not None
    assert all("pensando" not in m.content for m in saved)


def test_unknown_conversation_returns_404(client: TestClient) -> None:
    response = client.post("/chat", json={"message": "Oi", "conversation_id": "nao-existe"})
    assert response.status_code == 404
    assert response.json()["detail"] == "Conversa não encontrada."


@pytest.mark.parametrize(
    "payload",
    [
        {"message": "   "},
        {"message": "Hola", "language": "es"},
        {"message": "x" * 4001},
    ],
)
def test_invalid_input_returns_422(client: TestClient, payload: dict[str, str]) -> None:
    assert client.post("/chat", json=payload).status_code == 422


def test_context_overflow_returns_400(client: TestClient, fake_engine: FakeEngine) -> None:
    fake_engine.overflow = True
    response = client.post("/chat", json={"message": "Oi"})
    assert response.status_code == 400


def test_get_conversation(client: TestClient) -> None:
    conversation_id = client.post("/chat", json={"message": "Oi"}).json()["conversation_id"]
    response = client.get(f"/conversations/{conversation_id}")
    assert response.status_code == 200
    assert [m["role"] for m in response.json()["messages"]] == ["user", "assistant"]


def test_get_unknown_conversation_returns_404(client: TestClient) -> None:
    assert client.get("/conversations/nao-existe").status_code == 404