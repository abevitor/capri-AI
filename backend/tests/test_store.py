"""Testes do armazenamento de conversas em memória."""

import pytest

from app.conversations.store import InMemoryConversationStore
from app.llm.engine import ChatMessage


def test_create_and_append() -> None:
    store = InMemoryConversationStore()
    conversation_id = store.create()
    store.append(conversation_id, ChatMessage(role="user", content="Oi"))
    messages = store.get_messages(conversation_id)
    assert messages is not None
    assert [m.content for m in messages] == ["Oi"]


def test_unknown_conversation_returns_none() -> None:
    assert InMemoryConversationStore().get_messages("nao-existe") is None


def test_append_to_unknown_conversation_raises() -> None:
    with pytest.raises(KeyError):
        InMemoryConversationStore().append("nao-existe", ChatMessage(role="user", content="Oi"))


def test_get_messages_returns_a_copy() -> None:
    store = InMemoryConversationStore()
    conversation_id = store.create()
    copy = store.get_messages(conversation_id)
    assert copy is not None
    copy.append(ChatMessage(role="user", content="intruso"))
    assert store.get_messages(conversation_id) == []