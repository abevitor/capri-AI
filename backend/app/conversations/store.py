"""Armazenamento das conversas em memória (será trocado por SQLite na Fase 4)."""

import threading
import uuid

from app.llm.engine import ChatMessage


class InMemoryConversationStore:
    """Guarda o histórico de cada conversa enquanto o servidor estiver ligado."""

    def __init__(self) -> None:
        self._conversations: dict[str, list[ChatMessage]] = {}
        self._lock = threading.Lock()

    def create(self) -> str:
        """Cria uma conversa vazia e retorna o seu id."""
        conversation_id = uuid.uuid4().hex
        with self._lock:
            self._conversations[conversation_id] = []
        return conversation_id

    def get_messages(self, conversation_id: str) -> list[ChatMessage] | None:
        """Retorna uma cópia do histórico, ou None se a conversa não existir."""
        with self._lock:
            messages = self._conversations.get(conversation_id)
            return None if messages is None else list(messages)

    def append(self, conversation_id: str, *messages: ChatMessage) -> None:
        """Adiciona mensagens ao fim do histórico de uma conversa existente."""
        with self._lock:
            if conversation_id not in self._conversations:
                raise KeyError(conversation_id)
            self._conversations[conversation_id].extend(messages)