"""Rotas de conversa: enviar mensagens e consultar o histórico."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field

from app.api.dependencies import get_conversation_store, get_llm_engine
from app.conversations.store import InMemoryConversationStore
from app.llm.engine import ChatMessage, ContextOverflowError, GenerationResult, LLMEngine
from app.llm.prompts import Language, build_system_prompt, with_language_reminder

router = APIRouter(tags=["conversa"])

EngineDep = Annotated[LLMEngine, Depends(get_llm_engine)]
StoreDep = Annotated[InMemoryConversationStore, Depends(get_conversation_store)]


class ChatRequest(BaseModel):
    """Formato do corpo de POST /chat."""

    model_config = ConfigDict(str_strip_whitespace=True)

    message: str = Field(min_length=1, max_length=4000)
    conversation_id: str | None = None
    language: Language = "pt-BR"
    enable_thinking: bool = False


class ChatResponse(GenerationResult):
    """Resposta de POST /chat: o resultado da geração mais os dados da conversa."""

    conversation_id: str
    language: Language
    context_messages: int


class ConversationView(BaseModel):
    """Histórico de uma conversa."""

    conversation_id: str
    messages: list[ChatMessage]


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest, engine: EngineDep, store: StoreDep) -> ChatResponse:
    """Envia uma mensagem; sem conversation_id, inicia uma conversa nova."""
    conversation_id = request.conversation_id or store.create()
    history = store.get_messages(conversation_id)
    if history is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Conversa não encontrada.")

    user_message = ChatMessage(role="user", content=request.message)
    system_prompt = build_system_prompt(request.language)

    # O lembrete de idioma vai só no prompt enviado ao modelo; o histórico guarda o texto original.
    prompt_message = ChatMessage(
        role="user",
        content=with_language_reminder(request.message, request.language),
    )

    try:
        context = engine.fit_to_context(
            [*history, prompt_message], system_prompt, request.enable_thinking
        )
    except ContextOverflowError as error:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail=str(error)) from error

    result = engine.generate(context, system_prompt, request.enable_thinking)

    # Só a resposta final entra no histórico; o raciocínio não é guardado.
    if result.answer:
        store.append(
            conversation_id,
            user_message,
            ChatMessage(role="assistant", content=result.answer),
        )

    return ChatResponse(
        **result.model_dump(),
        conversation_id=conversation_id,
        language=request.language,
        context_messages=len(context),
    )


@router.get("/conversations/{conversation_id}", response_model=ConversationView)
def get_conversation(conversation_id: str, store: StoreDep) -> ConversationView:
    """Retorna o histórico guardado de uma conversa."""
    messages = store.get_messages(conversation_id)
    if messages is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Conversa não encontrada.")
    return ConversationView(conversation_id=conversation_id, messages=messages)