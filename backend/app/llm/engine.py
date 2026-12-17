"""Gerenciamento da LLM: carrega o modelo, ajusta o contexto, gera respostas e informa seu estado."""

import re
import threading
import time
from collections.abc import Sequence
from typing import Literal

import torch
from pydantic import BaseModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BatchEncoding,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from app.config import Settings

BYTES_PER_GIB: int = 1024**3

_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}

_THINK_OPEN: str = "<think>"
_THINK_BLOCK = re.compile(r"<think>(.*?)</think>", re.DOTALL)


class ContextOverflowError(ValueError):
    """A mensagem atual, sozinha, não cabe no contexto configurado."""


class LLMStatus(BaseModel):
    """Estado atual da LLM, exposto pela API."""

    loaded: bool
    name: str
    revision: str
    device: str
    dtype: str
    load_seconds: float | None
    vram_gib: float | None


class ChatMessage(BaseModel):
    """Uma mensagem da conversa (o system prompt é adicionado pelo engine)."""

    role: Literal["user", "assistant"]
    content: str


class GenerationResult(BaseModel):
    """Resposta gerada, com o raciocínio separado e as métricas."""

    answer: str
    reasoning: str | None
    truncated: bool
    prompt_tokens: int
    new_tokens: int
    seconds: float
    tokens_per_second: float


def split_reasoning(text: str) -> tuple[str | None, str]:
    """Separa o trecho <think>...</think> da resposta final."""
    match = _THINK_BLOCK.search(text)
    if match is not None:
        reasoning = match.group(1).strip() or None
        answer = (text[: match.start()] + text[match.end():]).strip()
        return reasoning, answer

    if _THINK_OPEN in text:
        # O limite de tokens cortou a geração no meio do raciocínio.
        reasoning = text.split(_THINK_OPEN, 1)[1].strip() or None
        return reasoning, ""

    return None, text.strip()


class LLMEngine:
    """Dono único do modelo e do tokenizer durante a vida do servidor."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._tokenizer: PreTrainedTokenizerBase | None = None
        self._model: PreTrainedModel | None = None
        self._load_seconds: float | None = None
        self._generation_lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._tokenizer is not None

    def load(self) -> None:
        """Carrega tokenizer e modelo na GPU, na versão fixada. Não faz nada se já estiver carregado."""
        if self.is_loaded:
            return
        if self._settings.llm_device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA não está disponível. Rode scripts\\check_gpu.py para diagnosticar."
            )

        start = time.perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(
            self._settings.llm_model_id,
            revision=self._settings.llm_model_revision,
        )
        model = AutoModelForCausalLM.from_pretrained(
            self._settings.llm_model_id,
            revision=self._settings.llm_model_revision,
            dtype=_DTYPES[self._settings.llm_dtype],
            device_map=self._settings.llm_device,
            # Kernels do Hub dependem do Triton, que o PyTorch não distribui para Windows.
            use_kernels=False,
        )
        model.eval()

        self._tokenizer = tokenizer
        self._model = model
        self._load_seconds = time.perf_counter() - start

    def unload(self) -> None:
        """Libera o modelo e devolve a VRAM ao sistema."""
        self._model = None
        self._tokenizer = None
        self._load_seconds = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def status(self) -> LLMStatus:
        """Retorna o estado atual da LLM."""
        vram_gib: float | None = None
        if self.is_loaded and torch.cuda.is_available():
            vram_gib = round(torch.cuda.memory_allocated() / BYTES_PER_GIB, 2)

        return LLMStatus(
            loaded=self.is_loaded,
            name=self._settings.llm_model_id,
            revision=self._settings.llm_model_revision,
            device=self._settings.llm_device,
            dtype=self._settings.llm_dtype,
            load_seconds=round(self._load_seconds, 1) if self._load_seconds else None,
            vram_gib=vram_gib,
        )

    def fit_to_context(
        self,
        messages: Sequence[ChatMessage],
        system_prompt: str,
        enable_thinking: bool,
    ) -> list[ChatMessage]:
        """Remove as mensagens mais antigas até o prompt caber no limite de contexto.

        A última mensagem (a do usuário) nunca é removida, e o histórico
        restante sempre começa com uma mensagem do usuário.
        """
        tokenizer, _ = self._require_loaded()
        budget = self._settings.llm_max_context_tokens - self._max_new_tokens(enable_thinking)
        kept = list(messages)

        while True:
            encoded = self._encode(tokenizer, kept, system_prompt, enable_thinking)
            if encoded["input_ids"].shape[-1] <= budget:
                return kept
            if len(kept) <= 1:
                raise ContextOverflowError(
                    "A mensagem é longa demais para o contexto disponível."
                )
            kept = kept[1:]
            while len(kept) > 1 and kept[0].role != "user":
                kept = kept[1:]

    def generate(
        self,
        messages: Sequence[ChatMessage],
        system_prompt: str,
        enable_thinking: bool,
    ) -> GenerationResult:
        """Gera a próxima resposta da assistente para a conversa recebida."""
        tokenizer, model = self._require_loaded()

        inputs = self._encode(tokenizer, messages, system_prompt, enable_thinking).to(model.device)
        prompt_length = int(inputs["input_ids"].shape[-1])
        max_new_tokens = self._max_new_tokens(enable_thinking)

        with self._generation_lock:
            start = time.perf_counter()
            with torch.inference_mode():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=self._settings.llm_temperature,
                    top_p=self._settings.llm_top_p,
                )
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start

        new_ids = output_ids[0, prompt_length:]
        new_tokens = int(new_ids.shape[-1])
        text = tokenizer.decode(
            new_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        reasoning, answer = split_reasoning(text)

        return GenerationResult(
            answer=answer,
            reasoning=reasoning,
            truncated=new_tokens >= max_new_tokens,
            prompt_tokens=prompt_length,
            new_tokens=new_tokens,
            seconds=round(seconds, 2),
            tokens_per_second=round(new_tokens / seconds, 1) if seconds > 0 else 0.0,
        )

    def _max_new_tokens(self, enable_thinking: bool) -> int:
        """Limite de tokens da resposta, maior quando o raciocínio está ligado."""
        if enable_thinking:
            return self._settings.llm_max_new_tokens_thinking
        return self._settings.llm_max_new_tokens

    @staticmethod
    def _encode(
        tokenizer: PreTrainedTokenizerBase,
        messages: Sequence[ChatMessage],
        system_prompt: str,
        enable_thinking: bool,
    ) -> BatchEncoding:
        """Aplica o template de conversa do modelo e devolve os tokens do prompt."""
        chat = [{"role": "system", "content": system_prompt}]
        chat.extend({"role": m.role, "content": m.content} for m in messages)
        return tokenizer.apply_chat_template(
            chat,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
            return_tensors="pt",
            return_dict=True,
        )

    def _require_loaded(self) -> tuple[PreTrainedTokenizerBase, PreTrainedModel]:
        """Garante que o modelo está carregado antes de usar."""
        if self._tokenizer is None or self._model is None:
            raise RuntimeError("A LLM não está carregada.")
        return self._tokenizer, self._model