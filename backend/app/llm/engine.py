"""Gerenciamento da LLM: carrega o modelo uma única vez e informa seu estado."""

import time

import torch
from pydantic import BaseModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from app.config import Settings

BYTES_PER_GIB: int = 1024**3

_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}


class LLMStatus(BaseModel):
    """Estado atual da LLM, exposto pela API."""

    loaded: bool
    name: str
    device: str
    dtype: str
    load_seconds: float | None
    vram_gib: float | None


class LLMEngine:
    """Dono único do modelo e do tokenizer durante a vida do servidor."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._tokenizer: PreTrainedTokenizerBase | None = None
        self._model: PreTrainedModel | None = None
        self._load_seconds: float | None = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._tokenizer is not None

    def load(self) -> None:
        """Carrega tokenizer e modelo na GPU. Não faz nada se já estiver carregado."""
        if self.is_loaded:
            return
        if self._settings.llm_device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA não está disponível. Rode scripts\\check_gpu.py para diagnosticar."
            )

        start = time.perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(self._settings.llm_model_id)
        model = AutoModelForCausalLM.from_pretrained(
            self._settings.llm_model_id,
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
            device=self._settings.llm_device,
            dtype=self._settings.llm_dtype,
            load_seconds=round(self._load_seconds, 1) if self._load_seconds else None,
            vram_gib=vram_gib,
        )