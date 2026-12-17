"""Configurações centralizadas do backend da Capri."""

from dataclasses import dataclass
from typing import Final, Literal


@dataclass(frozen=True)
class Settings:
    """Valores de configuração da aplicação (somente leitura)."""

    app_name: str = "Capri"
    app_version: str = "0.2.0"

    # LLM
    llm_model_id: str = "HuggingFaceTB/SmolLM3-3B"
    llm_device: str = "cuda"
    llm_dtype: Literal["bfloat16", "float16"] = "bfloat16"


settings: Final[Settings] = Settings()