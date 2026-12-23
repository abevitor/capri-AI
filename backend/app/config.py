"""Configurações centralizadas do backend da Capri."""

from dataclasses import dataclass
from typing import Final, Literal


@dataclass(frozen=True)
class Settings:
    """Valores de configuração da aplicação (somente leitura)."""

    app_name: str = "Capri"
    app_version: str = "0.5.0"

    # LLM: carregamento
    llm_model_id: str = "HuggingFaceTB/SmolLM3-3B"
    # Commit fixo do repositório do modelo, para ele não mudar sozinho quando sair versão nova.
    llm_model_revision: str = "a07cc9a04f16550a088caea529712d1d335b0ac1"
    llm_device: str = "cuda"
    llm_dtype: Literal["bfloat16", "float16"] = "bfloat16"

    # LLM: geração (temperature e top_p recomendados no model card do SmolLM3)
    llm_temperature: float = 0.6
    llm_top_p: float = 0.95
    llm_max_new_tokens: int = 1024
    llm_max_new_tokens_thinking: int = 2048

    # LLM: contexto total (prompt + resposta). 4096 tokens ≈ 288 MiB de cache na GPU.
    llm_max_context_tokens: int = 4096

    # Acesso a arquivos.
    # Vazio = todos os discos do computador. Para restringir, ex.: (r"D:\capri-teste",)
    files_allowed_roots: tuple[str, ...] = ()
    # Pastas bloqueadas além das áreas protegidas padrão (sistema, AppData etc.).
    files_extra_blocked_directories: tuple[str, ...] = ()


settings: Final[Settings] = Settings()