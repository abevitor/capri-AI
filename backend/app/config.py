"""Configurações centralizadas do backend da Capri."""

from dataclasses import dataclass
from typing import Final


@dataclass(frozen=True)
class Settings:
    """Valores de configuração da aplicação (somente leitura)."""

    app_name: str = "Capri"
    app_version: str = "0.1.0"


settings: Final[Settings] = Settings()