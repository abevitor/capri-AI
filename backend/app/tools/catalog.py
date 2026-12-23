"""Catálogo das ferramentas da Capri: monta o registro usado pelo servidor."""

from app.tools.clock import GET_CURRENT_TIME
from app.tools.registry import ToolRegistry


def build_tool_registry() -> ToolRegistry:
    """Registra todas as ferramentas disponíveis para a Capri."""
    registry = ToolRegistry()
    registry.register(GET_CURRENT_TIME)
    return registry