"""Registro de ferramentas: só ferramentas cadastradas, com argumentos validados, são executadas."""

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError

from app.security.paths import PathNotAllowedError

_TOOL_NAME = re.compile(r"[a-z][a-z0-9_]{0,63}")


class ToolKind(StrEnum):
    """Leitura só consulta; ação muda algo no computador e exige confirmação."""

    READ = "read"
    ACTION = "action"


class ToolArgs(BaseModel):
    """Base dos argumentos de toda ferramenta: campos extras são recusados."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ToolResult(BaseModel):
    """Resultado de uma execução, no formato que será devolvido ao modelo."""

    tool: str
    ok: bool
    content: JsonValue = None
    error: str | None = None


class ToolError(Exception):
    """Base dos erros do registro de ferramentas."""


class UnknownToolError(ToolError):
    """O modelo pediu uma ferramenta que não está registrada."""


class InvalidToolArgumentsError(ToolError):
    """Os argumentos não passaram na validação."""


class ConfirmationRequiredError(ToolError):
    """Tentativa de executar uma ação sem a confirmação do usuário."""


ArgsT = TypeVar("ArgsT", bound=ToolArgs)


@dataclass(frozen=True)
class Tool(Generic[ArgsT]):
    """Definição de uma ferramenta."""

    name: str
    description: str
    kind: ToolKind
    args_model: type[ArgsT]
    handler: Callable[[ArgsT], JsonValue]

    def __post_init__(self) -> None:
        if not _TOOL_NAME.fullmatch(self.name):
            raise ValueError(f"Nome de ferramenta inválido: {self.name!r}")
        if not self.description.strip():
            raise ValueError(f"A ferramenta {self.name} precisa de uma descrição.")

    @property
    def requires_confirmation(self) -> bool:
        return self.kind is ToolKind.ACTION

    def schema(self) -> dict[str, Any]:
        """Descrição em JSON Schema, para o modelo saber como chamar a ferramenta."""
        parameters = self.args_model.model_json_schema()
        parameters.pop("title", None)
        return {"name": self.name, "description": self.description, "parameters": parameters}


@dataclass(frozen=True)
class PreparedCall:
    """Uma chamada já validada, pronta para executar (ou para pedir confirmação)."""

    tool: Tool[Any]
    args: ToolArgs


def _describe_validation_error(error: ValidationError) -> str:
    """Resume os erros do Pydantic em uma linha legível."""
    return "; ".join(
        f"{'.'.join(str(part) for part in issue['loc']) or 'argumentos'}: {issue['msg']}"
        for issue in error.errors()
    )


class ToolRegistry:
    """Guarda as ferramentas disponíveis e controla como elas são chamadas."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool[Any]] = {}

    def register(self, tool: Tool[Any]) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Ferramenta já registrada: {tool.name}")
        self._tools[tool.name] = tool

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._tools)

    def schemas(self) -> list[dict[str, Any]]:
        return [tool.schema() for tool in self._tools.values()]

    def prepare(self, name: str, raw_arguments: object) -> PreparedCall:
        """Confere se a ferramenta existe e valida os argumentos."""
        tool = self._tools.get(name)
        if tool is None:
            raise UnknownToolError(f"Ferramenta desconhecida: {name}")

        arguments = {} if raw_arguments is None else raw_arguments
        if not isinstance(arguments, Mapping):
            raise InvalidToolArgumentsError("Os argumentos precisam ser um objeto JSON.")

        try:
            args = tool.args_model.model_validate(dict(arguments))
        except ValidationError as error:
            raise InvalidToolArgumentsError(
                f"Argumentos inválidos para {name}: {_describe_validation_error(error)}"
            ) from error
        return PreparedCall(tool=tool, args=args)

    def execute(self, call: PreparedCall, *, confirmed: bool = False) -> ToolResult:
        """Executa uma chamada validada. Ações só rodam com confirmed=True."""
        if call.tool.requires_confirmation and not confirmed:
            raise ConfirmationRequiredError(
                f"A ferramenta {call.tool.name} exige confirmação do usuário."
            )
        try:
            content = call.tool.handler(call.args)
        except PathNotAllowedError as error:
            return ToolResult(tool=call.tool.name, ok=False, error=str(error))
        except OSError as error:
            return ToolResult(
                tool=call.tool.name, ok=False, error=f"Erro do sistema: {error.strerror or error}"
            )
        return ToolResult(tool=call.tool.name, ok=True, content=content)