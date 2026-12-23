"""Testes do registro de ferramentas."""

import pytest
from pydantic import Field, JsonValue

from app.security.paths import PathNotAllowedError
from app.tools.catalog import build_tool_registry
from app.tools.registry import (
    ConfirmationRequiredError,
    InvalidToolArgumentsError,
    Tool,
    ToolArgs,
    ToolKind,
    ToolRegistry,
    UnknownToolError,
)


class EchoArgs(ToolArgs):
    text: str = Field(min_length=1, description="Texto a repetir.")


def echo(args: EchoArgs) -> JsonValue:
    return {"echo": args.text}


def always_denied(args: EchoArgs) -> JsonValue:
    raise PathNotAllowedError("Acesso negado: C:\\Windows está em uma área protegida.")


ECHO = Tool(
    name="echo", description="Repete o texto.", kind=ToolKind.READ, args_model=EchoArgs, handler=echo
)
ECHO_ACTION = Tool(
    name="echo_action",
    description="Repete o texto, como se fosse uma ação.",
    kind=ToolKind.ACTION,
    args_model=EchoArgs,
    handler=echo,
)


@pytest.fixture
def registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(ECHO)
    registry.register(ECHO_ACTION)
    return registry


def test_schema_describes_tool(registry: ToolRegistry) -> None:
    schema = next(s for s in registry.schemas() if s["name"] == "echo")
    assert schema["description"] == "Repete o texto."
    assert "text" in schema["parameters"]["properties"]
    assert schema["parameters"]["required"] == ["text"]
    assert "title" not in schema["parameters"]


def test_duplicate_name_is_rejected(registry: ToolRegistry) -> None:
    with pytest.raises(ValueError):
        registry.register(ECHO)


def test_invalid_tool_name_is_rejected() -> None:
    with pytest.raises(ValueError):
        Tool(name="Apagar Tudo", description="x", kind=ToolKind.ACTION, args_model=EchoArgs, handler=echo)


def test_unknown_tool(registry: ToolRegistry) -> None:
    with pytest.raises(UnknownToolError):
        registry.prepare("format_disk", {})


@pytest.mark.parametrize("arguments", [{}, {"text": ""}, {"text": "oi", "extra": 1}])
def test_invalid_arguments(registry: ToolRegistry, arguments: dict[str, object]) -> None:
    with pytest.raises(InvalidToolArgumentsError):
        registry.prepare("echo", arguments)


def test_arguments_must_be_an_object(registry: ToolRegistry) -> None:
    with pytest.raises(InvalidToolArgumentsError):
        registry.prepare("echo", ["oi"])


def test_read_tool_runs_without_confirmation(registry: ToolRegistry) -> None:
    result = registry.execute(registry.prepare("echo", {"text": "  oi  "}))
    assert result.ok
    assert result.content == {"echo": "oi"}


def test_action_requires_user_confirmation(registry: ToolRegistry) -> None:
    call = registry.prepare("echo_action", {"text": "oi"})
    with pytest.raises(ConfirmationRequiredError):
        registry.execute(call)
    assert registry.execute(call, confirmed=True).ok


def test_denied_path_becomes_failed_result() -> None:
    registry = ToolRegistry()
    registry.register(
        Tool(
            name="always_denied",
            description="Sempre negado.",
            kind=ToolKind.READ,
            args_model=EchoArgs,
            handler=always_denied,
        )
    )
    result = registry.execute(registry.prepare("always_denied", {"text": "x"}))
    assert not result.ok
    assert "área protegida" in (result.error or "")


def test_clock_tool() -> None:
    registry = build_tool_registry()
    result = registry.execute(registry.prepare("get_current_time", {}))
    assert result.ok
    assert isinstance(result.content, dict)
    assert set(result.content) == {"iso", "date", "time", "weekday", "utc_offset"}


def test_clock_tool_rejects_arguments() -> None:
    registry = build_tool_registry()
    with pytest.raises(InvalidToolArgumentsError):
        registry.prepare("get_current_time", {"timezone": "UTC"})