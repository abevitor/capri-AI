"""Ferramenta de leitura: data e hora atuais do computador."""

from datetime import datetime
from typing import Final

from pydantic import JsonValue

from app.tools.resgitry import Tool, ToolArgs, ToolKind

_WEEKDAYS_PT: Final[tuple[str, ...]] = (
    "segunda-feira", "terça-feira", "quarta-feira", "quinta-feira",
    "sexta-feira", "sábado", "domingo",
)


class GetCurrentTimeArgs(ToolArgs):
    """Esta ferramenta não recebe argumentos."""


def get_current_time(_: GetCurrentTimeArgs) -> JsonValue:
    """Data e hora locais, com o fuso horário do Windows."""
    now = datetime.now().astimezone()
    return {
        "iso": now.isoformat(timespec="seconds"),
        "date": now.strftime("%d/%m/%Y"),
        "time": now.strftime("%H:%M"),
        "weekday": _WEEKDAYS_PT[now.weekday()],
        "utc_offset": now.strftime("%z"),
    }


GET_CURRENT_TIME: Final[Tool[GetCurrentTimeArgs]] = Tool(
    name="get_current_time",
    description="Get the current local date, time and weekday on the user's computer.",
    kind=ToolKind.READ,
    args_model=GetCurrentTimeArgs,
    handler=get_current_time,
)