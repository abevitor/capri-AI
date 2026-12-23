r"""Etapa 3.4a - Diagnóstico do formato de tool calling do SmolLM3 (só o tokenizer, sem GPU).

Uso (dentro da pasta backend, com o venv ativado; igual no Windows e no Linux):
    python -m scripts.tool_call_probe
"""

import json

from transformers import AutoTokenizer

from app.config import settings
from app.tools.catalog import build_tool_registry

MARKERS: tuple[str, ...] = (
    "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>", "<think>", "</think>",
)


def check_markers(tokenizer: AutoTokenizer) -> None:
    """Mostra quantos tokens cada marca usa e se ela sobrevive ao decode do engine."""
    print("== 1) As marcas sobrevivem ao decode com skip_special_tokens=True? ==")
    for marker in MARKERS:
        ids = tokenizer.encode(marker, add_special_tokens=False)
        decoded = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        print(f"{marker:18} tokens={len(ids):<2} sobrevive={decoded == marker}")
    print(f"eos_token = {tokenizer.eos_token!r}")


def show_prompt(tokenizer: AutoTokenizer, conversation: list[dict[str, str]], title: str) -> None:
    """Imprime o prompt exato que o modelo recebe, com a ferramenta disponível."""
    print(f"\n== {title} ==")
    prompt = tokenizer.apply_chat_template(
        conversation,
        xml_tools=build_tool_registry().schemas(),
        enable_thinking=False,
        add_generation_prompt=True,
        tokenize=False,
    )
    print(prompt)


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(
        settings.llm_model_id, revision=settings.llm_model_revision
    )
    check_markers(tokenizer)

    conversation = [
        {"role": "system", "content": "Você é a Capri."},
        {"role": "user", "content": "Que horas são?"},
    ]
    show_prompt(tokenizer, conversation, "2) Prompt com a ferramenta disponível")

    call = {"name": "get_current_time", "arguments": {}}
    result = {"tool": "get_current_time", "ok": True, "content": {"time": "16:30"}}
    conversation += [
        {"role": "assistant", "content": f"<tool_call>\n{json.dumps(call)}\n</tool_call>"},
        {
            "role": "tool",
            "content": f"<tool_response>\n{json.dumps(result, ensure_ascii=False)}\n</tool_response>",
        },
    ]
    show_prompt(tokenizer, conversation, "3) Conversa com chamada e resultado de ferramenta")


if __name__ == "__main__":
    main()