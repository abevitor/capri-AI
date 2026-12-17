"""Testes das funções de texto da LLM: separação do raciocínio e prompts."""

from app.llm.engine import split_reasoning
from app.llm.prompts import build_system_prompt, with_language_reminder


def test_split_reasoning_with_think_block() -> None:
    reasoning, answer = split_reasoning("<think>\n3 x 12 = 36\n</think>\n\nSobraram 29.")
    assert reasoning == "3 x 12 = 36"
    assert answer == "Sobraram 29."


def test_split_reasoning_without_think_block() -> None:
    assert split_reasoning("  Olá!  ") == (None, "Olá!")


def test_split_reasoning_with_empty_think_block() -> None:
    assert split_reasoning("<think>\n\n</think>\n\nOi") == (None, "Oi")


def test_split_reasoning_truncated_inside_think() -> None:
    reasoning, answer = split_reasoning("<think>pensando sem terminar")
    assert reasoning == "pensando sem terminar"
    assert answer == ""


def test_system_prompt_per_language() -> None:
    assert build_system_prompt("pt-BR").startswith("Você é a Capri")
    assert build_system_prompt("en").startswith("You are Capri")


def test_language_reminder_is_appended() -> None:
    # Não depende do texto exato do lembrete, só de onde e em que idioma ele aparece.
    pt = with_language_reminder("Oi", "pt-BR")
    en = with_language_reminder("Hi", "en")
    assert pt.startswith("Oi") and len(pt) > len("Oi") and "português" in pt
    assert en.startswith("Hi") and len(en) > len("Hi") and "English" in en