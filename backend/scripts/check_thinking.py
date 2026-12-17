r"""Diagnóstico - Verifica se o modo com raciocínio gera texto dentro de <think> com várias seeds.

Uso (com o ambiente virtual ativado, dentro da pasta backend):
    python scripts\check_thinking.py
"""

import torch

from first_inference import MAX_NEW_TOKENS_THINKING, generate_reply
from model_loader import load_model

QUESTION: str = "Explique em poucas frases o que é inteligência artificial"
SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)
THINK_START: str = "<think>"
THINK_END: str = "</think>"


def reasoning_length(text: str) -> int:
    """Conta os caracteres entre <think> e </think>. Retorna -1 se não houver </think>."""
    if THINK_END not in text:
        return -1
    before_end = text.split(THINK_END, 1)[0]
    return len(before_end.replace(THINK_START, "").strip())


def main() -> None:
    print("Carregando o modelo...")
    tokenizer, model = load_model()

    with_reasoning = 0
    for seed in SEEDS:
        torch.manual_seed(seed)
        result = generate_reply(
            tokenizer, model, QUESTION,
            enable_thinking=True,
            max_new_tokens=MAX_NEW_TOKENS_THINKING,
        )
        length = reasoning_length(result.text)
        if length > 0:
            with_reasoning += 1
        print(f"seed {seed}: {result.new_tokens:4d} tokens, "
              f"{result.tokens_per_second:5.1f} tokens/s, "
              f"raciocínio = {length} caracteres")

    print(f"\nCom raciocínio: {with_reasoning} de {len(SEEDS)}")


if __name__ == "__main__":
    main()