r"""Etapa 1.6 - Primeira inferência em português com o SmolLM3-3B.

Uso (com o ambiente virtual ativado, dentro da pasta backend):
    python scripts\first_inference.py
    python scripts\first_inference.py "Sua pergunta aqui"

Gera a resposta para a mesma pergunta em dois modos:
com raciocínio (thinking) e sem raciocínio (equivalente ao /no_think).
"""

import sys
import time
from dataclasses import dataclass

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from model_loader import load_model, to_gib

SYSTEM_PROMPT: str = (
    "Você é a Capri, uma assistente pessoal. "
    "Responda sempre em português do Brasil."
)
DEFAULT_QUESTION: str = (
    "Tenho 3 caixas com 12 maçãs cada e dei 7 maçãs para um amigo. "
    "Quantas maçãs sobraram? Explique de forma curta."
)

# Parâmetros de amostragem recomendados no model card do SmolLM3.
TEMPERATURE: float = 0.6
TOP_P: float = 0.95

MAX_NEW_TOKENS_THINKING: int = 2048
MAX_NEW_TOKENS_NO_THINKING: int = 512
SEED: int = 42


@dataclass(frozen=True)
class GenerationResult:
    """Resultado de uma geração, com as métricas de desempenho."""

    text: str
    new_tokens: int
    seconds: float
    hit_token_limit: bool

    @property
    def tokens_per_second(self) -> float:
        return self.new_tokens / self.seconds if self.seconds > 0 else 0.0


def generate_reply(
    tokenizer: PreTrainedTokenizerBase,
    model: PreTrainedModel,
    question: str,
    enable_thinking: bool,
    max_new_tokens: int,
) -> GenerationResult:
    """Monta o prompt com o template de conversa do modelo e gera a resposta."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
        return_tensors="pt",
        return_dict=True,
    ).to(model.device)
    prompt_length = inputs["input_ids"].shape[-1]

    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=TEMPERATURE,
            top_p=TOP_P,
        )
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start

    new_ids = output_ids[0, prompt_length:]
    new_tokens = int(new_ids.shape[-1])
    text = tokenizer.decode(new_ids, skip_special_tokens=True).strip()

    return GenerationResult(
        text=text,
        new_tokens=new_tokens,
        seconds=seconds,
        hit_token_limit=new_tokens >= max_new_tokens,
    )


def print_result(title: str, result: GenerationResult) -> None:
    """Exibe a resposta e as métricas de uma geração."""
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")
    print(result.text)
    print(f"\n--- {result.new_tokens} tokens em {result.seconds:.1f} s "
          f"({result.tokens_per_second:.1f} tokens/s)")
    if result.hit_token_limit:
        print("--- [AVISO] A resposta atingiu o limite de tokens e pode estar cortada.")


def main() -> int:
    if not torch.cuda.is_available():
        print("[ERRO] CUDA não está disponível. Rode scripts\\check_gpu.py primeiro.")
        return 1

    question = " ".join(sys.argv[1:]).strip() or DEFAULT_QUESTION

    print("Carregando o modelo...")
    tokenizer, model = load_model()
    torch.manual_seed(SEED)
    torch.cuda.reset_peak_memory_stats()

    print(f"\nPergunta: {question}")

    thinking = generate_reply(
        tokenizer, model, question,
        enable_thinking=True,
        max_new_tokens=MAX_NEW_TOKENS_THINKING,
    )
    print_result("MODO COM RACIOCÍNIO (thinking)", thinking)

    direct = generate_reply(
        tokenizer, model, question,
        enable_thinking=False,
        max_new_tokens=MAX_NEW_TOKENS_NO_THINKING,
    )
    print_result("MODO SEM RACIOCÍNIO (/no_think)", direct)

    print(f"\nPico de VRAM durante a geração: {to_gib(torch.cuda.max_memory_allocated()):.2f} GiB")
    print("\n[OK] Inferência local concluída.")
    return 0


if __name__ == "__main__":
    sys.exit(main())