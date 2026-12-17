r"""Etapa 1.5 - Baixa o SmolLM3-3B e carrega o modelo na GPU, medindo tempo e VRAM.

Uso (com o ambiente virtual ativado, dentro da pasta backend):
    python scripts\model_loader.py

A função load_model() também é importada pelo script da etapa 1.6.
"""

import sys
import time

import torch
from huggingface_hub import snapshot_download
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

MODEL_ID: str = "HuggingFaceTB/SmolLM3-3B"
DEVICE: str = "cuda"
DTYPE: torch.dtype = torch.bfloat16
BYTES_PER_GIB: int = 1024**3


def to_gib(num_bytes: int) -> float:
    """Converte bytes para GiB."""
    return num_bytes / BYTES_PER_GIB


def load_model(model_id: str = MODEL_ID) -> tuple[PreTrainedTokenizerBase, PreTrainedModel]:
    """Carrega o tokenizer e o modelo em BF16 diretamente na GPU."""
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=DTYPE,
        device_map=DEVICE,
        # Kernels do Hub (ex.: liger-kernels) dependem do Triton, que o PyTorch
        # não distribui para Windows. Usamos as operações padrão do PyTorch.
        use_kernels=False,
    )
    model.eval()
    return tokenizer, model


def main() -> int:
    if not torch.cuda.is_available():
        print("[ERRO] CUDA não está disponível. Rode scripts\\check_gpu.py primeiro.")
        return 1

    # 1) Download (na primeira vez baixa ~6 GB; depois só confere o cache).
    print(f"Baixando/conferindo {MODEL_ID} ...")
    start = time.perf_counter()
    local_path = snapshot_download(repo_id=MODEL_ID)
    download_seconds = time.perf_counter() - start
    print(f"Arquivos em .......: {local_path}")
    print(f"Tempo de download .: {download_seconds:.1f} s")

    # 2) Carga na GPU.
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    tokenizer, model = load_model()
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - start

    # 3) Medições.
    num_params = sum(param.numel() for param in model.parameters())
    free_bytes, total_bytes = torch.cuda.mem_get_info()

    print(f"Tempo de carga ....: {load_seconds:.1f} s")
    print(f"Parâmetros ........: {num_params / 1e9:.2f} bilhões")
    print(f"dtype / device ....: {model.dtype} / {model.device}")
    print(f"Vocabulário .......: {len(tokenizer)} tokens")
    print(f"VRAM do modelo ....: {to_gib(torch.cuda.memory_allocated()):.2f} GiB")
    print(f"Pico durante carga : {to_gib(torch.cuda.max_memory_allocated()):.2f} GiB")
    print(f"VRAM livre agora ..: {to_gib(free_bytes):.2f} de {to_gib(total_bytes):.2f} GiB")

    print("\n[OK] Modelo carregado na GPU.")
    return 0


if __name__ == "__main__":
    sys.exit(main())