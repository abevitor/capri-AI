r"""Etapa 1.3 - Verifica se o PyTorch enxerga a GPU NVIDIA com CUDA.

Uso (com o ambiente virtual ativado, dentro da pasta backend):
    python scripts\check_gpu.py
"""

import platform
import sys

import torch

BYTES_PER_GIB: int = 1024**3


def to_gib(num_bytes: int) -> float:
    """Converte bytes para GiB."""
    return num_bytes / BYTES_PER_GIB


def print_environment() -> None:
    """Mostra as versões de Python, PyTorch e do CUDA embutido no PyTorch."""
    print(f"Python ............: {platform.python_version()} ({platform.architecture()[0]})")
    print(f"PyTorch ...........: {torch.__version__}")
    print(f"CUDA do PyTorch ...: {torch.version.cuda}")


def print_gpu_info(device_index: int) -> None:
    """Mostra nome, arquitetura, memória e suporte a BF16 da GPU."""
    props = torch.cuda.get_device_properties(device_index)
    free_bytes, total_bytes = torch.cuda.mem_get_info(device_index)
    bf16_native = torch.cuda.is_bf16_supported(including_emulation=False)

    print(f"GPU ...............: {props.name}")
    print(f"Compute capability : {props.major}.{props.minor}")
    print(f"VRAM total ........: {to_gib(total_bytes):.2f} GiB")
    print(f"VRAM livre agora ..: {to_gib(free_bytes):.2f} GiB")
    print(f"BF16 nativo .......: {'sim' if bf16_native else 'não'}")


def run_gpu_smoke_test() -> None:
    """Executa uma multiplicação de matrizes em BF16 na GPU para provar que o CUDA funciona."""
    a = torch.randn((1024, 1024), device="cuda", dtype=torch.bfloat16)
    b = torch.randn((1024, 1024), device="cuda", dtype=torch.bfloat16)
    result = a @ b
    torch.cuda.synchronize()
    print(f"Teste na GPU ......: OK ({result.dtype}, {result.device})")


def main() -> int:
    print_environment()

    if not torch.cuda.is_available():
        print("\n[ERRO] torch.cuda.is_available() retornou False.")
        if torch.version.cuda is None:
            print("O PyTorch instalado é a versão só para CPU (instalado sem o índice CUDA).")
        return 1

    device_index = torch.cuda.current_device()
    print_gpu_info(device_index)
    run_gpu_smoke_test()

    print("\n[OK] PyTorch com CUDA funcionando.")
    return 0


if __name__ == "__main__":
    sys.exit(main())