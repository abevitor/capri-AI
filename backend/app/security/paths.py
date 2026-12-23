"""Validação de caminhos: só permite acesso dentro das pastas autorizadas."""

from collections.abc import Iterable
from pathlib import Path


class PathNotAllowedError(PermissionError):
    """O caminho pedido é inválido ou está fora das pastas autorizadas."""


class PathGuard:
    """Decide se um caminho pode ser acessado pela Capri.

    Todo caminho é resolvido para o caminho real no disco (sem '..', com links
    simbólicos e junctions seguidos) ANTES de ser comparado com as pastas
    autorizadas. Sem pastas autorizadas, nenhum caminho é permitido.
    """

    def __init__(self, allowed_directories: Iterable[str | Path]) -> None:
        roots: list[Path] = []
        for directory in allowed_directories:
            root = Path(directory).expanduser().resolve(strict=True)
            if not root.is_dir():
                raise NotADirectoryError(f"A pasta autorizada não é um diretório: {root}")
            roots.append(root)
        self._roots: tuple[Path, ...] = tuple(roots)

    @property
    def roots(self) -> tuple[Path, ...]:
        """Pastas autorizadas, já resolvidas."""
        return self._roots

    def resolve(self, raw_path: str) -> Path:
        """Valida o caminho e devolve sua forma real; levanta PathNotAllowedError se negado."""
        if not raw_path.strip() or "\x00" in raw_path:
            raise PathNotAllowedError("Caminho vazio ou inválido.")

        candidate = Path(raw_path.strip()).expanduser()
        if not candidate.is_absolute():
            raise PathNotAllowedError(f"Use um caminho absoluto: {raw_path}")

        resolved = candidate.resolve(strict=False)
        if any(resolved.is_relative_to(root) for root in self._roots):
            return resolved

        raise PathNotAllowedError(
            f"Acesso negado: {raw_path} está fora das pastas autorizadas."
        )