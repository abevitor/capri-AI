"""Validação de caminhos: só permite acesso às pastas liberadas e fora das áreas protegidas."""

from collections.abc import Iterable
from pathlib import Path


class PathNotAllowedError(PermissionError):
    """O caminho pedido é inválido, está fora das pastas liberadas ou numa área protegida."""


class PathGuard:
    """Decide se um caminho pode ser acessado pela Capri.

    Todo caminho é resolvido para o caminho real no disco (sem '..', com links
    simbólicos e junctions seguidos) ANTES de ser comparado. Sem pastas
    liberadas, nenhum caminho é permitido.
    """

    def __init__(
        self,
        allowed_directories: Iterable[str | Path],
        protected_directories: Iterable[str | Path] = (),
        protected_names: Iterable[str] = (),
        protected_suffixes: Iterable[str] = (),
    ) -> None:
        roots: list[Path] = []
        for directory in allowed_directories:
            root = Path(directory).expanduser().resolve(strict=True)
            if not root.is_dir():
                raise NotADirectoryError(f"A pasta autorizada não é um diretório: {root}")
            roots.append(root)
        self._roots: tuple[Path, ...] = tuple(roots)

        # As áreas protegidas não precisam existir (ex.: .ssh de quem não usa SSH).
        self._protected: tuple[Path, ...] = tuple(
            Path(directory).expanduser().resolve(strict=False)
            for directory in protected_directories
        )
        self._protected_names = frozenset(name.casefold() for name in protected_names)
        self._protected_suffixes = frozenset(suffix.casefold() for suffix in protected_suffixes)

    @property
    def roots(self) -> tuple[Path, ...]:
        """Pastas liberadas, já resolvidas."""
        return self._roots

    @property
    def protected_directories(self) -> tuple[Path, ...]:
        """Áreas protegidas, já resolvidas."""
        return self._protected

    def resolve(self, raw_path: str) -> Path:
        """Valida o caminho e devolve sua forma real; levanta PathNotAllowedError se negado."""
        if not raw_path.strip() or "\x00" in raw_path:
            raise PathNotAllowedError("Caminho vazio ou inválido.")

        candidate = Path(raw_path.strip()).expanduser()
        if not candidate.is_absolute():
            raise PathNotAllowedError(f"Use um caminho absoluto: {raw_path}")

        resolved = candidate.resolve(strict=False)
        if not any(resolved.is_relative_to(root) for root in self._roots):
            raise PathNotAllowedError(
                f"Acesso negado: {raw_path} está fora das pastas autorizadas."
            )
        if self._is_protected(resolved):
            raise PathNotAllowedError(
                f"Acesso negado: {raw_path} está em uma área protegida."
            )
        return resolved

    def _is_protected(self, path: Path) -> bool:
        """Verdadeiro se o caminho está numa área protegida ou tem nome/extensão protegidos."""
        if any(path.is_relative_to(directory) for directory in self._protected):
            return True
        if any(part.casefold() in self._protected_names for part in path.parts):
            return True
        return path.suffix.casefold() in self._protected_suffixes