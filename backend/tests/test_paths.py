"""Testes da validação de caminhos (PathGuard)."""

import os
import sys
from pathlib import Path

import pytest

from app.security.paths import PathGuard, PathNotAllowedError


@pytest.fixture
def sandbox(tmp_path: Path) -> Path:
    """Pasta autorizada temporária, com um arquivo dentro."""
    root = tmp_path / "sandbox"
    root.mkdir()
    (root / "notas.txt").write_text("oi", encoding="utf-8")
    return root


@pytest.fixture
def guard(sandbox: Path) -> PathGuard:
    return PathGuard([sandbox])


def test_allows_file_inside(guard: PathGuard, sandbox: Path) -> None:
    assert guard.resolve(str(sandbox / "notas.txt")) == (sandbox / "notas.txt").resolve()


def test_allows_root_itself(guard: PathGuard, sandbox: Path) -> None:
    assert guard.resolve(str(sandbox)) == sandbox.resolve()


def test_allows_path_that_does_not_exist_yet(guard: PathGuard, sandbox: Path) -> None:
    assert guard.resolve(str(sandbox / "novo.txt")).name == "novo.txt"


def test_blocks_parent_traversal(guard: PathGuard, sandbox: Path) -> None:
    with pytest.raises(PathNotAllowedError):
        guard.resolve(str(sandbox / ".." / "fora.txt"))


def test_blocks_absolute_path_outside(guard: PathGuard, tmp_path: Path) -> None:
    with pytest.raises(PathNotAllowedError):
        guard.resolve(str(tmp_path / "outra-pasta" / "x.txt"))


def test_blocks_sibling_folder_with_same_prefix(guard: PathGuard, tmp_path: Path) -> None:
    sibling = tmp_path / "sandbox2"
    sibling.mkdir()
    with pytest.raises(PathNotAllowedError):
        guard.resolve(str(sibling / "x.txt"))


@pytest.mark.parametrize("raw", ["", "   ", "notas.txt", "..\\notas.txt", "a\x00b"])
def test_blocks_empty_relative_or_invalid(guard: PathGuard, raw: str) -> None:
    with pytest.raises(PathNotAllowedError):
        guard.resolve(raw)


@pytest.mark.skipif(sys.platform != "win32", reason="Só o Windows ignora maiúsculas em caminhos.")
def test_case_insensitive_on_windows(guard: PathGuard, sandbox: Path) -> None:
    guard.resolve(str(sandbox / "notas.txt").upper())  # não deve levantar erro


def test_blocks_symlink_pointing_outside(guard: PathGuard, sandbox: Path, tmp_path: Path) -> None:
    secret = tmp_path / "segredo.txt"
    secret.write_text("x", encoding="utf-8")
    link = sandbox / "atalho.txt"
    try:
        os.symlink(secret, link)
    except OSError:
        pytest.skip("Criar symlinks no Windows exige Modo de Desenvolvedor ou administrador.")
    with pytest.raises(PathNotAllowedError):
        guard.resolve(str(link))


def test_no_allowed_directories_blocks_everything(sandbox: Path) -> None:
    with pytest.raises(PathNotAllowedError):
        PathGuard([]).resolve(str(sandbox / "notas.txt"))


def test_missing_allowed_directory_fails_fast(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        PathGuard([tmp_path / "nao-existe"])


def test_allowed_entry_must_be_a_directory(sandbox: Path) -> None:
    with pytest.raises(NotADirectoryError):
        PathGuard([sandbox / "notas.txt"])