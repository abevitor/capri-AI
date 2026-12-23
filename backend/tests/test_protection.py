"""Testes das áreas protegidas e da política de acesso padrão."""

import os
import sys
from pathlib import Path

import pytest

from app.config import Settings
from app.security.paths import PathGuard, PathNotAllowedError
from app.security.policy import (
    PROTECTED_NAMES,
    PROTECTED_SUFFIXES,
    build_path_guard,
    default_protected_directories,
    detect_drives,
)

windows_only = pytest.mark.skipif(sys.platform != "win32", reason="Teste específico do Windows.")


@pytest.fixture
def disk(tmp_path: Path) -> Path:
    """Simula um disco: uma área liberada com uma pasta protegida dentro."""
    (tmp_path / "Fotos").mkdir()
    (tmp_path / "Fotos" / "imagem_2.png").write_bytes(b"png")
    (tmp_path / "Sistema").mkdir()
    return tmp_path


@pytest.fixture
def guard(disk: Path) -> PathGuard:
    return PathGuard(
        [disk],
        protected_directories=[disk / "Sistema"],
        protected_names=PROTECTED_NAMES,
        protected_suffixes=PROTECTED_SUFFIXES,
    )


def test_allows_normal_file(guard: PathGuard, disk: Path) -> None:
    assert guard.resolve(str(disk / "Fotos" / "imagem_2.png")).name == "imagem_2.png"


def test_blocks_protected_directory_and_contents(guard: PathGuard, disk: Path) -> None:
    for target in (disk / "Sistema", disk / "Sistema" / "config.ini"):
        with pytest.raises(PathNotAllowedError, match="área protegida"):
            guard.resolve(str(target))


def test_blocks_traversal_into_protected_directory(guard: PathGuard, disk: Path) -> None:
    with pytest.raises(PathNotAllowedError, match="área protegida"):
        guard.resolve(str(disk / "Fotos" / ".." / "Sistema" / "x.txt"))


@pytest.mark.parametrize(
    "relative",
    [
        ".ssh/id_rsa",
        "backup/.ssh/config",
        "projeto/.env",
        "chaves/servidor.PEM",
        "cofre/senhas.kdbx",
        ".aws/credentials",
    ],
)
def test_blocks_credentials_anywhere(guard: PathGuard, disk: Path, relative: str) -> None:
    with pytest.raises(PathNotAllowedError, match="área protegida"):
        guard.resolve(str(disk / relative))


def test_similar_names_are_not_blocked(guard: PathGuard, disk: Path) -> None:
    for name in ("ambiente.env.txt", "tutorial-ssh.pdf", "chaves.txt"):
        assert guard.resolve(str(disk / name)).name == name


def test_settings_can_restrict_roots(tmp_path: Path) -> None:
    guard = build_path_guard(Settings(files_allowed_roots=(str(tmp_path),)))
    assert guard.roots == (tmp_path.resolve(),)


@windows_only
def test_detects_system_drive() -> None:
    assert Path(os.environ.get("SystemDrive", "C:") + "\\") in detect_drives()


@windows_only
def test_default_protection_includes_windows_and_appdata() -> None:
    protected = default_protected_directories(detect_drives())
    assert Path(os.environ["SystemRoot"]) in protected
    assert Path.home() / "AppData" in protected


@windows_only
def test_default_guard_blocks_system_and_allows_documents() -> None:
    guard = build_path_guard(Settings())
    with pytest.raises(PathNotAllowedError):
        guard.resolve(str(Path(os.environ["SystemRoot"]) / "System32" / "drivers" / "etc" / "hosts"))
    with pytest.raises(PathNotAllowedError):
        guard.resolve(str(Path.home() / "AppData" / "Roaming"))
    assert guard.resolve(str(Path.home() / "Documents")).name == "Documents"