"""Testes das áreas protegidas e das políticas de acesso de Windows e Linux."""

import os
import sys
from pathlib import Path

import pytest

from app.config import Settings
from app.security.paths import PathGuard, PathNotAllowedError
from app.security.policy import (
    LINUX_SYSTEM_DIRECTORIES,
    PROTECTED_NAMES,
    PROTECTED_SUFFIXES,
    build_path_guard,
    detect_drives,
    linux_allowed_roots,
    linux_protected_directories,
    windows_protected_directories,
)

windows_only = pytest.mark.skipif(sys.platform != "win32", reason="Teste específico do Windows.")
linux_only = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="Teste específico do Linux."
)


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


# ------------------------------------------------------------ regras gerais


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


def test_unsupported_platform_fails_fast() -> None:
    with pytest.raises(NotImplementedError):
        build_path_guard(Settings(), platform="darwin")


# ------------------------------------------------------------ Windows


@windows_only
def test_detects_system_drive() -> None:
    assert Path(os.environ.get("SystemDrive", "C:") + "\\") in detect_drives()


@windows_only
def test_windows_protection_includes_system_and_appdata() -> None:
    protected = windows_protected_directories(detect_drives())
    assert Path(os.environ["SystemRoot"]) in protected
    assert Path.home() / "AppData" in protected


@windows_only
def test_default_windows_guard_blocks_system_and_allows_documents() -> None:
    guard = build_path_guard(Settings())
    with pytest.raises(PathNotAllowedError):
        guard.resolve(str(Path(os.environ["SystemRoot"]) / "System32" / "drivers" / "etc" / "hosts"))
    with pytest.raises(PathNotAllowedError):
        guard.resolve(str(Path.home() / "AppData" / "Roaming"))
    assert guard.resolve(str(Path.home() / "Documents")).name == "Documents"


# ------------------------------------------------------------ Linux (as listas rodam em qualquer sistema)


def test_linux_protects_browser_profiles_and_keyrings() -> None:
    protected = {p.as_posix() for p in linux_protected_directories(Path("/home/ana"))}
    assert {"/home/ana/.config", "/home/ana/.mozilla", "/home/ana/.local/share/keyrings"} <= protected


def test_linux_system_directories_keep_mounts_and_home_reachable() -> None:
    protected = {p.as_posix() for p in LINUX_SYSTEM_DIRECTORIES}
    assert {"/etc", "/root", "/proc", "/boot"} <= protected
    assert "/run" not in protected  # pendrives em /run/media continuam acessíveis
    assert "/var" not in protected  # há distribuições com a pasta pessoal em /var/home


def test_linux_roots_only_include_existing_folders(tmp_path: Path) -> None:
    roots = linux_allowed_roots(tmp_path, "ana")
    assert roots[0] == tmp_path
    assert all(root.is_dir() for root in roots)


@linux_only
def test_default_linux_guard_blocks_system_and_allows_home() -> None:
    guard = build_path_guard(Settings())
    with pytest.raises(PathNotAllowedError):
        guard.resolve("/etc/passwd")
    with pytest.raises(PathNotAllowedError):
        guard.resolve(str(Path.home() / ".config" / "google-chrome"))
    assert guard.resolve(str(Path.home() / "Documentos")).name == "Documentos"