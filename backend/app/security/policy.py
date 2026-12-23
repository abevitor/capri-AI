"""Política de acesso a arquivos da Capri: o que é liberado e o que é protegido."""

import os
import string
from collections.abc import Iterable
from pathlib import Path
from typing import Final

from app.config import Settings
from app.security.paths import PathGuard

# Pastas e arquivos que guardam credenciais e chaves, em qualquer lugar do disco.
PROTECTED_NAMES: Final[frozenset[str]] = frozenset({
    ".ssh", ".gnupg", ".aws", ".azure", ".kube", ".docker",
    ".env", ".netrc", ".git-credentials",
    "id_rsa", "id_dsa", "id_ecdsa", "id_ed25519",
})

# Extensões de chaves, certificados e cofres de senha.
PROTECTED_SUFFIXES: Final[frozenset[str]] = frozenset({
    ".pem", ".key", ".pfx", ".p12", ".ppk", ".kdbx",
})

# Variáveis do Windows que apontam para as pastas do sistema.
_SYSTEM_DIRECTORY_VARIABLES: Final[tuple[str, ...]] = (
    "SystemRoot",          # C:\Windows
    "ProgramFiles",        # C:\Program Files
    "ProgramFiles(x86)",   # C:\Program Files (x86)
    "ProgramData",         # C:\ProgramData
)


def detect_drives() -> tuple[Path, ...]:
    """Discos existentes no computador, de C:\\ a Z:\\ (A: e B: são ignorados)."""
    candidates = (Path(f"{letter}:\\") for letter in string.ascii_uppercase[2:])
    return tuple(drive for drive in candidates if drive.exists())


def default_protected_directories(drives: Iterable[Path]) -> tuple[Path, ...]:
    """Áreas do sistema e do perfil do usuário que a Capri nunca acessa."""
    directories = [
        Path(value)
        for variable in _SYSTEM_DIRECTORY_VARIABLES
        if (value := os.environ.get(variable))
    ]
    system_drive = os.environ.get("SystemDrive", "C:")
    directories.append(Path(f"{system_drive}\\Windows.old"))
    directories.append(Path.home() / "AppData")
    for drive in drives:
        directories.append(drive / "$Recycle.Bin")
        directories.append(drive / "System Volume Information")
    return tuple(directories)


def build_path_guard(settings: Settings) -> PathGuard:
    """Monta o PathGuard da Capri a partir das configurações."""
    drives = detect_drives()
    roots = settings.files_allowed_roots or drives
    protected = [
        *default_protected_directories(drives),
        *(Path(directory) for directory in settings.files_extra_blocked_directories),
    ]
    return PathGuard(
        roots,
        protected_directories=protected,
        protected_names=PROTECTED_NAMES,
        protected_suffixes=PROTECTED_SUFFIXES,
    )