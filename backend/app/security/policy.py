"""Política de acesso a arquivos da Capri: o que é liberado e o que é protegido.

Suporta Windows e Linux. Em qualquer outro sistema, o servidor não inicia.
"""

import getpass
import os
import string
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Final

from app.config import Settings
from app.security.paths import PathGuard

# ---------------------------------------------------------------- comum aos dois sistemas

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

# ---------------------------------------------------------------- Windows

# Variáveis do Windows que apontam para as pastas do sistema.
_WINDOWS_SYSTEM_VARIABLES: Final[tuple[str, ...]] = (
    "SystemRoot",          # C:\Windows
    "ProgramFiles",        # C:\Program Files
    "ProgramFiles(x86)",   # C:\Program Files (x86)
    "ProgramData",         # C:\ProgramData
)


def detect_drives() -> tuple[Path, ...]:
    """Discos existentes no Windows, de C:\\ a Z:\\ (A: e B: são ignorados)."""
    candidates = (Path(f"{letter}:\\") for letter in string.ascii_uppercase[2:])
    return tuple(drive for drive in candidates if drive.exists())


def windows_protected_directories(drives: Iterable[Path]) -> tuple[Path, ...]:
    """Áreas do sistema e do perfil do usuário no Windows."""
    directories = [
        Path(value)
        for variable in _WINDOWS_SYSTEM_VARIABLES
        if (value := os.environ.get(variable))
    ]
    system_drive = os.environ.get("SystemDrive", "C:")
    directories.append(Path(f"{system_drive}\\Windows.old"))
    directories.append(Path.home() / "AppData")
    for drive in drives:
        directories.append(drive / "$Recycle.Bin")
        directories.append(drive / "System Volume Information")
    return tuple(directories)

# ---------------------------------------------------------------- Linux

# Pastas do sistema. /run inteiro não entra porque os pendrives são montados em
# /run/media/<usuário>; /var inteiro não entra porque há distribuições com a
# pasta pessoal em /var/home.
LINUX_SYSTEM_DIRECTORIES: Final[tuple[Path, ...]] = tuple(
    Path(directory)
    for directory in (
        "/etc", "/root", "/boot", "/proc", "/sys", "/dev", "/usr",
        "/bin", "/sbin", "/lib", "/lib32", "/lib64", "/libx32", "/snap",
        "/run/user", "/var/lib", "/var/log", "/var/cache", "/var/spool", "/var/mail",
    )
)

# Pastas da pasta pessoal com senhas, perfis de navegador, tokens e chaveiros.
_LINUX_PROTECTED_IN_HOME: Final[tuple[str, ...]] = (
    ".config",                 # perfis do Chrome e do Discord, tokens, configurações de apps
    ".cache",                  # caches de navegador e de apps
    ".mozilla",                # perfis do Firefox
    ".thunderbird",
    ".pki",                    # certificados
    ".password-store",         # gerenciador de senhas "pass"
    ".steam",
    ".local/share/keyrings",   # chaveiro de senhas do GNOME
    ".local/share/kwalletd",   # chaveiro de senhas do KDE
    ".local/share/Trash",      # lixeira
)

# Onde ficam outros discos e pendrives no Linux.
_LINUX_MOUNT_POINTS: Final[tuple[Path, ...]] = (Path("/mnt"), Path("/media"))


def linux_allowed_roots(home: Path, user: str) -> tuple[Path, ...]:
    """Pasta pessoal e pontos de montagem que existirem neste computador."""
    candidates = (home, *_LINUX_MOUNT_POINTS, Path("/run/media") / user)
    return tuple(path for path in candidates if path.is_dir())


def linux_protected_directories(home: Path) -> tuple[Path, ...]:
    """Pastas sensíveis dentro da pasta pessoal."""
    return tuple(home / relative for relative in _LINUX_PROTECTED_IN_HOME)

# ---------------------------------------------------------------- montagem


def build_path_guard(settings: Settings, platform: str = sys.platform) -> PathGuard:
    """Monta o PathGuard da Capri com a política do sistema operacional atual."""
    if platform == "win32":
        drives = detect_drives()
        default_roots: tuple[Path, ...] = drives
        protected = list(windows_protected_directories(drives))
    elif platform.startswith("linux"):
        home = Path.home()
        default_roots = linux_allowed_roots(home, getpass.getuser())
        protected = [*LINUX_SYSTEM_DIRECTORIES, *linux_protected_directories(home)]
    else:
        raise NotImplementedError(f"Sistema operacional ainda não suportado: {platform}")

    protected.extend(Path(directory) for directory in settings.files_extra_blocked_directories)
    return PathGuard(
        settings.files_allowed_roots or default_roots,
        protected_directories=protected,
        protected_names=PROTECTED_NAMES,
        protected_suffixes=PROTECTED_SUFFIXES,
    )