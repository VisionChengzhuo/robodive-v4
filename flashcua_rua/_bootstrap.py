"""Dependency-light bootstrap helpers for zero-bytecode and zero-``/dev/shm`` enforcement.

This module uses the Python standard library only so package initialization, CLI launchers,
and kernel isolation can validate environment variables and path aliases before importing
heavy dependencies (``numpy``, ``PIL``, etc.).
"""

from __future__ import annotations

import os
import sys
from typing import Mapping

# Disable bytecode emission as early as package bootstrap can run.
sys.dont_write_bytecode = True

SHM_PREFIX = "/dev/shm"


def _discover_shm_aliases() -> tuple[str, ...]:
    """Return canonical shared-memory root aliases (`/dev/shm`, `/run/shm`, realpaths)."""
    candidates = [SHM_PREFIX, "/run/shm"]
    for probe in (SHM_PREFIX, "/run/shm"):
        try:
            resolved = os.path.realpath(probe)
        except OSError:
            continue
        if resolved:
            candidates.append(resolved)
    aliases: list[str] = []
    for cand in candidates:
        norm = os.path.normpath(cand)
        if norm and norm not in aliases:
            aliases.append(norm)
    return tuple(aliases)


SHM_MOUNT_ALIASES: tuple[str, ...] = _discover_shm_aliases()

FORBIDDEN_SHM_ENV_PATH_VARS: tuple[str, ...] = (
    "PYTHONPYCACHEPREFIX",
    "TMPDIR",
    "TEMP",
    "TMP",
    "XDG_CACHE_HOME",
    "XDG_RUNTIME_DIR",
    "TORCH_EXTENSIONS_DIR",
    "TRITON_CACHE_DIR",
    "TORCHINDUCTOR_CACHE_DIR",
    "VLLM_CACHE_ROOT",
    "VLLM_RPC_BASE_PATH",
    "HF_HOME",
    "HUGGINGFACE_HUB_CACHE",
    "HF_HUB_CACHE",
    "HF_ASSETS_CACHE",
    "TRANSFORMERS_CACHE",
    "CUDA_CACHE_PATH",
    "PYTORCH_KERNEL_CACHE_PATH",
    "MPLCONFIGDIR",
)


def is_dev_shm_path(raw: str | os.PathLike[str]) -> bool:
    """Return True if ``raw`` (after user expansion & realpath) falls under any SHM alias."""
    raw_s = os.fspath(raw).strip()
    if not raw_s:
        return False
    expanded = os.path.expanduser(raw_s)
    checks = [os.path.normpath(expanded), os.path.abspath(expanded)]
    try:
        checks.append(os.path.realpath(expanded))
    except OSError:
        pass
    for cand in checks:
        for alias in SHM_MOUNT_ALIASES:
            if cand == alias or cand.startswith(alias + os.sep):
                return True
    return False


def reject_dev_shm_path(
    path: str | os.PathLike[str],
    *,
    label: str = "path",
) -> str:
    """Expand ``~`` first, reject any SHM alias/symlink target, and return the expanded path."""
    expanded = os.path.expanduser(os.fspath(path).strip())
    if not expanded:
        raise ValueError(f"{label} must be a non-empty path")
    if is_dev_shm_path(expanded):
        raise RuntimeError(f"Forbidden shared-memory path for {label}: {expanded!r}")
    return expanded


def sanitize_shm_env_vars(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Validate process/target environment so no cache/temp variable resolves into SHM."""
    target = os.environ if env is None else env
    for key in FORBIDDEN_SHM_ENV_PATH_VARS:
        val = target.get(key, "")
        if val and is_dev_shm_path(val):
            raise RuntimeError(
                f"Forbidden shared-memory path in environment variable {key}={val!r}"
            )
    return dict(target)


def require_bytecode_disabled_for_cli(*, require_env_or_flag: bool = True) -> None:
    """Fail closed if CLI started without `-B` / `PYTHONDONTWRITEBYTECODE=1` or with SHM env vars."""
    sanitize_shm_env_vars()
    if require_env_or_flag and not sys.flags.dont_write_bytecode:
        raise RuntimeError(
            "CLI must be launched with `python3 -B` or `PYTHONDONTWRITEBYTECODE=1` "
            "before package imports to prevent pre-isolation bytecode writes."
        )


sanitize_shm_env_vars()
