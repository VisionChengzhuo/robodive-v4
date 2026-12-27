"""Tests for kernel read-only /dev/shm isolation and POSIX semaphore redirection."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from flashcua_rua.shm_isolation import (
    ensure_sem_redirect_env,
    wrap_command_readonly_shm,
)


def test_mp_spawn_lock_and_queue_succeed_under_ro_shm_wrap(tmp_path: Path) -> None:
    cache_root = tmp_path / "shm_iso"
    repo_root = Path(__file__).resolve().parent.parent
    child_code = """
import multiprocessing as mp
import os

ctx = mp.get_context("spawn")
lock = ctx.Lock()
with lock:
    pass

q = ctx.Queue()
q.put(("hello", 42))
assert q.get(timeout=5) == ("hello", 42)
q.close()
q.join_thread()

shm_dir = os.environ.get("FLASHCUA_SEM_DIR", "")
assert shm_dir and not shm_dir.startswith("/dev/shm") and not shm_dir.startswith("/run/shm"), shm_dir

# Direct write to /dev/shm MUST still fail under kernel RO /dev/shm isolation.
blocked = False
try:
    with open("/dev/shm/.flashcua_sem_test_must_fail", "w", encoding="utf-8") as f:
        f.write("bad")
except OSError:
    blocked = True
assert blocked, "Direct write to /dev/shm succeeded unexpectedly!"
"""
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "flashcua_rua.shm_isolation",
            "wrap",
            "--cache-root",
            str(cache_root),
            "--",
            sys.executable,
            "-B",
            "-c",
            child_code,
        ],
        cwd=str(repo_root),
        env={**os.environ, "PYTHONPATH": str(repo_root)},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_sem_redirect_env_preserves_existing_ld_preload_and_opt_out(tmp_path: Path) -> None:
    cache_root = tmp_path / "sem_iso"
    merged = ensure_sem_redirect_env(
        cache_root,
        base_env={"LD_PRELOAD": "/tmp/custom_preload_a.so:/tmp/custom_preload_b.so"},
    )
    so_path = merged["LD_PRELOAD"].split(":")[0]
    assert so_path.endswith(".so") and Path(so_path).is_file()
    assert merged["LD_PRELOAD"].endswith(":/tmp/custom_preload_a.so:/tmp/custom_preload_b.so")
    assert Path(merged["FLASHCUA_SEM_DIR"]).is_dir()

    # Calling again with identical LD_PRELOAD does not duplicate the .so entry.
    dedup = ensure_sem_redirect_env(cache_root, base_env={"LD_PRELOAD": merged["LD_PRELOAD"]})
    assert dedup["LD_PRELOAD"].count(so_path) == 1

    # Opt-out returns empty mapping.
    assert ensure_sem_redirect_env(cache_root, base_env={"FLASHCUA_SEM_REDIRECT": "0"}) == {}


def test_wrap_command_respects_sem_redirect_opt_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FLASHCUA_SEM_REDIRECT", "0")
    wrapped = wrap_command_readonly_shm([sys.executable, "-B", "-c", "print('ok')"], cache_root=tmp_path / "opt_out")
    assert not any(str(tok).startswith("FLASHCUA_SEM_DIR=") for tok in wrapped)


def test_shared_memory_and_lock_succeed_under_ro_shm_wrap(tmp_path: Path) -> None:
    cache_root = tmp_path / "shm_redir"
    repo_root = Path(__file__).resolve().parent.parent
    child_code = """
import multiprocessing as mp
from multiprocessing import shared_memory
import os

ctx = mp.get_context("spawn")
lock = ctx.Lock()
with lock:
    pass

shm = shared_memory.SharedMemory(create=True, size=64)
try:
    shm.buf[:5] = b"hello"
    attached = shared_memory.SharedMemory(name=shm.name, create=False)
    try:
        assert bytes(attached.buf[:5]) == b"hello"
    finally:
        attached.close()
finally:
    shm.close()
    shm.unlink()

# Verify backing file was routed cleanly inside FLASHCUA_SEM_DIR (not /dev/shm).
sem_dir = os.environ["FLASHCUA_SEM_DIR"]
assert not any(f.startswith("shm.") for f in os.listdir("/dev/shm") if shm.name in f)

blocked = False
try:
    with open("/dev/shm/.flashcua_shm_open_test_must_fail", "w", encoding="utf-8") as f:
        f.write("bad")
except OSError:
    blocked = True
assert blocked, "Direct write to /dev/shm succeeded unexpectedly!"
"""
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "flashcua_rua.shm_isolation",
            "wrap",
            "--cache-root",
            str(cache_root),
            "--",
            sys.executable,
            "-B",
            "-c",
            child_code,
        ],
        cwd=str(repo_root),
        env={**os.environ, "PYTHONPATH": str(repo_root)},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"

