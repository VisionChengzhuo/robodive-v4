"""Kernel-enforced read-only ``/dev/shm`` isolation without write probes.

Enforces zero ``/dev/shm`` writes for server and evaluation process trees via:
1. Already read-only ``/dev/shm`` mount (``ST_RDONLY`` + ``ro`` in ``/proc/self/mountinfo``).
2. ``unshare -m`` mount namespace with read-only bind mount over ``/dev/shm``.
3. Landlock LSM filesystem restriction (compiled C wrapper granting read/exec-only
   access to ``/dev/shm`` and full read/write to all other paths + ``PR_SET_NO_NEW_PRIVS``).

Fails closed whenever none of these kernel mechanisms can enforce read-only
``/dev/shm``; never uses ``LD_PRELOAD``-only fallback and never performs write probes
against ``/dev/shm``.
"""

from __future__ import annotations

import os
import sys

# P0-06: disable bytecode emission and sanitize /dev/shm cache/temp env paths before other imports.
sys.dont_write_bytecode = True

from ._bootstrap import (
    FORBIDDEN_SHM_ENV_PATH_VARS as _EARLY_ENV_PATH_VARS,
    SHM_MOUNT_ALIASES,
    SHM_PREFIX as _SHM_PREFIX,
    is_dev_shm_path,
    sanitize_shm_env_vars,
)


def _shm_roots() -> tuple[str, ...]:
    """Return authoritative resolved SHM root paths including ``/dev/shm`` and ``/run/shm`` aliases."""
    return SHM_MOUNT_ALIASES


sanitize_shm_env_vars()

import argparse
import ctypes
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Mapping, Sequence

_LANDLOCK_MARKER_ENV = "FLASHCUA_KERNEL_SHM_ISOLATION"
_LANDLOCK_ABI_MIN = 3

_LANDLOCK_C_SOURCE = r"""
#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#ifndef PR_SET_NO_NEW_PRIVS
#define PR_SET_NO_NEW_PRIVS 38
#endif

#ifndef __NR_landlock_create_ruleset
#define __NR_landlock_create_ruleset 444
#endif
#ifndef __NR_landlock_add_rule
#define __NR_landlock_add_rule 445
#endif
#ifndef __NR_landlock_restrict_self
#define __NR_landlock_restrict_self 446
#endif

#define LL_CREATE_RULESET_VERSION (1U << 0)
#define LL_RULE_PATH_BENEATH 1

#define LL_ACCESS_FS_EXECUTE    (1ULL << 0)
#define LL_ACCESS_FS_WRITE_FILE (1ULL << 1)
#define LL_ACCESS_FS_READ_FILE  (1ULL << 2)
#define LL_ACCESS_FS_READ_DIR   (1ULL << 3)
#define LL_ACCESS_FS_REMOVE_DIR (1ULL << 4)
#define LL_ACCESS_FS_REMOVE_FILE (1ULL << 5)
#define LL_ACCESS_FS_MAKE_CHAR  (1ULL << 6)
#define LL_ACCESS_FS_MAKE_DIR   (1ULL << 7)
#define LL_ACCESS_FS_MAKE_REG   (1ULL << 8)
#define LL_ACCESS_FS_MAKE_SOCK  (1ULL << 9)
#define LL_ACCESS_FS_MAKE_FIFO  (1ULL << 10)
#define LL_ACCESS_FS_MAKE_BLOCK (1ULL << 11)
#define LL_ACCESS_FS_MAKE_SYM   (1ULL << 12)
#define LL_ACCESS_FS_REFER      (1ULL << 13)
#define LL_ACCESS_FS_TRUNCATE   (1ULL << 14)

struct ll_ruleset_attr {
    uint64_t handled_access_fs;
};

struct ll_path_beneath_attr {
    uint64_t allowed_access;
    int32_t parent_fd;
} __attribute__((packed));

static long ll_create_ruleset(const struct ll_ruleset_attr *attr, size_t size, uint32_t flags) {
    return syscall(__NR_landlock_create_ruleset, attr, size, flags);
}

static long ll_add_rule(int ruleset_fd, uint32_t rule_type, const void *rule_attr, uint32_t flags) {
    return syscall(__NR_landlock_add_rule, ruleset_fd, rule_type, rule_attr, flags);
}

static long ll_restrict_self(int ruleset_fd, uint32_t flags) {
    return syscall(__NR_landlock_restrict_self, ruleset_fd, flags);
}

static int add_rule_for_path(int ruleset_fd, const char *path, uint64_t dir_access, uint64_t file_access) {
    char rp[PATH_MAX];
    if (!realpath(path, rp)) return 0;
    struct stat st;
    if (stat(rp, &st) != 0) return 0;
    if (S_ISSOCK(st.st_mode) || S_ISFIFO(st.st_mode)) return 0;
    uint64_t eff = S_ISDIR(st.st_mode) ? dir_access : (dir_access & file_access);
    if (!eff) return 0;
    int fd = open(rp, O_PATH | O_CLOEXEC);
    if (fd < 0) return -1;
    struct ll_path_beneath_attr pb;
    pb.allowed_access = eff;
    pb.parent_fd = fd;
    long rc = ll_add_rule(ruleset_fd, LL_RULE_PATH_BENEATH, &pb, 0);
    int saved = errno;
    close(fd);
    if (rc != 0) {
        if (!S_ISDIR(st.st_mode) && (saved == EINVAL || saved == EBADF)) return 0;
        errno = saved;
        return -1;
    }
    return 0;
}

static int is_same_or_descendant(const char *path, const char *base) {
    if (!path || !base || !base[0]) return 0;
    size_t blen = strlen(base);
    if (strcmp(path, base) == 0) return 1;
    if (blen == 1 && base[0] == '/') return path[0] == '/';
    return strncmp(path, base, blen) == 0 && path[blen] == '/';
}

static int add_dir_children_except(
    int ruleset_fd,
    const char *dir_path,
    const char *ro_target_real,
    uint64_t rw_dir,
    uint64_t rw_file,
    uint64_t ro_dir,
    uint64_t ro_file
) {
    if (add_rule_for_path(ruleset_fd, dir_path, ro_dir, ro_file) != 0) return -1;
    DIR *d = opendir(dir_path);
    if (!d) return -1;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
        if (strcmp(dir_path, "/dev") == 0 && (
                strcmp(ent->d_name, "fd") == 0 ||
                strcmp(ent->d_name, "stdin") == 0 ||
                strcmp(ent->d_name, "stdout") == 0 ||
                strcmp(ent->d_name, "stderr") == 0
            )) {
            continue;
        }
        char child[PATH_MAX];
        if (strcmp(dir_path, "/") == 0) {
            snprintf(child, sizeof(child), "/%s", ent->d_name);
        } else {
            snprintf(child, sizeof(child), "%s/%s", dir_path, ent->d_name);
        }
        char child_rp[PATH_MAX];
        if (!realpath(child, child_rp)) continue;
        /* Never grant RW to ro_target_real OR any resolved descendant / alias inside it (P0-02). */
        if (is_same_or_descendant(child_rp, ro_target_real)) {
            if (add_rule_for_path(ruleset_fd, child_rp, ro_dir, ro_file) != 0) {
                closedir(d);
                return -1;
            }
            continue;
        }
        /* If ro_target_real lives inside this directory, recurse instead of granting RW to the ancestor. */
        if (ro_target_real && ro_target_real[0]) {
            size_t clen = strlen(child_rp);
            if (strncmp(ro_target_real, child_rp, clen) == 0 && ro_target_real[clen] == '/') {
                if (add_dir_children_except(
                        ruleset_fd, child_rp, ro_target_real, rw_dir, rw_file, ro_dir, ro_file
                    ) != 0) {
                    closedir(d);
                    return -1;
                }
                continue;
            }
        }
        if (add_rule_for_path(ruleset_fd, child_rp, rw_dir, rw_file) != 0) {
            closedir(d);
            return -1;
        }
    }
    closedir(d);
    return 0;
}

static int _install_ro_shm_landlock(void) {
    long abi = ll_create_ruleset(NULL, 0, LL_CREATE_RULESET_VERSION);
    if (abi < 3) {
        fprintf(stderr, "ABORT: Landlock ABI >= 3 required for LANDLOCK_ACCESS_FS_TRUNCATE (abi=%ld, errno=%d)\n", abi, errno);
        return 3;
    }

    uint64_t all_fs =
        LL_ACCESS_FS_EXECUTE | LL_ACCESS_FS_WRITE_FILE | LL_ACCESS_FS_READ_FILE |
        LL_ACCESS_FS_READ_DIR | LL_ACCESS_FS_REMOVE_DIR | LL_ACCESS_FS_REMOVE_FILE |
        LL_ACCESS_FS_MAKE_CHAR | LL_ACCESS_FS_MAKE_DIR | LL_ACCESS_FS_MAKE_REG |
        LL_ACCESS_FS_MAKE_SOCK | LL_ACCESS_FS_MAKE_FIFO | LL_ACCESS_FS_MAKE_BLOCK |
        LL_ACCESS_FS_MAKE_SYM | LL_ACCESS_FS_REFER | LL_ACCESS_FS_TRUNCATE;

    uint64_t ro_dir = LL_ACCESS_FS_EXECUTE | LL_ACCESS_FS_READ_FILE | LL_ACCESS_FS_READ_DIR;
    uint64_t ro_file = LL_ACCESS_FS_EXECUTE | LL_ACCESS_FS_READ_FILE;
    uint64_t rw_file =
        LL_ACCESS_FS_EXECUTE | LL_ACCESS_FS_WRITE_FILE | LL_ACCESS_FS_READ_FILE |
        LL_ACCESS_FS_TRUNCATE;

    struct ll_ruleset_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.handled_access_fs = all_fs;

    int ruleset_fd = (int)ll_create_ruleset(&attr, sizeof(attr), 0);
    if (ruleset_fd < 0) {
        perror("ABORT: landlock_create_ruleset");
        return 3;
    }

    char shm_rp[PATH_MAX];
    if (!realpath("/dev/shm", shm_rp)) {
        snprintf(shm_rp, sizeof(shm_rp), "/dev/shm");
    }
    struct stat shm_lst;
    if (lstat("/dev/shm", &shm_lst) == 0 && S_ISLNK(shm_lst.st_mode)) {
        if (strcmp(shm_rp, "/run/shm") != 0) {
            fprintf(stderr, "ABORT: unexpected /dev/shm symlink alias -> %s\n", shm_rp);
            close(ruleset_fd);
            return 3;
        }
    }
    if (strcmp(shm_rp, "/dev/shm") != 0 && strcmp(shm_rp, "/run/shm") != 0) {
        fprintf(stderr, "ABORT: unexpected realpath(/dev/shm) -> %s\n", shm_rp);
        close(ruleset_fd);
        return 3;
    }

    if (add_dir_children_except(ruleset_fd, "/", shm_rp, all_fs, rw_file, ro_dir, ro_file) != 0) {
        perror("ABORT: landlock add rules");
        close(ruleset_fd);
        return 3;
    }

    if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0) {
        perror("ABORT: prctl(PR_SET_NO_NEW_PRIVS)");
        close(ruleset_fd);
        return 3;
    }

    if (ll_restrict_self(ruleset_fd, 0) != 0) {
        perror("ABORT: landlock_restrict_self");
        close(ruleset_fd);
        return 3;
    }
    close(ruleset_fd);
    return 0;
}

int flashcua_enforce_ro_shm_in_process(void) {
    return _install_ro_shm_landlock();
}

#ifndef FLASHCUA_LANDLOCK_SHARED
int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <cmd> [args...]\n", argv[0]);
        return 2;
    }

    int rc = _install_ro_shm_landlock();
    if (rc != 0) {
        return rc;
    }

    setenv("FLASHCUA_KERNEL_SHM_ISOLATION", "landlock", 1);
    execvp(argv[1], &argv[1]);
    perror("ABORT: execvp");
    return 127;
}
#endif
"""


def _read_mountinfo_shm_readonly(
    mountinfo_path: str | Path = "/proc/self/mountinfo",
    shm_path: str = "/dev/shm",
) -> tuple[bool, str]:
    """Verify covering mount AND all nested mounts under ``/dev/shm`` are strictly read-only."""
    mountinfo = Path(mountinfo_path)
    if not mountinfo.is_file():
        return False, "missing_mountinfo"
    st_rdonly = getattr(os, "ST_RDONLY", 1)
    if os.path.islink(shm_path):
        try:
            rp = os.path.realpath(shm_path)
        except OSError:
            return False, "unexpected_dev_shm_symlink"
        if rp != "/run/shm":
            return False, "unexpected_dev_shm_symlink"
    shm_targets = {shm_path}
    try:
        shm_targets.add(os.path.realpath(shm_path))
    except OSError:
        pass
    try:
        lines = mountinfo.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return False, "unreadable_mountinfo"

    best_len_by_target: dict[str, int] = {t: -1 for t in shm_targets}
    best_ro_by_target: dict[str, bool] = {t: False for t in shm_targets}
    nested_ro_by_mp: dict[str, bool] = {}

    for line in lines:
        sep = line.split(" - ", 1)
        if len(sep) != 2:
            continue
        left = sep[0].split()
        right = sep[1].split()
        if len(left) < 6 or len(right) < 3:
            continue
        mount_point = left[4].replace("\\040", " ")
        vfs_opts = set(left[5].split(","))
        fs_opts = set(right[2].split(","))
        is_ro = ("ro" in vfs_opts) or ("ro" in fs_opts)
        for target in shm_targets:
            t_prefix = target.rstrip("/") + "/"
            if target == mount_point or target.startswith(mount_point.rstrip("/") + "/"):
                if len(mount_point) >= best_len_by_target[target]:
                    best_len_by_target[target] = len(mount_point)
                    best_ro_by_target[target] = is_ro
            if mount_point.startswith(t_prefix):
                # Mountinfo lists mount stack in chronological order; later entries
                # at the same mount_point occlude earlier stacked mounts.
                nested_ro_by_mp[mount_point] = is_ro

    for target, bro in best_ro_by_target.items():
        if best_len_by_target[target] < 0 or not bro:
            return False, "unrestricted"

    for nmp, nro in nested_ro_by_mp.items():
        if not nro:
            return False, "nested_rw_mount"
        try:
            if (int(os.statvfs(nmp).f_flag) & st_rdonly) == 0:
                return False, "nested_rw_mount"
        except OSError:
            return False, "nested_rw_mount"

    return True, "ro_mount"


def _read_no_new_privs() -> bool:
    status = Path("/proc/self/status")
    if not status.is_file():
        return False
    try:
        for line in status.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("NoNewPrivs:"):
                return line.split(":", 1)[1].strip() == "1"
    except OSError:
        return False
    return False


def check_kernel_shm_readonly() -> tuple[bool, str]:
    """Check (without writing to ``/dev/shm``) if kernel RO mount isolation is active.

    Never trusts environment markers alone; only an independently verified read-only
    mount state (``ST_RDONLY`` + ``ro`` covering ``/dev/shm`` and all nested mounts)
    counts as active.
    """
    if not os.path.isdir("/dev/shm"):
        return False, "/dev/shm directory absent"

    st_rdonly = getattr(os, "ST_RDONLY", 1)
    try:
        f_flag = int(os.statvfs("/dev/shm").f_flag)
    except OSError as exc:
        return False, f"statvfs(/dev/shm) failed: {exc}"

    if (f_flag & st_rdonly) == 0:
        return False, "unrestricted"

    mi_ok, mi_reason = _read_mountinfo_shm_readonly()
    if mi_ok:
        return True, "ro_mount"
    return False, mi_reason


_UNSHARE_RO_SHM_SHELL = (
    "mount --make-rprivate / && "
    "mount --rbind /dev/shm /dev/shm && "
    "mount -o remount,ro,bind /dev/shm && "
    '{ while IFS=" " read -r _id _pid _dev _root _mp _rest; do '
    'case "${_mp:-}" in /dev/shm/*|/run/shm/*) mount -o remount,ro,bind "${_mp}" || exit 1 ;; esac; '
    'done < /proc/self/mountinfo; } && '
)


def _detect_unshare_ro_flags() -> tuple[str, ...] | None:
    if not shutil.which("unshare") or not os.path.isdir("/dev/shm"):
        return None
    probe_script = _UNSHARE_RO_SHM_SHELL + 'exec "$@"'
    repo_root = str(Path(__file__).resolve().parent.parent)
    env = dict(os.environ)
    pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_root}:{pp}" if pp else repo_root
    for flags in (("-m",), ("-U", "-r", "-m")):
        try:
            proc = subprocess.run(
                [
                    "unshare",
                    *flags,
                    "sh",
                    "-c",
                    probe_script,
                    "flashcua_ro_shm_probe",
                    sys.executable,
                    "-B",
                    "-c",
                    "import sys; from flashcua_rua.shm_isolation import check_kernel_shm_readonly; "
                    "ok, _ = check_kernel_shm_readonly(); "
                    "sys.exit(0 if (ok and sys.argv[1:] == ['arg1', 'arg 2', 'arg3']) else 1)",
                    "arg1",
                    "arg 2",
                    "arg3",
                ],
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                check=False,
            )
            if proc.returncode == 0:
                return flags
        except Exception:
            continue
    return None


def _probe_unshare_ro_mount() -> bool:
    return _detect_unshare_ro_flags() is not None


def _validate_safe_dir_component(cur: Path, *, create: bool = False, mode: int = 0o700) -> None:
    import stat as stat_mod

    try:
        st = os.lstat(cur)
    except FileNotFoundError:
        if not create:
            raise RuntimeError(f"Missing required directory component: {cur}")
        os.mkdir(cur, mode)
        st = os.lstat(cur)
    if stat_mod.S_ISLNK(st.st_mode):
        raise RuntimeError(f"Refusing symlink directory component: {cur}")
    if not stat_mod.S_ISDIR(st.st_mode):
        raise RuntimeError(f"Expected directory component, got non-dir: {cur}")
    if is_dev_shm_path(cur):
        raise RuntimeError(f"Unsafe directory resolves inside /dev/shm: {cur}")


def _validate_non_shm_cache_root(cache_root: str | Path) -> Path:
    expanded = os.path.expanduser(os.fspath(cache_root))
    raw = Path(expanded)
    if not raw.is_absolute():
        raw = Path(os.path.abspath(str(raw)))
    if raw.is_symlink():
        raise RuntimeError(f"cache_root must not be a symlink: {cache_root}")
    if is_dev_shm_path(raw):
        raise RuntimeError(f"Unsafe cache_root resolves inside /dev/shm: {cache_root}")
    resolved = Path(os.path.realpath(str(raw)))
    resolved.mkdir(parents=True, exist_ok=True)
    _validate_safe_dir_component(resolved, create=False)
    return resolved


def _read_regular_nofollow_bytes(dir_fd: int, name: str, *, uid: int) -> bytes:
    import stat as stat_mod

    o_nofollow = getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(name, os.O_RDONLY | o_nofollow | os.O_CLOEXEC, dir_fd=dir_fd)
    try:
        st = os.fstat(fd)
        if not stat_mod.S_ISREG(st.st_mode):
            raise RuntimeError(f"Expected regular file, got mode {oct(st.st_mode)}: {name}")
        if st.st_uid != uid:
            raise RuntimeError(f"Untrusted owner uid={st.st_uid} (expected {uid}) on {name}")
        if (st.st_mode & 0o022) != 0:
            raise RuntimeError(f"Refusing group/world-writable artifact {name} (mode={oct(st.st_mode)})")
        chunks: list[bytes] = []
        while True:
            blk = os.read(fd, 65536)
            if not blk:
                break
            chunks.append(blk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _compile_c_artifact(
    cache_root: str | Path,
    *,
    c_source: str,
    src_stem: str,
    bin_stem: str,
    shared: bool = False,
    extra_cc_flags: tuple[str, ...] = (),
    manifest_extra: Mapping[str, Any] | None = None,
) -> Path:
    import stat as stat_mod

    uid = os.getuid()
    root = _validate_non_shm_cache_root(cache_root)
    bin_dir = root / "bin"
    _validate_safe_dir_component(bin_dir, create=True, mode=0o700)

    o_dir = getattr(os, "O_DIRECTORY", 0)
    o_nofollow = getattr(os, "O_NOFOLLOW", 0)
    dir_fd = os.open(str(bin_dir), os.O_RDONLY | o_dir | o_nofollow | os.O_CLOEXEC)
    try:
        st_dir = os.fstat(dir_fd)
        if not stat_mod.S_ISDIR(st_dir.st_mode):
            raise RuntimeError(f"Expected real directory for {bin_dir}")
        if st_dir.st_uid != uid:
            raise RuntimeError(f"Untrusted bin_dir owner uid={st_dir.st_uid} on {bin_dir}")
        if (st_dir.st_mode & 0o077) != 0:
            os.fchmod(dir_fd, 0o700)

        src_sha_full = hashlib.sha256(c_source.encode("utf-8")).hexdigest()
        src_hash = src_sha_full[:12]
        src_name = f"{src_stem}_{src_hash}.c"
        ext = ".so" if shared else ""
        bin_name = f"{bin_stem}_{src_hash}{ext}"
        manifest_name = f"{bin_name}.sha256"
        src_path = bin_dir / src_name
        bin_path = bin_dir / bin_name
        expected_extra = dict(manifest_extra or {})

        need_build = True
        try:
            st_bin = os.lstat(bin_name, dir_fd=dir_fd)
            if stat_mod.S_ISLNK(st_bin.st_mode):
                raise RuntimeError(f"Refusing pre-existing symlink at {bin_path}")
            if stat_mod.S_ISREG(st_bin.st_mode) and (shared or os.access(bin_path, os.X_OK)):
                bin_bytes = _read_regular_nofollow_bytes(dir_fd, bin_name, uid=uid)
                manifest_bytes = _read_regular_nofollow_bytes(dir_fd, manifest_name, uid=uid)
                manifest = json.loads(manifest_bytes.decode("utf-8"))
                actual_bin_sha = hashlib.sha256(bin_bytes).hexdigest()
                if (
                    isinstance(manifest, dict)
                    and manifest.get("src_sha256") == src_sha_full
                    and manifest.get("bin_sha256") == actual_bin_sha
                    and bool(manifest.get("shared", False)) is bool(shared)
                    and all(manifest.get(k) == v for k, v in expected_extra.items())
                ):
                    need_build = False
        except FileNotFoundError:
            need_build = True
        except RuntimeError:
            # Fail closed on symlinks or untrusted foreign-owned paths, rebuild on tampered/stale content
            st_check = os.lstat(bin_name, dir_fd=dir_fd)
            if stat_mod.S_ISLNK(st_check.st_mode) or st_check.st_uid != uid:
                raise
            need_build = True
        except Exception:
            need_build = True

        if need_build:
            cc_bin = (
                shutil.which("gcc")
                or shutil.which("cc")
                or next(
                    (
                        p
                        for p in ("/usr/bin/gcc", "/usr/bin/cc", "/usr/local/bin/gcc", "/bin/gcc")
                        if os.path.isfile(p) and os.access(p, os.X_OK)
                    ),
                    None,
                )
            )
            if not cc_bin:
                raise RuntimeError(f"Cannot build {bin_stem} helper: gcc/cc unavailable")
            gcc_tmp_name = ".gcc_tmp"
            try:
                os.mkdir(gcc_tmp_name, 0o700, dir_fd=dir_fd)
            except FileExistsError:
                pass
            fd_tmp = os.open(
                gcc_tmp_name,
                os.O_RDONLY | os.O_DIRECTORY | o_nofollow | os.O_CLOEXEC,
                dir_fd=dir_fd,
            )
            try:
                st_tmp = os.fstat(fd_tmp)
                if not stat_mod.S_ISDIR(st_tmp.st_mode) or st_tmp.st_uid != uid:
                    raise RuntimeError(f"Unsafe gcc temp directory: {bin_dir / gcc_tmp_name}")
                os.fchmod(fd_tmp, 0o700)
            finally:
                os.close(fd_tmp)
            gcc_tmp_dir = bin_dir / gcc_tmp_name
            _validate_safe_dir_component(gcc_tmp_dir, create=False)
            gcc_env = dict(os.environ)
            cur_path = gcc_env.get("PATH", "")
            gcc_env["PATH"] = f"{cur_path}:/usr/bin:/bin" if cur_path else "/usr/bin:/bin"
            gcc_env["TMPDIR"] = str(gcc_tmp_dir)
            gcc_env["TEMP"] = str(gcc_tmp_dir)
            gcc_env["TMP"] = str(gcc_tmp_dir)

            tmp_src_name = f".{src_name}.{os.getpid()}.tmp"
            tmp_bin_name = f".{bin_name}.{os.getpid()}.tmp"
            tmp_man_name = f".{manifest_name}.{os.getpid()}.tmp"
            try:
                fd_src = os.open(
                    tmp_src_name,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL | o_nofollow | os.O_CLOEXEC,
                    0o600,
                    dir_fd=dir_fd,
                )
                try:
                    os.write(fd_src, c_source.encode("utf-8"))
                    os.fsync(fd_src)
                finally:
                    os.close(fd_src)
                os.replace(tmp_src_name, src_name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)

                cc_cmd = [cc_bin, "-O2", "-Wall"]
                if shared:
                    cc_cmd.extend(["-shared", "-fPIC"])
                cc_cmd.extend([str(src_path), "-o", str(bin_dir / tmp_bin_name)])
                cc_cmd.extend(extra_cc_flags)

                proc = subprocess.run(
                    cc_cmd,
                    env=gcc_env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if proc.returncode != 0:
                    raise RuntimeError(f"Failed compiling {bin_stem} helper: {proc.stderr.strip()}")
                st_tmp = os.lstat(tmp_bin_name, dir_fd=dir_fd)
                if stat_mod.S_ISLNK(st_tmp.st_mode) or not stat_mod.S_ISREG(st_tmp.st_mode):
                    raise RuntimeError("Compiled helper is unexpectedly a symlink or non-regular file")
                fd_bin = os.open(
                    tmp_bin_name,
                    os.O_RDONLY | o_nofollow | os.O_CLOEXEC,
                    dir_fd=dir_fd,
                )
                try:
                    os.fchmod(fd_bin, 0o700)
                finally:
                    os.close(fd_bin)
                compiled_bytes = _read_regular_nofollow_bytes(dir_fd, tmp_bin_name, uid=uid)
                compiled_sha = hashlib.sha256(compiled_bytes).hexdigest()
                man_dict: dict[str, Any] = {
                    "src_sha256": src_sha_full,
                    "bin_sha256": compiled_sha,
                    "shared": bool(shared),
                }
                man_dict.update(expected_extra)
                manifest_payload = json.dumps(man_dict, sort_keys=True).encode("utf-8")
                fd_man = os.open(
                    tmp_man_name,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL | o_nofollow | os.O_CLOEXEC,
                    0o600,
                    dir_fd=dir_fd,
                )
                try:
                    os.write(fd_man, manifest_payload)
                    os.fsync(fd_man)
                finally:
                    os.close(fd_man)
                os.replace(tmp_bin_name, bin_name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
                os.replace(tmp_man_name, manifest_name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
            finally:
                for tmp_n in (tmp_src_name, tmp_bin_name, tmp_man_name):
                    try:
                        os.unlink(tmp_n, dir_fd=dir_fd)
                    except OSError:
                        pass
        return bin_path
    finally:
        os.close(dir_fd)


def _compile_landlock_artifact(cache_root: str | Path, *, shared: bool = False) -> Path:
    return _compile_c_artifact(
        cache_root,
        c_source=_LANDLOCK_C_SOURCE,
        src_stem="flashcua_landlock_ro_shm",
        bin_stem="flashcua_landlock_inproc" if shared else "flashcua_landlock_ro_shm",
        shared=shared,
        extra_cc_flags=("-DFLASHCUA_LANDLOCK_SHARED",) if shared else (),
        manifest_extra={"abi_min": _LANDLOCK_ABI_MIN},
    )


_SEM_REDIRECT_C_SOURCE = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <semaphore.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef SEM_VALUE_MAX
#define SEM_VALUE_MAX 2147483647
#endif
#ifndef O_NOFOLLOW
#define O_NOFOLLOW 0
#endif
#ifndef O_CLOEXEC
#define O_CLOEXEC 0
#endif

static pthread_mutex_t g_tbl_mu = PTHREAD_MUTEX_INITIALIZER;
static sem_t **g_mapped = NULL;
static size_t g_len = 0;
static size_t g_cap = 0;

static int is_shm_prefix(const char *p) {
    if (!p) return 0;
    if (strncmp(p, "/dev/shm", 8) == 0 && (p[8] == '\0' || p[8] == '/')) return 1;
    if (strncmp(p, "/run/shm", 8) == 0 && (p[8] == '\0' || p[8] == '/')) return 1;
    return 0;
}

static int _resolve_prefixed_path(const char *prefix, const char *name, char *out, size_t outsz) {
    const char *dir = getenv("FLASHCUA_SEM_DIR");
    if (!dir || !dir[0]) return 0;
    if (is_shm_prefix(dir)) {
        errno = EACCES;
        return -1;
    }
    char rp[PATH_MAX];
    if (realpath(dir, rp) != NULL && is_shm_prefix(rp)) {
        errno = EACCES;
        return -1;
    }
    if (!name || !name[0]) {
        errno = EINVAL;
        return -1;
    }
    const char *p = name;
    while (*p == '/') p++;
    if (!p[0]) {
        errno = EINVAL;
        return -1;
    }
    char clean[NAME_MAX + 1];
    size_t j = 0;
    for (; p[j] != '\0'; j++) {
        if (j >= NAME_MAX - 8) {
            errno = ENAMETOOLONG;
            return -1;
        }
        clean[j] = (p[j] == '/') ? '_' : p[j];
    }
    clean[j] = '\0';
    int n = snprintf(out, outsz, "%s/%s%s", dir, prefix, clean);
    if (n < 0 || (size_t)n >= outsz) {
        errno = ENAMETOOLONG;
        return -1;
    }
    return 1;
}

static int track_mapping(sem_t *s) {
    pthread_mutex_lock(&g_tbl_mu);
    if (g_len == g_cap) {
        size_t new_cap = (g_cap == 0) ? 256 : (g_cap * 2);
        sem_t **nb = (sem_t **)realloc(g_mapped, new_cap * sizeof(sem_t *));
        if (!nb) {
            pthread_mutex_unlock(&g_tbl_mu);
            return -1;
        }
        g_mapped = nb;
        g_cap = new_cap;
    }
    g_mapped[g_len++] = s;
    pthread_mutex_unlock(&g_tbl_mu);
    return 0;
}

static int untrack_if_ours(sem_t *s) {
    int found = 0;
    pthread_mutex_lock(&g_tbl_mu);
    for (size_t i = 0; i < g_len; i++) {
        if (g_mapped[i] == s) {
            g_mapped[i] = g_mapped[--g_len];
            found = 1;
            break;
        }
    }
    pthread_mutex_unlock(&g_tbl_mu);
    return found;
}

sem_t *sem_open(const char *name, int oflag, ...) {
    mode_t mode = 0;
    unsigned int value = 0;
    if (oflag & O_CREAT) {
        va_list ap;
        va_start(ap, oflag);
        mode = (mode_t)va_arg(ap, unsigned int);
        value = va_arg(ap, unsigned int);
        va_end(ap);
    }

    char path[PATH_MAX];
    int r = _resolve_prefixed_path("sem.", name, path, sizeof(path));
    if (r < 0) return SEM_FAILED;
    if (r == 0) {
        sem_t *(*real_sem_open)(const char *, int, ...) =
            (sem_t *(*)(const char *, int, ...))dlsym(RTLD_NEXT, "sem_open");
        if (!real_sem_open) {
            errno = ENOSYS;
            return SEM_FAILED;
        }
        return (oflag & O_CREAT)
            ? real_sem_open(name, oflag, mode, value)
            : real_sem_open(name, oflag);
    }

    if ((oflag & O_CREAT) && value > (unsigned int)SEM_VALUE_MAX) {
        errno = EINVAL;
        return SEM_FAILED;
    }

    int open_flags = O_RDWR | O_NOFOLLOW | O_CLOEXEC | (oflag & (O_CREAT | O_EXCL));
    mode_t open_mode = (oflag & O_CREAT) ? (mode ? mode : 0600) : 0600;
    int fd = open(path, open_flags, open_mode);
    if (fd < 0) return SEM_FAILED;

    while (flock(fd, LOCK_EX) != 0) {
        if (errno != EINTR) {
            int saved = errno;
            close(fd);
            errno = saved;
            return SEM_FAILED;
        }
    }

    struct stat st;
    if (fstat(fd, &st) != 0) {
        int saved = errno;
        flock(fd, LOCK_UN);
        close(fd);
        errno = saved;
        return SEM_FAILED;
    }

    int need_init = 0;
    if (st.st_size < (off_t)sizeof(sem_t)) {
        if (!(oflag & O_CREAT)) {
            flock(fd, LOCK_UN);
            close(fd);
            errno = EINVAL;
            return SEM_FAILED;
        }
        if (ftruncate(fd, (off_t)sizeof(sem_t)) != 0) {
            int saved = errno;
            flock(fd, LOCK_UN);
            close(fd);
            errno = saved;
            return SEM_FAILED;
        }
        need_init = 1;
    }

    void *mem = mmap(NULL, sizeof(sem_t), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (mem == MAP_FAILED) {
        int saved = errno;
        flock(fd, LOCK_UN);
        close(fd);
        errno = saved;
        return SEM_FAILED;
    }

    if (need_init) {
        if (sem_init((sem_t *)mem, 1, value) != 0) {
            int saved = errno;
            munmap(mem, sizeof(sem_t));
            flock(fd, LOCK_UN);
            close(fd);
            errno = saved;
            return SEM_FAILED;
        }
    }

    flock(fd, LOCK_UN);
    close(fd);

    sem_t *sem = (sem_t *)mem;
    if (track_mapping(sem) != 0) {
        munmap(mem, sizeof(sem_t));
        errno = ENOMEM;
        return SEM_FAILED;
    }
    return sem;
}

int sem_close(sem_t *sem) {
    if (untrack_if_ours(sem)) {
        return munmap((void *)sem, sizeof(sem_t));
    }
    int (*real_sem_close)(sem_t *) = (int (*)(sem_t *))dlsym(RTLD_NEXT, "sem_close");
    if (real_sem_close) return real_sem_close(sem);
    errno = EINVAL;
    return -1;
}

int sem_unlink(const char *name) {
    char path[PATH_MAX];
    int r = _resolve_prefixed_path("sem.", name, path, sizeof(path));
    if (r < 0) return -1;
    if (r == 0) {
        int (*real_sem_unlink)(const char *) = (int (*)(const char *))dlsym(RTLD_NEXT, "sem_unlink");
        if (real_sem_unlink) return real_sem_unlink(name);
        errno = ENOSYS;
        return -1;
    }
    return unlink(path);
}

int shm_open(const char *name, int oflag, mode_t mode) {
    char path[PATH_MAX];
    int r = _resolve_prefixed_path("shm.", name, path, sizeof(path));
    if (r < 0) return -1;
    if (r == 0) {
        int (*real_shm_open)(const char *, int, mode_t) =
            (int (*)(const char *, int, mode_t))dlsym(RTLD_NEXT, "shm_open");
        if (real_shm_open) return real_shm_open(name, oflag, mode);
        errno = ENOSYS;
        return -1;
    }
    return open(path, oflag | O_NOFOLLOW | O_CLOEXEC, mode ? mode : 0600);
}

int shm_unlink(const char *name) {
    char path[PATH_MAX];
    int r = _resolve_prefixed_path("shm.", name, path, sizeof(path));
    if (r < 0) return -1;
    if (r == 0) {
        int (*real_shm_unlink)(const char *) = (int (*)(const char *))dlsym(RTLD_NEXT, "shm_unlink");
        if (real_shm_unlink) return real_shm_unlink(name);
        errno = ENOSYS;
        return -1;
    }
    return unlink(path);
}
"""


def _compile_sem_redirect_helper(cache_root: str | Path) -> Path:
    return _compile_c_artifact(
        cache_root,
        c_source=_SEM_REDIRECT_C_SOURCE,
        src_stem="libflashcua_sem_var",
        bin_stem="libflashcua_sem_var",
        shared=True,
        extra_cc_flags=("-pthread", "-ldl"),
    )


def ensure_sem_redirect_env(
    cache_root: str | Path,
    *,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Ensure POSIX named-semaphore redirector ``.so`` and ``<cache_root>/sem`` exist outside SHM."""
    env_src = os.environ if base_env is None else base_env
    if str(env_src.get("FLASHCUA_SEM_REDIRECT", "")).strip() == "0":
        return {}
    root = _validate_non_shm_cache_root(cache_root)
    sem_dir = root / "sem"
    _validate_safe_dir_component(sem_dir, create=True, mode=0o700)
    sem_real = os.path.realpath(sem_dir)
    if is_dev_shm_path(sem_dir) or is_dev_shm_path(sem_real):
        raise RuntimeError(f"ABORT: semaphore redirect dir resolves inside /dev/shm: {sem_dir}")
    so_path = _compile_sem_redirect_helper(root)
    so_str = str(so_path)
    existing_raw = str(env_src.get("LD_PRELOAD", "")).strip()
    existing_parts = [p for p in re.split(r"[:\s]+", existing_raw) if p] if existing_raw else []
    merged_parts = [so_str] + [p for p in existing_parts if p != so_str]
    return {
        "FLASHCUA_SEM_DIR": sem_real,
        "LD_PRELOAD": ":".join(merged_parts),
    }


def _compile_landlock_helper(cache_root: str | Path) -> Path:
    return _compile_landlock_artifact(cache_root, shared=False)


def _read_proc_thread_count() -> int:
    status = Path("/proc/self/status")
    if not status.is_file():
        return 1
    try:
        for line in status.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("Threads:"):
                return int(line.split(":", 1)[1].strip())
    except Exception:
        return 1
    return 1


def enforce_kernel_shm_readonly_in_process(
    *,
    cache_root: str | Path | None = None,
) -> tuple[bool, str]:
    """Enforce kernel read-only ``/dev/shm`` inside the current single-threaded process (P0).

    Note: Landlock applies to the calling thread and future descendants only. If sibling threads
    already exist (``Threads > 1``), fails closed instead of advertising process-wide protection.
    """
    already_ok, mode = check_kernel_shm_readonly()
    if already_ok:
        return True, mode

    num_threads = _read_proc_thread_count()
    if num_threads > 1:
        raise RuntimeError(
            f"Cannot install thread-local Landlock when sibling threads already exist (Threads={num_threads}); "
            "launch via pre-exec wrap_command_readonly_shm"
        )

    eff_cache = cache_root or os.environ.get("FLASHCUA_CACHE_ROOT") or "/var/tmp/flashcua_shm_iso"
    so_path = _compile_landlock_artifact(eff_cache, shared=True)
    lib = ctypes.CDLL(str(so_path))
    fn = lib.flashcua_enforce_ro_shm_in_process
    fn.argtypes = []
    fn.restype = ctypes.c_int
    rc = int(fn())
    if rc != 0 or not _read_no_new_privs():
        raise RuntimeError(
            f"In-process Landlock ABI >= {_LANDLOCK_ABI_MIN} /dev/shm enforcement failed (rc={rc})"
        )
    os.environ[_LANDLOCK_MARKER_ENV] = "landlock"
    return True, "landlock"


def _probe_landlock_helper(helper_bin: Path) -> bool:
    try:
        proc = subprocess.run(
            [
                str(helper_bin),
                sys.executable,
                "-B",
                "-c",
                "import os, sys; "
                "st = open('/proc/self/status', encoding='utf-8').read(); "
                "nnp = any(ln.startswith('NoNewPrivs:') and ln.split(':',1)[1].strip() == '1' for ln in st.splitlines()); "
                "sys.exit(0 if (nnp and os.environ.get('FLASHCUA_KERNEL_SHM_ISOLATION') == 'landlock') else 1)",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
            check=False,
        )
        return proc.returncode == 0
    except Exception:
        return False


def build_kernel_shm_wrapped_cmd(
    cmd: Sequence[str],
    *,
    cache_root: str | Path | None = None,
) -> list[str]:
    """Wrap ``cmd`` so it executes strictly with kernel-enforced RO ``/dev/shm`` and redirected semaphores."""
    cmd_list = [str(c) for c in cmd]
    if not cmd_list:
        raise ValueError("cmd must be non-empty")

    eff_cache = cache_root or os.environ.get("FLASHCUA_CACHE_ROOT") or "/var/tmp/flashcua_shm_iso"
    sem_env = ensure_sem_redirect_env(eff_cache)
    inner_cmd = cmd_list
    if sem_env:
        need_wrap = (
            os.environ.get("FLASHCUA_SEM_DIR") != sem_env["FLASHCUA_SEM_DIR"]
            or sem_env["LD_PRELOAD"].split(":")[0] not in re.split(r"[:\s]+", os.environ.get("LD_PRELOAD", ""))
        )
        if need_wrap:
            env_bin = "/usr/bin/env" if os.path.isfile("/usr/bin/env") and os.access("/usr/bin/env", os.X_OK) else (shutil.which("env") or "env")
            inner_cmd = [
                env_bin,
                f"FLASHCUA_SEM_DIR={sem_env['FLASHCUA_SEM_DIR']}",
                f"LD_PRELOAD={sem_env['LD_PRELOAD']}",
                *cmd_list,
            ]

    already_ok, _mode = check_kernel_shm_readonly()
    if already_ok:
        return inner_cmd

    unshare_flags = _detect_unshare_ro_flags()
    if unshare_flags is not None:
        return [
            "unshare",
            *unshare_flags,
            "sh",
            "-c",
            _UNSHARE_RO_SHM_SHELL + 'exec "$@"',
            "flashcua_ro_shm",
            *inner_cmd,
        ]

    helper_bin = _compile_landlock_helper(eff_cache)
    if _probe_landlock_helper(helper_bin):
        return [str(helper_bin), *inner_cmd]

    raise RuntimeError(
        "Kernel /dev/shm read-only isolation unavailable (neither ro_mount, unshare -m/-U -r -m, nor Landlock succeeded)"
    )


def verify_kernel_shm_readonly() -> tuple[bool, str]:
    """Alias for ``check_kernel_shm_readonly`` returning ``(is_readonly, mode)``."""
    return check_kernel_shm_readonly()


def wrap_command_readonly_shm(
    cmd: Sequence[str],
    cache_root: str | Path | None = None,
) -> list[str]:
    """Wrap ``cmd`` with kernel-enforced read-only ``/dev/shm`` isolation."""
    return build_kernel_shm_wrapped_cmd(cmd, cache_root=cache_root)


def canonicalize_non_shm_cache_root(raw_path: str | Path) -> Path:
    """Reject symlink components / SHM alias targets in expanded ``raw_path`` before directory creation."""
    raw = os.path.expanduser(os.fspath(raw_path))
    abs_p = os.path.abspath(raw)
    cur = abs_p
    while cur and cur != "/":
        if os.path.islink(cur):
            raise RuntimeError(f"ABORT: symlink component in CACHE_ROOT refused: {cur}")
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    rp = os.path.realpath(abs_p)
    if is_dev_shm_path(abs_p) or is_dev_shm_path(rp):
        raise RuntimeError(f"ABORT: CACHE_ROOT resolves inside /dev/shm ({raw_path} -> {rp})")
    shm_iso = os.path.join(rp, "shm_iso")
    if os.path.islink(shm_iso):
        raise RuntimeError(f"ABORT: symlink at {shm_iso} refused")
    return Path(rp)


def assert_not_dev_shm(raw_path: str | Path, *, label: str = "path") -> Path:
    """Verify neither expanded ``raw_path`` nor its parent resolves inside SHM."""
    raw = os.path.expanduser(os.fspath(raw_path))
    if is_dev_shm_path(raw):
        raise RuntimeError(f"ABORT: {label} resolves inside /dev/shm ({raw_path})")
    resolved = os.path.realpath(raw)
    if is_dev_shm_path(resolved):
        raise RuntimeError(f"ABORT: {label} resolves inside /dev/shm ({raw_path} -> {resolved})")
    parent_resolved = os.path.realpath(os.path.dirname(os.path.abspath(raw)))
    if is_dev_shm_path(parent_resolved):
        raise RuntimeError(f"ABORT: parent of {label} resolves inside /dev/shm ({raw_path} -> {parent_resolved})")
    return Path(resolved)


def assert_no_shm_symlinks_under(root_dir: str | Path) -> None:
    """Fail closed if ``root_dir`` or any symlink inside it escapes into ``/dev/shm``."""
    root = os.path.realpath(os.fspath(root_dir))
    if is_dev_shm_path(root):
        raise RuntimeError(f"ABORT: root resolves into /dev/shm: {root}")
    if not os.path.exists(root):
        return
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        for name in list(dirnames) + list(filenames):
            full = os.path.join(dirpath, name)
            if os.path.islink(full):
                target = os.path.realpath(full)
                if is_dev_shm_path(target):
                    raise RuntimeError(f"ABORT: symlink {full} escapes into /dev/shm ({target})")


def unlink_non_shm_file(raw_path: str | Path) -> None:
    """Unlink a regular file only after confirming it is not a symlink or inside ``/dev/shm``."""
    p = os.fspath(raw_path)
    if os.path.islink(p):
        return
    parent_real = os.path.realpath(os.path.dirname(os.path.abspath(p)))
    target_real = os.path.realpath(p)
    if is_dev_shm_path(parent_real) or is_dev_shm_path(target_real):
        return
    if os.path.isfile(p):
        try:
            os.unlink(p)
        except OSError:
            pass


_SHM_SUSPECT_RE = re.compile(r"(flashcua|vllm|triton|torch|inductor|nccl|pymp)", re.I)
_SHM_BALLOON_RE = re.compile(r"^(?:(?:h200-)?keepalive.*\.balloon|res_balloon)$")


def snapshot_dev_shm() -> dict[str, list[int]]:
    """Snapshot ``/dev/shm`` filenames -> ``[mtime_ns, size]`` without writing."""
    snap: dict[str, list[int]] = {}
    if os.path.isdir("/dev/shm"):
        for name in os.listdir("/dev/shm"):
            p = os.path.join("/dev/shm", name)
            try:
                st = os.lstat(p)
                snap[name] = [int(st.st_mtime_ns), int(st.st_size)]
            except OSError:
                pass
    return snap


def find_new_dev_shm_writes(before: Mapping[str, Sequence[int]]) -> list[str]:
    """Return paths written/modified under ``/dev/shm`` since ``before``."""
    if not os.path.isdir("/dev/shm"):
        return []
    offenders: list[str] = []
    for name in os.listdir("/dev/shm"):
        p = os.path.join("/dev/shm", name)
        try:
            st = os.lstat(p)
        except OSError:
            continue
        if name not in before:
            if not _SHM_BALLOON_RE.search(name):
                offenders.append(p)
        else:
            prev_mtime, prev_size = before[name]
            if (int(st.st_mtime_ns) != int(prev_mtime) or int(st.st_size) != int(prev_size)) and _SHM_SUSPECT_RE.search(
                name
            ):
                offenders.append(p)
    return sorted(offenders)


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Kernel read-only /dev/shm isolation helper")
    sub = parser.add_subparsers(dest="subcmd", required=True)

    sub.add_parser("check", help="Check whether kernel RO /dev/shm isolation is active")

    p_wrap = sub.add_parser("wrap", help="Print or execute kernel-wrapped command")
    p_wrap.add_argument("--cache-root", default=None)
    p_wrap.add_argument("--json", action="store_true", help="Print wrapped argv as JSON and exit")
    p_wrap.add_argument("--nul", action="store_true", help="Print NUL-delimited wrapped argv and exit")
    p_wrap.add_argument("cmd", nargs=argparse.REMAINDER)

    p_canon = sub.add_parser("canonicalize-cache-root")
    p_canon.add_argument("path")

    p_assert = sub.add_parser("assert-not-shm")
    p_assert.add_argument("--label", default="path")
    p_assert.add_argument("--batch-env", action="store_true", help="Validate LABEL=VALUE pairs")
    p_assert.add_argument("paths", nargs="+")

    p_syms = sub.add_parser("assert-no-shm-symlinks")
    p_syms.add_argument("root")

    p_unlink = sub.add_parser("unlink-non-shm")
    p_unlink.add_argument("path")

    sub.add_parser("snapshot-shm")

    p_new = sub.add_parser("check-new-shm-writes")
    p_new.add_argument("before_json")

    p_sem = sub.add_parser("sem-env")
    p_sem.add_argument("--cache-root", default=None)
    p_sem.add_argument("--nul", action="store_true")

    args = parser.parse_args(argv)
    if args.subcmd == "check":
        ok, mode = check_kernel_shm_readonly()
        print(json.dumps({"isolated": ok, "mode": mode}))
        return 0 if ok else 3

    if args.subcmd == "canonicalize-cache-root":
        try:
            print(str(canonicalize_non_shm_cache_root(args.path)))
            return 0
        except Exception as exc:
            sys.stderr.write(f"{exc}\n")
            return 3

    if args.subcmd == "assert-not-shm":
        try:
            if args.batch_env:
                for item in args.paths:
                    if "=" not in item:
                        raise RuntimeError(f"Expected LABEL=PATH, got {item!r}")
                    lbl, raw_p = item.split("=", 1)
                    assert_not_dev_shm(raw_p, label=lbl)
                return 0
            resolved_out = [str(assert_not_dev_shm(p, label=args.label)) for p in args.paths]
            for r in resolved_out:
                print(r)
            return 0
        except Exception as exc:
            sys.stderr.write(f"{exc}\n")
            return 3

    if args.subcmd == "assert-no-shm-symlinks":
        try:
            assert_no_shm_symlinks_under(args.root)
            return 0
        except Exception as exc:
            sys.stderr.write(f"{exc}\n")
            return 3

    if args.subcmd == "unlink-non-shm":
        unlink_non_shm_file(args.path)
        return 0

    if args.subcmd == "snapshot-shm":
        print(json.dumps(snapshot_dev_shm()))
        return 0

    if args.subcmd == "check-new-shm-writes":
        before = json.loads(args.before_json)
        offenders = find_new_dev_shm_writes(before)
        if offenders:
            sys.stderr.write("ABORT: vLLM process tree wrote to /dev/shm: " + ", ".join(offenders) + "\n")
            return 3
        return 0

    if args.subcmd == "sem-env":
        eff_cache = args.cache_root or os.environ.get("FLASHCUA_CACHE_ROOT") or "/var/tmp/flashcua_shm_iso"
        try:
            sem_env = ensure_sem_redirect_env(eff_cache)
        except Exception as exc:
            sys.stderr.write(f"ABORT: {exc}\n")
            return 3
        pairs = [f"{k}={v}" for k, v in sem_env.items()]
        if args.nul:
            if pairs:
                sys.stdout.buffer.write(b"\0".join(p.encode("utf-8") for p in pairs) + b"\0")
            sys.stdout.buffer.flush()
        else:
            for p in pairs:
                print(p)
        return 0

    if args.subcmd == "wrap":
        raw_cmd = list(args.cmd)
        if raw_cmd and raw_cmd[0] == "--":
            raw_cmd = raw_cmd[1:]
        if not raw_cmd:
            sys.stderr.write("ERROR: wrap requires `-- <cmd...>`\n")
            return 2
        try:
            wrapped = build_kernel_shm_wrapped_cmd(raw_cmd, cache_root=args.cache_root)
        except Exception as exc:
            sys.stderr.write(f"ABORT: {exc}\n")
            return 3
        if args.nul:
            if wrapped:
                sys.stdout.buffer.write(b"\0".join(str(part).encode("utf-8") for part in wrapped) + b"\0")
            sys.stdout.buffer.flush()
            return 0
        if args.json:
            print(json.dumps(wrapped))
            return 0
        os.execvp(wrapped[0], wrapped)
        return 127

    return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(_main())
