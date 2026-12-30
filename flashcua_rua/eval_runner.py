"""Pure-harness parallel K=1 evaluation runner for RoboDojo and LIBERO-Pro."""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True

import argparse
from dataclasses import fields
from datetime import datetime, timezone
import hashlib
import hmac
import importlib.util
import inspect
import json
import math
from pathlib import Path
import re
import shlex
import shutil
import signal
import socket
import subprocess
import threading
import time
from typing import Any, Mapping, MutableMapping, Sequence
from urllib.parse import urlparse
import urllib.request

from ._bootstrap import (
    is_dev_shm_path,
    require_bytecode_disabled_for_cli,
    sanitize_shm_env_vars,
)
from .config import (
    ALLOWED_CLUSTERS as _ALLOWED_CLUSTERS_TUPLE,
    FORBIDDEN_ENV_VALUE_RE as _FORBIDDEN_ENV_VALUE_RE,
    FORBIDDEN_SCRIPT_CONTENT_RE as _FORBIDDEN_SCRIPT_CONTENT_RE,
    VALID_ABLATION_IDS,
    VALID_BENCHES,
    VALID_R2_MODES,
    VALID_THINKING_MODES,
    HarnessConfig,
    contains_forbidden_mode_text,
    has_yinhe_dlc_runtime_provenance,
    is_forbidden_flag_or_value,
    is_valid_gpu_uuid,
    normalize_gpu_type,
    strict_json_loads,
    validate_gpu_cluster_pairing,
    validate_no_forbidden_flags,
    validate_serving_profile_name,
    verify_yinhe_scheduler_proof,
)
from .serving_profile import (
    check_pod_resource_guard,
    collect_listening_socket_inodes_and_uids as _sp_collect_listening_socket_inodes_and_uids,
    collect_pid_and_descendants as _sp_collect_pid_and_descendants,
    is_authorized_fallback,
    parse_profile_timestamp as _sp_parse_profile_timestamp,
    query_local_gpu_inventory as _sp_query_local_gpu_inventory,
    read_proc_cuda_visible_devices as _sp_read_proc_cuda_visible_devices,
    verify_live_serving_params,
)
from .shm_isolation import (
    _read_no_new_privs,
    enforce_kernel_shm_readonly_in_process,
    verify_kernel_shm_readonly,
    wrap_command_readonly_shm,
)
from .summarize import (
    _coerce_int_strict,
    _extract_episode_record,
    build_validated_result_index,
    canonical_episode_key,
    discover_result_files,
    ensure_contained_path,
    load_manifest_entries,
    normalize_layout,
    reject_dev_shm_path as _reject_dev_shm_path,
    safe_task_slug,
    summarize_run,
    validate_result_payload,
)

DEFAULT_NO_PROXY = (
    "127.0.0.1,localhost,klink.internal,10.0.0.0/8,10.82.0.0/16,10.83.0.0/16,"
    "*.kuaishou.com,*.kwaidc.com"
)
DEFAULT_API_BASE = "http://127.0.0.1:8000/v1"
DEFAULT_MODEL = "SenseNova-RoboRSI-27B"
ALLOWED_EXEC_PREFIXES: tuple[str, ...] = tuple(
    dict.fromkeys(
        p
        for p in (
            "/usr/bin",
            "/usr/local/bin",
            "/opt/sglang",
            "/opt/fast_rua_work",
            "/opt/fast_rua_robodojo",
            "/opt/dsv41_venv",
            "/ytech_m2v",
            "/ytech_m2v5_hdd",
            "/ytech_m2v5_hdd/tcz",
            "/ytech_m2v8_hdd",
            "/ytech_m2v8_hdd/tcz",
            "/m2v_intern",
            "/m2v_intern/tcz",
            "/mnt/project/humanoid-vla",
            "/home/linuxuser/.local",
            "/var/tmp/nvidia590_userlibs/python_isaac_5kpro.sh",
            os.path.realpath(sys.prefix),
            os.path.realpath(os.path.dirname(sys.executable)),
            str(Path(__file__).resolve().parents[1]),
        )
        if p
    )
)
_FORBIDDEN_A800_RE = re.compile(r"(?:^|[^a-z0-9])a800(?:$|[^a-z0-9])", re.IGNORECASE)
_KEEPALIVE_SHM_RE = re.compile(r"^(?:(?:h200-)?keepalive(?:\.[a-z0-9_.-]+)?\.balloon|res_balloon)$", re.IGNORECASE)
_FORBIDDEN_SHM_ENTRY_RE = re.compile(
    r"(?:flashcua|vllm|torch|triton|robodojo|libero|inductor|huggingface|sem\.|pymp)",
    re.IGNORECASE,
)
_MAX_PROFILE_AGE_S = 86400.0
_LOCAL_ENDPOINT_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "0.0.0.0"})
_FORBIDDEN_ENV_PREFIXES: tuple[str, ...] = (
    "RTC_",
    "DECISION2_",
    "CAG_",
    "MC_",
    "S1_",
    "JEV_",
    "V3_",
    "ROBODIVE_RTC_",
    "HEXASHELL_CAG",
    "BEST_OF_K",
)
_CACHE_ENV_VARS: tuple[str, ...] = (
    "TMPDIR",
    "TEMP",
    "TMP",
    "HF_HOME",
    "TRITON_CACHE_DIR",
    "TORCHINDUCTOR_CACHE_DIR",
    "VLLM_CACHE_ROOT",
    "CUDA_CACHE_PATH",
    "PYTORCH_KERNEL_CACHE_PATH",
    "PYTHONPYCACHEPREFIX",
    "XDG_CACHE_HOME",
    "XDG_CONFIG_HOME",
    "TORCH_HOME",
    "MPLCONFIGDIR",
)
_PROCESS_SHM_ENV_VARS: tuple[str, ...] = (
    *_CACHE_ENV_VARS,
    "XDG_DATA_HOME",
    "XDG_STATE_HOME",
    "XDG_RUNTIME_DIR",
    "HF_HUB_CACHE",
    "HF_DATASETS_CACHE",
    "TRANSFORMERS_CACHE",
)
_CACHE_SUBDIRS: Mapping[str, str] = {
    "HF_HOME": "hf",
    "TRITON_CACHE_DIR": "triton",
    "TORCHINDUCTOR_CACHE_DIR": "inductor",
    "VLLM_CACHE_ROOT": "vllm",
    "CUDA_CACHE_PATH": "cuda",
    "PYTORCH_KERNEL_CACHE_PATH": "torch_kernels",
    "PYTHONPYCACHEPREFIX": "pycache",
    "XDG_CACHE_HOME": "xdg_cache",
    "XDG_CONFIG_HOME": "xdg_config",
    "TORCH_HOME": "torch",
    "MPLCONFIGDIR": "mpl",
}
_ALLOWED_ENV_EXACT: frozenset[str] = frozenset({
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "TERM",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "PYTHONPATH",
    "LD_LIBRARY_PATH",
    "VIRTUAL_ENV",
    "CONDA_PREFIX",
    "CUDA_VISIBLE_DEVICES",
    "CUDA_DEVICE_ORDER",
    "MUJOCO_GL",
    "PYOPENGL_PLATFORM",
    "MESA_GL_VERSION_OVERRIDE",
    "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE",
    "PYTORCH_CUDA_ALLOC_CONF",
    "PYTHONDONTWRITEBYTECODE",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "TOKENIZERS_PARALLELISM",
    "OPENAI_API_KEY",
    "SSL_CERT_FILE",
    "REQUESTS_CA_BUNDLE",
    "HEXASHELL_SAM3_URL",
    "HEXASHELL_POLICY_TIMEOUT",
    "HEXASHELL_EGL_DEVICE",
    "HEXASHELL_API_BASE",
    "HEXASHELL_MODEL",
    "HEXASHELL_ROOT",
    "HEXASHELL_RESULT_DIR",
    "ROBODOJO_ROOT",
    "ROBODOJO_ASSETS_DIR",
    "ROBODOJO_EXPERIENCE_KIT",
    "ACCEPT_EULA",
    "OMNI_KIT_ACCEPT_EULA",
    "PRIVACY_CONSENT",
    "PYTHONNOUSERSITE",
    "NVIDIA_DRIVER_CAPABILITIES",
    "VK_ICD_FILENAMES",
    "FLASHCUA_ABLATION",
    "FLASHCUA_CONFIG_JSON",
    "FLASHCUA_RUN_FINGERPRINT",
    "FLASHCUA_CLUSTER",
    "FLASHCUA_SEM_DIR",
    "LD_PRELOAD",
    "CLUSTER_NAME",
    "DLC_CLUSTER",
    "DLC_JOB_ID",
    "PAI_JOB_ID",
    "YINHE_DLC_JOB",
    "PAI_WORKSPACE_ID",
    "PAI_RESOURCE_ID",
    "PAI_REGION_ID",
    "VLLM_USE_FLASHINFER_SAMPLER",
    "VLLM_LOGGING_LEVEL",
    "VLLM_DEEP_GEMM_WARMUP",
    "VLLM_ENGINE_READY_TIMEOUT_S",
    "VLLM_MM_INPUT_CACHE_SIZE",
    "VLLM_WORKER_MULTIPROC_METHOD",
    "VLLM_ATTENTION_BACKEND",
    "VLLM_NO_USAGE_STATS",
    *_CACHE_ENV_VARS,
})
_ALLOWED_CLUSTERS: frozenset[str] = frozenset(_ALLOWED_CLUSTERS_TUPLE)


def _extract_and_validate_profile(source: Mapping[str, Any], *, label: str) -> str:
    """Validate and return canonical serving profile from a dict, rejecting conflicts or invalid names."""
    eff_val = source.get("effective_profile")
    srv_val = source.get("serving_profile")
    has_eff = "effective_profile" in source and eff_val is not None
    has_srv = "serving_profile" in source and srv_val is not None
    eff = validate_serving_profile_name(eff_val) if has_eff else ""
    srv = validate_serving_profile_name(srv_val) if has_srv else ""
    if eff and srv and eff != srv:
        raise ValueError(
            f"Conflicting serving profile fields in {label}: "
            f"effective_profile={eff!r} != serving_profile={srv!r}"
        )
    return eff or srv


def _sanitize_process_shm_env_early(env: MutableMapping[str, str] | None = None) -> None:
    """Fail closed if any inherited temp/cache env var resolves into `/dev/shm`, and set safe defaults."""
    target: MutableMapping[str, str] = os.environ if env is None else env
    for var in _PROCESS_SHM_ENV_VARS:
        raw = str(target.get(var) or "").strip()
        if raw and is_dev_shm_path(raw):
            _reject_dev_shm_path(os.path.expanduser(raw), label=f"env[{var}]")
    try:
        sanitize_shm_env_vars(target)
    except RuntimeError as exc:
        raise ValueError(str(exc)) from exc
    var_tmp = str(_reject_dev_shm_path("/var/tmp", label="/var/tmp"))
    cache_root = str(_reject_dev_shm_path("/var/tmp/flashcua_cache", label="cache_root"))
    target.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    for var in _CACHE_ENV_VARS:
        if not str(target.get(var) or "").strip():
            subdir = _CACHE_SUBDIRS.get(var)
            target[var] = f"{cache_root}/{subdir}" if subdir else var_tmp
            _reject_dev_shm_path(target[var], label=f"env[{var}]")


def _is_local_endpoint(url: str) -> bool:
    try:
        host = (urlparse(url).hostname or "").strip().lower()
    except Exception:
        return False
    return host in _LOCAL_ENDPOINT_HOSTS


def _extract_gpu_uuids(source: Mapping[str, Any]) -> list[str]:
    raw = source.get("gpu_uuids")
    if isinstance(raw, (list, tuple)):
        return [str(u).strip() for u in raw if str(u).strip()]
    if isinstance(raw, str) and raw.strip():
        return [x.strip() for x in raw.split(",") if x.strip()]
    return []


def _parse_profile_timestamp(raw: Any) -> float | None:
    return _sp_parse_profile_timestamp(raw)


def _validate_profile_file_freshness_and_trust(
    pdata: Mapping[str, Any],
    pf: Path,
    *,
    require_timestamp: bool = True,
) -> None:
    verified_by = pdata.get("provenance_verified_by")
    if verified_by is not None:
        vb_s = str(verified_by).strip()
        if not vb_s or vb_s.lower() in ("self", "unknown", "unverified") or _FORBIDDEN_A800_RE.search(vb_s):
            raise ValueError(f"Untrusted provenance_verified_by={verified_by!r} in {pf}")
    now = time.time()
    raw_ts = pdata.get("generated_at")
    if raw_ts is None:
        raw_ts = pdata.get("timestamp")
    if raw_ts is None:
        if require_timestamp:
            raise ValueError(
                f"serving_profile_file {pf} is missing required non-stale 'generated_at' timestamp"
            )
        return
    ts = _parse_profile_timestamp(raw_ts)
    if ts is None:
        raise ValueError(f"Unparseable generated_at={raw_ts!r} in {pf}")
    if ts > now + 300.0 or (now - ts) > _MAX_PROFILE_AGE_S:
        raise ValueError(
            f"Stale or future serving_profile_file {pf}: generated_at={raw_ts!r}"
        )


def _load_profile_file_endpoint_meta(
    serving_profile_file: str,
    api_base: str,
    expected_model: str = "",
) -> dict[str, Any]:
    if not serving_profile_file:
        return {}
    pf = _reject_dev_shm_path(serving_profile_file, label="serving_profile_file")
    if not pf.exists():
        return {}
    pdata = json.loads(pf.read_text(encoding="utf-8"))
    if not isinstance(pdata, Mapping):
        return {}

    ep_map = pdata.get("endpoints")
    if isinstance(ep_map, Mapping) and api_base in ep_map:
        entry = ep_map[api_base]
        if isinstance(entry, Mapping):
            merged = dict(pdata)
            merged.pop("endpoints", None)
            merged.update(entry)
            _validate_profile_file_freshness_and_trust(merged, pf, require_timestamp=True)
            _extract_and_validate_profile(pdata, label=f"serving_profile_file[{pf}]")
            _extract_and_validate_profile(entry, label=f"serving_profile_file[{pf}][{api_base}]")
            return merged
        _validate_profile_file_freshness_and_trust(pdata, pf, require_timestamp=True)
        top_prof = _extract_and_validate_profile(pdata, label=f"serving_profile_file[{pf}]")
        entry_prof = validate_serving_profile_name(entry)
        if top_prof and entry_prof != top_prof:
            raise ValueError(
                f"Conflicting serving profile in {pf} for {api_base!r}: {entry_prof!r} != {top_prof!r}"
            )
        return {"effective_profile": entry_prof, "generated_at": pdata.get("generated_at")}

    _validate_profile_file_freshness_and_trust(pdata, pf, require_timestamp=True)
    _extract_and_validate_profile(pdata, label=f"serving_profile_file[{pf}]")

    if expected_model:
        matched_prof = _profile_file_matches_endpoint(pdata, api_base, expected_model)
        if not matched_prof:
            return {}
    else:
        # Match host + port even if model wasn't specified.
        if pdata.get("port") is None:
            return {}
        parsed = urlparse(api_base)
        ep_host = (parsed.hostname or "").strip().lower()
        ep_port = parsed.port or (443 if parsed.scheme == "https" else 80)
        try:
            if int(pdata["port"]) != int(ep_port):
                return {}
        except Exception:
            return {}
        if not _profile_file_host_matches(pdata, ep_host):
            return {}
    return dict(pdata)


def validate_no_a800_hardware(
    gpus: Sequence[str],
    *,
    endpoints: Sequence[str] = (),
    endpoint_gpu_types: Mapping[str, str] | None = None,
    endpoint_inventory: Mapping[str, Mapping[str, Any]] | None = None,
    serving_profile_file: str = "",
    expected_model: str = "",
    sam3_url: str = "",
    extra_strings: Sequence[str] = (),
    check_nvidia_smi: bool = True,
) -> dict[str, str]:
    """Enforce strict NO A800 rule, centralized GPU/cluster pairing, Yinhe-only H200, and UUID provenance."""
    for s in [*endpoints, sam3_url, *extra_strings]:
        if s and _FORBIDDEN_A800_RE.search(str(s)):
            raise ValueError(f"Forbidden A800 reference detected: {s!r}")

    if endpoint_gpu_types:
        for ep, gtype in endpoint_gpu_types.items():
            try:
                normalize_gpu_type(gtype)
            except ValueError as exc:
                raise ValueError(
                    f"Endpoint {ep!r} has disallowed gpu_type={gtype!r}; only RTX PRO 5000 / H200 allowed"
                ) from exc
    if endpoint_inventory:
        for ep, meta in endpoint_inventory.items():
            _extract_and_validate_profile(meta, label=f"endpoint_inventory[{ep}]")
            gtype = str(meta.get("gpu_type") or "").strip()
            nh = str(meta.get("node_host") or "").strip()
            host_field = str(meta.get("host") or "").strip()
            if host_field.lower() in _LOCAL_ENDPOINT_HOSTS or host_field.lower() in ("::", "*"):
                host_field = ""
            if nh and _FORBIDDEN_A800_RE.search(nh):
                raise ValueError(f"Endpoint {ep!r} references forbidden A800 host {nh!r}")
            if host_field and _FORBIDDEN_A800_RE.search(host_field):
                raise ValueError(f"Endpoint {ep!r} references forbidden A800 host {host_field!r}")
            uuids_meta = _extract_gpu_uuids(meta)
            for uid in uuids_meta:
                if not is_valid_gpu_uuid(uid):
                    raise ValueError(f"Endpoint {ep!r} references invalid or forbidden GPU UUID {uid!r}")
            cluster_meta = str(meta.get("cluster") or "").strip().lower()
            if gtype:
                validate_gpu_cluster_pairing(
                    gpu_type=gtype,
                    cluster=cluster_meta,
                    node_host=nh or host_field,
                    gpu_uuids=uuids_meta,
                    require_cluster=bool(cluster_meta),
                    require_uuids=bool(uuids_meta),
                    is_local=_is_local_endpoint(ep),
                    scheduler_proof=str(meta.get("scheduler_proof") or ""),
                    scheduler_mount_proof=str(meta.get("scheduler_mount_proof") or ""),
                )

    if not check_nvidia_smi:
        return {}

    if not shutil.which("nvidia-smi"):
        raise ValueError(
            "Cannot verify allowed GPU hardware (RTX PRO 5000 / H200): nvidia-smi not found"
        )

    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid,name", "--format=csv,noheader"],
            text=True,
            timeout=5,
        )
    except Exception as exc:
        raise ValueError(
            f"Cannot verify allowed GPU hardware & UUIDs (RTX PRO 5000 / H200): nvidia-smi failed ({exc})"
        ) from exc

    gpu_map: dict[str, str] = {}
    gpu_idx_to_uuid: dict[str, str] = {}
    local_uuid_to_name: dict[str, str] = {}
    for line in out.splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            raise ValueError(
                f"nvidia-smi output missing required index,uuid,name columns: {line!r}"
            )
        idx, uuid_str, name = parts[0], parts[1], ",".join(parts[2:]).strip()
        if not is_valid_gpu_uuid(uuid_str):
            raise ValueError(
                f"Local GPU {idx} ({name!r}) returned invalid/forbidden UUID {uuid_str!r}"
            )
        gpu_map[idx] = name
        gpu_idx_to_uuid[idx] = uuid_str
        local_uuid_to_name[uuid_str] = name
    if not gpu_map:
        raise ValueError(
            "Cannot verify allowed GPU hardware (RTX PRO 5000 / H200): nvidia-smi returned no GPUs"
        )

    selected_gpu_uuids: dict[str, str] = {}
    local_has_h200 = False
    for gid in gpus:
        gkey = str(gid)
        name = gpu_map.get(gkey)
        if name is None:
            raise ValueError(f"Requested GPU {gid!r} not found in nvidia-smi indices {sorted(gpu_map)}")
        try:
            canon_local = normalize_gpu_type(name)
        except ValueError as exc:
            raise ValueError(
                f"GPU {gid} ({name!r}) is not in allowed RTX PRO 5000 / H200 allowlist (A800 forbidden)"
            ) from exc
        if canon_local == "H200":
            local_has_h200 = True
        selected_gpu_uuids[gkey] = gpu_idx_to_uuid[gkey]

    def _validate_endpoint_provenance(ep_url: str, *, kind: str = "Endpoint") -> bool:
        inv_meta = dict((endpoint_inventory or {}).get(ep_url) or {})
        prof_meta = _load_profile_file_endpoint_meta(serving_profile_file, ep_url, expected_model)
        if inv_meta and prof_meta:
            for fld in ("cluster", "gpu_type", "node_host"):
                iv = str(inv_meta.get(fld) or "").strip()
                pv = str(prof_meta.get(fld) or "").strip()
                if iv and pv and iv.lower() != pv.lower():
                    raise ValueError(
                        f"{kind} {ep_url!r} inventory {fld}={iv!r} conflicts with serving_profile_file {fld}={pv!r}"
                    )
            inv_prof = _extract_and_validate_profile(inv_meta, label=f"{kind} {ep_url!r} inventory")
            file_prof = _extract_and_validate_profile(prof_meta, label=f"{kind} {ep_url!r} serving_profile_file")
            if inv_prof and file_prof and inv_prof != file_prof:
                raise ValueError(
                    f"{kind} {ep_url!r} inventory profile={inv_prof!r} conflicts with serving_profile_file profile={file_prof!r}"
                )
            inv_uids = _extract_gpu_uuids(inv_meta)
            prof_uids = _extract_gpu_uuids(prof_meta)
            if inv_uids and prof_uids and set(inv_uids) != set(prof_uids):
                raise ValueError(
                    f"{kind} {ep_url!r} inventory gpu_uuids={inv_uids!r} conflicts with serving_profile_file gpu_uuids={prof_uids!r}"
                )
        merged: dict[str, Any] = {**inv_meta, **prof_meta}
        gtype = str(merged.get("gpu_type") or (endpoint_gpu_types or {}).get(ep_url) or "").strip()
        uuids = _extract_gpu_uuids(merged)
        cluster = str(merged.get("cluster") or "").strip().lower()
        raw_nh = str(merged.get("node_host") or "").strip()
        raw_host = str(merged.get("host") or "").strip()
        if raw_host.lower() in _LOCAL_ENDPOINT_HOSTS or raw_host.lower() in ("::", "*"):
            raw_host = ""
        node_host = raw_nh or raw_host
        is_local_ep = _is_local_endpoint(ep_url)

        if not gtype:
            raise ValueError(
                f"{kind} {ep_url!r} lacks verified allowed gpu_type (RTX PRO 5000 / H200); "
                "supply --serving-profile-file or JSON --endpoints-file with gpu_type and gpu_uuids."
            )
        try:
            canon_gpu = normalize_gpu_type(gtype)
        except ValueError as exc:
            raise ValueError(
                f"{kind} {ep_url!r} has disallowed gpu_type={gtype!r} (only RTX PRO 5000 / H200 allowed)"
            ) from exc
        if not uuids or any(not is_valid_gpu_uuid(u) for u in uuids):
            raise ValueError(
                f"{kind} {ep_url!r} lacks valid GPU-xxxx formatted gpu_uuids ({uuids!r}); "
                "supply --serving-profile-file or JSON --endpoints-file with gpu_type and gpu_uuids."
            )
        if raw_nh and raw_nh.lower() in ("localhost", "unknown", "0.0.0.0", "::", "*"):
            raise ValueError(f"{kind} {ep_url!r} references invalid/forbidden node_host {raw_nh!r}")
        if not is_local_ep and not node_host:
            raise ValueError(
                f"Remote {kind.lower()} {ep_url!r} must include verified non-loopback node_host"
            )
        if is_local_ep and canon_gpu == "H200":
            ok_local_y, _ = has_yinhe_dlc_runtime_provenance(
                node_host=node_host,
                scheduler_proof=merged.get("scheduler_proof") or "",
                scheduler_mount_proof=merged.get("scheduler_mount_proof") or "",
                gpu_uuids=uuids,
            )
            if not ok_local_y:
                raise ValueError(
                    f"{kind} {ep_url!r} local H200 requires verified runtime Yinhe DLC provenance"
                )
        _, canon_cluster = validate_gpu_cluster_pairing(
            gpu_type=canon_gpu,
            cluster=cluster,
            node_host=node_host,
            gpu_uuids=uuids,
            require_cluster=(not is_local_ep),
            require_uuids=True,
            is_local=is_local_ep,
            scheduler_proof=merged.get("scheduler_proof") or "",
            scheduler_mount_proof=merged.get("scheduler_mount_proof") or "",
        )
        if is_local_ep:
            for uid in uuids:
                local_name = local_uuid_to_name.get(uid)
                if local_name is None:
                    raise ValueError(
                        f"{kind} {ep_url!r} GPU UUID {uid!r} is missing or disallowed in local nvidia-smi"
                    )
                try:
                    if normalize_gpu_type(local_name) != canon_gpu:
                        raise ValueError(
                            f"{kind} {ep_url!r} GPU UUID {uid!r} local type {local_name!r} mismatches {canon_gpu!r}"
                        )
                except ValueError as exc:
                    raise ValueError(
                        f"{kind} {ep_url!r} GPU UUID {uid!r} is missing or disallowed in local nvidia-smi"
                    ) from exc
        return is_local_ep and (canon_cluster == "yinhe_dlc")

    for ep in endpoints:
        _validate_endpoint_provenance(ep, kind="Endpoint")

    if local_has_h200:
        ok_y, _ = has_yinhe_dlc_runtime_provenance()
        if not ok_y:
            raise ValueError(
                "Local H200 hardware requires verified local Yinhe DLC runtime provenance "
                "(YINHE_DLC_JOB / PAI_WORKSPACE_ID=696563 / PAI_RESOURCE_ID=quotam1od1nmgo75 / "
                "DLC_JOB_ID+cn-hangzhou / Yinhe DLC hostname)"
            )

    if sam3_url:
        if _FORBIDDEN_A800_RE.search(sam3_url):
            raise ValueError(f"Forbidden A800 SAM3 endpoint: {sam3_url!r}")
        if _is_local_endpoint(sam3_url):
            for idx, name in gpu_map.items():
                try:
                    normalize_gpu_type(name)
                except ValueError as exc:
                    raise ValueError(
                        f"Local SAM3 endpoint {sam3_url!r} disallowed: local GPU {idx} ({name!r}) is not RTX PRO 5000 / H200"
                    ) from exc
            if (endpoint_inventory and sam3_url in endpoint_inventory) or (
                serving_profile_file and _load_profile_file_endpoint_meta(serving_profile_file, sam3_url, "")
            ):
                _validate_endpoint_provenance(sam3_url, kind="SAM3 endpoint")
        else:
            _validate_endpoint_provenance(sam3_url, kind="SAM3 endpoint")

    return selected_gpu_uuids


_GUARD_DETAIL_RE = re.compile(r"ram=([0-9.]+)%.*shm=([0-9.]+)%")


def read_mem_shm_pct() -> tuple[float, float]:
    """Return ``(ram_used_pct, shm_used_pct)`` via fail-closed Pod resource guard."""
    _, detail = check_pod_resource_guard()
    m = _GUARD_DETAIL_RE.search(detail)
    if not m:
        raise RuntimeError(f"Unparseable check_pod_resource_guard detail: {detail!r}")
    return float(m.group(1)), float(m.group(2))


def _snapshot_shm_entries(shm_dir: str = "/dev/shm") -> dict[str, tuple[int, int]]:
    """Snapshot `/dev/shm` entry `(inode, size)` pairs for runtime zero-SHM watch; fail closed on error."""
    snap: dict[str, tuple[int, int]] = {}
    try:
        with os.scandir(shm_dir) as it:
            for entry in it:
                try:
                    st = entry.stat(follow_symlinks=False)
                except OSError as exc:
                    raise RuntimeError(
                        f"Failed to stat /dev/shm entry {entry.name!r} during baseline snapshot: {exc}"
                    ) from exc
                snap[entry.name] = (int(st.st_ino), int(st.st_size))
    except OSError as exc:
        raise RuntimeError(f"Failed to scan {shm_dir!r} for SHM baseline snapshot: {exc}") from exc
    return snap


def detect_forbidden_shm_writes(
    baseline: Mapping[str, tuple[int, int]],
    shm_dir: str = "/dev/shm",
) -> list[str]:
    """Detect any new/modified non-keepalive entry in `/dev/shm`; fail closed on error."""
    violations: list[str] = []
    uid = os.getuid()
    try:
        with os.scandir(shm_dir) as it:
            for entry in it:
                name = entry.name
                if _KEEPALIVE_SHM_RE.search(name):
                    continue
                try:
                    st = entry.stat(follow_symlinks=False)
                except OSError as exc:
                    raise RuntimeError(
                        f"Failed to stat /dev/shm entry {name!r} during SHM guard check: {exc}"
                    ) from exc
                sig = (int(st.st_ino), int(st.st_size))
                entry_uid = int(st.st_uid)
                is_new = name not in baseline
                is_changed = (not is_new) and (baseline[name] != sig)
                if not (is_new or is_changed):
                    continue
                if _FORBIDDEN_SHM_ENTRY_RE.search(name) or (is_new and entry_uid == uid):
                    violations.append(name)
    except OSError as exc:
        raise RuntimeError(f"Failed to scan {shm_dir!r} during SHM guard check: {exc}") from exc
    return sorted(violations)


def _compute_source_tree_digests(hexashell_root: str = "") -> dict[str, str]:
    """Compute SHA-256 digests of harness Python sources, pyproject.toml, and HexaShell backend files."""
    digests: dict[str, str] = {}
    pkg_dir = Path(__file__).resolve().parent
    repo_root = pkg_dir.parent
    pyproject = repo_root / "pyproject.toml"
    if pyproject.is_file():
        digests["pyproject.toml"] = hashlib.sha256(pyproject.read_bytes()).hexdigest()[:16]
    for py_path in sorted(pkg_dir.rglob("*.py")):
        if "__pycache__" in py_path.parts:
            continue
        rel = py_path.relative_to(repo_root).as_posix()
        digests[rel] = hashlib.sha256(py_path.read_bytes()).hexdigest()[:16]
    h_pkg: Path | None = None
    if hexashell_root:
        cand_pkg = Path(hexashell_root) / "hexashell"
        if cand_pkg.is_dir():
            h_pkg = cand_pkg
    else:
        try:
            spec = importlib.util.find_spec("hexashell")
            if spec and spec.submodule_search_locations:
                cand_pkg = Path(next(iter(spec.submodule_search_locations)))
                if cand_pkg.is_dir():
                    h_pkg = cand_pkg
        except Exception:
            h_pkg = None
    if h_pkg is not None:
        for py_path in sorted(h_pkg.rglob("*.py")):
            if "__pycache__" in py_path.parts:
                continue
            rel = f"hexashell/{py_path.relative_to(h_pkg).as_posix()}"
            digests[rel] = hashlib.sha256(py_path.read_bytes()).hexdigest()[:16]
    return digests


def compute_run_fingerprint(
    cfg: HarnessConfig,
    *,
    ablation: str,
    model: str,
    max_turns: int,
    budget_s: float,
    verified_serving_profile: str = "",
    serving_params: Mapping[str, Any] | None = None,
    hexashell_root: str = "",
    robodojo_root: str = "",
    policy_python: str = "",
    sim_python: str = "",
    sim_env_file: str = "",
    sam3_url: str = "",
    sam3_urls: Sequence[str] = (),
    sam3_port_base: int | None = None,
) -> str:
    sim_python_real = ""
    sim_python_sha = ""
    if sim_python:
        sim_python_real = os.path.realpath(os.path.expanduser(sim_python))
        try:
            sp_file = Path(sim_python_real)
            if sp_file.is_file():
                sim_python_sha = hashlib.sha256(sp_file.read_bytes()).hexdigest()
        except Exception:
            sim_python_sha = ""

    policy_python_real = ""
    policy_python_sha = ""
    if policy_python:
        policy_python_real = os.path.realpath(os.path.expanduser(policy_python))
        try:
            pp_file = Path(policy_python_real)
            if pp_file.is_file():
                policy_python_sha = hashlib.sha256(pp_file.read_bytes()).hexdigest()
        except Exception:
            policy_python_sha = ""

    sim_env_sha = ""
    if sim_env_file:
        try:
            sef = Path(sim_env_file)
            if sef.is_file():
                parsed_env = _parse_sim_env_assignments(str(sef))
                sim_env_sha = hashlib.sha256(
                    json.dumps(parsed_env, sort_keys=True).encode("utf-8")
                ).hexdigest()
        except Exception:
            sim_env_sha = ""

    all_sam3 = sorted({u.strip() for u in ([sam3_url, *sam3_urls]) if str(u or "").strip()})

    payload_dict: dict[str, Any] = {
        "ablation": ablation,
        "config": cfg.to_dict(),
        "model": model,
        "max_turns": int(max_turns),
        "budget_s": float(budget_s),
        "verified_serving_profile": verified_serving_profile or cfg.serving_profile,
        "source_digests": _compute_source_tree_digests(hexashell_root),
        "execution_backend": {
            "hexashell_root": os.path.realpath(os.path.expanduser(hexashell_root)) if hexashell_root else "",
            **(
                {
                    "robodojo_root": os.path.realpath(os.path.expanduser(robodojo_root)),
                }
                if robodojo_root
                else {}
            ),
            **(
                {
                    "policy_python": policy_python,
                    "policy_python_realpath": policy_python_real,
                    "policy_python_sha256": policy_python_sha,
                }
                if policy_python
                else {}
            ),
            "sim_python": sim_python,
            "sim_python_realpath": sim_python_real,
            "sim_python_sha256": sim_python_sha,
            "sim_env_file": os.path.realpath(os.path.expanduser(sim_env_file)) if sim_env_file else "",
            "sim_env_file_sha256": sim_env_sha,
            "sam3_url": sam3_url,
            "sam3_urls": all_sam3,
            "sam3_port_base": sam3_port_base,
        },
    }
    if serving_params and serving_params.get("provenance_verified"):
        payload_dict["verified_serving_params"] = {
            k: serving_params[k]
            for k in (
                "verified_serving_model",
                "gpu_type",
                "model_path",
                "dtype",
                "tp_size",
                "max_model_len",
                "max_num_seqs",
                "gpu_memory_utilization",
                "limit_mm_images",
                "quantization",
                "kv_cache_dtype",
                "speculative_config",
                "mamba_cache_mode",
                "enable_prefix_caching",
                "disable_custom_all_reduce",
                "enforce_eager",
            )
            if k in serving_params and (k != "verified_serving_model" or serving_params[k] is not None)
        }
    payload = json.dumps(payload_dict, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def load_manifest(
    manifest_path: Path,
    *,
    episodes_limit: int = 0,
    bench: str | None = None,
    default_layout: int | None = None,
) -> list[dict[str, Any]]:
    return load_manifest_entries(
        manifest_path,
        episodes_limit=episodes_limit,
        bench=bench,
        default_layout=default_layout,
    )


def load_endpoint_inventory(
    api_base: str,
    endpoints_file: str = "",
) -> tuple[list[str], dict[str, dict[str, Any]]]:
    """Load endpoints plus per-URL inventory metadata (`gpu_type`, `gpu_uuids`, `node_host`, `effective_profile`)."""
    inventory: dict[str, dict[str, Any]] = {}
    if endpoints_file:
        p = _reject_dev_shm_path(endpoints_file, label="endpoints_file")
        if p.exists():
            text = p.read_text(encoding="utf-8").strip()
            if text.startswith(("{", "[")):
                raw = json.loads(text)
                items = raw.get("endpoints", raw) if isinstance(raw, Mapping) else raw
                eps: list[str] = []
                for item in items:
                    if isinstance(item, str):
                        eps.append(item.strip())
                    elif isinstance(item, Mapping) and item.get("url"):
                        url = str(item["url"]).strip()
                        eps.append(url)
                        inventory[url] = dict(item)
                if isinstance(raw, Mapping):
                    sam3_items = raw.get("sam3_endpoints") or []
                    for item in sam3_items:
                        if isinstance(item, Mapping) and item.get("url"):
                            inventory[str(item["url"]).strip()] = dict(item)
                if eps:
                    return eps, inventory
            else:
                eps = [
                    ln.strip()
                    for ln in text.splitlines()
                    if ln.strip() and not ln.strip().startswith("#")
                ]
                if eps:
                    return eps, inventory
    eps = [x.strip() for x in str(api_base).split(",") if x.strip()]
    return (eps or [DEFAULT_API_BASE]), inventory


def load_endpoints_with_metadata(
    api_base: str,
    endpoints_file: str = "",
) -> tuple[list[str], dict[str, str], dict[str, str]]:
    """Load endpoints and validated gpu_type / effective_profile metadata."""
    eps, inventory = load_endpoint_inventory(api_base, endpoints_file)
    gpu_types: dict[str, str] = {}
    profiles: dict[str, str] = {}
    for url, meta in inventory.items():
        if "gpu_type" in meta and meta.get("gpu_type") is not None:
            gtype_raw = str(meta["gpu_type"]).strip()
            normalize_gpu_type(gtype_raw)
            gpu_types[url] = gtype_raw
        prof = _extract_and_validate_profile(meta, label=f"endpoints_file[{url}]")
        if prof:
            profiles[url] = prof
    return eps, gpu_types, profiles


def load_endpoints(api_base: str, endpoints_file: str = "") -> list[str]:
    eps, _, _ = load_endpoints_with_metadata(api_base, endpoints_file)
    return eps


def _profile_file_host_matches(pdata: Mapping[str, Any], ep_host: str) -> bool:
    """Match endpoint hostname against endpoint_host / listen_host / host (separate from node_host)."""
    ep_h = ep_host.strip().lower()
    endpoint_host = str(pdata.get("endpoint_host") or "").strip().lower()
    listen_host = str(pdata.get("listen_host") or "").strip().lower()
    legacy_host = str(pdata.get("host") or "").strip().lower()
    if not (endpoint_host or listen_host or legacy_host):
        return False

    ep_is_local = ep_h in _LOCAL_ENDPOINT_HOSTS
    if endpoint_host:
        ep_match = (endpoint_host == ep_h) or (
            ep_is_local and endpoint_host in _LOCAL_ENDPOINT_HOSTS
        )
        if not ep_match:
            return False

    bind_host = listen_host or legacy_host
    if bind_host:
        bind_match = (bind_host == ep_h) or (
            ep_is_local and bind_host in (_LOCAL_ENDPOINT_HOSTS | {"0.0.0.0", "::", "*"})
        )
        if not bind_match:
            return False

    return True


def _profile_file_matches_endpoint(
    pdata: Mapping[str, Any],
    api_base: str,
    expected_model: str,
) -> str:
    """Return validated profile from serving_profile_file only if host, port, and model all match."""
    top_prof = _extract_and_validate_profile(pdata, label="serving_profile_file")
    ep_map = pdata.get("endpoints")
    if isinstance(ep_map, Mapping):
        if api_base not in ep_map:
            return ""
        entry = ep_map[api_base]
        if isinstance(entry, Mapping):
            entry_model = str(entry.get("model") or pdata.get("model") or "").strip()
            if entry_model != expected_model:
                return ""
            entry_prof = _extract_and_validate_profile(entry, label=f"serving_profile_file[{api_base}]")
            if entry_prof and top_prof and entry_prof != top_prof:
                raise ValueError(
                    f"Conflicting serving profile for {api_base!r} in serving_profile_file: "
                    f"{entry_prof!r} != {top_prof!r}"
                )
            return entry_prof or top_prof
        if pdata.get("model") and str(pdata["model"]).strip() != expected_model:
            return ""
        entry_prof = validate_serving_profile_name(entry)
        if top_prof and entry_prof != top_prof:
            raise ValueError(
                f"Conflicting serving profile for {api_base!r} in serving_profile_file: "
                f"{entry_prof!r} != {top_prof!r}"
            )
        return entry_prof

    prof = top_prof
    if not prof:
        return ""

    # Require explicit bind/endpoint host, port, and model fields for provenance verification.
    if pdata.get("port") is None or not pdata.get("model"):
        return ""

    parsed = urlparse(api_base)
    ep_host = (parsed.hostname or "").strip().lower()
    ep_port = parsed.port or (443 if parsed.scheme == "https" else 80)

    try:
        if int(pdata["port"]) != int(ep_port):
            return ""
    except Exception:
        return ""

    if not _profile_file_host_matches(pdata, ep_host):
        return ""

    file_model = str(pdata["model"]).strip()
    if file_model != expected_model:
        return ""

    return prof


def _extract_serving_params(source: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in (
        "effective_profile",
        "serving_profile",
        "model",
        "model_path",
        "port",
        "dtype",
        "tp_size",
        "max_model_len",
        "max_num_seqs",
        "gpu_memory_utilization",
        "limit_mm_images",
        "quantization",
        "kv_cache_dtype",
        "speculative_config",
        "mamba_cache_mode",
        "unsupported_vllm_flags",
        "enable_prefix_caching",
        "disable_custom_all_reduce",
        "enforce_eager",
        "gpu_type",
        "cluster",
        "node_host",
        "endpoint_host",
        "listen_host",
        "provenance_verified_by",
        "generated_at",
        "serving_attestation_hmac",
        "vllm_pid",
        "vllm_port_socket_bound",
        "vllm_socket_inode",
    ):
        if key in source:
            out[key] = source[key]
    if "gpu_uuids" in source:
        out["gpu_uuids"] = _extract_gpu_uuids(source)
    return out


_NON_SERVING_CMD_BASENAMES: frozenset[str] = frozenset({
    "sleep", "cat", "tail", "head", "bash", "sh", "dash", "zsh", "pause", "true", "false",
})
_SERVING_CMD_MARKERS: tuple[str, ...] = (
    "vllm", "sglang", "python", "uvicorn", "gunicorn", "pytest", "flashcua",
)


def _collect_listening_socket_inodes_and_uids(ep_port: int) -> tuple[set[str], set[int]]:
    """Return ``(inodes, uids)`` for sockets listening on ``ep_port`` via shared helper."""
    return _sp_collect_listening_socket_inodes_and_uids(ep_port)


def _collect_listening_socket_inodes(ep_port: int) -> set[str]:
    """Return socket inodes currently listening on ``ep_port`` from Linux /proc/net/tcp{,6}."""
    inodes, _ = _collect_listening_socket_inodes_and_uids(ep_port)
    return inodes


def _extract_proc_explicit_ports(pid: int) -> set[int]:
    """Return explicit ``--port`` / ``-p`` / ``port=`` integer arguments from ``/proc/<pid>/cmdline``."""
    ports: set[int] = set()
    cmd_p = Path(f"/proc/{pid}/cmdline")
    if not cmd_p.is_file():
        return ports
    try:
        raw = cmd_p.read_bytes()
    except OSError:
        return ports
    argv = [a.decode("utf-8", errors="replace") for a in raw.split(b"\x00") if a]
    i = 0
    while i < len(argv):
        tok = argv[i].strip()
        if tok in ("--port", "-p") and (i + 1) < len(argv):
            nxt = argv[i + 1].strip()
            if nxt.isdigit():
                ports.add(int(nxt))
            i += 2
            continue
        for pref in ("--port=", "-p=", "port="):
            if tok.lower().startswith(pref):
                val = tok[len(pref) :].strip()
                if val.isdigit():
                    ports.add(int(val))
                break
        i += 1
    return ports


def _collect_pid_and_descendants(root_pid: int) -> list[int]:
    """Return ``root_pid`` plus any live descendant PIDs via shared process-tree helper."""
    return _sp_collect_pid_and_descendants(root_pid)


def _query_local_gpu_inventory() -> tuple[dict[str, str], dict[str, str]]:
    """Return ``(idx_to_uuid, uuid_to_name)`` via shared ``nvidia-smi`` helper; fails closed on error."""
    if not shutil.which("nvidia-smi"):
        raise ValueError("Cannot query local GPU inventory: nvidia-smi not found")
    try:
        uuid_to_name, idx_to_uuid = _sp_query_local_gpu_inventory()
        return idx_to_uuid, uuid_to_name
    except FileNotFoundError as exc:
        raise ValueError("Cannot query local GPU inventory: nvidia-smi not found") from exc
    except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
        raise ValueError(f"Failed to query local GPU inventory via nvidia-smi: {exc}") from exc


def _query_local_compute_apps() -> list[tuple[int, str]]:
    """Return ``[(pid, gpu_uuid), ...]`` of active GPU compute processes from ``nvidia-smi``."""
    if not shutil.which("nvidia-smi"):
        raise ValueError("Cannot query active GPU compute processes: nvidia-smi not found")
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader"],
            text=True,
            timeout=5,
        )
    except Exception as exc:
        raise ValueError(f"nvidia-smi compute-apps query failed: {exc}") from exc
    apps: list[tuple[int, str]] = []
    for line in out.splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            raise ValueError(f"Unparseable nvidia-smi compute-apps row: {line!r}")
        try:
            pid_val = int(parts[0])
        except ValueError as exc:
            raise ValueError(f"Invalid PID in nvidia-smi compute-apps row: {line!r}") from exc
        uuid_val = parts[1]
        if pid_val <= 0 or not is_valid_gpu_uuid(uuid_val):
            raise ValueError(f"Invalid compute-app PID/UUID in nvidia-smi row: {line!r}")
        apps.append((pid_val, uuid_val))
    return apps


def _find_local_listening_pids(ep_port: int) -> list[int]:
    """Return live PIDs holding listening TCP sockets on ``ep_port`` from ``/proc``."""
    inodes = _collect_listening_socket_inodes(ep_port)
    if not inodes:
        return []
    proc_dir = Path("/proc")
    if not proc_dir.is_dir():
        return []
    matched: list[int] = []
    for entry in proc_dir.iterdir():
        if not entry.name.isdigit():
            continue
        fd_dir = entry / "fd"
        if not fd_dir.is_dir():
            continue
        try:
            for fd_entry in fd_dir.iterdir():
                try:
                    target = os.readlink(fd_entry)
                except OSError:
                    continue
                if target.startswith("socket:[") and target.endswith("]") and target[8:-1] in inodes:
                    matched.append(int(entry.name))
                    break
        except OSError:
            continue
    return matched


def _verify_local_proc_tree_gpu_binding(
    pids: Sequence[int],
    *,
    expected_uuids: Sequence[str],
    endpoint_label: str,
) -> list[str]:
    """Bind a local process tree's CUDA_VISIBLE_DEVICES and active compute-apps to verified GPU UUIDs."""
    pid_set = {int(p) for p in pids if int(p) > 0}
    if not pid_set:
        return []
    idx_to_uuid, uuid_to_name = _query_local_gpu_inventory()
    compute_apps = _query_local_compute_apps()
    expected_set = {str(u).strip() for u in expected_uuids if str(u).strip()}
    active_matched_uuids: list[str] = []

    for pid in sorted(pid_set):
        env_path = Path(f"/proc/{pid}/environ")
        if not env_path.is_file():
            continue
        try:
            raw_env = env_path.read_bytes()
        except OSError:
            continue
        cvd = ""
        for item in raw_env.split(b"\x00"):
            if item.startswith(b"CUDA_VISIBLE_DEVICES="):
                cvd = item[len(b"CUDA_VISIBLE_DEVICES=") :].decode("utf-8", errors="replace").strip()
                break
        if not cvd or cvd.lower() in ("all", "none", "void", "-1"):
            continue
        for tok_raw in cvd.split(","):
            tok = tok_raw.strip()
            if not tok:
                continue
            if _FORBIDDEN_A800_RE.search(tok):
                raise ValueError(
                    f"{endpoint_label} process {pid} has forbidden A800 CUDA_VISIBLE_DEVICES={cvd!r}"
                )
            if is_valid_gpu_uuid(tok):
                if uuid_to_name and tok in uuid_to_name:
                    normalize_gpu_type(uuid_to_name[tok])
                if expected_set and tok not in expected_set:
                    raise ValueError(
                        f"{endpoint_label} process {pid} CUDA_VISIBLE_DEVICES={tok!r} "
                        f"mismatches verified gpu_uuids={sorted(expected_set)!r}"
                    )
            elif tok.isdigit() and idx_to_uuid:
                mapped = idx_to_uuid.get(tok)
                if not mapped or not is_valid_gpu_uuid(mapped):
                    raise ValueError(
                        f"{endpoint_label} process {pid} CUDA_VISIBLE_DEVICES index {tok!r} "
                        f"maps to missing/invalid GPU UUID {mapped!r}"
                    )
                if mapped in uuid_to_name:
                    normalize_gpu_type(uuid_to_name[mapped])
                if expected_set and mapped not in expected_set:
                    raise ValueError(
                        f"{endpoint_label} process {pid} GPU index {tok} ({mapped!r}) "
                        f"mismatches verified gpu_uuids={sorted(expected_set)!r}"
                    )

    for app_pid, app_uuid in compute_apps:
        if app_pid not in pid_set:
            continue
        if not is_valid_gpu_uuid(app_uuid):
            raise ValueError(
                f"{endpoint_label} active compute pid={app_pid} uses invalid GPU UUID {app_uuid!r}"
            )
        if uuid_to_name:
            gname = uuid_to_name.get(app_uuid)
            if gname is None:
                raise ValueError(
                    f"{endpoint_label} active compute pid={app_pid} GPU UUID {app_uuid!r} not in local nvidia-smi"
                )
            normalize_gpu_type(gname)
        if expected_set and app_uuid not in expected_set:
            raise ValueError(
                f"{endpoint_label} active compute pid={app_pid} uses GPU UUID {app_uuid!r} "
                f"outside verified gpu_uuids={sorted(expected_set)!r}"
            )
        if app_uuid not in active_matched_uuids:
            active_matched_uuids.append(app_uuid)
    return active_matched_uuids


_self_no_new_privs = _read_no_new_privs


def _self_fd_readable() -> bool:
    try:
        for entry in Path("/proc/self/fd").iterdir():
            os.readlink(entry)
            return True
    except OSError:
        return False
    return False


def _verify_local_vllm_pid_ownership(
    vllm_pid: int,
    ep_port: int,
    *,
    api_base: str,
    expected_uuids: Sequence[str] = (),
    port_socket_bound: Any = None,
    socket_inode: Any = None,
) -> list[str]:
    """Verify ``vllm_pid`` is a live serving/python process owning the listening port and GPUs."""
    try:
        os.kill(vllm_pid, 0)
    except OSError as exc:
        raise ValueError(
            f"Endpoint {api_base!r} live /provenance vllm_pid={vllm_pid} is not alive ({exc})"
        ) from exc

    if port_socket_bound is not None and port_socket_bound is not True:
        raise ValueError(
            f"Endpoint {api_base!r} live /provenance reported vllm_port_socket_bound={port_socket_bound!r} for port {ep_port}"
        )

    proc_root = Path(f"/proc/{vllm_pid}")
    if Path("/proc").is_dir():
        if not proc_root.is_dir():
            raise ValueError(
                f"Endpoint {api_base!r} live /provenance vllm_pid={vllm_pid} missing from /proc"
            )
        pid_uids: set[int] = set()
        try:
            status_txt = (proc_root / "status").read_text(encoding="utf-8", errors="replace")
            for ln in status_txt.splitlines():
                if ln.startswith("State:") and any(ch in ln for ch in ("\tZ", " Z", "\tX", " X")):
                    raise ValueError(
                        f"Endpoint {api_base!r} live /provenance vllm_pid={vllm_pid} is a zombie/dead process"
                    )
                if ln.startswith("Uid:"):
                    for uid_tok in ln.split()[1:]:
                        if uid_tok.isdigit():
                            pid_uids.add(int(uid_tok))
        except OSError as exc:
            raise ValueError(
                f"Endpoint {api_base!r} live /provenance vllm_pid={vllm_pid} unreadable status ({exc})"
            ) from exc

        try:
            raw_cmd = (proc_root / "cmdline").read_bytes()
        except OSError as exc:
            raise ValueError(
                f"Endpoint {api_base!r} live /provenance vllm_pid={vllm_pid} unreadable cmdline ({exc})"
            ) from exc
        argv = [a.decode("utf-8", errors="replace") for a in raw_cmd.split(b"\x00") if a]
        if not argv:
            raise ValueError(
                f"Endpoint {api_base!r} live /provenance vllm_pid={vllm_pid} has empty cmdline"
            )
        exe_base = os.path.basename(argv[0]).lower()
        cmd_joined = " ".join(argv).lower()
        if exe_base in _NON_SERVING_CMD_BASENAMES or not any(m in cmd_joined for m in _SERVING_CMD_MARKERS):
            raise ValueError(
                f"Endpoint {api_base!r} live /provenance vllm_pid={vllm_pid} cmdline={cmd_joined[:120]!r} "
                "does not match a serving/python process"
            )

        proc_tree = _collect_pid_and_descendants(vllm_pid)
        explicit_ports: set[int] = set()
        for pid_cand in proc_tree:
            explicit_ports.update(_extract_proc_explicit_ports(pid_cand))
        port_cmdline_ok = (not explicit_ports) or (explicit_ports == {int(ep_port)})
        if not port_cmdline_ok:
            raise ValueError(
                f"Endpoint {api_base!r} live /provenance vllm_pid={vllm_pid} cmdline specifies mismatched port(s) "
                f"{sorted(explicit_ports)} != {ep_port}"
            )
        listen_inodes, listen_uids = _collect_listening_socket_inodes_and_uids(ep_port)
        if not listen_inodes:
            raise ValueError(
                f"Endpoint {api_base!r} has no active listening socket on port {ep_port}"
            )
        owns_socket = False
        readable_fd_count = 0
        saw_perm_error = False
        for pid_cand in proc_tree:
            fd_dir = Path(f"/proc/{pid_cand}/fd")
            if not fd_dir.is_dir():
                continue
            try:
                for fd_entry in fd_dir.iterdir():
                    try:
                        target = os.readlink(fd_entry)
                        readable_fd_count += 1
                    except PermissionError:
                        saw_perm_error = True
                        continue
                    except OSError:
                        continue
                    if target.startswith("socket:[") and target.endswith("]"):
                        sock_ino = target[8:-1]
                        if sock_ino in listen_inodes:
                            owns_socket = True
                            break
            except PermissionError:
                saw_perm_error = True
                continue
            except OSError:
                continue
            if owns_socket:
                break
        if not owns_socket:
            raise ValueError(
                f"Endpoint {api_base!r} live /provenance vllm_pid={vllm_pid} "
                f"does not own listening socket on port {ep_port}"
            )
        return _verify_local_proc_tree_gpu_binding(
            proc_tree,
            expected_uuids=expected_uuids,
            endpoint_label=f"Endpoint {api_base!r}",
        )
    else:  # pragma: no cover - non-Linux fallback
        try:
            ps_out = subprocess.check_output(
                ["ps", "-p", str(vllm_pid), "-o", "args="],
                text=True,
                timeout=3,
            ).strip()
        except Exception as exc:
            raise ValueError(
                f"Endpoint {api_base!r} live /provenance vllm_pid={vllm_pid} verification failed ({exc})"
            ) from exc
        if not ps_out:
            raise ValueError(f"Endpoint {api_base!r} live /provenance vllm_pid={vllm_pid} not found in ps")
        exe_base = os.path.basename(ps_out.split()[0]).lower()
        if exe_base in _NON_SERVING_CMD_BASENAMES or not any(m in ps_out.lower() for m in _SERVING_CMD_MARKERS):
            raise ValueError(
                f"Endpoint {api_base!r} live /provenance vllm_pid={vllm_pid} does not match serving process"
            )
        return []


def _extract_active_uuids(source: Mapping[str, Any], *, label: str) -> tuple[bool, list[str]]:
    """Return ``(present, uuids)`` for ``active_tree_uuids`` / ``active_gpu_uuids``, rejecting empty/invalid."""
    for fld in ("active_tree_uuids", "active_gpu_uuids"):
        if fld in source:
            raw = source.get(fld)
            if raw is None:
                raise ValueError(f"{label} reported empty/null {fld!r}")
            uuids = _extract_gpu_uuids({"gpu_uuids": raw})
            if not uuids or any(not is_valid_gpu_uuid(u) for u in uuids):
                raise ValueError(f"{label} reported empty or invalid {fld}={raw!r}")
            return True, uuids
    return False, []


def _validate_provenance_binding(
    pdata: Mapping[str, Any],
    *,
    api_base: str,
    expected_model: str,
    baseline_node_host: str,
    is_local_ep: bool,
    require_all: bool,
    expected_uuids: Sequence[str] = (),
) -> list[str]:
    """Bind /provenance (or /models provenance fields) to exact model, port, node_host, and live vllm_pid."""
    parsed = urlparse(api_base)
    ep_port = parsed.port or (443 if parsed.scheme == "https" else 80)

    if require_all or "model" in pdata:
        sc_model = pdata.get("model")
        if not isinstance(sc_model, str) or sc_model.strip() != expected_model:
            raise ValueError(
                f"Endpoint {api_base!r} live /provenance model={sc_model!r} missing or mismatches expected_model={expected_model!r}"
            )

    if require_all or "port" in pdata:
        sc_port = pdata.get("port")
        if sc_port is None or isinstance(sc_port, bool):
            raise ValueError(
                f"Endpoint {api_base!r} live /provenance port={sc_port!r} missing or invalid for port {ep_port}"
            )
        try:
            sc_port_int = int(sc_port)
        except Exception as exc:
            raise ValueError(
                f"Endpoint {api_base!r} live /provenance port={sc_port!r} is not an integer"
            ) from exc
        if sc_port_int != int(ep_port):
            raise ValueError(
                f"Endpoint {api_base!r} live /provenance port={sc_port_int} mismatches endpoint port {ep_port}"
            )

    if require_all or "node_host" in pdata:
        sc_nh = str(pdata.get("node_host") or "").strip()
        if (
            not sc_nh
            or _FORBIDDEN_A800_RE.search(sc_nh)
            or sc_nh.lower() in ("localhost", "127.0.0.1", "::1", "unknown", "0.0.0.0", "::", "*")
        ):
            raise ValueError(
                f"Endpoint {api_base!r} live /provenance node_host={sc_nh!r} is missing, placeholder, or forbidden"
            )
        if baseline_node_host:
            if sc_nh.lower() != baseline_node_host.lower():
                raise ValueError(
                    f"Endpoint {api_base!r} live /provenance node_host={sc_nh!r} "
                    f"conflicts with baseline node_host={baseline_node_host!r}"
                )
        elif is_local_ep:
            local_cands: set[str] = set()
            for hn in (socket.gethostname(), socket.getfqdn()):
                h = str(hn or "").strip().lower()
                if h and h not in ("localhost", "127.0.0.1", "::1"):
                    local_cands.add(h)
                    local_cands.add(h.split(".", 1)[0])
            sc_short = sc_nh.lower().split(".", 1)[0]
            if local_cands and sc_nh.lower() not in local_cands and sc_short not in local_cands:
                raise ValueError(
                    f"Endpoint {api_base!r} live /provenance node_host={sc_nh!r} "
                    f"does not match local host {sorted(local_cands)!r}"
                )

    ep_host_rep = str(pdata.get("endpoint_host") or pdata.get("host") or "").strip().lower()
    ep_url_host = (parsed.hostname or "").strip().lower()
    if (not is_local_ep) and (require_all or "endpoint_host" in pdata or "host" in pdata):
        if not ep_host_rep or not ep_url_host or ep_host_rep != ep_url_host:
            raise ValueError(
                f"Remote endpoint {api_base!r} live /provenance endpoint_host={ep_host_rep!r} "
                f"missing or mismatches URL host {ep_url_host!r}"
            )
    elif is_local_ep and "endpoint_host" in pdata and ep_host_rep:
        if ep_host_rep not in (_LOCAL_ENDPOINT_HOSTS | ({ep_url_host} if ep_url_host else set())):
            raise ValueError(
                f"Local endpoint {api_base!r} live /provenance endpoint_host={ep_host_rep!r} "
                f"mismatches local URL host {ep_url_host!r}"
            )

    active_pid_uuids: list[str] = []
    if "vllm_port_socket_bound" in pdata and pdata.get("vllm_port_socket_bound") is not True:
        raise ValueError(
            f"Endpoint {api_base!r} live /provenance vllm_port_socket_bound="
            f"{pdata.get('vllm_port_socket_bound')!r} must be True for port {ep_port}"
        )
    if require_all or "vllm_pid" in pdata:
        raw_pid = pdata.get("vllm_pid")
        if isinstance(raw_pid, bool) or not isinstance(raw_pid, int) or raw_pid <= 0:
            raise ValueError(
                f"Endpoint {api_base!r} live /provenance vllm_pid={raw_pid!r} must be a positive integer"
            )
        if is_local_ep:
            active_pid_uuids = _verify_local_vllm_pid_ownership(
                raw_pid,
                int(ep_port),
                api_base=api_base,
                expected_uuids=expected_uuids,
                port_socket_bound=pdata.get("vllm_port_socket_bound"),
                socket_inode=(pdata.get("vllm_socket_inode") or pdata.get("socket_inode")),
            )
    return active_pid_uuids


def _candidate_provenance_urls(api_base: str, provenance_url: str = "") -> list[str]:
    urls: list[str] = []
    parsed = urlparse(api_base)
    api_host = (parsed.hostname or "").strip().lower()
    if provenance_url:
        if _FORBIDDEN_A800_RE.search(provenance_url):
            raise ValueError(f"Forbidden A800 provenance_url: {provenance_url!r}")
        prov_stripped = provenance_url.strip()
        prov_host = (urlparse(prov_stripped).hostname or "").strip().lower()
        both_local = (api_host in _LOCAL_ENDPOINT_HOSTS) and (prov_host in _LOCAL_ENDPOINT_HOSTS)
        if not prov_host or not api_host or (prov_host != api_host and not both_local):
            raise ValueError(
                f"Refusing mismatched provenance_url {prov_stripped!r}: "
                f"host {prov_host!r} != endpoint host {api_host!r}"
            )
        urls.append(prov_stripped)
    base_no_slash = api_base.rstrip("/")
    urls.append(f"{base_no_slash}/provenance")
    if parsed.scheme and parsed.netloc:
        if parsed.path.rstrip("/"):
            urls.append(f"{parsed.scheme}://{parsed.netloc}/provenance")
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        if parsed.hostname and port:
            urls.append(f"{parsed.scheme}://{parsed.hostname}:{port + 1000}/provenance")
    deduped: list[str] = []
    for u in urls:
        if u and u not in deduped:
            deduped.append(u)
    return deduped


def _fetch_live_provenance(
    urls: Sequence[str],
    *,
    timeout_s: float = 2.0,
) -> dict[str, Any]:
    for purl in urls:
        try:
            req = urllib.request.Request(purl, headers={"Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                pdata = json.loads(resp.read().decode("utf-8"))
            if isinstance(pdata, Mapping) and pdata.get("ok") is not False and (
                "gpu_uuids" in pdata or "cluster" in pdata or "gpu_type" in pdata
            ):
                if pdata.get("generated_at") is not None:
                    ts = _parse_profile_timestamp(pdata.get("generated_at"))
                    now = time.time()
                    if ts is None or ts > now + 300.0 or (now - ts) > _MAX_PROFILE_AGE_S:
                        raise ValueError(
                            f"Stale or unparseable live provenance timestamp from {purl}: {pdata.get('generated_at')!r}"
                        )
                return dict(pdata)
        except ValueError:
            raise
        except Exception:
            continue
    return {}


def probe_serving_endpoint(
    api_base: str,
    *,
    expected_model: str,
    default_profile: str,
    serving_profile_file: str = "",
    endpoint_profile_hint: str = "",
    endpoint_metadata: Mapping[str, Any] | None = None,
    timeout_s: float = 3.0,
) -> dict[str, Any]:
    """Probe one OpenAI-compatible endpoint `/models` + live provenance for strict verification."""
    canon_default_profile = validate_serving_profile_name(default_profile)
    info: dict[str, Any] = {
        "url": api_base,
        "verified_serving_model": "",
        "verified_serving_models": [],
        "verified_serving_profile": f"unverified:{canon_default_profile}",
        "provenance_verified": False,
        "serving_probe_status": "unverified",
    }
    hint_prof = validate_serving_profile_name(endpoint_profile_hint) if endpoint_profile_hint.strip() else ""
    meta_profile = (
        _extract_and_validate_profile(endpoint_metadata, label=f"endpoint_metadata[{api_base}]")
        if endpoint_metadata
        else ""
    )
    if hint_prof and meta_profile and hint_prof != meta_profile:
        raise ValueError(
            f"Endpoint {api_base!r} conflicting profile hint={hint_prof!r} != endpoint_metadata={meta_profile!r}"
        )
    explicit_profile = hint_prof or meta_profile
    inventory_params = _extract_serving_params(endpoint_metadata) if endpoint_metadata else {}
    file_params: dict[str, Any] = {}
    explicit_prov_url = str((endpoint_metadata or {}).get("provenance_url") or "").strip()
    if serving_profile_file:
        pf = _reject_dev_shm_path(serving_profile_file, label="serving_profile_file")
        if pf.exists():
            pdata = json.loads(pf.read_text(encoding="utf-8"))
            if isinstance(pdata, Mapping):
                matched = _profile_file_matches_endpoint(pdata, api_base, expected_model)
                if matched:
                    matched_prof = validate_serving_profile_name(matched)
                    if explicit_profile and matched_prof != explicit_profile:
                        raise ValueError(
                            f"Endpoint {api_base!r} serving_profile_file profile={matched_prof!r} "
                            f"conflicts with configured profile={explicit_profile!r}"
                        )
                    explicit_profile = matched_prof
                    ep_map = pdata.get("endpoints")
                    merged_file = dict(pdata)
                    if isinstance(ep_map, Mapping) and isinstance(ep_map.get(api_base), Mapping):
                        merged_file.update(ep_map[api_base])
                    _validate_profile_file_freshness_and_trust(merged_file, pf, require_timestamp=True)
                    file_params = _extract_serving_params(merged_file)
                    if not explicit_prov_url and merged_file.get("provenance_url"):
                        explicit_prov_url = str(merged_file["provenance_url"]).strip()
    url = api_base.rstrip("/") + "/models"
    try:
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            resp_headers = {str(k).lower(): str(v) for k, v in (resp.headers.items() if resp.headers else ())}
            data = json.loads(resp.read().decode("utf-8"))
        ids = [
            str(m.get("id"))
            for m in (data.get("data") or [])
            if isinstance(m, Mapping) and m.get("id")
        ]
        info["verified_serving_models"] = ids
        if expected_model in ids:
            info["verified_serving_model"] = expected_model
        elif ids:
            info["verified_serving_model"] = ids[0]

        models_prof = (
            _extract_and_validate_profile(data, label=f"{api_base}/models")
            if isinstance(data, Mapping)
            else ""
        )
        hdr_eff = resp_headers.get("x-effective-profile")
        hdr_srv = resp_headers.get("x-serving-profile")
        hdr_prof = ""
        if hdr_eff is not None and hdr_eff.strip():
            hdr_prof = validate_serving_profile_name(hdr_eff)
        if hdr_srv is not None and hdr_srv.strip():
            s_p = validate_serving_profile_name(hdr_srv)
            if hdr_prof and s_p != hdr_prof:
                raise ValueError(f"Conflicting live serving profile headers from {api_base!r}: {hdr_prof!r} != {s_p!r}")
            hdr_prof = s_p

        if isinstance(data, Mapping) and data.get("provenance_url") and not explicit_prov_url:
            explicit_prov_url = str(data.get("provenance_url")).strip()
        baseline_uuids = file_params.get("gpu_uuids") or inventory_params.get("gpu_uuids") or []
        if baseline_uuids and any(not is_valid_gpu_uuid(u) for u in baseline_uuids):
            info["provenance_verified"] = False
            info["verified_serving_profile"] = f"disallowed_gpu:{explicit_profile or canon_default_profile}"
            raise ValueError(
                f"Endpoint {api_base!r} has invalid or disallowed baseline gpu_uuids={baseline_uuids!r}"
            )
        baseline_cluster = str(file_params.get("cluster") or inventory_params.get("cluster") or "").strip().lower()
        baseline_node_host = str(file_params.get("node_host") or inventory_params.get("node_host") or "").strip()

        live_params: dict[str, Any] = {}
        if isinstance(data, Mapping):
            live_params = _extract_serving_params(data)
        hdr_uuids_raw = resp_headers.get("x-gpu-uuids", "").strip()
        if "gpu_uuids" not in live_params and hdr_uuids_raw:
            live_params["gpu_uuids"] = _extract_gpu_uuids({"gpu_uuids": hdr_uuids_raw})
        hdr_cluster = (resp_headers.get("x-cluster") or resp_headers.get("x-gpu-cluster") or "").strip()
        if "cluster" not in live_params and hdr_cluster:
            live_params["cluster"] = hdr_cluster
        hdr_nh = resp_headers.get("x-node-host", "").strip()
        if "node_host" not in live_params and hdr_nh:
            live_params["node_host"] = hdr_nh

        sidecar_data: dict[str, Any] = {}
        _needed_live_keys = (
            "gpu_uuids",
            "gpu_type",
            "cluster",
            "node_host",
            "endpoint_host",
            "effective_profile",
            "model",
            "port",
            "dtype",
            "tp_size",
            "quantization",
            "kv_cache_dtype",
            "max_model_len",
            "max_num_seqs",
            "gpu_memory_utilization",
            "mamba_cache_mode",
            "enable_prefix_caching",
            "enforce_eager",
            "vllm_pid",
            "vllm_port_socket_bound",
            "vllm_socket_inode",
        )
        if any(k not in live_params or live_params.get(k) in (None, "", []) for k in _needed_live_keys) or (
            str(live_params.get("mamba_cache_mode") or "").strip().lower() == "unsupported"
            and not live_params.get("unsupported_vllm_flags")
        ):
            sidecar_data = _fetch_live_provenance(
                _candidate_provenance_urls(api_base, explicit_prov_url),
                timeout_s=min(2.0, timeout_s),
            )
            if sidecar_data and isinstance(data, Mapping):
                models_extracted = _extract_serving_params(data)
                sidecar_extracted = _extract_serving_params(sidecar_data)
                for xkey in ("model", "port", "node_host", "endpoint_host", "cluster", "vllm_pid", "gpu_type", "gpu_uuids"):
                    if xkey in models_extracted and xkey in sidecar_extracted:
                        mv = models_extracted[xkey]
                        sv = sidecar_extracted[xkey]
                        if mv is None or sv is None:
                            continue
                        if xkey == "gpu_type":
                            if normalize_gpu_type(str(mv)) != normalize_gpu_type(str(sv)):
                                raise ValueError(
                                    f"Endpoint {api_base!r} conflicting gpu_type between /models ({mv!r}) and /provenance ({sv!r})"
                                )
                        elif xkey == "gpu_uuids":
                            if set(mv) != set(sv):
                                raise ValueError(
                                    f"Endpoint {api_base!r} conflicting gpu_uuids between /models ({mv!r}) and /provenance ({sv!r})"
                                )
                        elif xkey in ("cluster", "node_host", "endpoint_host"):
                            if str(mv).strip().lower() != str(sv).strip().lower():
                                raise ValueError(
                                    f"Endpoint {api_base!r} conflicting {xkey} between /models ({mv!r}) and /provenance ({sv!r})"
                                )
                        elif mv != sv:
                            raise ValueError(
                                f"Endpoint {api_base!r} conflicting {xkey} between /models ({mv!r}) and /provenance ({sv!r})"
                            )
            for k, v in _extract_serving_params(sidecar_data).items():
                if k == "unsupported_vllm_flags" and v and not live_params.get(k):
                    live_params[k] = v
                else:
                    live_params.setdefault(k, v)

        sidecar_prof = (
            _extract_and_validate_profile(sidecar_data, label=f"{api_base}/provenance")
            if sidecar_data
            else ""
        )
        live_profs = [p for p in (models_prof, hdr_prof, sidecar_prof) if p]
        if len(set(live_profs)) > 1:
            raise ValueError(
                f"Endpoint {api_base!r} returned conflicting live profiles across /models, headers, and /provenance: "
                f"{sorted(set(live_profs))}"
            )
        live_prof = live_profs[0] if live_profs else ""
        if live_prof:
            if explicit_profile and live_prof != explicit_profile:
                raise ValueError(
                    f"Endpoint {api_base!r} live profile {live_prof!r} conflicts with configured profile {explicit_profile!r}"
                )
            explicit_profile = live_prof
            live_params["effective_profile"] = live_prof

        merged_params = {**inventory_params, **file_params, **live_params}
        info.update(merged_params)
        info["_live_params"] = dict(live_params)
        info["serving_probe_status"] = "ok"

        # P1-14: Verify configured inventory/file parameters do not disagree with live endpoint values.
        for cfg_src_label, cfg_src in (("inventory", inventory_params), ("serving_profile_file", file_params)):
            for pkey, cval in cfg_src.items():
                if pkey == "generated_at":
                    continue
                if pkey in live_params and live_params[pkey] is not None and cval is not None:
                    if pkey == "gpu_type":
                        if normalize_gpu_type(str(live_params[pkey])) != normalize_gpu_type(str(cval)):
                            raise ValueError(
                                f"Endpoint {api_base!r} live gpu_type={live_params[pkey]!r} conflicts with {cfg_src_label} {cval!r}"
                            )
                    elif pkey == "gpu_uuids":
                        if not set(live_params[pkey]).issubset(set(cval)):
                            raise ValueError(
                                f"Endpoint {api_base!r} live gpu_uuids={live_params[pkey]!r} do not match verified gpu_uuids={cval!r}"
                            )
                    elif pkey in ("cluster", "node_host"):
                        if str(live_params[pkey]).strip().lower() != str(cval).strip().lower():
                            raise ValueError(
                                f"Endpoint {api_base!r} live {pkey}={live_params[pkey]!r} conflicts with {cfg_src_label} {cval!r}"
                            )
                    elif json.dumps(live_params[pkey], sort_keys=True) != json.dumps(cval, sort_keys=True):
                        raise ValueError(
                            f"Endpoint {api_base!r} live {pkey}={live_params[pkey]!r} conflicts with {cfg_src_label} {cval!r}"
                        )

        live_gpu_type = str(live_params.get("gpu_type") or "").strip()
        if "gpu_type" in live_params or live_gpu_type:
            try:
                normalize_gpu_type(live_gpu_type)
            except ValueError as exc:
                info["provenance_verified"] = False
                info["verified_serving_profile"] = f"disallowed_gpu:{explicit_profile or canon_default_profile}"
                raise ValueError(
                    f"Endpoint {api_base!r} has disallowed live gpu_type={live_gpu_type!r}: {exc}"
                ) from exc
        if "gpu_type" in info:
            try:
                normalize_gpu_type(str(info.get("gpu_type") or ""))
            except ValueError as exc:
                info["provenance_verified"] = False
                info["verified_serving_profile"] = f"disallowed_gpu:{explicit_profile or canon_default_profile}"
                raise ValueError(
                    f"Endpoint {api_base!r} has disallowed gpu_type={info.get('gpu_type')!r}: {exc}"
                ) from exc

        live_uuids = list(live_params.get("gpu_uuids") or []) if "gpu_uuids" in live_params else []
        if "gpu_uuids" in live_params:
            if not live_uuids or any(not is_valid_gpu_uuid(u) for u in live_uuids):
                info["provenance_verified"] = False
                info["verified_serving_profile"] = f"disallowed_gpu:{explicit_profile or canon_default_profile}"
                raise ValueError(
                    f"Endpoint {api_base!r} has invalid or disallowed live gpu_uuids={live_uuids!r}"
                )
            if baseline_uuids and not set(live_uuids).issubset(set(baseline_uuids)):
                info["provenance_verified"] = False
                info["verified_serving_profile"] = f"disallowed_gpu:{explicit_profile or canon_default_profile}"
                raise ValueError(
                    f"Endpoint {api_base!r} live gpu_uuids={live_uuids!r} do not match verified gpu_uuids={baseline_uuids!r}"
                )

        # P0-3: Validate active_tree_uuids / active_gpu_uuids strictly whenever reported.
        live_active_uuids: list[str] = []
        for src_label, src_obj in (("/models", data), ("/provenance", sidecar_data)):
            if not isinstance(src_obj, Mapping):
                continue
            has_act, act_list = _extract_active_uuids(src_obj, label=f"Endpoint {api_base!r} {src_label}")
            if has_act:
                if live_uuids and not set(act_list).issubset(set(live_uuids)):
                    raise ValueError(
                        f"Endpoint {api_base!r} {src_label} active UUIDs {act_list!r} exceed live gpu_uuids={live_uuids!r}"
                    )
                if baseline_uuids and not set(act_list).issubset(set(baseline_uuids)):
                    raise ValueError(
                        f"Endpoint {api_base!r} {src_label} active UUIDs {act_list!r} exceed baseline gpu_uuids={baseline_uuids!r}"
                    )
                for u in act_list:
                    if u not in live_active_uuids:
                        live_active_uuids.append(u)

        live_cluster = str(live_params.get("cluster") or "").strip().lower()
        if live_cluster:
            if live_cluster not in _ALLOWED_CLUSTERS:
                info["provenance_verified"] = False
                info["verified_serving_profile"] = f"disallowed_cluster:{explicit_profile or canon_default_profile}"
                raise ValueError(
                    f"Endpoint {api_base!r} reported disallowed live cluster={live_cluster!r}"
                )
            if baseline_cluster and live_cluster != baseline_cluster:
                info["provenance_verified"] = False
                info["verified_serving_profile"] = f"cluster_mismatch:{explicit_profile or canon_default_profile}"
                raise ValueError(
                    f"Endpoint {api_base!r} live cluster={live_cluster!r} conflicts with baseline cluster={baseline_cluster!r}"
                )
        live_node_host = str(live_params.get("node_host") or "").strip()
        if live_node_host:
            if _FORBIDDEN_A800_RE.search(live_node_host) or live_node_host.lower() in (
                "localhost", "unknown", "0.0.0.0", "::", "*"
            ):
                raise ValueError(f"Endpoint {api_base!r} reported invalid live node_host={live_node_host!r}")
            if baseline_node_host and live_node_host.lower() != baseline_node_host.lower():
                raise ValueError(
                    f"Endpoint {api_base!r} live node_host={live_node_host!r} conflicts with baseline node_host={baseline_node_host!r}"
                )

        # P1-14: Verify live hardware/cluster pairing independently (no static backfill).
        is_local_ep = _is_local_endpoint(api_base)
        live_sched_proof: Any = (
            sidecar_data.get("scheduler_proof")
            if (sidecar_data and sidecar_data.get("scheduler_proof") is not None)
            else (data.get("scheduler_proof") if isinstance(data, Mapping) else None)
        )
        if live_sched_proof is None:
            live_sched_proof = ""
        live_mount_proof: Any = (
            sidecar_data.get("scheduler_mount_proof")
            if (sidecar_data and sidecar_data.get("scheduler_mount_proof") is not None)
            else (data.get("scheduler_mount_proof") if isinstance(data, Mapping) else None)
        )
        if live_mount_proof is None:
            live_mount_proof = ""
        if live_gpu_type:
            validate_gpu_cluster_pairing(
                gpu_type=live_gpu_type,
                cluster=live_cluster,
                node_host=live_node_host,
                gpu_uuids=live_uuids,
                require_cluster=bool(live_cluster),
                require_uuids=bool(live_uuids),
                is_local=is_local_ep,
                scheduler_proof=live_sched_proof,
                scheduler_mount_proof=live_mount_proof,
            )
        elif live_cluster == "yinhe_dlc":
            ok_y, _ = has_yinhe_dlc_runtime_provenance(
                node_host=live_node_host,
                env=(None if is_local_ep else {}),
                scheduler_proof=live_sched_proof,
                scheduler_mount_proof=live_mount_proof,
                gpu_uuids=live_uuids,
            )
            if not ok_y:
                raise ValueError(
                    f"Endpoint {api_base!r} with live cluster='yinhe_dlc' requires Yinhe DLC node_host/runtime provenance (got node_host={live_node_host!r})"
                )

        active_expected_uuids = live_uuids or list(baseline_uuids or ())
        local_active_uuids: list[str] = []
        if isinstance(data, Mapping):
            local_active_uuids.extend(
                _validate_provenance_binding(
                    data,
                    api_base=api_base,
                    expected_model=expected_model,
                    baseline_node_host=baseline_node_host,
                    is_local_ep=is_local_ep,
                    require_all=(not is_local_ep and not sidecar_data),
                    expected_uuids=active_expected_uuids,
                )
            )
        if sidecar_data:
            local_active_uuids.extend(
                _validate_provenance_binding(
                    sidecar_data,
                    api_base=api_base,
                    expected_model=expected_model,
                    baseline_node_host=baseline_node_host,
                    is_local_ep=is_local_ep,
                    require_all=True,
                    expected_uuids=active_expected_uuids,
                )
            )
        if is_local_ep and active_expected_uuids:
            parsed_ep = urlparse(api_base)
            ep_port_int = parsed_ep.port or (443 if parsed_ep.scheme == "https" else 80)
            listen_pids = _find_local_listening_pids(int(ep_port_int))
            if listen_pids:
                tree_pids: list[int] = []
                for lp in listen_pids:
                    tree_pids.extend(_collect_pid_and_descendants(lp))
                local_active_uuids.extend(
                    _verify_local_proc_tree_gpu_binding(
                        tree_pids,
                        expected_uuids=active_expected_uuids,
                        endpoint_label=f"Endpoint {api_base!r}",
                    )
                )

        remote_attested_ok = True
        if not is_local_ep:
            remote_attested_ok = _verify_remote_endpoint_attestation(
                api_base,
                live_data=sidecar_data or (data if isinstance(data, Mapping) else {}),
                inv_meta=endpoint_metadata or {},
                file_meta=file_params,
                gpu_type=live_gpu_type,
                gpu_uuids=live_uuids,
                cluster=live_cluster,
                node_host=live_node_host,
                scheduler_proof=live_sched_proof,
                scheduler_mount_proof=live_mount_proof,
            )

        has_active_gpu_evidence = (
            bool(live_active_uuids or local_active_uuids)
            if is_local_ep
            else bool(live_active_uuids)
        )
        live_vllm_pid = live_params.get("vllm_pid")
        live_pid_valid = (
            (not isinstance(live_vllm_pid, bool))
            and isinstance(live_vllm_pid, int)
            and live_vllm_pid > 0
        )
        if is_local_ep:
            live_pid_ok = live_pid_valid if (sidecar_data or "vllm_pid" in live_params) else True
            live_bound_ok = live_params.get("vllm_port_socket_bound") is not False
        else:
            live_pid_ok = live_pid_valid
            live_bound_ok = live_params.get("vllm_port_socket_bound") is True
        live_provenance_ok = (
            bool(live_gpu_type)
            and bool(live_node_host)
            and (live_cluster in _ALLOWED_CLUSTERS)
            and bool(live_uuids)
            and has_active_gpu_evidence
            and live_pid_ok
            and live_bound_ok
            and remote_attested_ok
        )

        if explicit_profile and expected_model in ids and live_provenance_ok:
            info["verified_serving_profile"] = validate_serving_profile_name(explicit_profile)
            info["provenance_verified"] = True
        elif explicit_profile and expected_model in ids:
            info["verified_serving_profile"] = f"unverified_provenance:{explicit_profile}"
        elif explicit_profile:
            info["verified_serving_profile"] = f"unverified_model:{explicit_profile}"
    except ValueError:
        raise
    except Exception:
        info.update(inventory_params)
        info["serving_probe_status"] = "unreachable"
        info["verified_serving_profile"] = f"unreachable:{canon_default_profile}"
    return info


def probe_sam3_endpoint(
    sam3_url: str,
    *,
    endpoint_metadata: Mapping[str, Any] | None = None,
    serving_profile_file: str = "",
    timeout_s: float = 3.0,
) -> dict[str, Any]:
    """Verify live SAM3 service identity, host/port, PID/socket ownership, and GPU binding."""
    if not sam3_url:
        return {}
    if _FORBIDDEN_A800_RE.search(sam3_url):
        raise ValueError(f"Forbidden A800 SAM3 endpoint: {sam3_url!r}")
    inv_meta = dict(endpoint_metadata or {})
    prof_meta = _load_profile_file_endpoint_meta(serving_profile_file, sam3_url, "") if serving_profile_file else {}
    merged_base = {**inv_meta, **prof_meta}
    explicit_prov_url = str(merged_base.get("provenance_url") or "").strip()
    live_data = _fetch_live_provenance(
        _candidate_provenance_urls(sam3_url, explicit_prov_url),
        timeout_s=timeout_s,
    )
    if not live_data:
        raise ValueError(
            f"SAM3 endpoint {sam3_url!r} failed live /provenance hardware check"
        )

    live_service = str(live_data.get("service") or "").strip().lower()
    if live_service != "sam3":
        raise ValueError(
            f"SAM3 endpoint {sam3_url!r} live /provenance must identify service='sam3' (got {live_data.get('service')!r})"
        )

    parsed_sam = urlparse(sam3_url)
    sam_port = parsed_sam.port or (443 if parsed_sam.scheme == "https" else 80)
    sc_port = live_data.get("port")
    if sc_port is None or isinstance(sc_port, bool):
        raise ValueError(
            f"SAM3 endpoint {sam3_url!r} live /provenance port={sc_port!r} missing or invalid for port {sam_port}"
        )
    try:
        sc_port_int = int(sc_port)
    except Exception as exc:
        raise ValueError(f"SAM3 endpoint {sam3_url!r} live /provenance port={sc_port!r} is not an integer") from exc
    if sc_port_int != int(sam_port):
        raise ValueError(
            f"SAM3 endpoint {sam3_url!r} live /provenance port={sc_port_int} mismatches endpoint port {sam_port}"
        )

    live_gtype = str(live_data.get("gpu_type") or "").strip()
    try:
        canon_gtype = normalize_gpu_type(live_gtype)
    except ValueError as exc:
        raise ValueError(
            f"SAM3 endpoint {sam3_url!r} has disallowed or missing live gpu_type={live_gtype!r}; "
            "only RTX PRO 5000 / H200 allowed"
        ) from exc
    live_uuids = _extract_gpu_uuids(live_data)
    if not live_uuids or any(not is_valid_gpu_uuid(u) for u in live_uuids):
        raise ValueError(
            f"SAM3 endpoint {sam3_url!r} lacks valid live GPU-xxxx gpu_uuids ({live_uuids!r})"
        )
    has_sam_act, sam_act_uuids = _extract_active_uuids(live_data, label=f"SAM3 endpoint {sam3_url!r}")
    if has_sam_act and not set(sam_act_uuids).issubset(set(live_uuids)):
        raise ValueError(
            f"SAM3 endpoint {sam3_url!r} active UUIDs {sam_act_uuids!r} exceed live gpu_uuids={live_uuids!r}"
        )
    base_uuids = _extract_gpu_uuids(merged_base)
    if base_uuids and not set(live_uuids).issubset(set(base_uuids)):
        raise ValueError(
            f"SAM3 endpoint {sam3_url!r} live gpu_uuids={live_uuids!r} mismatch baseline {base_uuids!r}"
        )
    live_cluster = str(live_data.get("cluster") or "").strip().lower()
    if live_cluster not in _ALLOWED_CLUSTERS:
        raise ValueError(
            f"SAM3 endpoint {sam3_url!r} lacks verified live cluster in {sorted(_ALLOWED_CLUSTERS)} (got {live_cluster!r})"
        )
    live_nh = str(live_data.get("node_host") or "").strip()
    if (
        not live_nh
        or _FORBIDDEN_A800_RE.search(live_nh)
        or live_nh.lower() in ("localhost", "127.0.0.1", "::1", "unknown", "0.0.0.0", "::", "*")
    ):
        raise ValueError(f"SAM3 endpoint {sam3_url!r} missing or invalid node_host={live_nh!r}")
    is_local_sam = _is_local_endpoint(sam3_url)
    base_nh = str(merged_base.get("node_host") or "").strip()
    if base_nh and live_nh.lower() != base_nh.lower():
        raise ValueError(f"SAM3 endpoint {sam3_url!r} live node_host={live_nh!r} mismatches baseline {base_nh!r}")
    ep_host_rep = str(live_data.get("endpoint_host") or live_data.get("host") or "").strip().lower()
    sam_url_host = (parsed_sam.hostname or "").strip().lower()
    if ep_host_rep and ep_host_rep not in ("0.0.0.0", "::") and sam_url_host and ep_host_rep != sam_url_host:
        if not (is_local_sam and ep_host_rep in _LOCAL_ENDPOINT_HOSTS and sam_url_host in _LOCAL_ENDPOINT_HOSTS):
            raise ValueError(
                f"SAM3 endpoint {sam3_url!r} live endpoint_host={ep_host_rep!r} mismatches URL host {sam_url_host!r}"
            )
    if is_local_sam:
        local_cands: set[str] = set()
        for hn in (socket.gethostname(), socket.getfqdn()):
            h = str(hn or "").strip().lower()
            if h and h not in ("localhost", "127.0.0.1", "::1"):
                local_cands.add(h)
                local_cands.add(h.split(".", 1)[0])
        sc_short = live_nh.lower().split(".", 1)[0]
        if local_cands and live_nh.lower() not in local_cands and sc_short not in local_cands:
            raise ValueError(
                f"SAM3 endpoint {sam3_url!r} live node_host={live_nh!r} does not match local host {sorted(local_cands)!r}"
            )
    elif sam_url_host and not re.match(r"^\d+\.\d+\.\d+\.\d+$", sam_url_host):
        if live_nh.lower() != sam_url_host and live_nh.lower().split(".", 1)[0] != sam_url_host.split(".", 1)[0]:
            if not base_nh:
                raise ValueError(
                    f"SAM3 remote endpoint {sam3_url!r} live node_host={live_nh!r} mismatches URL host {sam_url_host!r}"
                )

    raw_sam_pid = live_data.get("sam3_pid")
    if raw_sam_pid is None:
        raw_sam_pid = live_data.get("pid")
    if raw_sam_pid is None:
        raw_sam_pid = live_data.get("vllm_pid")
    if isinstance(raw_sam_pid, bool) or not isinstance(raw_sam_pid, int) or raw_sam_pid <= 0:
        raise ValueError(
            f"SAM3 endpoint {sam3_url!r} live /provenance pid={raw_sam_pid!r} missing or invalid positive integer"
        )

    _, canon_cluster = validate_gpu_cluster_pairing(
        gpu_type=canon_gtype,
        cluster=live_cluster,
        node_host=live_nh,
        gpu_uuids=live_uuids,
        require_cluster=True,
        require_uuids=True,
        is_local=is_local_sam,
        scheduler_proof=(live_data.get("scheduler_proof") or ""),
        scheduler_mount_proof=(live_data.get("scheduler_mount_proof") or ""),
    )
    local_sam_active: list[str] = []
    if is_local_sam:
        local_sam_active.extend(
            _verify_local_vllm_pid_ownership(
                raw_sam_pid,
                int(sam_port),
                api_base=sam3_url,
                expected_uuids=live_uuids,
                port_socket_bound=live_data.get("vllm_port_socket_bound"),
                socket_inode=(live_data.get("vllm_socket_inode") or live_data.get("socket_inode")),
            )
        )
        sam_listen_pids = _find_local_listening_pids(int(sam_port))
        if sam_listen_pids:
            sam_tree: list[int] = []
            for lp in sam_listen_pids:
                sam_tree.extend(_collect_pid_and_descendants(lp))
            local_sam_active.extend(
                _verify_local_proc_tree_gpu_binding(
                    sam_tree,
                    expected_uuids=live_uuids,
                    endpoint_label=f"SAM3 {sam3_url!r}",
                )
            )
    if not (sam_act_uuids or local_sam_active):
        raise ValueError(
            f"SAM3 endpoint {sam3_url!r} lacks positive active GPU binding (active_tree_uuids / active_gpu_uuids)"
        )
    if not is_local_sam:
        if not _verify_remote_endpoint_attestation(
            sam3_url,
            live_data=live_data,
            inv_meta=inv_meta,
            file_meta=prof_meta,
            gpu_type=live_gtype,
            gpu_uuids=live_uuids,
            cluster=canon_cluster,
            node_host=live_nh,
            scheduler_proof=(live_data.get("scheduler_proof") or ""),
            scheduler_mount_proof=(live_data.get("scheduler_mount_proof") or ""),
        ):
            raise ValueError(
                f"Remote SAM3 endpoint {sam3_url!r} lacks authoritative scheduler/HMAC/inventory attestation"
            )
    return {
        "url": sam3_url,
        "service": live_service,
        "port": sc_port_int,
        "pid": raw_sam_pid,
        "gpu_type": live_gtype,
        "gpu_uuids": live_uuids,
        "cluster": canon_cluster,
        "node_host": live_nh,
    }


def probe_serving_endpoints(
    endpoints: Sequence[str],
    *,
    expected_model: str,
    default_profile: str,
    requested_profile: str = "",
    serving_profile_file: str = "",
    endpoint_profiles: Mapping[str, str] | None = None,
    endpoint_inventory: Mapping[str, Mapping[str, Any]] | None = None,
    timeout_s: float = 3.0,
    strict: bool = False,
) -> dict[str, Any]:
    """Probe ALL endpoints, verify model consistency, and summarize serving provenance."""
    canon_default = validate_serving_profile_name(default_profile)
    for ep_h, p_hint in (endpoint_profiles or {}).items():
        if p_hint is not None:
            validate_serving_profile_name(p_hint)
    for ep_m, meta_m in (endpoint_inventory or {}).items():
        _extract_and_validate_profile(meta_m, label=f"endpoint_inventory[{ep_m}]")
    per_endpoint: list[dict[str, Any]] = []
    for ep in endpoints:
        ep_info = probe_serving_endpoint(
            ep,
            expected_model=expected_model,
            default_profile=canon_default,
            serving_profile_file=serving_profile_file,
            endpoint_profile_hint=(endpoint_profiles or {}).get(ep, ""),
            endpoint_metadata=(endpoint_inventory or {}).get(ep),
            timeout_s=timeout_s,
        )
        if not _is_local_endpoint(ep) and (
            ep_info["serving_probe_status"] != "ok" or not ep_info.get("verified_serving_models")
        ):
            raise ValueError(
                f"Remote endpoint {ep!r} failed live /models reachability check "
                f"(status={ep_info['serving_probe_status']!r})"
            )
        if ep_info["serving_probe_status"] == "ok":
            ids = ep_info["verified_serving_models"]
            if ids and expected_model not in ids:
                raise ValueError(
                    f"Endpoint {ep!r} serves {ids}, which does not match expected model {expected_model!r}"
                )
        per_endpoint.append(ep_info)

    profiles = {p["verified_serving_profile"] for p in per_endpoint}
    if len(profiles) > 1:
        raise ValueError(
            f"Inconsistent effective serving profiles across endpoints: {sorted(profiles)}"
        )
    statuses = {p["serving_probe_status"] for p in per_endpoint}
    agg_status = "ok" if statuses == {"ok"} else ("unreachable" if statuses == {"unreachable"} else "partial")
    all_verified = bool(per_endpoint) and all(p["provenance_verified"] for p in per_endpoint)
    first = per_endpoint[0] if per_endpoint else {}
    models_union = sorted(
        {m for p in per_endpoint for m in (p.get("verified_serving_models") or []) if m}
    )
    non_empty_models = sorted(
        {str(p.get("verified_serving_model") or "") for p in per_endpoint if p.get("verified_serving_model")}
    )
    agg_model = (
        expected_model
        if expected_model in non_empty_models
        else (non_empty_models[0] if non_empty_models else "")
    )
    out: dict[str, Any] = {
        "verified_serving_model": agg_model,
        "verified_serving_models": models_union,
        "verified_serving_profile": next(iter(profiles), f"unverified:{default_profile}"),
        "provenance_verified": all_verified,
        "serving_probe_status": agg_status,
        "per_endpoint": per_endpoint,
    }
    for key in (
        "gpu_type",
        "model_path",
        "dtype",
        "tp_size",
        "max_model_len",
        "max_num_seqs",
        "gpu_memory_utilization",
        "limit_mm_images",
        "quantization",
        "kv_cache_dtype",
        "speculative_config",
        "mamba_cache_mode",
        "unsupported_vllm_flags",
        "enable_prefix_caching",
        "disable_custom_all_reduce",
        "enforce_eager",
    ):
        vals = [p[key] for p in per_endpoint if key in p]
        if vals and len(vals) != len(per_endpoint):
            raise ValueError(
                f"Inconsistent serving parameter {key!r} across endpoints: "
                f"present on {len(vals)}/{len(per_endpoint)} endpoints"
            )
        if key == "gpu_type" and vals:
            canon_vals = [normalize_gpu_type(str(v or "")) for v in vals]
            if len(set(canon_vals)) > 1:
                raise ValueError(f"Inconsistent serving parameter {key!r} across endpoints: {vals}")
            out[key] = canon_vals[0]
        else:
            if vals and len({json.dumps(v, sort_keys=True) for v in vals}) > 1:
                raise ValueError(f"Inconsistent serving parameter {key!r} across endpoints: {vals}")
            if vals:
                out[key] = vals[0]
    if len(per_endpoint) == 1 and per_endpoint:
        ep0 = per_endpoint[0]
        for epk in ("gpu_uuids", "cluster", "node_host", "vllm_pid", "vllm_socket_inode"):
            if epk in ep0 and ep0[epk] not in (None, "", []):
                out[epk] = ep0[epk]
    if strict and (not out["provenance_verified"] or out["serving_probe_status"] != "ok" or expected_model not in models_union):
        raise ValueError(
            f"Serving provenance verification failed (status={agg_status!r}, "
            f"profile={out['verified_serving_profile']!r}, models={models_union!r})"
        )
    if strict:
        req_prof = validate_serving_profile_name(requested_profile) if requested_profile else canon_default
        if not is_authorized_fallback(req_prof, out["verified_serving_profile"]):
            raise ValueError(
                f"Unauthorized serving profile fallback: requested={req_prof!r}, "
                f"effective={out['verified_serving_profile']!r}"
            )
        for ep_p in per_endpoint:
            live_meta = ep_p.pop("_live_params", None)
            if not isinstance(live_meta, Mapping):
                live_meta = {}
            verify_live_serving_params(out["verified_serving_profile"], live_meta)
    else:
        for ep_p in per_endpoint:
            ep_p.pop("_live_params", None)
    return out


def find_existing_result(
    out_dir: Path,
    task: str,
    seed: int,
    layout: int | None = None,
    *,
    run_fingerprint: str = "",
    bench: str | None = None,
) -> Path | None:
    index = build_validated_result_index(
        out_dir,
        run_fingerprint=run_fingerprint,
        bench=bench,
        quarantine_corrupt=False,
        allow_corrupt_skip=True,
    )
    key = canonical_episode_key(task, seed, layout, bench=bench)
    return index.get(key)


def _quarantine_invalid_results(
    out_dir: Path,
    task: str = "",
    seed: int = 0,
    layout: int | None = None,
    *,
    run_fingerprint: str = "",
    bench: str | None = None,
) -> None:
    """Rename corrupt/incomplete matching `result.json` files so reruns replace them cleanly."""
    build_validated_result_index(
        out_dir,
        run_fingerprint=run_fingerprint,
        bench=bench,
        quarantine_corrupt=True,
    )


def _resolve_opt_path(raw: str, *, label: str = "path") -> str:
    if not raw:
        return ""
    return str(_reject_dev_shm_path(raw, label=label))


def _resolve_executable_path(raw: str, *, label: str = "executable") -> str:
    """Validate target realpath is not under /dev/shm while preserving venv symlink path."""
    if not raw:
        return ""
    _reject_dev_shm_path(raw, label=label)
    return os.path.abspath(os.path.expanduser(raw))


def validate_allowed_exec_path(raw: str, *, label: str = "executable") -> str:
    """Enforce ``ALLOWED_EXEC_PREFIXES`` & non-SHM validation on backend roots / interpreters (P0-08)."""
    if not raw:
        return ""
    s = os.path.expanduser(str(raw).strip())
    if not s:
        return ""
    candidate = s
    if os.path.sep not in s and "/" not in s:
        found = shutil.which(s)
        if not found:
            raise ValueError(f"{label} {raw!r} could not be resolved on PATH")
        candidate = found
    real_p = str(_reject_dev_shm_path(candidate, label=label))
    abs_p = os.path.abspath(candidate)
    allowed_prefixes = tuple(
        p for pref in ALLOWED_EXEC_PREFIXES for p in (os.path.abspath(pref), os.path.realpath(pref)) if p
    )
    if not any(
        cand == pref or cand.startswith(pref + os.sep)
        for cand in (real_p, abs_p)
        for pref in allowed_prefixes
    ):
        raise ValueError(
            f"Refusing {label} outside ALLOWED_EXEC_PREFIXES: {raw!r} (resolved={real_p!r})"
        )
    return abs_p


def _sanitize_pythonpath_entries(raw_pp: str) -> str:
    if not raw_pp:
        return ""
    allowed_prefixes = tuple(
        p for pref in ALLOWED_EXEC_PREFIXES for p in (os.path.abspath(pref), os.path.realpath(pref)) if p
    )
    kept: list[str] = []
    for item in raw_pp.split(os.pathsep):
        tok = item.strip()
        if not tok:
            continue
        if is_dev_shm_path(tok):
            raise ValueError(f"Refusing shared-memory PYTHONPATH entry: {tok!r}")
        real_tok = os.path.realpath(os.path.expanduser(tok))
        abs_tok = os.path.abspath(os.path.expanduser(tok))
        if any(
            cand == pref or cand.startswith(pref + os.sep)
            for cand in (real_tok, abs_tok)
            for pref in allowed_prefixes
        ):
            kept.append(abs_tok)
    return os.pathsep.join(dict.fromkeys(kept))


def resolve_egl_device_for_uuid(gpu_uuid: str, *, fallback_idx: str = "") -> str:
    """Map a verified physical GPU UUID to its effective EGL device ID via PCI/DRM/nvidia-smi (P0-04)."""
    uid = str(gpu_uuid or "").strip()
    if not is_valid_gpu_uuid(uid):
        if fallback_idx and str(fallback_idx).strip().isdigit():
            return str(fallback_idx).strip()
        raise ValueError(f"Cannot resolve EGL device for invalid GPU UUID: {gpu_uuid!r}")

    pci_bus = ""
    mapped_idx = ""
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=index,pci.bus_id,uuid", "--format=csv,noheader"],
                text=True,
                timeout=5,
            )
            for line in out.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 3 and parts[2] == uid:
                    mapped_idx = parts[0]
                    pci_bus = parts[1].lower()
                    break
        except Exception:
            pass
        if not mapped_idx:
            try:
                inv_idx_to_uuid, _ = _query_local_gpu_inventory()
                for idx_k, uuid_v in inv_idx_to_uuid.items():
                    if uuid_v == uid:
                        mapped_idx = idx_k
                        break
            except Exception:
                pass

    # Normalize PCI domain (nvidia-smi often emits 00000000:01:00.0 vs sysfs 0000:01:00.0).
    short_pci = pci_bus[-12:] if len(pci_bus) >= 12 else pci_bus
    if short_pci:
        drm_cards: list[tuple[int, str]] = []
        sys_drm = Path("/sys/class/drm")
        if sys_drm.is_dir():
            for card in sorted(sys_drm.iterdir()):
                if not re.fullmatch(r"card\d+", card.name):
                    continue
                try:
                    dev_real = os.path.realpath(card / "device")
                except OSError:
                    continue
                bus_tail = os.path.basename(dev_real).lower()
                try:
                    drm_cards.append((int(card.name[4:]), bus_tail))
                except ValueError:
                    continue
        if drm_cards:
            # Map only when NVIDIA DRM cards exist matching PCI bus.
            matched_cards = [cidx for cidx, btail in drm_cards if btail == short_pci]
            if len(matched_cards) == 1 and len(drm_cards) == 1:
                return str(matched_cards[0])

    if mapped_idx:
        return mapped_idx
    if fallback_idx and str(fallback_idx).strip().isdigit():
        return str(fallback_idx).strip()
    raise ValueError(f"Unable to map verified GPU UUID {uid!r} to an EGL device index")


def _resolve_attestation_hmac_secret() -> str:
    env_sec = (
        os.environ.get("FLASHCUA_PROVENANCE_HMAC_SECRET", "")
        or os.environ.get("FLASHCUA_ATTESTATION_KEY", "")
    ).strip()
    if env_sec:
        return env_sec
    key_file = (
        os.environ.get("FLASHCUA_PROVENANCE_KEY_PATH", "")
        or os.environ.get("FLASHCUA_ATTESTATION_KEY_FILE", "")
    ).strip()
    if key_file:
        kp = _reject_dev_shm_path(key_file, label="attestation_key_file")
        if not kp.is_file():
            raise ValueError(f"Missing attestation key file: {kp}")
        return kp.read_text(encoding="utf-8").strip()
    return ""


def _verify_remote_endpoint_attestation(
    ep_url: str,
    *,
    live_data: Mapping[str, Any],
    inv_meta: Mapping[str, Any],
    file_meta: Mapping[str, Any],
    gpu_type: str,
    gpu_uuids: Sequence[str],
    cluster: str,
    node_host: str,
    scheduler_proof: Any,
    scheduler_mount_proof: Any,
) -> bool:
    """Require authoritative HMAC, scheduler proof, or infra inventory for remote endpoints (P0-03)."""
    parsed = urlparse(ep_url)
    ep_port = parsed.port or (443 if parsed.scheme == "https" else 80)
    canon_gpu = normalize_gpu_type(gpu_type)
    canon_uuids = sorted({str(u).strip() for u in gpu_uuids if str(u).strip()})
    if not canon_uuids or any(not is_valid_gpu_uuid(u) for u in canon_uuids):
        return False

    secret = _resolve_attestation_hmac_secret()
    sig = str(
        live_data.get("serving_attestation_hmac")
        or file_meta.get("serving_attestation_hmac")
        or inv_meta.get("serving_attestation_hmac")
        or ""
    ).strip().lower()
    if secret or sig:
        if not secret or not sig:
            return False
        signing_payload = json.dumps(
            {
                "cluster": cluster,
                "gpu_type": canon_gpu,
                "gpu_uuids": canon_uuids,
                "host": (parsed.hostname or "").strip().lower(),
                "node_host": node_host.strip().lower(),
                "port": int(ep_port),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        expected_sig = hmac.new(secret.encode("utf-8"), signing_payload, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected_sig):
            return False

    if cluster == "yinhe_dlc":
        eff_proof = scheduler_proof or scheduler_mount_proof
        if not eff_proof:
            return False
        return verify_yinhe_scheduler_proof(
            eff_proof,
            expected_node_host=node_host,
            expected_gpu_uuids=canon_uuids,
            require_remote_binding=True,
            hmac_secret=secret,
        )

    # Remote kml_5kpro: require HMAC OR authoritative non-self inventory/profile attestation binding endpoint.
    if sig:
        return True
    for src in (inv_meta, file_meta):
        if not src:
            continue
        vby = str(src.get("provenance_verified_by") or "").strip().lower()
        if vby in ("self", "unknown", "unverified"):
            continue
        src_uuids = sorted(_extract_gpu_uuids(src))
        src_nh = str(src.get("node_host") or "").strip().lower()
        src_gt = str(src.get("gpu_type") or "").strip()
        if src_uuids and src_nh == node_host.strip().lower() and src_gt:
            try:
                if normalize_gpu_type(src_gt) == canon_gpu and set(canon_uuids).issubset(set(src_uuids)):
                    return True
            except ValueError:
                continue
    return False


def build_harness_config_from_args(args: argparse.Namespace) -> HarnessConfig:
    base_cfg = HarnessConfig.from_ablation_id(
        args.ablation,
        bench=args.bench,
    )

    config_json = getattr(args, "config_json", "") or os.environ.get("FLASHCUA_CONFIG_JSON", "")
    if config_json:
        data = json.loads(config_json)
        if not isinstance(data, Mapping):
            raise ValueError("config_json must decode to a JSON object")
        base_cfg = HarnessConfig.merge_overrides(base_cfg, data)

    overrides: dict[str, Any] = {}
    if getattr(args, "r2_mode", ""):
        overrides["r2_mode"] = args.r2_mode
    if getattr(args, "thinking_mode", ""):
        overrides["thinking_mode"] = args.thinking_mode
    if getattr(args, "history_reasoning", None) is not None:
        overrides["history_reasoning"] = bool(args.history_reasoning)
    if getattr(args, "compact_prompt", None) is not None:
        overrides["compact_prompt"] = bool(args.compact_prompt)
    if getattr(args, "raw_flashcua_no_tools", None) is not None:
        overrides["raw_flashcua_no_tools"] = bool(args.raw_flashcua_no_tools)
    if getattr(args, "duplex_tail_prefill", None) is not None:
        overrides["duplex_tail_prefill"] = bool(args.duplex_tail_prefill)
    if getattr(args, "ast_lookahead", None) is not None:
        overrides["ast_lookahead"] = bool(args.ast_lookahead)
    if getattr(args, "code_as_guard", None) is not None:
        overrides["code_as_guard"] = bool(args.code_as_guard)
    if getattr(args, "tri_speed_router", None) is not None:
        overrides["tri_speed_router"] = bool(args.tri_speed_router)
    if getattr(args, "jpeg_quality", 0) > 0:
        overrides["jpeg_quality"] = int(args.jpeg_quality)
    if getattr(args, "max_tokens", 0) > 0:
        overrides["max_tokens"] = int(args.max_tokens)
    if getattr(args, "images_max", 0) > 0:
        overrides["images_max"] = int(args.images_max)
    if getattr(args, "images_low", 0) > 0:
        overrides["images_low"] = int(args.images_low)
    if getattr(args, "serving_profile", "").strip():
        overrides["serving_profile"] = validate_serving_profile_name(args.serving_profile)

    if overrides:
        base_cfg = HarnessConfig.merge_overrides(base_cfg, overrides)
    return base_cfg


def _is_safe_env_kv(key: str, val: str) -> bool:
    ku = key.upper()
    if any(ku.startswith(pref) for pref in _FORBIDDEN_ENV_PREFIXES):
        return False
    if is_forbidden_flag_or_value(key, val):
        return False
    if ku.endswith(("_DIR", "_ROOT", "_PATH", "_HOME", "_CACHE")) or ku in _CACHE_ENV_VARS:
        if is_dev_shm_path(val):
            return False
    if ku == "LD_PRELOAD":
        for entry in re.split(r"[:\s]+", str(val or "").strip()):
            if entry and is_dev_shm_path(entry):
                return False
    return True


def _configure_episode_env(
    base_env: Mapping[str, str],
    *,
    gpu: str,
    cuda_visible_devices: str = "",
    egl_device: str = "",
    api_base: str,
    model: str,
    sam3_url: str,
    hexashell_root: str,
) -> dict[str, str]:
    """Build a strict allowlisted child environment with zero forbidden flags or /dev/shm paths."""
    env: dict[str, str] = {}
    for k, v in base_env.items():
        if k in _ALLOWED_ENV_EXACT and _is_safe_env_kv(k, v):
            if k == "PYTHONPATH":
                cleaned_pp = _sanitize_pythonpath_entries(v)
                if cleaned_pp:
                    env[k] = cleaned_pp
            else:
                env[k] = v

    eff_cuda = cuda_visible_devices or gpu
    eff_egl = str(egl_device or "").strip()
    if not eff_egl:
        if is_valid_gpu_uuid(eff_cuda):
            eff_egl = resolve_egl_device_for_uuid(eff_cuda, fallback_idx=gpu)
        else:
            eff_egl = str(gpu)

    env["no_proxy"] = DEFAULT_NO_PROXY
    env["NO_PROXY"] = DEFAULT_NO_PROXY
    env["CUDA_VISIBLE_DEVICES"] = eff_cuda
    env["MUJOCO_EGL_DEVICE_ID"] = eff_egl
    env["HEXASHELL_EGL_DEVICE"] = eff_egl
    env["HEXASHELL_API_BASE"] = api_base
    env["HEXASHELL_MODEL"] = model
    env["HEXASHELL_SAM3_URL"] = sam3_url
    env.setdefault("OPENAI_API_KEY", "dummy")
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("TRANSFORMERS_OFFLINE", "1")
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")

    var_tmp = str(_reject_dev_shm_path("/var/tmp", label="/var/tmp"))
    cache_root = str(_reject_dev_shm_path("/var/tmp/flashcua_cache", label="cache_root"))
    for var in _CACHE_ENV_VARS:
        val = env.get(var, "")
        subdir = _CACHE_SUBDIRS.get(var)
        default_target = f"{cache_root}/{subdir}" if subdir else var_tmp
        if val:
            if is_dev_shm_path(val):
                env[var] = default_target
        else:
            env[var] = default_target
        _reject_dev_shm_path(env[var], label=var)

    if hexashell_root:
        validated_root = validate_allowed_exec_path(hexashell_root, label="hexashell_root")
        pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{validated_root}:{pp}".rstrip(":") if pp else validated_root
    return env


def _verify_runtime_endpoints_and_sam3(
    *,
    gpus: Sequence[str],
    endpoints: Sequence[str],
    sam3_urls: Sequence[str],
    expected_model: str,
    default_profile: str,
    endpoints_file: str = "",
    serving_profile_file: str = "",
    extra_strings: Sequence[str] = (),
) -> tuple[dict[str, str], dict[str, Any]]:
    """Run unified A800/GPU-pairing check plus strict live serving & SAM3 provenance probes."""
    endpoints_str = ",".join(endpoints)
    _, endpoint_gpu_types, endpoint_profiles = load_endpoints_with_metadata(
        endpoints_str,
        endpoints_file,
    )
    _, endpoint_inventory = load_endpoint_inventory(endpoints_str, endpoints_file)
    selected_uuids = validate_no_a800_hardware(
        gpus,
        endpoints=endpoints,
        endpoint_gpu_types=endpoint_gpu_types,
        endpoint_inventory=endpoint_inventory,
        serving_profile_file=serving_profile_file,
        expected_model=expected_model,
        sam3_url=sam3_urls[0] if sam3_urls else "",
        extra_strings=[*extra_strings, *sam3_urls[1:]],
        check_nvidia_smi=True,
    )
    for extra_surl in sam3_urls[1:]:
        validate_no_a800_hardware(
            gpus,
            endpoints=(),
            endpoint_gpu_types=endpoint_gpu_types,
            endpoint_inventory=endpoint_inventory,
            serving_profile_file=serving_profile_file,
            expected_model=expected_model,
            sam3_url=extra_surl,
            check_nvidia_smi=True,
        )
    serving_probe = probe_serving_endpoints(
        endpoints,
        expected_model=expected_model,
        default_profile=default_profile,
        requested_profile=default_profile,
        serving_profile_file=serving_profile_file,
        endpoint_profiles=endpoint_profiles,
        endpoint_inventory=endpoint_inventory,
        strict=True,
    )
    sam3_probes: dict[str, dict[str, Any]] = {}
    for surl in sam3_urls:
        sam3_probes[surl] = probe_sam3_endpoint(
            surl,
            endpoint_metadata=endpoint_inventory.get(surl),
            serving_profile_file=serving_profile_file,
        )
    serving_probe["sam3_probes"] = sam3_probes
    return selected_uuids, serving_probe


_PROTECTED_SIM_ENV_KEYS: frozenset[str] = frozenset({
    "CUDA_VISIBLE_DEVICES",
    "CUDA_DEVICE_ORDER",
    "LD_PRELOAD",
    "LD_LIBRARY_PATH",
    "PATH",
    "PYTHONPATH",
    "MUJOCO_EGL_DEVICE_ID",
    "HEXASHELL_EGL_DEVICE",
    "HEXASHELL_API_BASE",
    "HEXASHELL_MODEL",
    "HEXASHELL_SAM3_URL",
    "OPENAI_API_KEY",
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "PYTHONHOME",
    "VIRTUAL_ENV",
    "CONDA_PREFIX",
    *_PROCESS_SHM_ENV_VARS,
})
_SIM_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SIM_ENV_SHELL_META_RE = re.compile(r"(?:\$\(|`|;|&&|\|\|)")


def _parse_sim_env_assignments(sim_env_file: str) -> dict[str, str]:
    """Validate `--sim-env-file` path/lines strictly and return validated ``{key: val}`` pairs."""
    if not sim_env_file:
        return {}
    p = _reject_dev_shm_path(sim_env_file, label="sim_env_file")
    if not p.is_file():
        raise ValueError(f"--sim-env-file does not exist or is not a regular file: {p}")
    content = p.read_text(encoding="utf-8", errors="replace")
    joined = re.sub(r"\\\r?\n\s*", " ", content)
    assignments: dict[str, str] = {}
    for lineno, raw_line in enumerate(joined.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if _SIM_ENV_SHELL_META_RE.search(line):
            raise ValueError(
                f"Unsafe shell metacharacter in --sim-env-file {p}:{lineno}: {line!r}"
            )
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            raise ValueError(
                f"Unsupported non-assignment statement in --sim-env-file {p}:{lineno}: {raw_line.strip()!r}"
            )
        key, raw_val = line.split("=", 1)
        key = key.strip()
        if not _SIM_ENV_KEY_RE.match(key):
            raise ValueError(f"Invalid env identifier {key!r} in --sim-env-file {p}:{lineno}")
        parsed_vals: list[str] = []
        try:
            parsed_vals = shlex.split(raw_val.strip(), comments=True)
        except ValueError as exc:
            raise ValueError(
                f"Malformed quoting in --sim-env-file {p}:{lineno} for {key!r}: {exc}"
            ) from exc
        if len(parsed_vals) > 1:
            raise ValueError(
                f"Extra tokens after env assignment {key!r} in --sim-env-file {p}:{lineno}"
            )
        val = parsed_vals[0] if parsed_vals else ""
        if key.upper() in _PROTECTED_SIM_ENV_KEYS or key in _PROTECTED_SIM_ENV_KEYS:
            raise ValueError(
                f"--sim-env-file {p}:{lineno} cannot override protected env var {key!r}"
            )
        kv_str = f"{key}={val}"
        validate_no_forbidden_flags([kv_str])
        if not _is_safe_env_kv(key, val) or contains_forbidden_mode_text(kv_str, include_script_rules=True):
            raise ValueError(
                f"--sim-env-file {p}:{lineno} contains forbidden or /dev/shm assignment for {key!r}"
            )
        assignments[key] = val
    return assignments


def _materialize_validated_sim_env(sim_env_file: str, out_dir: Path) -> str:
    """Materialize validated sim_env assignments into an immutable 0o400 private file inside out_dir (P1-04)."""
    if not sim_env_file:
        return ""
    assignments = _parse_sim_env_assignments(sim_env_file)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = ensure_contained_path(
        out_dir,
        f".flashcua_sim_env_{os.getpid()}_{threading.get_ident()}.env",
        label="materialized_sim_env",
    )
    if target.exists():
        try:
            os.chmod(target, 0o600)
        except OSError:
            pass
        target.unlink()
    lines = [f"{k}={shlex.quote(assignments[k])}\n" for k in sorted(assignments)]
    fd = os.open(os.fspath(target), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.write(fd, "".join(lines).encode("utf-8"))
    finally:
        os.close(fd)
    os.chmod(target, 0o400)
    return str(target)


def _validate_sim_env_file(sim_env_file: str) -> str:
    """Validate `--sim-env-file` path and every assignment line against policy/SHM/overrides."""
    if not sim_env_file:
        return ""
    p = _reject_dev_shm_path(sim_env_file, label="sim_env_file")
    _parse_sim_env_assignments(str(p))
    return str(p)


def _terminate_child_descendants(parent_pid: int) -> None:
    """Terminate all child/descendant processes of ``parent_pid`` without killing ``parent_pid``."""
    desc = [p for p in _collect_pid_and_descendants(parent_pid) if p != parent_pid and p > 1]
    for cpid in desc:
        try:
            os.kill(cpid, signal.SIGTERM)
        except OSError:
            pass
    if desc:
        time.sleep(0.5)
    for cpid in desc:
        try:
            os.kill(cpid, signal.SIGKILL)
        except OSError:
            pass


def _build_expected_provenance(
    serving_probe: Mapping[str, Any],
    *,
    ep_url: str = "",
    sam3_url: str = "",
) -> dict[str, Any]:
    ep_meta: Mapping[str, Any] = serving_probe
    per_ep = serving_probe.get("per_endpoint")
    if isinstance(per_ep, list):
        if ep_url:
            matched_ep = next((p for p in per_ep if isinstance(p, Mapping) and p.get("url") == ep_url), None)
            if matched_ep is None:
                raise ValueError(
                    f"Cannot build expected provenance: endpoint {ep_url!r} missing from serving_probe['per_endpoint']"
                )
            ep_meta = matched_ep
        elif len(per_ep) == 1 and isinstance(per_ep[0], Mapping):
            ep_meta = per_ep[0]
        else:
            raise ValueError(
                "Cannot build expected provenance across multiple endpoints without explicit ep_url"
            )

    def _pick(key: str, default: Any = None) -> Any:
        v = ep_meta.get(key)
        if v not in (None, "", []):
            return v
        return serving_probe.get(key, default)

    v_model = str(_pick("verified_serving_model", "") or "").strip()
    v_prof = str(_pick("verified_serving_profile", "") or "").strip()
    g_type = str(_pick("gpu_type", "") or "").strip()
    g_uuids = list(_pick("gpu_uuids", []) or [])
    cluster = str(_pick("cluster", "") or "").strip().lower()
    node_host = str(_pick("node_host", "") or "").strip()
    vllm_pid = _pick("vllm_pid")
    if (
        not v_model
        or not v_prof
        or not g_type
        or not g_uuids
        or any(not is_valid_gpu_uuid(u) for u in g_uuids)
        or cluster not in _ALLOWED_CLUSTERS
        or not node_host
        or isinstance(vllm_pid, bool)
        or not isinstance(vllm_pid, int)
        or vllm_pid <= 0
    ):
        raise ValueError(
            "Cannot build expected provenance without verified model, profile, gpu_type, gpu_uuids, "
            f"cluster, node_host, and positive vllm_pid (got model={v_model!r}, profile={v_prof!r}, "
            f"gpu_type={g_type!r}, uuids={g_uuids!r}, cluster={cluster!r}, node_host={node_host!r}, pid={vllm_pid!r})"
        )

    sam3_map = serving_probe.get("sam3_probes") if isinstance(serving_probe.get("sam3_probes"), Mapping) else {}
    sam3_info = sam3_map.get(sam3_url, {}) if isinstance(sam3_map, Mapping) else {}
    sam3_uuids: list[str] = []
    sam3_cluster = ""
    sam3_pid: Any = None
    if sam3_url:
        if not isinstance(sam3_info, Mapping):
            raise ValueError(f"Missing SAM3 provenance for {sam3_url!r}")
        sam3_uuids = list(sam3_info.get("gpu_uuids") or [])
        sam3_cluster = str(sam3_info.get("cluster") or "").strip().lower()
        sam3_pid = sam3_info.get("pid")
        if (
            not sam3_uuids
            or any(not is_valid_gpu_uuid(u) for u in sam3_uuids)
            or sam3_cluster not in _ALLOWED_CLUSTERS
            or isinstance(sam3_pid, bool)
            or not isinstance(sam3_pid, int)
            or sam3_pid <= 0
        ):
            raise ValueError(
                f"Incomplete SAM3 provenance for {sam3_url!r}: uuids={sam3_uuids!r}, "
                f"cluster={sam3_cluster!r}, pid={sam3_pid!r}"
            )
    return {
        "ep_url": ep_url,
        "verified_serving_model": v_model,
        "verified_serving_profile": v_prof,
        "gpu_type": g_type,
        "gpu_uuids": g_uuids,
        "cluster": cluster,
        "node_host": node_host,
        "vllm_pid": vllm_pid,
        "dtype": _pick("dtype"),
        "tp_size": _pick("tp_size"),
        "sam3_url": sam3_url,
        "sam3_gpu_uuids": sam3_uuids,
        "sam3_cluster": sam3_cluster,
        "sam3_pid": sam3_pid,
    }


def _assert_expected_provenance_matches(
    child_probe: Mapping[str, Any],
    expected_prov: Mapping[str, Any],
    *,
    ep_url: str = "",
    sam3_url: str = "",
) -> None:
    if not expected_prov:
        return
    if not child_probe.get("provenance_verified"):
        raise ValueError(
            f"Worker live provenance verification failed: {child_probe.get('verified_serving_profile')!r}"
        )
    got_view: dict[str, Any] = dict(child_probe)
    per_ep = child_probe.get("per_endpoint")
    target_url = ep_url or str(expected_prov.get("ep_url") or "")
    if isinstance(per_ep, list):
        ep_entry: Mapping[str, Any] | None = None
        if target_url:
            ep_entry = next((p for p in per_ep if isinstance(p, Mapping) and p.get("url") == target_url), None)
        elif len(per_ep) == 1 and isinstance(per_ep[0], Mapping):
            ep_entry = per_ep[0]
        if ep_entry is None:
            raise ValueError(
                f"Worker provenance missing endpoint {target_url!r} in per_endpoint"
            )
        for k, v in ep_entry.items():
            if v not in (None, "", []):
                got_view[k] = v

    for k in ("verified_serving_model", "verified_serving_profile", "cluster", "node_host"):
        exp_v = expected_prov.get(k)
        if not exp_v:
            raise ValueError(f"Expected provenance missing mandatory field {k!r}")
        got_v = got_view.get(k)
        if str(got_v or "").strip().lower() != str(exp_v).strip().lower():
            raise ValueError(
                f"Worker provenance mismatch for {k!r}: parent={exp_v!r} != worker={got_v!r}"
            )
    exp_gtype = expected_prov.get("gpu_type")
    if not exp_gtype:
        raise ValueError("Expected provenance missing mandatory field 'gpu_type'")
    got_gtype = str(got_view.get("gpu_type") or "")
    if normalize_gpu_type(got_gtype) != normalize_gpu_type(str(exp_gtype)):
        raise ValueError(
            f"Worker provenance mismatch for 'gpu_type': parent={exp_gtype!r} != worker={got_gtype!r}"
        )
    exp_uuids = list(expected_prov.get("gpu_uuids") or [])
    if not exp_uuids:
        raise ValueError("Expected provenance missing mandatory field 'gpu_uuids'")
    got_uuids = list(got_view.get("gpu_uuids") or [])
    if set(got_uuids) != set(exp_uuids):
        raise ValueError(
            f"Worker provenance mismatch for 'gpu_uuids': parent={exp_uuids!r} != worker={got_uuids!r}"
        )
    exp_pid = expected_prov.get("vllm_pid")
    if isinstance(exp_pid, bool) or not isinstance(exp_pid, int) or exp_pid <= 0:
        raise ValueError(f"Expected provenance missing valid 'vllm_pid': {exp_pid!r}")
    if got_view.get("vllm_pid") != exp_pid:
        raise ValueError(
            f"Worker provenance mismatch for 'vllm_pid': parent={exp_pid!r} != worker={got_view.get('vllm_pid')!r}"
        )
    for k in ("dtype", "tp_size"):
        exp_v = expected_prov.get(k)
        if exp_v is not None and got_view.get(k) != exp_v:
            raise ValueError(
                f"Worker provenance mismatch for {k!r}: parent={exp_v!r} != worker={got_view.get(k)!r}"
            )
    if sam3_url:
        sam3_map = child_probe.get("sam3_probes") if isinstance(child_probe.get("sam3_probes"), Mapping) else {}
        got_sam = sam3_map.get(sam3_url, {}) if isinstance(sam3_map, Mapping) else {}
        exp_sam_uuids = list(expected_prov.get("sam3_gpu_uuids") or [])
        if not exp_sam_uuids or set(got_sam.get("gpu_uuids") or []) != set(exp_sam_uuids):
            raise ValueError(
                f"Worker SAM3 gpu_uuids mismatch: parent={exp_sam_uuids!r} != worker={got_sam.get('gpu_uuids')!r}"
            )
        exp_sam_cl = expected_prov.get("sam3_cluster")
        if not exp_sam_cl or str(got_sam.get("cluster") or "").lower() != str(exp_sam_cl).lower():
            raise ValueError(
                f"Worker SAM3 cluster mismatch: parent={exp_sam_cl!r} != worker={got_sam.get('cluster')!r}"
            )
        exp_sam_pid = expected_prov.get("sam3_pid")
        if exp_sam_pid is None or got_sam.get("pid") != exp_sam_pid:
            raise ValueError(
                f"Worker SAM3 pid mismatch: parent={exp_sam_pid!r} != worker={got_sam.get('pid')!r}"
            )


def _validate_and_stamp_episode_result(
    out_dir: Path,
    *,
    task: str,
    seed: int,
    layout: int | None,
    bench: str,
    run_fingerprint: str,
    verified_serving_model: str,
    verified_serving_profile: str,
    pre_existing_mtimes: Mapping[Path, int],
) -> Path | None:
    """Validate newly written `result.json` via strict extractor and persist `run_meta.json`."""
    seed_int = _coerce_int_strict(seed, field="seed")
    layout_int = normalize_layout(layout, bench=bench)
    for cand in reversed(discover_result_files(out_dir)):
        c_res = _reject_dev_shm_path(cand, label="result.json")
        prev_ns = pre_existing_mtimes.get(c_res)
        if prev_ns is not None and cand.stat().st_mtime_ns == prev_ns:
            continue
        try:
            d = json.loads(c_res.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(d, Mapping) or str(d.get("task", "")) != str(task):
            continue
        try:
            if _coerce_int_strict(d.get("seed"), field="seed") != seed_int:
                continue
        except ValueError:
            continue
        explicit_res_bench = str(d.get("bench") or "").strip()
        if explicit_res_bench and explicit_res_bench.lower() != bench.strip().lower():
            continue
        rec = _extract_episode_record(
            c_res,
            default_bench=bench,
            require_telemetry=True,
        )
        if str(rec.get("bench") or "").strip().lower() != bench.strip().lower():
            continue
        if rec.get("layout") != layout_int:
            continue
        meta_payload = json.dumps(
            {
                "run_fingerprint": run_fingerprint,
                "bench": bench,
                "verified_serving_model": verified_serving_model,
                "verified_serving_profile": verified_serving_profile,
            }
        ) + "\n"
        meta_target = _reject_dev_shm_path(c_res.parent / "run_meta.json", label="run_meta.json")
        meta_target.write_text(meta_payload, encoding="utf-8")
        return c_res
    return None


def run_single_hexashell_episode(
    *,
    cfg: HarnessConfig,
    ablation_id: str,
    task: str,
    seed: int,
    layout: int | None = None,
    out_dir: Path,
    api_base: str,
    model: str,
    max_turns: int,
    budget_s: float,
    sim_python: str = "",
    sim_env_file: str = "",
    egl_device: str = "0",
    hexashell_root: str = "",
    robodojo_root: str = "",
    policy_python: str = "",
    sam3_url: str = "",
    sam3_port_base: int = 18300,
    endpoints_file: str = "",
    serving_profile_file: str = "",
) -> int:
    """Lock `/dev/shm` RO, verify serving/SAM3/socket-fd ownership, run, and validate `result.json`."""
    sys.dont_write_bytecode = True
    _sanitize_process_shm_env_early()
    real_out_dir = _reject_dev_shm_path(out_dir, label="out_dir")
    if hexashell_root:
        hexashell_root = validate_allowed_exec_path(hexashell_root, label="hexashell_root")
    if robodojo_root:
        robodojo_root = validate_allowed_exec_path(robodojo_root, label="robodojo_root")
    if policy_python:
        policy_python = validate_allowed_exec_path(policy_python, label="policy_python")
    if sim_python:
        sim_python = validate_allowed_exec_path(sim_python, label="sim_python")
    if not verify_kernel_shm_readonly()[0]:
        enforce_kernel_shm_readonly_in_process(
            cache_root=_reject_dev_shm_path("/var/tmp/flashcua_shm_iso", label="shm_cache_root")
        )
    if sim_env_file:
        sim_env_file = _validate_sim_env_file(sim_env_file)
    eff_sam3 = (
        sam3_url.strip()
        or os.environ.get("HEXASHELL_SAM3_URL", "").strip()
        or f"http://127.0.0.1:{int(sam3_port_base) + int(egl_device)}"
    )
    selected_uuids, serving_probe = _verify_runtime_endpoints_and_sam3(
        gpus=[egl_device],
        endpoints=[api_base],
        sam3_urls=[eff_sam3],
        expected_model=model,
        default_profile=cfg.serving_profile,
        endpoints_file=endpoints_file,
        serving_profile_file=serving_profile_file,
        extra_strings=[model, hexashell_root],
    )
    pre_existing_mtimes = {
        _reject_dev_shm_path(p, label="result.json"): p.stat().st_mtime_ns
        for p in discover_result_files(real_out_dir)
    }
    rc = _run_single_episode_after_verified(
        cfg=cfg,
        ablation_id=ablation_id,
        task=task,
        seed=seed,
        layout=layout,
        out_dir=real_out_dir,
        api_base=api_base,
        model=model,
        max_turns=max_turns,
        budget_s=budget_s,
        sim_python=sim_python,
        sim_env_file=sim_env_file,
        egl_device=egl_device,
        hexashell_root=hexashell_root,
        robodojo_root=robodojo_root,
        policy_python=policy_python,
        eff_sam3=eff_sam3,
        selected_uuids=selected_uuids,
    )
    if rc == 0:
        run_fp = compute_run_fingerprint(
            cfg,
            ablation=ablation_id,
            model=model,
            max_turns=max_turns,
            budget_s=budget_s,
            verified_serving_profile=serving_probe["verified_serving_profile"],
            serving_params=serving_probe,
            hexashell_root=hexashell_root,
            robodojo_root=robodojo_root,
            policy_python=policy_python,
            sim_python=sim_python,
            sim_env_file=sim_env_file,
            sam3_url=eff_sam3,
            sam3_port_base=int(sam3_port_base),
        )
        res_p = _validate_and_stamp_episode_result(
            real_out_dir,
            task=task,
            seed=seed,
            layout=layout,
            bench=cfg.bench,
            run_fingerprint=run_fp,
            verified_serving_model=str(serving_probe.get("verified_serving_model") or ""),
            verified_serving_profile=str(serving_probe.get("verified_serving_profile") or ""),
            pre_existing_mtimes=pre_existing_mtimes,
        )
        if res_p is None:
            raise RuntimeError(
                f"Single-episode run did not produce a valid result.json matching ({task}, {seed}, {layout}) in {real_out_dir}"
            )
    return rc


def _run_robodojo_xpl_policy_server_main(argv: Sequence[str] | None = None) -> int:
    """CPU-only XPolicyLab WebSocket server entrypoint hooking HexaShell Episode in memory."""
    sys.dont_write_bytecode = True
    _sanitize_process_shm_env_early()
    ablation_id = os.environ.get("FLASHCUA_ABLATION", "A7").strip() or "A7"
    cfg_raw = os.environ.get("FLASHCUA_CONFIG_JSON", "").strip()
    cfg = HarnessConfig.from_ablation_id(ablation_id, bench="robodojo")
    if cfg_raw:
        cfg_data = json.loads(cfg_raw)
        if not isinstance(cfg_data, Mapping):
            raise ValueError("FLASHCUA_CONFIG_JSON must decode to a JSON object")
        cfg = HarnessConfig.merge_overrides(cfg, cfg_data)

    raw_hex_root = os.environ.get("HEXASHELL_ROOT", "").strip()
    raw_rd_root = os.environ.get("ROBODOJO_ROOT", "").strip()
    if not raw_rd_root:
        raise ValueError("ROBODOJO_ROOT is required for XPolicyLab policy server")
    rd_root = Path(validate_allowed_exec_path(raw_rd_root, label="robodojo_root"))
    xpl_root = rd_root / "XPolicyLab"
    setup_script = xpl_root / "setup_policy_server.py"
    if not setup_script.is_file():
        raise FileNotFoundError(f"Missing XPolicyLab setup_policy_server.py at {setup_script}")

    repo_root = str(Path(__file__).resolve().parents[1])
    add_paths = [repo_root, str(xpl_root), str(rd_root)]
    if raw_hex_root:
        hex_root = Path(validate_allowed_exec_path(raw_hex_root, label="hexashell_root"))
        add_paths.append(str(hex_root))
    for p in reversed(add_paths):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)

    import runpy
    import types
    from .adapters.hexashell_hook import install_harness_hooks

    with install_harness_hooks(cfg, ablation_id=ablation_id):
        import XPolicyLab  # noqa: F401
        from XPolicyLab.model_template import ModelTemplate
        from hexashell.xpl.adapter import PolicyHost

        pkg_policy = sys.modules.get("XPolicyLab.policy")
        if pkg_policy is None:
            pkg_policy = types.ModuleType("XPolicyLab.policy")
            pkg_policy.__path__ = [str(xpl_root / "policy")]
            sys.modules["XPolicyLab.policy"] = pkg_policy

        pkg_hs = types.ModuleType("XPolicyLab.policy.HexaShell")
        hs_dir = xpl_root / "policy" / "HexaShell"
        pkg_hs.__path__ = [str(hs_dir)] if hs_dir.is_dir() else [str(xpl_root / "policy")]
        sys.modules["XPolicyLab.policy.HexaShell"] = pkg_hs

        mod = types.ModuleType("XPolicyLab.policy.HexaShell.model")

        class Model(ModelTemplate):
            def __init__(self, deploy_cfg: Any):
                super().__init__()
                self.host = PolicyHost(dict(deploy_cfg))
                self.model = self.host

            def reset(self) -> Any:
                return self.host.reset()

            def update_obs(self, obs: Any) -> Any:
                return self.host.update_obs(obs)

            def get_action(self) -> Any:
                return self.host.get_action()

            def on_trial_end(self, result: Any = None) -> Any:
                return self.host.on_trial_end(result)

            def update_obs_batch(self, obs_list: Any) -> Any:
                raise NotImplementedError("HexaShell drives one environment per policy server (eval_batch: false)")

            def get_action_batch(self, env_idx_list: Any = None) -> Any:
                raise NotImplementedError("HexaShell drives one environment per policy server (eval_batch: false)")

        mod.Model = Model
        sys.modules["XPolicyLab.policy.HexaShell.model"] = mod

        cli_args = list(argv) if argv is not None else list(sys.argv[1:])
        sys.argv = [str(setup_script), *cli_args]
        runpy.run_path(str(setup_script), run_name="__main__")
    return 0


def _terminate_proc_group(proc: subprocess.Popen[Any] | None, *, wait_s: float = 3.0) -> None:
    if proc is None:
        return
    try:
        pgid = os.getpgid(proc.pid)
    except Exception:
        pgid = proc.pid
    if proc.poll() is None:
        try:
            os.killpg(pgid, signal.SIGTERM)
        except Exception:
            try:
                proc.terminate()
            except Exception:
                pass
        try:
            proc.wait(timeout=wait_s)
        except Exception:
            pass
    if pgid:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except Exception:
            pass


def _episode_watchdog_timeout_s(budget_s: float) -> float:
    eff = float(budget_s) if (budget_s is not None and float(budget_s) > 0.0) else 600.0
    return max(300.0, eff + 300.0)


def _run_robodojo_episode(
    *,
    cfg: HarnessConfig,
    ablation_id: str,
    task: str,
    seed: int,
    layout: int | None,
    real_out_dir: Path,
    api_base: str,
    model: str,
    max_turns: int,
    budget_s: float,
    validated_sim_py: str,
    sim_env_file: str,
    egl_device: str,
    eff_egl: str,
    verified_uuid: str,
    real_root: str,
    robodojo_root: str,
    policy_python: str,
    eff_sam3: str,
    hard_timeout_s: float | None = None,
) -> int:
    """Launch CPU XPolicyLab server + Isaac Sim eval_client for a single RoboDojo episode."""
    eff_rd_root = robodojo_root or os.environ.get("ROBODOJO_ROOT", "").strip()
    if not eff_rd_root:
        raise ValueError("--robodojo-root (or ROBODOJO_ROOT) is required when bench == 'robodojo'")
    real_rd_root = validate_allowed_exec_path(eff_rd_root, label="robodojo_root")
    rd_path = Path(real_rd_root)
    setup_server_py = rd_path / "XPolicyLab" / "setup_policy_server.py"
    eval_client_py = rd_path / "src" / "eval_client" / "main.py"
    if not setup_server_py.is_file():
        raise FileNotFoundError(f"RoboDojo XPolicyLab server script not found: {setup_server_py}")
    if not eval_client_py.is_file():
        raise FileNotFoundError(f"RoboDojo eval_client script not found: {eval_client_py}")

    eff_pol_raw = policy_python or os.environ.get("POLICY_PY", "").strip() or sys.executable
    eff_pol_py = validate_allowed_exec_path(eff_pol_raw, label="policy_python")
    eff_sim_py = validated_sim_py or sys.executable

    sim_env_assignments = _parse_sim_env_assignments(sim_env_file) if sim_env_file else {}

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s_sock:
        s_sock.bind(("127.0.0.1", 0))
        ws_port = int(s_sock.getsockname()[1])

    layout_val = 0 if layout is None else int(layout)
    slug = safe_task_slug(task)
    isaac_cache_root = _reject_dev_shm_path(
        f"/var/tmp/flashcua_isaac_cache/{slug}_s{seed}_l{layout_val}_g{egl_device}_p{os.getpid()}",
        label="isaac_cache_root",
    )
    kit_tok = isaac_cache_root / "kit_tokens"
    for sub in ("tmp", "xdg", "omni", "warp", "cuda", "shaders"):
        (isaac_cache_root / sub).mkdir(parents=True, exist_ok=True)
    for sub in ("cache", "data", "logs"):
        (kit_tok / sub).mkdir(parents=True, exist_ok=True)

    eff_max_turns = int(max_turns if max_turns > 0 else 80)
    eff_budget_s = float(budget_s if budget_s > 0 else 900.0)
    eff_reasoning = "low" if cfg.thinking_mode in ("off", "low", "adaptive_turn1") else "medium"
    deploy_cfg: dict[str, Any] = {
        "policy_name": "HexaShell",
        "protocol": "ws",
        "host": "127.0.0.1",
        "port": ws_port,
        "bench_name": "RoboDojo",
        "task_name": task,
        "ckpt_name": "no-checkpoint",
        "env_cfg_type": "arx_x5",
        "seed": int(seed),
        "action_type": "joint",
        "gpu_id": str(egl_device),
        "eval_batch": False,
        "api": "openai",
        "api_base": api_base,
        "api_key_file": "",
        "ca_file": "",
        "model": model,
        "reasoning_effort": eff_reasoning,
        "thinking_display": "summarized",
        "max_tokens": int(cfg.max_tokens),
        "stream": True,
        "history_reasoning": bool(cfg.history_reasoning),
        "skills": False,
        "ladder": False,
        "two_hands": bool(cfg.dual_arm),
        "max_turns": eff_max_turns,
        "budget_s": eff_budget_s,
        "nudges": 3,
        "images_max": int(cfg.images_max),
        "images_low": int(cfg.images_low),
        "images_bytes_max": 10_000_000,
        "jpeg_quality": int(cfg.jpeg_quality),
        "sam3_url": eff_sam3,
        "poll_s": 20.0,
        "wrap_up_s": 30.0,
        "result_dir": str(real_out_dir),
    }
    deploy_yml = ensure_contained_path(
        real_out_dir,
        f".flashcua_deploy_s{seed}_l{layout_val}.yml",
        label="deploy_yml",
    )
    deploy_yml.write_text(json.dumps(deploy_cfg, indent=2) + "\n", encoding="utf-8")

    repo_root = str(Path(__file__).resolve().parents[1])
    xpl_dir = str(rd_path / "XPolicyLab")

    server_env = dict(os.environ)
    server_env["CUDA_VISIBLE_DEVICES"] = ""
    server_env["FLASHCUA_ABLATION"] = ablation_id
    server_env["FLASHCUA_CONFIG_JSON"] = json.dumps(cfg.to_dict())
    server_env["ROBODOJO_ROOT"] = real_rd_root
    if real_root:
        server_env["HEXASHELL_ROOT"] = real_root
    server_env["HEXASHELL_RESULT_DIR"] = str(real_out_dir)
    server_env["HEXASHELL_API_BASE"] = api_base
    server_env["HEXASHELL_MODEL"] = model
    server_env["HEXASHELL_SAM3_URL"] = eff_sam3
    server_env["HEXASHELL_SKILLS"] = "0"
    server_env["HEXASHELL_LADDER"] = "0"
    server_env["HEXASHELL_HISTORY_REASONING"] = "1" if cfg.history_reasoning else "0"
    server_env["HEXASHELL_REASONING_EFFORT"] = eff_reasoning
    server_env["HEXASHELL_MAX_TURNS"] = str(eff_max_turns)
    server_env["HEXASHELL_BUDGET_S"] = str(eff_budget_s)
    server_env["PYTHONDONTWRITEBYTECODE"] = "1"
    server_env["PYTHONNOUSERSITE"] = "1"
    server_env["PYTHONUNBUFFERED"] = "1"
    server_pp = [repo_root, xpl_dir, real_rd_root]
    if real_root:
        server_pp.append(real_root)
    if server_env.get("PYTHONPATH"):
        server_pp.append(server_env["PYTHONPATH"])
    server_env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(server_pp))

    server_cmd = [
        eff_pol_py,
        "-B",
        "-u",
        "-c",
        "import sys; from flashcua_rua.eval_runner import _run_robodojo_xpl_policy_server_main; raise SystemExit(_run_robodojo_xpl_policy_server_main())",
        "--config_path",
        str(deploy_yml),
        "--overrides",
        f"port={ws_port}",
        "host=127.0.0.1",
        "bench_name=RoboDojo",
        f"task_name={task}",
        "ckpt_name=no-checkpoint",
        "env_cfg_type=arx_x5",
        f"seed={seed}",
        "policy_name=HexaShell",
        "action_type=joint",
        f"gpu_id={egl_device}",
        f"result_dir={real_out_dir}",
    ]

    client_env = dict(os.environ)
    for k, v in sim_env_assignments.items():
        if _is_safe_env_kv(k, v):
            client_env[k] = v
    client_env["CUDA_VISIBLE_DEVICES"] = verified_uuid or str(egl_device)
    client_env["MUJOCO_EGL_DEVICE_ID"] = eff_egl
    client_env["HEXASHELL_EGL_DEVICE"] = eff_egl
    client_env["ROBODOJO_LAYOUT_IDS"] = str(layout_val)
    client_env["ROBODOJO_ROOT"] = real_rd_root
    client_env["HEXASHELL_RESULT_DIR"] = str(real_out_dir)
    client_env["ACCEPT_EULA"] = "Y"
    client_env["OMNI_KIT_ACCEPT_EULA"] = "YES"
    client_env["PRIVACY_CONSENT"] = "N"
    client_env["PYTHONNOUSERSITE"] = "1"
    client_env["PYTHONDONTWRITEBYTECODE"] = "1"
    client_env["PYTHONUNBUFFERED"] = "1"
    client_env["ROBODOJO_BASE_CACHE_ROOT"] = str(isaac_cache_root)
    client_env["ROBODOJO_CACHE_ROOT"] = str(isaac_cache_root)
    client_env["TMPDIR"] = str(isaac_cache_root / "tmp")
    client_env["TEMP"] = str(isaac_cache_root / "tmp")
    client_env["TMP"] = str(isaac_cache_root / "tmp")
    client_env["XDG_CACHE_HOME"] = str(isaac_cache_root / "xdg")
    client_env["OMNI_CACHE_DIR"] = str(isaac_cache_root / "omni")
    client_env["WARP_CACHE_DIR"] = str(isaac_cache_root / "warp")
    client_env["CUDA_CACHE_PATH"] = str(isaac_cache_root / "cuda")
    client_env["OV_SHADER_CACHE_DIR"] = str(isaac_cache_root / "shaders")
    client_pp = [real_rd_root, xpl_dir]
    if real_root:
        client_pp.append(real_root)
    if client_env.get("PYTHONPATH"):
        client_pp.append(client_env["PYTHONPATH"])
    client_env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(client_pp))

    kit_args = (
        "--enable isaacsim.replicator.behavior "
        "--enable isaacsim.sensors.camera "
        "--/renderer/multiGpu/autoEnable=false "
        f"--/app/tokens/cache={kit_tok / 'cache'} "
        f"--/app/tokens/data={kit_tok / 'data'} "
        f"--/app/tokens/logs={kit_tok / 'logs'}"
    )
    client_cmd = [
        eff_sim_py,
        "-u",
        str(eval_client_py),
        "--task_name",
        task,
        "--env_cfg_type",
        "arx_x5",
        "--num_envs",
        "1",
        "--enable_cameras",
        "--kit_args",
        kit_args,
        "--device_id",
        "0",
        "--policy_name",
        "HexaShell",
        "--port",
        str(ws_port),
        "--protocol",
        "ws",
        "--policy_server_url",
        f"ws://127.0.0.1:{ws_port}",
        "--additional_info",
        "ckpt_name=no-checkpoint,action_type=joint",
        "--seed",
        str(seed),
        "--host",
        "127.0.0.1",
        "--headless",
    ]
    exp_kit = str(client_env.get("ROBODOJO_EXPERIENCE_KIT") or "").strip()
    if exp_kit:
        client_cmd.extend(["--experience", exp_kit])

    server_log = ensure_contained_path(
        real_out_dir,
        f"policy_server_{slug}_s{seed}_l{layout_val}.log",
        label="policy_server_log",
    )
    client_log = ensure_contained_path(
        real_out_dir,
        f"isaac_client_{slug}_s{seed}_l{layout_val}.log",
        label="isaac_client_log",
    )

    pre_ram_ep, pre_shm_ep = read_mem_shm_pct()
    if pre_ram_ep >= 95.0 or pre_shm_ep >= 95.0:
        raise RuntimeError(
            f"Pre-episode resource guard abort: RAM={pre_ram_ep:.1f}% SHM={pre_shm_ep:.1f}% >= 95%"
        )
    baseline_shm = _snapshot_shm_entries()
    stop_ep_mon = threading.Event()
    mon_violations: list[str] = []
    server_proc: subprocess.Popen[Any] | None = None
    client_proc: subprocess.Popen[Any] | None = None
    watchdog_s = (
        float(hard_timeout_s)
        if (hard_timeout_s is not None and float(hard_timeout_s) > 0.0)
        else _episode_watchdog_timeout_s(eff_budget_s)
    )
    ep_deadline = time.monotonic() + watchdog_s

    def _ep_monitor() -> None:
        warned = False
        try:
            while True:
                rem = ep_deadline - time.monotonic()
                if rem <= 0.0:
                    mon_violations.append(
                        f"episode wall-clock watchdog timeout exceeded ({watchdog_s:.1f}s)"
                    )
                    _terminate_proc_group(client_proc)
                    _terminate_proc_group(server_proc)
                    return
                if stop_ep_mon.wait(min(1.0, max(0.05, rem))):
                    return
                hits = detect_forbidden_shm_writes(baseline_shm)
                if hits:
                    mon_violations.append(f"forbidden /dev/shm write detected: {hits}")
                    _terminate_proc_group(client_proc)
                    _terminate_proc_group(server_proc)
                    return
                ram_pct, shm_pct = read_mem_shm_pct()
                if ram_pct >= 95.0 or shm_pct >= 95.0:
                    mon_violations.append(f"RAM={ram_pct:.1f}% SHM={shm_pct:.1f}% >= 95%")
                    _terminate_proc_group(client_proc)
                    _terminate_proc_group(server_proc)
                    return
                if not warned and (ram_pct >= 85.0 or shm_pct >= 85.0):
                    print(f"[GUARD-WARN] RAM={ram_pct:.1f}% SHM={shm_pct:.1f}%", flush=True)
                    warned = True
        except Exception as exc:
            mon_violations.append(f"resource monitor error: {exc}")
            _terminate_proc_group(client_proc)
            _terminate_proc_group(server_proc)

    mon_t = threading.Thread(target=_ep_monitor, daemon=True)
    mon_t.start()
    client_rc = -1
    try:
        with open(server_log, "w", encoding="utf-8") as sfh:
            server_proc = subprocess.Popen(
                server_cmd,
                cwd=real_rd_root,
                env=server_env,
                stdout=sfh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        listen_deadline = time.monotonic() + 60.0
        ready = False
        while time.monotonic() < listen_deadline:
            if stop_ep_mon.is_set() or mon_violations:
                break
            if server_proc.poll() is not None:
                tail = server_log.read_text(encoding="utf-8", errors="replace")[-1500:]
                raise RuntimeError(
                    f"RoboDojo XPolicyLab policy server exited early (rc={server_proc.returncode}): {tail}"
                )
            try:
                with socket.create_connection(("127.0.0.1", ws_port), timeout=1.0):
                    ready = True
                    break
            except OSError:
                time.sleep(0.25)
        if not ready and not mon_violations:
            tail = server_log.read_text(encoding="utf-8", errors="replace")[-1500:]
            raise RuntimeError(
                f"Timed out waiting for RoboDojo XPolicyLab policy server on 127.0.0.1:{ws_port}: {tail}"
            )
        if not mon_violations:
            with open(client_log, "w", encoding="utf-8") as cfh:
                client_proc = subprocess.Popen(
                    client_cmd,
                    cwd=real_rd_root,
                    env=client_env,
                    stdout=cfh,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            wait_rem = max(0.1, ep_deadline - time.monotonic())
            try:
                client_rc = int(client_proc.wait(timeout=wait_rem))
            except subprocess.TimeoutExpired:
                mon_violations.append(
                    f"RoboDojo client wall-clock watchdog timeout exceeded ({watchdog_s:.1f}s)"
                )
                _terminate_proc_group(client_proc, wait_s=2.0)
                _terminate_proc_group(server_proc, wait_s=2.0)
                client_rc = 124
    finally:
        stop_ep_mon.set()
        mon_t.join(timeout=2.0)
        _terminate_proc_group(client_proc, wait_s=2.0)
        if server_proc is not None and server_proc.poll() is None:
            flush_deadline = time.monotonic() + 3.0
            while server_proc.poll() is None and time.monotonic() < flush_deadline:
                if discover_result_files(real_out_dir):
                    break
                time.sleep(0.1)
        _terminate_proc_group(server_proc, wait_s=3.0)

    post_hits = detect_forbidden_shm_writes(baseline_shm)
    if post_hits:
        mon_violations.append(f"post-episode forbidden /dev/shm write detected: {post_hits}")
    if mon_violations:
        raise RuntimeError(f"RoboDojo episode guard aborted: {'; '.join(mon_violations)}")
    return client_rc


def _run_single_episode_after_verified(
    *,
    cfg: HarnessConfig,
    ablation_id: str,
    task: str,
    seed: int,
    layout: int | None,
    out_dir: Path,
    api_base: str,
    model: str,
    max_turns: int,
    budget_s: float,
    sim_python: str,
    sim_env_file: str,
    egl_device: str,
    hexashell_root: str,
    robodojo_root: str = "",
    policy_python: str = "",
    eff_sam3: str,
    selected_uuids: Mapping[str, str],
) -> int:
    """Enforce RO-/dev/shm and run a pre-verified episode inside HexaShell."""
    sys.dont_write_bytecode = True
    _sanitize_process_shm_env_early()
    real_out_dir = _reject_dev_shm_path(out_dir, label="out_dir")
    shm_ro_ok, _shm_iso_mode = verify_kernel_shm_readonly()
    if not shm_ro_ok:
        enforce_kernel_shm_readonly_in_process(
            cache_root=_reject_dev_shm_path("/var/tmp/flashcua_shm_iso", label="shm_cache_root")
        )
    real_out_dir.mkdir(parents=True, exist_ok=True)
    real_root = validate_allowed_exec_path(hexashell_root, label="hexashell_root") if hexashell_root else ""
    validated_sim_py = validate_allowed_exec_path(sim_python, label="sim_python") if sim_python else ""
    verified_uuid = selected_uuids.get(str(egl_device), "")
    eff_egl = (
        resolve_egl_device_for_uuid(verified_uuid, fallback_idx=str(egl_device))
        if is_valid_gpu_uuid(verified_uuid)
        else str(egl_device)
    )
    sanitized = _configure_episode_env(
        os.environ,
        gpu=str(egl_device),
        cuda_visible_devices=verified_uuid or str(egl_device),
        egl_device=eff_egl,
        api_base=api_base,
        model=model,
        sam3_url=eff_sam3,
        hexashell_root=real_root,
    )
    os.environ.clear()
    os.environ.update(sanitized)
    if verified_uuid and os.environ.get("CUDA_VISIBLE_DEVICES") != verified_uuid:
        raise RuntimeError(
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r} != verified UUID {verified_uuid!r}"
        )
    if os.environ.get("MUJOCO_EGL_DEVICE_ID") != eff_egl or os.environ.get("HEXASHELL_EGL_DEVICE") != eff_egl:
        raise RuntimeError(
            f"EGL device mismatch: MUJOCO_EGL_DEVICE_ID={os.environ.get('MUJOCO_EGL_DEVICE_ID')!r} != {eff_egl!r}"
        )
    if cfg.bench == "robodojo":
        return _run_robodojo_episode(
            cfg=cfg,
            ablation_id=ablation_id,
            task=task,
            seed=seed,
            layout=layout,
            real_out_dir=real_out_dir,
            api_base=api_base,
            model=model,
            max_turns=max_turns,
            budget_s=budget_s,
            validated_sim_py=validated_sim_py,
            sim_env_file=sim_env_file,
            egl_device=egl_device,
            eff_egl=eff_egl,
            verified_uuid=verified_uuid,
            real_root=real_root,
            robodojo_root=robodojo_root,
            policy_python=policy_python,
            eff_sam3=eff_sam3,
        )
    if real_root and real_root not in sys.path:
        sys.path.insert(0, real_root)

    materialized_env_file = (
        _materialize_validated_sim_env(sim_env_file, real_out_dir) if sim_env_file else ""
    )

    from hexashell.benches.run import bench_defaults, make_session
    from hexashell.runtime.episode import Episode, Settings

    defaults = bench_defaults(cfg.bench, task)
    ep_cfg: dict[str, Any] = {
        **defaults,
        "api": "openai",
        "api_base": api_base,
        "model": model,
        "max_turns": max_turns if max_turns > 0 else defaults.get("max_turns", 40),
        "budget_s": budget_s if budget_s > 0 else defaults.get("budget_s", 600.0),
        "max_tokens": cfg.max_tokens,
        "history_reasoning": cfg.history_reasoning,
        "images_max": cfg.images_max,
        "images_low": cfg.images_low,
        "jpeg_quality": cfg.jpeg_quality,
        "stream": True,
        "reasoning_effort": "low" if cfg.thinking_mode in ("off", "low", "adaptive_turn1") else "medium",
    }
    valid_names = {f.name for f in fields(Settings)}
    settings = Settings.from_config({k: v for k, v in ep_cfg.items() if k in valid_names})

    session_kwargs: dict[str, Any] = {
        "python": validated_sim_py or sys.executable,
        "env_file": materialized_env_file or None,
        "egl": eff_egl,
    }
    if layout is not None:
        try:
            sig = inspect.signature(make_session)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                f"Cannot inspect make_session signature while layout={layout!r} was requested: {exc}"
            ) from exc
        params = sig.parameters
        has_varkw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        if "layout" in params:
            session_kwargs["layout"] = layout
        elif "layout_id" in params:
            session_kwargs["layout_id"] = layout
        elif has_varkw:
            session_kwargs["layout"] = layout
        else:
            raise RuntimeError(
                f"make_session({list(params)}) does not accept 'layout', 'layout_id', or **kwargs "
                f"for requested layout={layout!r}"
            )

    pre_ram_ep, pre_shm_ep = read_mem_shm_pct()
    if pre_ram_ep >= 95.0 or pre_shm_ep >= 95.0:
        raise RuntimeError(
            f"Pre-episode resource guard abort: RAM={pre_ram_ep:.1f}% SHM={pre_shm_ep:.1f}% >= 95%"
        )
    baseline_shm = _snapshot_shm_entries()
    stop_ep_mon = threading.Event()
    mon_violations: list[str] = []
    ep_obj: Any = None

    def _ep_monitor() -> None:
        warned = False
        try:
            while not stop_ep_mon.wait(1.0):
                hits = detect_forbidden_shm_writes(baseline_shm)
                if hits:
                    mon_violations.append(f"forbidden /dev/shm write detected: {hits}")
                    sess = getattr(ep_obj, "session", None)
                    if sess is not None:
                        try:
                            sess.over = True
                        except Exception:
                            pass
                    _terminate_child_descendants(os.getpid())
                    return
                ram_pct, shm_pct = read_mem_shm_pct()
                if ram_pct >= 95.0 or shm_pct >= 95.0:
                    mon_violations.append(f"RAM={ram_pct:.1f}% SHM={shm_pct:.1f}% >= 95%")
                    sess = getattr(ep_obj, "session", None)
                    if sess is not None:
                        try:
                            sess.over = True
                        except Exception:
                            pass
                    _terminate_child_descendants(os.getpid())
                    return
                if not warned and (ram_pct >= 85.0 or shm_pct >= 85.0):
                    print(f"[GUARD-WARN] RAM={ram_pct:.1f}% SHM={shm_pct:.1f}%", flush=True)
                    warned = True
        except Exception as exc:
            mon_violations.append(f"resource monitor error: {exc}")
            sess = getattr(ep_obj, "session", None)
            if sess is not None:
                try:
                    sess.over = True
                except Exception:
                    pass
            _terminate_child_descendants(os.getpid())

    from .adapters.hexashell_hook import install_harness_hooks

    mon_t = threading.Thread(target=_ep_monitor, daemon=True)
    mon_t.start()
    try:
        session = make_session(
            cfg.bench,
            task,
            seed,
            **session_kwargs,
        )
        if layout is not None and isinstance(getattr(session, "info", None), dict):
            session.info["layout"] = layout
        with install_harness_hooks(cfg, ablation_id=ablation_id):
            ep_obj = Episode(session, settings, real_out_dir)
            ep_obj.run()
    finally:
        stop_ep_mon.set()
        mon_t.join(timeout=2.0)

    post_hits = detect_forbidden_shm_writes(baseline_shm)
    if post_hits:
        mon_violations.append(f"post-episode forbidden /dev/shm write detected: {post_hits}")
    if mon_violations:
        raise RuntimeError(f"Single-episode guard aborted: {'; '.join(mon_violations)}")
    return 0


def _run_single_episode_json_stdin() -> int:
    """Internal Landlock-wrapped worker: re-verify live serving & SAM3 provenance before session init."""
    sys.dont_write_bytecode = True
    _sanitize_process_shm_env_early()
    if not verify_kernel_shm_readonly()[0]:
        enforce_kernel_shm_readonly_in_process(
            cache_root=_reject_dev_shm_path("/var/tmp/flashcua_shm_iso", label="shm_cache_root")
        )
    raw = sys.stdin.read()
    payload = strict_json_loads(raw)
    if not isinstance(payload, Mapping):
        raise ValueError("Single-episode stdin payload must be a JSON object")
    cfg_dict = payload.get("config")
    if not isinstance(cfg_dict, Mapping):
        raise ValueError("Single-episode payload missing 'config' mapping")
    cfg = HarnessConfig.from_ablation_id(
        str(payload["ablation_id"]),
        bench=str(cfg_dict.get("bench") or payload.get("bench") or "robodojo"),
    )
    cfg = HarnessConfig.merge_overrides(cfg, cfg_dict)
    egl_dev = str(payload.get("egl_device") or "0")
    sim_env = str(payload.get("sim_env_file") or "")
    if sim_env:
        sim_env = _validate_sim_env_file(sim_env)
    eff_sam3 = str(payload.get("sam3_url") or "").strip() or f"http://127.0.0.1:{int(payload.get('sam3_port_base', 18300)) + int(egl_dev)}"
    raw_hex_root = str(payload.get("hexashell_root") or "")
    hex_root = validate_allowed_exec_path(raw_hex_root, label="hexashell_root") if raw_hex_root else ""
    raw_rd_root = str(payload.get("robodojo_root") or "")
    rd_root = validate_allowed_exec_path(raw_rd_root, label="robodojo_root") if raw_rd_root else ""
    raw_pol_py = str(payload.get("policy_python") or "")
    pol_py = validate_allowed_exec_path(raw_pol_py, label="policy_python") if raw_pol_py else ""
    raw_sim_py = str(payload.get("sim_python") or "")
    sim_py = validate_allowed_exec_path(raw_sim_py, label="sim_python") if raw_sim_py else ""
    endpoints_file = str(payload.get("endpoints_file") or "")
    serving_profile_file = str(payload.get("serving_profile_file") or "")
    selected_uuids, child_probe = _verify_runtime_endpoints_and_sam3(
        gpus=[egl_dev],
        endpoints=[str(payload["api_base"])],
        sam3_urls=[eff_sam3],
        expected_model=str(payload["model"]),
        default_profile=cfg.serving_profile,
        endpoints_file=endpoints_file,
        serving_profile_file=serving_profile_file,
        extra_strings=[str(payload["model"]), hex_root],
    )
    exp_prov = payload.get("expected_provenance")
    if isinstance(exp_prov, Mapping) and exp_prov:
        _assert_expected_provenance_matches(
            child_probe,
            exp_prov,
            ep_url=str(payload["api_base"]),
            sam3_url=eff_sam3,
        )
    return _run_single_episode_after_verified(
        cfg=cfg,
        ablation_id=str(payload["ablation_id"]),
        task=str(payload["task"]),
        seed=_coerce_int_strict(payload.get("seed", 0), field="seed"),
        layout=payload.get("layout"),
        out_dir=Path(str(payload["out_dir"])),
        api_base=str(payload["api_base"]),
        model=str(payload["model"]),
        max_turns=int(payload.get("max_turns", 40)),
        budget_s=float(payload.get("budget_s", 600.0)),
        sim_python=sim_py,
        sim_env_file=sim_env,
        egl_device=egl_dev,
        hexashell_root=hex_root,
        robodojo_root=rd_root,
        policy_python=pol_py,
        eff_sam3=eff_sam3,
        selected_uuids=selected_uuids,
    )


def _terminate_active_procs(procs: set[subprocess.Popen[Any]], proc_lock: threading.Lock) -> None:
    with proc_lock:
        snapshot = list(procs)
    pgids: list[int] = []
    for proc in snapshot:
        try:
            pgid = os.getpgid(proc.pid)
        except Exception:
            pgid = proc.pid
        if pgid and pgid not in pgids:
            pgids.append(pgid)
        if proc.poll() is None:
            try:
                os.killpg(pgid, signal.SIGTERM)
            except Exception:
                try:
                    proc.terminate()
                except Exception:
                    pass
    deadline = time.monotonic() + 3.0
    for proc in snapshot:
        if proc.poll() is None:
            wait_s = max(0.0, deadline - time.monotonic())
            try:
                proc.wait(timeout=wait_s)
            except Exception:
                pass
    # Unconditionally SIGKILL every process group so descendants cannot survive leader exit.
    for pgid in pgids:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except Exception:
            pass
    for proc in snapshot:
        if proc.poll() is None:
            try:
                proc.kill()
            except Exception:
                pass


def _run_supervised_subprocess(
    cmd: Sequence[str],
    *,
    cwd: str,
    env: Mapping[str, str],
    stdin_bytes: bytes,
    baseline_shm: Mapping[str, tuple[int, int]],
    log_path: Path | None = None,
    active_procs: set[subprocess.Popen[Any]] | None = None,
    proc_lock: threading.Lock | None = None,
    abort_evt: threading.Event | None = None,
    install_signal_handlers: bool = False,
    timeout_s: float | None = None,
) -> tuple[int, list[str]]:
    """Run an episode subprocess in a new session with shared RAM/SHM watch & signal-safe pgid cleanup (P1-06)."""
    pre_ram, pre_shm = read_mem_shm_pct()
    if pre_ram >= 95.0 or pre_shm >= 95.0:
        raise RuntimeError(f"Pre-episode resource guard abort: RAM={pre_ram:.1f}% SHM={pre_shm:.1f}% >= 95%")

    own_lock = proc_lock or threading.Lock()
    own_procs = active_procs if active_procs is not None else set()
    own_abort = abort_evt or threading.Event()
    stop_mon = threading.Event()
    guard_errors: list[str] = []
    spawn_own_monitor = active_procs is None

    def _local_mon() -> None:
        warned = False
        try:
            while not stop_mon.wait(1.0):
                hits = detect_forbidden_shm_writes(baseline_shm)
                if hits:
                    guard_errors.append(f"forbidden /dev/shm write detected: {hits}")
                    own_abort.set()
                    _terminate_active_procs(own_procs, own_lock)
                    return
                ram_pct, shm_pct = read_mem_shm_pct()
                if ram_pct >= 95.0 or shm_pct >= 95.0:
                    guard_errors.append(f"RAM={ram_pct:.1f}% SHM={shm_pct:.1f}% >= 95%")
                    own_abort.set()
                    _terminate_active_procs(own_procs, own_lock)
                    return
                if not warned and (ram_pct >= 85.0 or shm_pct >= 85.0):
                    print(f"[GUARD-WARN] RAM={ram_pct:.1f}% SHM={shm_pct:.1f}%", flush=True)
                    warned = True
        except Exception as exc:
            guard_errors.append(f"resource monitor error: {exc}")
            own_abort.set()
            _terminate_active_procs(own_procs, own_lock)

    prev_sigs: dict[int, Any] = {}
    interrupted: list[int] = []

    def _on_sig(signum: int, _frame: Any) -> None:
        if not interrupted:
            interrupted.append(signum)
        guard_errors.append(f"interrupted by signal {signum}")
        own_abort.set()
        _terminate_active_procs(own_procs, own_lock)

    if install_signal_handlers and threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                prev_sigs[sig] = signal.getsignal(sig)
                signal.signal(sig, _on_sig)
            except Exception:
                pass

    mon_t = threading.Thread(target=_local_mon, daemon=True) if spawn_own_monitor else None
    if mon_t is not None:
        mon_t.start()

    rc = -1
    proc: subprocess.Popen[Any] | None = None
    log_fh = open(log_path, "w", encoding="utf-8") if log_path is not None else None
    try:
        with own_lock:
            if own_abort.is_set():
                return -1, guard_errors
            proc = subprocess.Popen(
                list(cmd),
                cwd=cwd,
                env=dict(env),
                stdin=subprocess.PIPE,
                stdout=log_fh if log_fh is not None else None,
                stderr=subprocess.STDOUT if log_fh is not None else None,
                start_new_session=True,
            )
            own_procs.add(proc)
        try:
            proc.communicate(input=stdin_bytes, timeout=timeout_s)
            rc = int(proc.returncode if proc.returncode is not None else -1)
        except subprocess.TimeoutExpired:
            msg = f"[WATCHDOG-TIMEOUT] episode subprocess exceeded {timeout_s:.1f}s -> killing pgid\n"
            if log_fh is not None:
                try:
                    log_fh.write(msg)
                    log_fh.flush()
                except Exception:
                    pass
            print(msg.rstrip(), file=sys.stderr, flush=True)
            _terminate_active_procs({proc}, threading.Lock())
            try:
                proc.kill()
            except Exception:
                pass
            try:
                proc.communicate(timeout=2.0)
            except Exception:
                pass
            rc = 124
        except BaseException:
            own_abort.set()
            _terminate_active_procs({proc}, threading.Lock())
            raise
        finally:
            if interrupted or own_abort.is_set():
                _terminate_active_procs({proc}, threading.Lock())
            with own_lock:
                own_procs.discard(proc)
    finally:
        if log_fh is not None:
            log_fh.close()
        stop_mon.set()
        if mon_t is not None:
            mon_t.join(timeout=2.0)
        for sig, prev_h in prev_sigs.items():
            try:
                signal.signal(sig, prev_h)
            except Exception:
                pass

    post_hits = detect_forbidden_shm_writes(baseline_shm)
    if post_hits:
        guard_errors.append(f"post-episode forbidden /dev/shm write detected: {post_hits}")
    return rc, guard_errors


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m flashcua_rua.eval_runner",
        description="Pure-harness parallel K=1 evaluation runner for RoboDojo and LIBERO-Pro",
    )
    ap.add_argument("--bench", required=True, choices=VALID_BENCHES)
    ap.add_argument("--ablation", default="A7", choices=VALID_ABLATION_IDS)
    ap.add_argument("--manifest", default="", help="Path to JSON episode manifest")
    ap.add_argument("--out-dir", required=True, help="Output directory for episode records")
    ap.add_argument("--episodes-limit", type=int, default=0, help="Limit number of episodes (0=all)")
    ap.add_argument("--dry-run", action="store_true", help="Validate config & plan without launching episodes")
    ap.add_argument("--workers", type=int, default=1, help="Parallel K=1 worker slots")
    ap.add_argument("--gpus", default="0", help="Comma-separated GPU IDs (5000pro / H200 only; never A800)")
    ap.add_argument("--api-base", default=DEFAULT_API_BASE, help="OpenAI-compatible vLLM base URL(s)")
    ap.add_argument("--endpoints-file", default="", help="Optional file or JSON inventory of vLLM endpoints")
    ap.add_argument("--serving-profile-file", default="", help="Optional JSON metadata emitted by serving launcher")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--max-turns", type=int, default=0, help="0 = bench default (80 robodojo, 40 liberopro2)")
    ap.add_argument("--budget-s", type=float, default=0.0, help="0 = bench default (900 robodojo, 600 liberopro2)")
    ap.add_argument("--sam3-port-base", type=int, default=18300)
    ap.add_argument("--sam3-url", default="")
    ap.add_argument("--hexashell-root", default="", help="Path containing hexashell package if not on PYTHONPATH")
    ap.add_argument("--robodojo-root", default="", help="Path to RoboDojo checkout containing XPolicyLab and src/eval_client")
    ap.add_argument("--policy-python", default="", help="Python interpreter for CPU-only XPolicyLab policy server")
    ap.add_argument("--sim-python", default="")
    ap.add_argument("--sim-env-file", default="")
    ap.add_argument("--r2-mode", default="", choices=("",) + VALID_R2_MODES)
    ap.add_argument("--thinking-mode", default="", choices=("",) + VALID_THINKING_MODES)
    ap.add_argument("--history-reasoning", dest="history_reasoning", action="store_true", default=None)
    ap.add_argument("--no-history-reasoning", dest="history_reasoning", action="store_false")
    ap.add_argument("--compact-prompt", dest="compact_prompt", action="store_true", default=None)
    ap.add_argument("--no-compact-prompt", dest="compact_prompt", action="store_false")
    ap.add_argument("--raw-flashcua-no-tools", dest="raw_flashcua_no_tools", action="store_true", default=None)
    ap.add_argument("--no-raw-flashcua-no-tools", dest="raw_flashcua_no_tools", action="store_false")
    ap.add_argument("--duplex-tail-prefill", dest="duplex_tail_prefill", action="store_true", default=None)
    ap.add_argument("--no-duplex-tail-prefill", dest="duplex_tail_prefill", action="store_false")
    ap.add_argument("--ast-lookahead", dest="ast_lookahead", action="store_true", default=None)
    ap.add_argument("--no-ast-lookahead", dest="ast_lookahead", action="store_false")
    ap.add_argument("--code-as-guard", dest="code_as_guard", action="store_true", default=None)
    ap.add_argument("--no-code-as-guard", dest="code_as_guard", action="store_false")
    ap.add_argument("--tri-speed-router", dest="tri_speed_router", action="store_true", default=None)
    ap.add_argument("--no-tri-speed-router", dest="tri_speed_router", action="store_false")
    ap.add_argument("--jpeg-quality", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=0)
    ap.add_argument("--images-max", type=int, default=0)
    ap.add_argument("--images-low", type=int, default=0)
    ap.add_argument("--serving-profile", default="", help="Override expected serving profile name")
    ap.add_argument("--single-episode", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--task", default="", help=argparse.SUPPRESS)
    ap.add_argument("--seed", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--layout", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--config-json", default="", help=argparse.SUPPRESS)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    sys.dont_write_bytecode = True
    _sanitize_process_shm_env_early()
    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    validate_no_forbidden_flags(raw_argv)

    ap = _build_parser()
    args = ap.parse_args(raw_argv)
    cfg = build_harness_config_from_args(args)

    out_dir = _reject_dev_shm_path(args.out_dir, label="out_dir")
    hexashell_root = (
        validate_allowed_exec_path(args.hexashell_root, label="hexashell_root")
        if args.hexashell_root
        else ""
    )
    robodojo_root = (
        validate_allowed_exec_path(args.robodojo_root, label="robodojo_root")
        if args.robodojo_root
        else ""
    )
    policy_python = (
        validate_allowed_exec_path(args.policy_python, label="policy_python")
        if args.policy_python
        else ""
    )
    sim_python = (
        validate_allowed_exec_path(args.sim_python, label="sim_python")
        if args.sim_python
        else ""
    )
    sim_env_file = _validate_sim_env_file(args.sim_env_file) if args.sim_env_file else ""
    endpoints_file = _resolve_opt_path(args.endpoints_file, label="endpoints_file")
    serving_profile_file = _resolve_opt_path(args.serving_profile_file, label="serving_profile_file")

    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()] or ["0"]
    endpoints, endpoint_gpu_types, endpoint_profiles = load_endpoints_with_metadata(
        args.api_base,
        endpoints_file,
    )
    _, endpoint_inventory = load_endpoint_inventory(args.api_base, endpoints_file)
    explicit_api_bases = [x.strip() for x in str(args.api_base).split(",") if x.strip()] or [DEFAULT_API_BASE]
    target_endpoints = [explicit_api_bases[0]] if args.single_episode else endpoints
    explicit_sam3_override = args.sam3_url.strip() or os.environ.get("HEXASHELL_SAM3_URL", "").strip()
    eff_sam3_url = explicit_sam3_override or f"http://127.0.0.1:{args.sam3_port_base + int(gpus[0])}"
    if args.single_episode or explicit_sam3_override:
        target_sam3_urls = [eff_sam3_url]
    else:
        target_sam3_urls = list(
            dict.fromkeys(f"http://127.0.0.1:{args.sam3_port_base + int(g)}" for g in gpus)
        )
    selected_gpu_uuids = validate_no_a800_hardware(
        gpus,
        endpoints=target_endpoints,
        endpoint_gpu_types=endpoint_gpu_types,
        endpoint_inventory=endpoint_inventory,
        serving_profile_file=serving_profile_file,
        expected_model=args.model,
        sam3_url=target_sam3_urls[0],
        extra_strings=[args.model, hexashell_root, *target_sam3_urls[1:]],
        check_nvidia_smi=not args.dry_run,
    )
    if not args.dry_run:
        for extra_surl in target_sam3_urls[1:]:
            validate_no_a800_hardware(
                gpus,
                endpoints=(),
                endpoint_gpu_types=endpoint_gpu_types,
                endpoint_inventory=endpoint_inventory,
                serving_profile_file=serving_profile_file,
                expected_model=args.model,
                sam3_url=extra_surl,
                check_nvidia_smi=True,
            )

    # Dry-run MUST run before single-episode or manifest execution branches.
    if args.dry_run:
        episodes = (
            load_manifest(
                _reject_dev_shm_path(args.manifest, label="manifest"),
                episodes_limit=args.episodes_limit,
                bench=cfg.bench,
                default_layout=(0 if cfg.bench == "robodojo" else None),
            )
            if args.manifest
            else ([{"task": args.task, "seed": args.seed, "layout": args.layout}] if args.task else [])
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        if not verify_kernel_shm_readonly()[0]:
            enforce_kernel_shm_readonly_in_process(
                cache_root=_reject_dev_shm_path(out_dir / ".flashcua_shm_guard", label="shm_cache_root")
            )
        run_fp = compute_run_fingerprint(
            cfg,
            ablation=args.ablation,
            model=args.model,
            max_turns=args.max_turns,
            budget_s=args.budget_s,
            hexashell_root=hexashell_root,
            robodojo_root=robodojo_root,
            policy_python=policy_python,
            sim_python=sim_python,
            sim_env_file=sim_env_file,
            sam3_url=eff_sam3_url,
            sam3_urls=target_sam3_urls,
            sam3_port_base=int(args.sam3_port_base),
        )
        plan = {
            "dry_run": True,
            "bench": cfg.bench,
            "ablation": args.ablation,
            "run_fingerprint": run_fp,
            "config": cfg.to_dict(),
            "episodes_total": len(episodes),
            "workers": max(1, int(args.workers)),
            "gpus": gpus,
            "endpoints": endpoints,
            "model": args.model,
            "sample_episodes": episodes[:5],
        }
        plan_path = _reject_dev_shm_path(out_dir / "dry_run_plan.json", label="dry_run_plan")
        plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        print(
            f"[DRY-RUN] bench={cfg.bench} ablation={args.ablation} episodes={len(episodes)} "
            f"workers={max(1, int(args.workers))} r2_mode={cfg.r2_mode} thinking={cfg.thinking_mode} "
            f"stream_exec={cfg.stream_exec} plan={plan_path}"
        )
        return 0

    if args.single_episode:
        if not args.task:
            raise SystemExit("--single-episode requires --task")
        out_dir.mkdir(parents=True, exist_ok=True)
        shm_cache_dir = _reject_dev_shm_path(out_dir / ".flashcua_shm_guard", label="shm_cache_root")
        if not verify_kernel_shm_readonly()[0]:
            enforce_kernel_shm_readonly_in_process(cache_root=shm_cache_dir)
        selected_gpu_uuids, serving_probe = _verify_runtime_endpoints_and_sam3(
            gpus=[gpus[0]],
            endpoints=[explicit_api_bases[0]],
            sam3_urls=[eff_sam3_url],
            expected_model=args.model,
            default_profile=cfg.serving_profile,
            endpoints_file=endpoints_file,
            serving_profile_file=serving_profile_file,
            extra_strings=[args.model, hexashell_root],
        )
        run_fp = compute_run_fingerprint(
            cfg,
            ablation=args.ablation,
            model=args.model,
            max_turns=args.max_turns,
            budget_s=args.budget_s,
            verified_serving_profile=serving_probe["verified_serving_profile"],
            serving_params=serving_probe,
            hexashell_root=hexashell_root,
            robodojo_root=robodojo_root,
            policy_python=policy_python,
            sim_python=sim_python,
            sim_env_file=sim_env_file,
            sam3_url=eff_sam3_url,
            sam3_urls=[eff_sam3_url],
            sam3_port_base=int(args.sam3_port_base),
        )
        run_meta_path = _reject_dev_shm_path(out_dir / "run_meta.json", label="run_meta.json")
        if run_meta_path.exists():
            prev_meta = json.loads(run_meta_path.read_text(encoding="utf-8"))
            if prev_meta.get("run_fingerprint") != run_fp:
                raise SystemExit(
                    f"Refusing to mix incompatible run in {out_dir}: "
                    f"existing fingerprint {prev_meta.get('run_fingerprint')!r} != {run_fp!r}"
                )
        else:
            run_meta_path.write_text(
                json.dumps(
                    {
                        "run_fingerprint": run_fp,
                        "ablation": args.ablation,
                        "bench": cfg.bench,
                        "config": cfg.to_dict(),
                        "model": args.model,
                        **serving_probe,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
        pre_existing_se = {
            _reject_dev_shm_path(p, label="result.json"): p.stat().st_mtime_ns
            for p in discover_result_files(out_dir)
        }
        child_env = _configure_episode_env(
            os.environ,
            gpu=gpus[0],
            cuda_visible_devices=selected_gpu_uuids.get(gpus[0], gpus[0]),
            api_base=explicit_api_bases[0],
            model=args.model,
            sam3_url=eff_sam3_url,
            hexashell_root=hexashell_root,
        )
        child_cmd = wrap_command_readonly_shm(
            [
                sys.executable,
                "-B",
                "-c",
                "import sys; from flashcua_rua.eval_runner import _run_single_episode_json_stdin; raise SystemExit(_run_single_episode_json_stdin())",
            ],
            cache_root=shm_cache_dir,
        )
        se_payload = json.dumps(
            {
                "ablation_id": args.ablation,
                "bench": cfg.bench,
                "config": cfg.to_dict(),
                "task": args.task,
                "seed": args.seed,
                "layout": args.layout,
                "out_dir": str(out_dir),
                "api_base": explicit_api_bases[0],
                "model": args.model,
                "max_turns": args.max_turns,
                "budget_s": args.budget_s,
                "sim_python": sim_python,
                "sim_env_file": sim_env_file,
                "egl_device": gpus[0],
                "hexashell_root": hexashell_root,
                "robodojo_root": robodojo_root,
                "policy_python": policy_python,
                "sam3_url": eff_sam3_url,
                "sam3_port_base": int(args.sam3_port_base),
                "endpoints_file": endpoints_file,
                "serving_profile_file": serving_profile_file,
                "expected_provenance": _build_expected_provenance(
                    serving_probe,
                    ep_url=explicit_api_bases[0],
                    sam3_url=eff_sam3_url,
                ),
            }
        ).encode("utf-8")
        baseline_se = _snapshot_shm_entries()
        repo_root_se = str(Path(__file__).resolve().parents[1])
        rc_se, se_errors = _run_supervised_subprocess(
            child_cmd,
            cwd=repo_root_se,
            env=child_env,
            stdin_bytes=se_payload,
            baseline_shm=baseline_se,
            install_signal_handlers=True,
            timeout_s=_episode_watchdog_timeout_s(args.budget_s) + 30.0,
        )
        if se_errors:
            raise RuntimeError(f"Single-episode guard aborted: {'; '.join(se_errors)}")
        if rc_se == 0:
            res_se = _validate_and_stamp_episode_result(
                out_dir,
                task=args.task,
                seed=args.seed,
                layout=args.layout,
                bench=cfg.bench,
                run_fingerprint=run_fp,
                verified_serving_model=str(serving_probe.get("verified_serving_model") or ""),
                verified_serving_profile=str(serving_probe.get("verified_serving_profile") or ""),
                pre_existing_mtimes=pre_existing_se,
            )
            if res_se is None:
                raise RuntimeError(
                    f"--single-episode exited 0 without producing valid result.json for ({args.task}, {args.seed}, {args.layout}) in {out_dir}"
                )
        return rc_se

    if not args.manifest:
        raise SystemExit("--manifest is required unless --single-episode is set")

    manifest_path = _reject_dev_shm_path(args.manifest, label="manifest")
    episodes = load_manifest(
        manifest_path,
        episodes_limit=args.episodes_limit,
        bench=cfg.bench,
        default_layout=(0 if cfg.bench == "robodojo" else None),
    )
    workers = max(1, int(args.workers))
    resolved_cfg_json = json.dumps(cfg.to_dict())

    out_dir.mkdir(parents=True, exist_ok=True)
    shm_cache_dir = _reject_dev_shm_path(out_dir / ".flashcua_shm_guard", label="shm_cache_root")
    if not verify_kernel_shm_readonly()[0]:
        enforce_kernel_shm_readonly_in_process(cache_root=shm_cache_dir)
    # Fail-closed verify kernel RO-/dev/shm isolation support before dispatching workers.
    wrap_command_readonly_shm([sys.executable, "-V"], cache_root=shm_cache_dir)

    selected_gpu_uuids, serving_probe = _verify_runtime_endpoints_and_sam3(
        gpus=gpus,
        endpoints=endpoints,
        sam3_urls=target_sam3_urls,
        expected_model=args.model,
        default_profile=cfg.serving_profile,
        endpoints_file=endpoints_file,
        serving_profile_file=serving_profile_file,
        extra_strings=[args.model, hexashell_root],
    )
    provenance_tag = serving_probe["verified_serving_profile"]
    run_fp = compute_run_fingerprint(
        cfg,
        ablation=args.ablation,
        model=args.model,
        max_turns=args.max_turns,
        budget_s=args.budget_s,
        verified_serving_profile=provenance_tag,
        serving_params=serving_probe,
        hexashell_root=hexashell_root,
        robodojo_root=robodojo_root,
        policy_python=policy_python,
        sim_python=sim_python,
        sim_env_file=sim_env_file,
        sam3_url=eff_sam3_url,
        sam3_urls=target_sam3_urls,
        sam3_port_base=int(args.sam3_port_base),
    )
    run_meta_path = _reject_dev_shm_path(out_dir / "run_meta.json", label="run_meta.json")
    if run_meta_path.exists():
        prev_meta = json.loads(run_meta_path.read_text(encoding="utf-8"))
        if prev_meta.get("run_fingerprint") != run_fp:
            raise SystemExit(
                f"Refusing to mix incompatible run in {out_dir}: "
                f"existing fingerprint {prev_meta.get('run_fingerprint')!r} != {run_fp!r}"
            )
    else:
        run_meta_path.write_text(
            json.dumps(
                {
                    "run_fingerprint": run_fp,
                    "ablation": args.ablation,
                    "bench": cfg.bench,
                    "config": cfg.to_dict(),
                    "model": args.model,
                    **serving_probe,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    validated_result_index = build_validated_result_index(
        out_dir,
        run_fingerprint=run_fp,
        bench=cfg.bench,
        quarantine_corrupt=True,
        require_telemetry=True,
    )

    lock = threading.Lock()
    proc_lock = threading.Lock()
    active_procs: set[subprocess.Popen[Any]] = set()
    abort_evt = threading.Event()
    stop_monitor_evt = threading.Event()
    worker_errors: list[str] = []
    q_idx = [0]
    stats = {"done": 0, "ok": 0, "fail": 0, "skipped": 0}
    repo_root = str(Path(__file__).resolve().parents[1])
    pre_ram_ep, pre_shm_ep = read_mem_shm_pct()
    if pre_ram_ep >= 95.0 or pre_shm_ep >= 95.0:
        raise RuntimeError(
            f"Pre-episode resource guard abort: RAM={pre_ram_ep:.1f}% SHM={pre_shm_ep:.1f}% >= 95%"
        )
    baseline_shm = _snapshot_shm_entries()

    def _check_shm_guard(tag: str) -> bool:
        shm_hits = detect_forbidden_shm_writes(baseline_shm)
        if not shm_hits:
            return False
        msg = f"[GUARD-ABORT] {tag} forbidden /dev/shm write detected: {shm_hits}"
        print(msg, flush=True)
        with lock:
            worker_errors.append(msg)
        abort_evt.set()
        _terminate_active_procs(active_procs, proc_lock)
        return True

    def monitor_loop() -> None:
        warned = False
        try:
            while not stop_monitor_evt.wait(1.0):
                if _check_shm_guard("continuous monitor"):
                    return
                ram_pct, shm_pct = read_mem_shm_pct()
                if ram_pct >= 95.0 or shm_pct >= 95.0:
                    print(
                        f"[GUARD-ABORT] continuous monitor RAM={ram_pct:.1f}% SHM={shm_pct:.1f}% -> terminating active workers",
                        flush=True,
                    )
                    abort_evt.set()
                    _terminate_active_procs(active_procs, proc_lock)
                    return
                if not warned and (ram_pct >= 85.0 or shm_pct >= 85.0):
                    print(f"[GUARD-WARN] RAM={ram_pct:.1f}% SHM={shm_pct:.1f}%", flush=True)
                    warned = True
        except Exception as exc:
            msg = f"[GUARD-ABORT] continuous monitor failed closed: {exc}"
            print(msg, flush=True)
            with lock:
                worker_errors.append(msg)
            abort_evt.set()
            _terminate_active_procs(active_procs, proc_lock)

    def worker(slot: int) -> None:
        try:
            gpu = gpus[slot % len(gpus)]
            gpu_cuda = selected_gpu_uuids.get(gpu, gpu)
            ep_api = endpoints[slot % len(endpoints)]
            while not abort_evt.is_set():
                if _check_shm_guard(f"slot={slot} pre-launch"):
                    return
                ram_pct, shm_pct = read_mem_shm_pct()
                if ram_pct >= 95.0 or shm_pct >= 95.0:
                    print(f"[GUARD-ABORT] slot={slot} RAM={ram_pct:.1f}% SHM={shm_pct:.1f}%", flush=True)
                    abort_evt.set()
                    _terminate_active_procs(active_procs, proc_lock)
                    return

                with lock:
                    if abort_evt.is_set() or q_idx[0] >= len(episodes):
                        return
                    idx = q_idx[0]
                    ep = episodes[idx]
                    q_idx[0] += 1

                task = str(ep["task"])
                seed = _coerce_int_strict(ep.get("seed", 0), field="seed")
                layout = ep.get("layout")
                layout_int = normalize_layout(layout, bench=cfg.bench)
                ep_key = canonical_episode_key(task, seed, layout_int, bench=cfg.bench)
                if serving_probe["provenance_verified"] and ep_key in validated_result_index:
                    with lock:
                        stats["skipped"] += 1
                        stats["done"] += 1
                    print(f"[SKIP] ({idx+1}/{len(episodes)}) {task} s={seed}", flush=True)
                    continue

                sam3_url = (
                    args.sam3_url.strip()
                    or os.environ.get("HEXASHELL_SAM3_URL", "").strip()
                    or f"http://127.0.0.1:{args.sam3_port_base + int(gpu)}"
                )
                env = _configure_episode_env(
                    os.environ,
                    gpu=gpu,
                    cuda_visible_devices=gpu_cuda,
                    api_base=ep_api,
                    model=args.model,
                    sam3_url=sam3_url,
                    hexashell_root=hexashell_root,
                )
                env["FLASHCUA_ABLATION"] = args.ablation
                env["FLASHCUA_CONFIG_JSON"] = resolved_cfg_json
                env["FLASHCUA_RUN_FINGERPRINT"] = run_fp

                cmd = wrap_command_readonly_shm(
                    [
                        sys.executable,
                        "-B",
                        "-c",
                        "import sys; from flashcua_rua.eval_runner import _run_single_episode_json_stdin; raise SystemExit(_run_single_episode_json_stdin())",
                    ],
                    cache_root=shm_cache_dir,
                )
                suffix = f"_l{layout_int}" if layout_int is not None else ""
                ep_slug = safe_task_slug(task)
                ep_out_dir = ensure_contained_path(
                    out_dir,
                    f"ep_{ep_slug}_s{seed}{suffix}",
                    label="episode_out_dir",
                )
                ep_out_dir.mkdir(parents=True, exist_ok=True)
                log_path = ensure_contained_path(
                    out_dir,
                    f"ep_{ep_slug}_s{seed}{suffix}.log",
                    label="episode_log",
                )
                worker_payload = json.dumps(
                    {
                        "ablation_id": args.ablation,
                        "bench": cfg.bench,
                        "config": cfg.to_dict(),
                        "task": task,
                        "seed": seed,
                        "layout": layout_int,
                        "out_dir": str(ep_out_dir),
                        "api_base": ep_api,
                        "model": args.model,
                        "max_turns": args.max_turns,
                        "budget_s": args.budget_s,
                        "sim_python": sim_python,
                        "sim_env_file": sim_env_file,
                        "egl_device": gpu,
                        "hexashell_root": hexashell_root,
                        "robodojo_root": robodojo_root,
                        "policy_python": policy_python,
                        "sam3_url": sam3_url,
                        "sam3_port_base": int(args.sam3_port_base),
                        "endpoints_file": endpoints_file,
                        "serving_profile_file": serving_profile_file,
                        "expected_provenance": _build_expected_provenance(
                            serving_probe,
                            ep_url=ep_api,
                            sam3_url=sam3_url,
                        ),
                    }
                ).encode("utf-8")

                pre_existing_mtimes = {
                    _reject_dev_shm_path(p, label="result.json"): p.stat().st_mtime_ns
                    for p in discover_result_files(ep_out_dir)
                }
                t0 = time.monotonic()
                rc, sub_errs = _run_supervised_subprocess(
                    cmd,
                    cwd=repo_root,
                    env=env,
                    stdin_bytes=worker_payload,
                    baseline_shm=baseline_shm,
                    log_path=log_path,
                    active_procs=active_procs,
                    proc_lock=proc_lock,
                    abort_evt=abort_evt,
                    install_signal_handlers=False,
                    timeout_s=_episode_watchdog_timeout_s(args.budget_s) + 30.0,
                )
                if sub_errs:
                    with lock:
                        worker_errors.extend(sub_errs)
                    abort_evt.set()
                dt = time.monotonic() - t0
                res_p = None
                if not _check_shm_guard(f"slot={slot} post-episode") and rc == 0 and not abort_evt.is_set():
                    res_p = _validate_and_stamp_episode_result(
                        ep_out_dir,
                        task=task,
                        seed=seed,
                        layout=layout_int,
                        bench=cfg.bench,
                        run_fingerprint=run_fp,
                        verified_serving_model=str(serving_probe["verified_serving_model"]),
                        verified_serving_profile=str(serving_probe["verified_serving_profile"]),
                        pre_existing_mtimes=pre_existing_mtimes,
                    )
                ep_ok = (rc == 0) and (res_p is not None) and (not abort_evt.is_set())
                with lock:
                    stats["done"] += 1
                    if ep_ok:
                        stats["ok"] += 1
                    else:
                        stats["fail"] += 1
                print(
                    f"[{'OK' if ep_ok else 'ERR'}] ({idx+1}/{len(episodes)}) "
                    f"{task} s={seed} gpu={gpu} rc={rc} {dt:.1f}s",
                    flush=True,
                )
        except Exception as exc:
            with lock:
                worker_errors.append(f"slot={slot}: {type(exc).__name__}: {exc}")
                stats["fail"] += 1
            abort_evt.set()
            _terminate_active_procs(active_procs, proc_lock)

    interrupted_sig: list[int] = []
    prev_sig_handlers: dict[int, Any] = {}

    def _on_signal(signum: int, _frame: Any) -> None:
        if not interrupted_sig:
            interrupted_sig.append(signum)
        abort_evt.set()
        _terminate_active_procs(active_procs, proc_lock)

    is_main = threading.current_thread() is threading.main_thread()
    if is_main:
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                prev_sig_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, _on_signal)
            except Exception:
                pass

    pre_ram_batch, pre_shm_batch = read_mem_shm_pct()
    if pre_ram_batch >= 95.0 or pre_shm_batch >= 95.0:
        raise RuntimeError(
            f"Pre-launch resource guard abort: RAM={pre_ram_batch:.1f}% SHM={pre_shm_batch:.1f}% >= 95%"
        )

    monitor_t = threading.Thread(target=monitor_loop, daemon=True)
    threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(workers)]
    try:
        monitor_t.start()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        stop_monitor_evt.set()
        monitor_t.join(timeout=2.0)
        if interrupted_sig:
            _terminate_active_procs(active_procs, proc_lock)
        for sig, prev_h in prev_sig_handlers.items():
            try:
                signal.signal(sig, prev_h)
            except Exception:
                pass

    summary = summarize_run(
        args.ablation,
        out_dir,
        manifest=manifest_path,
        episodes_limit=args.episodes_limit,
        run_fingerprint=run_fp,
        default_layout=(0 if cfg.bench == "robodojo" else None),
        bench=cfg.bench,
        allow_empty=(stats["ok"] == 0 and stats["skipped"] == 0),
        require_telemetry=True,
    )
    summary_path = _reject_dev_shm_path(out_dir / "summary.json", label="summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    all_accounted = stats["done"] >= len(episodes)
    print(
        f"[DONE] ablation={args.ablation} stats={json.dumps(stats)} "
        f"worker_errors={len(worker_errors)} summary={json.dumps(summary)}",
        flush=True,
    )
    if worker_errors:
        print(f"[WORKER-ERRORS] {worker_errors}", flush=True)
    return 0 if (stats["fail"] == 0 and not worker_errors and all_accounted and not abort_evt.is_set()) else 1


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    require_bytecode_disabled_for_cli()
    _sanitize_process_shm_env_early()
    _cli_ro_ok, _ = verify_kernel_shm_readonly()
    if not _cli_ro_ok and not _self_no_new_privs():
        _cli_cache = _reject_dev_shm_path("/var/tmp/flashcua_shm_iso", label="cli_shm_cache_root")
        _cli_wrapped = wrap_command_readonly_shm(
            [sys.executable, "-B", "-m", "flashcua_rua.eval_runner", *sys.argv[1:]],
            cache_root=_cli_cache,
        )
        raise SystemExit(subprocess.call(_cli_wrapped))
    sys.exit(main())
