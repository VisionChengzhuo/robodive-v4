"""vLLM serving profiles, canonical live schema, fallback ladder, and hardware/guard helpers.

Designed for ``SenseNova-RoboRSI-27B`` (``qwen3_5`` Gated DeltaNet + full attention
hybrid) on RTX 5000 Pro (Blackwell 72GB) and Yinhe H200 (141GB) GPUs.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence, Set as AbstractSet
from dataclasses import dataclass
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import socket
import stat as stat_mod
import subprocess
import sys
import tempfile
from types import MappingProxyType
from typing import Any
import urllib.request

from .config import (
    FALLBACK_PROFILE_ORDER,
    PROFILE_ALIASES,
    SERVING_PROFILE_REGISTRY,
    _parse_yinhe_mountinfo_line,
    build_yinhe_scheduler_proof,
    contains_forbidden_mode_text,
    normalize_gpu_type,
    resolve_serving_profile_alias,
    validate_serving_profile_name,
)
from .shm_isolation import is_dev_shm_path


DEFAULT_LIMIT_MM_IMAGES: int = 96

_ALLOWED_QUANTIZATIONS = frozenset({"fp8", "compressed-tensors", "awq", "gptq", "bitsandbytes"})
_ALLOWED_DTYPES = frozenset({"bfloat16", "float16", "auto"})
_ALLOWED_KV_CACHE_DTYPES = frozenset({"auto", "fp8", "fp8_e4m3", "fp8_e5m2"})
_ALLOWED_MAMBA_CACHE_MODES = frozenset({"none", "align", "all", "unsupported"})
_ALLOWED_MM_CACHE_TYPES = frozenset({"lru", "fifo"})
_ALLOWED_SPEC_KEYS = frozenset({"method", "num_speculative_tokens", "prompt_lookup_min", "prompt_lookup_max"})
_ALLOWED_PYTHON_PREFIXES = (
    "/usr/bin/",
    "/usr/local/bin/",
    "/opt/sglang/bin/",
    "/opt/fast_rua_work/",
    "/opt/fast_rua_robodojo/",
    "/opt/dsv41_venv/",
    "/ytech_m2v5_hdd/",
    "/ytech_m2v5_hdd/tcz/",
    "/ytech_m2v8_hdd/",
    "/ytech_m2v8_hdd/tcz/",
    "/m2v_intern/",
    "/m2v_intern/tcz/",
    "/mnt/project/humanoid-vla/",
)
_EXACT_ALLOWED_PYTHON_WRAPPERS = frozenset({
    "/var/tmp/nvidia590_userlibs/python_isaac_5kpro.sh",
})
_ALLOWED_PYTHON_BASENAME_RE = re.compile(r"^python(?:\d+(?:\.\d+)*)?$")
_MANAGED_VLLM_FLAGS = frozenset({
    "--host",
    "--port",
    "--model",
    "--served-model-name",
    "--chat-template",
    "--generation-config",
    "--tensor-parallel-size",
    "--seed",
    "--dtype",
    "--max-model-len",
    "--max-num-seqs",
    "--gpu-memory-utilization",
    "--quantization",
    "--kv-cache-dtype",
    "--mamba-cache-mode",
    "--enable-prefix-caching",
    "--enable-chunked-prefill",
    "--no-enable-chunked-prefill",
    "--max-num-batched-tokens",
    "--mm-processor-cache-gb",
    "--mm-processor-cache-type",
    "--speculative-config",
    "--enforce-eager",
    "--disable-custom-all-reduce",
    "--enable-auto-tool-choice",
    "--tool-call-parser",
    "--reasoning-parser",
    "--structured-outputs-config",
    "--mm-tensor-ipc",
    "--skip-mm-profiling",
    "--limit-mm-per-prompt",
})
_ALLOWED_EXTRA_VALUE_FLAGS = frozenset({
    "--attention-backend",
    "--kv-cache-metrics",
    "--gdn-prefill-backend",
    "--mamba-cache-dtype",
})
_ALLOWED_EXTRA_BOOL_FLAGS = frozenset({
    "--trust-remote-code",
    "--disable-log-requests",
    "--enable-mamba-shared-prefix-checkpoint",
    "--disable-prefix-caching",
    "--no-enable-prefix-caching",
})
_REQUIRED_LIVE_PARAM_KEYS = (
    "effective_profile",
    "model",
    "model_path",
    "port",
    "dtype",
    "tp_size",
    "quantization",
    "kv_cache_dtype",
    "max_model_len",
    "max_num_seqs",
    "gpu_memory_utilization",
    "limit_mm_images",
    "enable_prefix_caching",
    "disable_custom_all_reduce",
    "enforce_eager",
    "mamba_cache_mode",
    "speculative_config",
    "endpoint_host",
    "listen_host",
    "node_host",
    "generated_at",
)
_FORBIDDEN_SHM_PATTERN = ("shm", "shared_memory", "/dev/shm")


def _check_no_shm_token(label: str, text: str) -> None:
    low = text.lower()
    for bad in _FORBIDDEN_SHM_PATTERN:
        if bad in low:
            raise ValueError(f"Shared-memory token {bad!r} is forbidden in {label}: {text!r}")


def validate_extra_args(extra_args: Sequence[str]) -> tuple[str, ...]:
    """Validate optional vLLM extra CLI arguments against strict allowlists."""
    idx = 0
    extra = tuple(str(tok) for tok in extra_args)
    seen_extra_flags: set[str] = set()
    while idx < len(extra):
        tok = extra[idx]
        if contains_forbidden_mode_text(tok):
            raise ValueError(f"Forbidden token in extra_args: {tok!r}")
        _check_no_shm_token("extra_args", tok)
        flag_name = tok.split("=", 1)[0]
        if flag_name in _MANAGED_VLLM_FLAGS:
            raise ValueError(f"Duplicate/managed CLI flag not allowed in extra_args: {flag_name!r}")
        if flag_name in seen_extra_flags:
            raise ValueError(f"Duplicate flag in extra_args: {flag_name!r}")
        seen_extra_flags.add(flag_name)
        if flag_name in _ALLOWED_EXTRA_BOOL_FLAGS:
            if "=" in tok:
                raise ValueError(f"Boolean extra_args flag {flag_name!r} does not take a value")
            idx += 1
            continue
        if flag_name in _ALLOWED_EXTRA_VALUE_FLAGS:
            if "=" in tok:
                val = tok.split("=", 1)[1]
            else:
                if idx + 1 >= len(extra):
                    raise ValueError(f"extra_args flag {flag_name!r} missing value")
                idx += 1
                val = extra[idx]
            if contains_forbidden_mode_text(val):
                raise ValueError(f"Forbidden value in extra_args for {flag_name!r}: {val!r}")
            _check_no_shm_token(f"extra_args[{flag_name}]", val)
            idx += 1
            continue
        raise ValueError(f"Disallowed extra_args flag {tok!r}")
    return extra


def validate_serving_profile_policy(prof: ServingProfile) -> ServingProfile:
    """Validate complete custom or preset ``ServingProfile`` schema (P1-3 / P2-1 / P2-16)."""
    if not isinstance(prof.name, str) or not prof.name.strip():
        raise ValueError("ServingProfile.name must be a non-empty string")
    if contains_forbidden_mode_text(prof.name):
        raise ValueError(f"ServingProfile.name {prof.name!r} contains forbidden mode token")
    _check_no_shm_token("ServingProfile.name", prof.name)
    normalize_gpu_memory_utilization(prof.gpu_memory_utilization)

    if prof.quantization is not None:
        if not isinstance(prof.quantization, str) or not prof.quantization.strip():
            raise ValueError(f"Unsupported quantization {prof.quantization!r}")
        _check_no_shm_token("quantization", prof.quantization)
        if prof.quantization not in _ALLOWED_QUANTIZATIONS:
            raise ValueError(f"Unsupported quantization {prof.quantization!r}")
    if not isinstance(prof.dtype, str) or prof.dtype not in _ALLOWED_DTYPES:
        raise ValueError(f"Unsupported dtype {prof.dtype!r}")
    _check_no_shm_token("dtype", prof.dtype)
    if prof.kv_cache_dtype is not None:
        _check_no_shm_token("kv_cache_dtype", prof.kv_cache_dtype)
        if prof.kv_cache_dtype not in _ALLOWED_KV_CACHE_DTYPES:
            raise ValueError(f"Unsupported kv_cache_dtype {prof.kv_cache_dtype!r}")
    if prof.mamba_cache_mode is not None:
        _check_no_shm_token("mamba_cache_mode", prof.mamba_cache_mode)
        if prof.mamba_cache_mode not in _ALLOWED_MAMBA_CACHE_MODES:
            raise ValueError(f"Unsupported mamba_cache_mode {prof.mamba_cache_mode!r}")
    if prof.mm_processor_cache_type is not None:
        _check_no_shm_token("mm_processor_cache_type", prof.mm_processor_cache_type)
        if prof.mm_processor_cache_type not in _ALLOWED_MM_CACHE_TYPES:
            raise ValueError(f"Unsupported mm_processor_cache_type {prof.mm_processor_cache_type!r}")
    if isinstance(prof.mm_processor_cache_gb, bool) or not isinstance(prof.mm_processor_cache_gb, (int, float)):
        raise ValueError(f"Invalid mm_processor_cache_gb {prof.mm_processor_cache_gb!r}")
    if not math.isfinite(float(prof.mm_processor_cache_gb)) or float(prof.mm_processor_cache_gb) < 0.0 or float(prof.mm_processor_cache_gb) > 64.0:
        raise ValueError(f"Invalid mm_processor_cache_gb {prof.mm_processor_cache_gb!r}")

    for b_name in ("enable_prefix_caching", "enforce_eager", "enable_chunked_prefill"):
        if not isinstance(getattr(prof, b_name), bool):
            raise ValueError(f"ServingProfile.{b_name} must be bool, got {getattr(prof, b_name)!r}")
    for i_name in ("max_num_batched_tokens", "max_model_len", "max_num_seqs", "limit_mm_images"):
        iv = getattr(prof, i_name)
        if isinstance(iv, bool) or not isinstance(iv, int) or iv <= 0:
            raise ValueError(f"ServingProfile.{i_name} must be positive int, got {iv!r}")

    if prof.speculative_config is not None:
        if not isinstance(prof.speculative_config, Mapping):
            raise ValueError("speculative_config must be a mapping")
        unknown_keys = set(prof.speculative_config.keys()) - _ALLOWED_SPEC_KEYS
        if unknown_keys:
            raise ValueError(f"Disallowed speculative_config keys: {sorted(unknown_keys)}")
        spec_method = prof.speculative_config.get("method")
        if spec_method not in ("ngram", "qwen3_5_mtp"):
            raise ValueError(
                f"Only speculative method in ('ngram', 'qwen3_5_mtp') is allowed, got {spec_method!r}"
            )
        n_tok = prof.speculative_config.get("num_speculative_tokens")
        if isinstance(n_tok, bool) or not isinstance(n_tok, int) or not (1 <= n_tok <= 8):
            raise ValueError(f"num_speculative_tokens must be int in [1, 8], got {n_tok!r}")
        if spec_method == "ngram":
            p_max = prof.speculative_config.get("prompt_lookup_max")
            if isinstance(p_max, bool) or not isinstance(p_max, int) or not (1 <= p_max <= 16):
                raise ValueError(f"prompt_lookup_max must be int in [1, 16], got {p_max!r}")
            p_min = prof.speculative_config.get("prompt_lookup_min")
            if p_min is not None:
                if isinstance(p_min, bool) or not isinstance(p_min, int) or not (1 <= p_min <= p_max):
                    raise ValueError(f"prompt_lookup_min must be int in [1, {p_max}], got {p_min!r}")

    validate_extra_args(prof.extra_args)
    return prof


def normalize_gpu_memory_utilization(value: float) -> float:
    """Validate and normalize GPU memory utilization consistently across CLI and provenance."""
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"gpu_memory_utilization must be finite, got {value!r}")
    rounded = round(val, 4)
    if not (0.05 < rounded <= 0.99):
        raise ValueError(
            f"gpu_memory_utilization must be in (0.05, 0.99] after rounding, got {value!r} (-> {rounded})"
        )
    return rounded


@dataclass(frozen=True)
class ServingProfile:
    name: str
    quantization: str | None = None
    kv_cache_dtype: str | None = None
    speculative_config: Mapping[str, Any] | None = None
    mamba_cache_mode: str = "align"
    enable_prefix_caching: bool = True
    mm_processor_cache_gb: float = 4.0
    mm_processor_cache_type: str = "lru"
    enforce_eager: bool = False
    enable_chunked_prefill: bool = True
    max_num_batched_tokens: int = 8192
    gpu_memory_utilization: float = 0.88
    dtype: str = "bfloat16"
    max_model_len: int = 65536
    max_num_seqs: int = 8
    limit_mm_images: int = DEFAULT_LIMIT_MM_IMAGES
    extra_args: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        validate_serving_profile_policy(self)


def _serving_profile_from_meta(meta: Mapping[str, Any]) -> ServingProfile:
    raw_spec = meta.get("speculative_config")
    spec = MappingProxyType(dict(raw_spec)) if isinstance(raw_spec, Mapping) else None
    return ServingProfile(
        name=str(meta["name"]),
        quantization=meta.get("quantization"),
        kv_cache_dtype=meta.get("kv_cache_dtype"),
        speculative_config=spec,
        mamba_cache_mode=str(meta.get("mamba_cache_mode", "align")),
        enable_prefix_caching=bool(meta.get("enable_prefix_caching", True)),
        mm_processor_cache_gb=float(meta.get("mm_processor_cache_gb", 4.0)),
        enforce_eager=bool(meta.get("enforce_eager", False)),
    )


def _build_fallback_ladder() -> tuple[ServingProfile, ...]:
    return tuple(
        _serving_profile_from_meta(SERVING_PROFILE_REGISTRY[pname])
        for pname in FALLBACK_PROFILE_ORDER
    )


FALLBACK_LADDER: tuple[ServingProfile, ...] = _build_fallback_ladder()

PROFILES_BY_NAME: Mapping[str, ServingProfile] = MappingProxyType(
    {
        **{p.name: p for p in FALLBACK_LADDER},
        **{
            str(meta["name"]): _serving_profile_from_meta(meta)
            for pname, meta in SERVING_PROFILE_REGISTRY.items()
            if str(meta["name"]) not in FALLBACK_PROFILE_ORDER
        },
    }
)

_EXPLICIT_BRANCH_LADDERS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "fp8_kvfp8_plain": ("fp8_kvfp8_plain", "fp8_plain", "bf16_plain", "bf16_eager"),
        "fp8_plain": ("fp8_plain", "bf16_plain", "bf16_eager"),
        "bf16_mtp": ("bf16_mtp", "bf16_plain", "bf16_eager"),
    }
)


def resolve_serving_profile_name(name: str) -> str:
    return resolve_serving_profile_alias(name)


def get_serving_profile(name: str) -> ServingProfile:
    validated = validate_serving_profile_name(name)
    resolved = resolve_serving_profile_name(validated)
    if resolved not in PROFILES_BY_NAME:
        valid = ", ".join(PROFILES_BY_NAME.keys())
        raise ValueError(f"Unknown serving profile {name!r}; expected one of: {valid}")
    return PROFILES_BY_NAME[resolved]


def ladder_from(start_profile: str | None = None) -> tuple[ServingProfile, ...]:
    if not start_profile:
        return FALLBACK_LADDER
    validated = validate_serving_profile_name(start_profile)
    resolved = resolve_serving_profile_name(validated)
    if resolved in _EXPLICIT_BRANCH_LADDERS:
        branch_names = _EXPLICIT_BRANCH_LADDERS[resolved]
        missing = [bn for bn in branch_names if bn not in PROFILES_BY_NAME]
        if not missing:
            return tuple(PROFILES_BY_NAME[bn] for bn in branch_names)
    names = [p.name for p in FALLBACK_LADDER]
    if resolved not in names:
        valid = ", ".join(PROFILES_BY_NAME.keys())
        raise ValueError(f"Unknown start_profile {start_profile!r}; expected one of: {valid}")
    idx = names.index(resolved)
    return FALLBACK_LADDER[idx:]


get_fallback_profiles = ladder_from


def is_authorized_fallback(requested_profile: str, effective_profile: str) -> bool:
    """Return True iff ``effective_profile`` is on the authorized fallback ladder from ``requested_profile``."""
    try:
        req = get_serving_profile(requested_profile)
        eff = get_serving_profile(effective_profile)
    except ValueError:
        return False
    allowed = {p.name for p in ladder_from(req.name)}
    return eff.name in allowed


def verify_live_serving_params(profile: ServingProfile | str, live_meta: Mapping[str, Any]) -> None:
    """Validate complete reported live serving parameters against resolved ``ServingProfile`` (P1-13)."""
    if not isinstance(live_meta, Mapping) or not live_meta:
        raise ValueError("live_meta must be a non-empty mapping with complete serving parameters")
    prof = get_serving_profile(profile) if isinstance(profile, str) else validate_serving_profile_policy(profile)

    missing_keys = [k for k in _REQUIRED_LIVE_PARAM_KEYS if k not in live_meta]
    if missing_keys:
        raise ValueError(f"live_meta missing required serving fields: {missing_keys}")

    eff_raw = live_meta["effective_profile"]
    if not isinstance(eff_raw, str) or not eff_raw.strip():
        raise ValueError(f"Live effective_profile must be a non-empty string, got {eff_raw!r}")
    live_prof = get_serving_profile(eff_raw)
    if live_prof.name != prof.name:
        raise ValueError(
            f"Live effective_profile mismatch: expected {prof.name!r}, got {live_prof.name!r}"
        )

    if live_meta["quantization"] != prof.quantization:
        raise ValueError(
            f"Live quantization mismatch: expected {prof.quantization!r}, got {live_meta['quantization']!r}"
        )
    if live_meta["kv_cache_dtype"] != prof.kv_cache_dtype:
        raise ValueError(
            f"Live kv_cache_dtype mismatch: expected {prof.kv_cache_dtype!r}, got {live_meta['kv_cache_dtype']!r}"
        )

    max_len = live_meta["max_model_len"]
    if isinstance(max_len, bool) or not isinstance(max_len, int) or max_len <= 0:
        raise ValueError(f"Live max_model_len must be a positive int, got {max_len!r}")

    max_seqs = live_meta["max_num_seqs"]
    if isinstance(max_seqs, bool) or not isinstance(max_seqs, int) or max_seqs <= 0:
        raise ValueError(f"Live max_num_seqs must be a positive int, got {max_seqs!r}")

    gpu_util = live_meta["gpu_memory_utilization"]
    if isinstance(gpu_util, bool) or not isinstance(gpu_util, (int, float)):
        raise ValueError(f"Live gpu_memory_utilization must be float/int, got {gpu_util!r}")
    normalize_gpu_memory_utilization(float(gpu_util))

    if not isinstance(live_meta["enforce_eager"], bool):
        raise ValueError(f"Live enforce_eager must be bool, got {live_meta['enforce_eager']!r}")
    if live_meta["enforce_eager"] != bool(prof.enforce_eager):
        raise ValueError(
            f"Live enforce_eager mismatch: expected {prof.enforce_eager!r}, got {live_meta['enforce_eager']!r}"
        )

    live_spec = live_meta["speculative_config"]
    expected_spec = dict(prof.speculative_config) if prof.speculative_config is not None else None
    if expected_spec is None:
        if live_spec is not None:
            raise ValueError(f"Live speculative_config unexpected for {prof.name!r}: {live_spec!r}")
    else:
        if not isinstance(live_spec, Mapping) or dict(live_spec) != expected_spec:
            raise ValueError(
                f"Live speculative_config mismatch for {prof.name!r}: expected {expected_spec!r}, got {live_spec!r}"
            )

    if not isinstance(live_meta["enable_prefix_caching"], bool):
        raise ValueError(
            f"Live enable_prefix_caching must be bool, got {live_meta['enable_prefix_caching']!r}"
        )
    if live_meta["enable_prefix_caching"] != bool(prof.enable_prefix_caching):
        raise ValueError(
            f"Live enable_prefix_caching mismatch: expected {prof.enable_prefix_caching!r}, got {live_meta['enable_prefix_caching']!r}"
        )

    raw_unsupported = live_meta.get("unsupported_vllm_flags")
    unsupported_set: set[str] = set()
    if raw_unsupported is not None:
        if not isinstance(raw_unsupported, Sequence) or isinstance(raw_unsupported, (str, bytes)):
            raise ValueError(f"Live unsupported_vllm_flags must be a sequence of flag strings, got {raw_unsupported!r}")
        for uf in raw_unsupported:
            if not isinstance(uf, str) or not uf.strip().startswith("--"):
                raise ValueError(f"Invalid flag in live unsupported_vllm_flags: {uf!r}")
            unsupported_set.add(uf.strip())

    mamba_mode = live_meta["mamba_cache_mode"]
    expected_mamba_mode = str(prof.mamba_cache_mode)
    mamba_unsupported = "--mamba-cache-mode" in unsupported_set
    if not isinstance(mamba_mode, str) or (
        mamba_mode != expected_mamba_mode and not (mamba_unsupported and mamba_mode == "unsupported")
    ):
        raise ValueError(
            f"Live mamba_cache_mode mismatch: expected {prof.mamba_cache_mode!r}, got {mamba_mode!r}"
        )

    dtype_val = live_meta["dtype"]
    if not isinstance(dtype_val, str) or dtype_val != str(prof.dtype):
        raise ValueError(f"Live dtype mismatch: expected {prof.dtype!r}, got {dtype_val!r}")

    limit_mm = live_meta["limit_mm_images"]
    if isinstance(limit_mm, bool) or not isinstance(limit_mm, int) or limit_mm <= 0:
        raise ValueError(f"Live limit_mm_images must be a positive integer, got {limit_mm!r}")

    tp_size = live_meta["tp_size"]
    if isinstance(tp_size, bool) or not isinstance(tp_size, int) or tp_size < 1:
        raise ValueError(f"Live tp_size must be an integer >= 1, got {tp_size!r}")

    port_val = live_meta["port"]
    if isinstance(port_val, bool) or not isinstance(port_val, int) or not (1 <= port_val <= 65535):
        raise ValueError(f"Live port must be an integer in 1..65535, got {port_val!r}")

    if not isinstance(live_meta["disable_custom_all_reduce"], bool):
        raise ValueError(
            f"Live disable_custom_all_reduce must be bool, got {live_meta['disable_custom_all_reduce']!r}"
        )

    for str_key in ("model", "model_path", "listen_host"):
        sv = live_meta[str_key]
        if not isinstance(sv, str) or not sv.strip():
            raise ValueError(f"Live {str_key} must be a non-empty string, got {sv!r}")

    ep_host = live_meta["endpoint_host"]
    if not isinstance(ep_host, str) or not ep_host.strip() or ep_host.strip() in ("0.0.0.0", "::"):
        raise ValueError(f"Live endpoint_host must be non-wildcard reachable host, got {ep_host!r}")

    node_host = live_meta["node_host"]
    if (
        not isinstance(node_host, str)
        or not node_host.strip()
        or node_host.strip().lower() in ("0.0.0.0", "::", "127.0.0.1", "localhost", "::1")
    ):
        raise ValueError(f"Live node_host must be non-loopback/non-wildcard host, got {node_host!r}")

    # P1-01 / P1-02: Validate live generated_at freshness independently (never compare across static vs live).
    ts_val = parse_profile_timestamp(live_meta["generated_at"])
    if ts_val is None or not math.isfinite(ts_val):
        raise ValueError(f"Live generated_at timestamp missing or unparseable: {live_meta['generated_at']!r}")
    now_ts = datetime.now(timezone.utc).timestamp()
    if ts_val > now_ts + 30.0 or (now_ts - ts_val) > 600.0:
        raise ValueError(f"Stale or future live generated_at timestamp: {live_meta['generated_at']!r}")


def parse_profile_timestamp(raw_ts: Any) -> float | None:
    """Parse ISO-8601 string or numeric UNIX epoch seconds to UTC timestamp."""
    if isinstance(raw_ts, bool) or raw_ts is None:
        return None
    if isinstance(raw_ts, (int, float)):
        val = float(raw_ts)
        return val if math.isfinite(val) else None
    if isinstance(raw_ts, str):
        s = raw_ts.strip()
        if not s:
            return None
        try:
            fval = float(s)
            return fval if math.isfinite(fval) else None
        except ValueError:
            pass
        try:
            if s.endswith("Z"):
                s = s[:-1] + "+00:00"
            dt = datetime.fromisoformat(s)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except ValueError:
            return None
    return None


def build_effective_serving_metadata(
    profile: ServingProfile | str,
    *,
    served_model: str,
    model_path: str,
    listen_host: str,
    node_host: str,
    port: int,
    tp_size: int = 1,
    gpu_memory_utilization: float | None = None,
    max_model_len: int | None = None,
    max_num_seqs: int | None = None,
    limit_mm_images: int = DEFAULT_LIMIT_MM_IMAGES,
    disable_custom_all_reduce: bool = False,
    provenance_port: int | None = None,
    cluster: str | None = None,
    gpu_type: str | None = None,
    gpu_uuids: Sequence[str] | None = None,
    active_gpu_uuids: Sequence[str] | None = None,
    provenance_verified_by: str | None = None,
    scheduler_mount_proof: str | None = None,
    dlc_job_id: str | None = None,
    vllm_pid: int | None = None,
    mamba_cache_mode: str | None = None,
    unsupported_vllm_flags: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Build the single canonical effective serving metadata schema (P1-16)."""
    prof = get_serving_profile(profile) if isinstance(profile, str) else validate_serving_profile_policy(profile)
    eff_util = normalize_gpu_memory_utilization(
        float(gpu_memory_utilization) if gpu_memory_utilization is not None else prof.gpu_memory_utilization
    )
    eff_max_len = int(max_model_len) if max_model_len is not None else prof.max_model_len
    eff_max_seqs = int(max_num_seqs) if max_num_seqs is not None else prof.max_num_seqs
    eff_tp = int(tp_size)
    eff_port = int(port)
    eff_limit_mm = int(limit_mm_images)
    eff_listen = str(listen_host)
    endpoint_host = "127.0.0.1" if eff_listen in ("0.0.0.0", "::", "", "127.0.0.1", "localhost") else eff_listen
    eff_prov_port = int(provenance_port) if provenance_port is not None else (eff_port + 1000)
    eff_mamba_mode = str(mamba_cache_mode).strip() if (mamba_cache_mode is not None and str(mamba_cache_mode).strip()) else str(prof.mamba_cache_mode)
    if eff_mamba_mode not in _ALLOWED_MAMBA_CACHE_MODES:
        raise ValueError(f"Unsupported mamba_cache_mode {eff_mamba_mode!r}")

    payload: dict[str, Any] = {
        "ok": True,
        "effective_profile": prof.name,
        "model": str(served_model),
        "model_path": os.path.realpath(str(model_path)),
        "port": eff_port,
        "provenance_port": eff_prov_port,
        "provenance_url": f"http://{endpoint_host}:{eff_prov_port}/provenance",
        "dtype": str(prof.dtype),
        "tp_size": eff_tp,
        "quantization": prof.quantization,
        "kv_cache_dtype": prof.kv_cache_dtype,
        "max_model_len": eff_max_len,
        "max_num_seqs": eff_max_seqs,
        "gpu_memory_utilization": eff_util,
        "limit_mm_images": eff_limit_mm,
        "enable_prefix_caching": bool(prof.enable_prefix_caching),
        "disable_custom_all_reduce": bool(bool(disable_custom_all_reduce) and eff_tp > 1),
        "enforce_eager": bool(prof.enforce_eager),
        "mamba_cache_mode": eff_mamba_mode,
        "speculative_config": (dict(prof.speculative_config) if prof.speculative_config is not None else None),
        "listen_host": eff_listen,
        "endpoint_host": endpoint_host,
        "host": endpoint_host,
        "node_host": str(node_host),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    if unsupported_vllm_flags:
        payload["unsupported_vllm_flags"] = [str(f).strip() for f in unsupported_vllm_flags if str(f).strip()]
    if cluster is not None:
        payload["cluster"] = str(cluster)
    if gpu_type is not None:
        payload["gpu_type"] = str(gpu_type)
    if gpu_uuids is not None:
        payload["gpu_uuids"] = [str(u) for u in gpu_uuids if str(u)]
    if active_gpu_uuids is not None:
        payload["active_gpu_uuids"] = [str(u) for u in active_gpu_uuids if str(u)]
    if provenance_verified_by is not None:
        payload["provenance_verified_by"] = str(provenance_verified_by)
    if scheduler_mount_proof is not None:
        payload["scheduler_mount_proof"] = str(scheduler_mount_proof)
    if dlc_job_id is not None:
        payload["dlc_job_id"] = dlc_job_id or None
    if vllm_pid is not None:
        payload["vllm_pid"] = int(vllm_pid)
        payload["vllm_pid_bound"] = True
    return payload


def select_verified_gpus(
    nvidia_smi_csv: str,
    tp_size: int,
    *,
    cuda_visible_devices: str | None = None,
    cluster_env: str | None = None,
) -> tuple[str, list[str], str]:
    """Parse ``nvidia-smi`` CSV rows, enforce GPU allowlist, and determine cluster tag."""
    rows: list[tuple[str, str, str]] = []
    for line in str(nvidia_smi_csv or "").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            rows.append((parts[0], parts[1], ",".join(parts[2:]).strip()))
    if not rows:
        raise ValueError("ABORT: empty GPU table from nvidia-smi")

    vis = (os.environ.get("CUDA_VISIBLE_DEVICES", "") if cuda_visible_devices is None else str(cuda_visible_devices)).strip()
    if vis and vis.lower() not in ("all",):
        if vis == "NoDevFiles":
            raise ValueError("ABORT: CUDA_VISIBLE_DEVICES=NoDevFiles")
        selected: list[tuple[str, str, str]] = []
        by_idx = {r[0]: r for r in rows}
        by_uuid = {r[1]: r for r in rows}
        for tok in [t.strip() for t in vis.split(",") if t.strip()]:
            if tok in by_idx:
                selected.append(by_idx[tok])
            elif tok in by_uuid:
                selected.append(by_uuid[tok])
            else:
                raise ValueError(f"ABORT: CUDA_VISIBLE_DEVICES entry {tok!r} not found in nvidia-smi")
    else:
        selected = rows

    if not selected:
        raise ValueError("ABORT: no physical GPUs selected")

    gpu_types: set[str] = set()
    uuids: list[str] = []
    for idx, uuid, name in selected:
        try:
            canon = normalize_gpu_type(name)
        except ValueError as exc:
            raise ValueError(f"ABORT: GPU index {idx}: {exc}") from exc
        gpu_types.add(canon)
        uuids.append(uuid)

    if len(gpu_types) != 1:
        raise ValueError(f"ABORT: heterogeneous GPU types not allowed ({sorted(gpu_types)})")

    if len(uuids) < int(tp_size):
        raise ValueError(f"ABORT: tp-size={tp_size} exceeds selected verified GPUs ({len(uuids)})")

    gpu_type_one = next(iter(gpu_types))
    expected_cluster = "kml_5kpro" if gpu_type_one == "RTX PRO 5000" else "yinhe_dlc"
    env_cluster = (os.environ.get("FLASHCUA_CLUSTER", "") if cluster_env is None else str(cluster_env)).strip()
    eff_cluster = env_cluster or expected_cluster
    return gpu_type_one, uuids, eff_cluster


def validate_serving_python_executable(raw_bin: str) -> str:
    """Validate that ``--python-bin`` / ``HELPER_PY`` points to an allowlisted non-SHM Python binary (P0-08)."""
    import shutil
    import stat as stat_mod

    raw = str(raw_bin or "").strip()
    if not raw or any(ch.isspace() for ch in raw):
        raise ValueError(f"Invalid empty/whitespace python executable: {raw_bin!r}")
    if is_dev_shm_path(raw):
        raise ValueError(f"Refusing /dev/shm python executable: {raw_bin!r}")
    resolved_cmd = shutil.which(raw) if "/" not in raw else raw
    if not resolved_cmd:
        raise ValueError(f"Python executable not found: {raw_bin!r}")
    expanded = os.path.expanduser(resolved_cmd)
    abs_cmd = os.path.abspath(expanded)
    is_exact_wrapper_cand = abs_cmd in _EXACT_ALLOWED_PYTHON_WRAPPERS
    if is_exact_wrapper_cand and os.path.islink(abs_cmd):
        raise ValueError(f"Refusing symlinked Python wrapper executable: {abs_cmd!r}")
    cur_dir = os.path.dirname(abs_cmd)
    while cur_dir and cur_dir != "/":
        if os.path.exists(cur_dir):
            dst = os.lstat(cur_dir)
            if is_exact_wrapper_cand and stat_mod.S_ISLNK(dst.st_mode):
                raise ValueError(f"Refusing symlinked directory in Python wrapper path: {cur_dir!r}")
            allow_sticky_var_tmp = (
                is_exact_wrapper_cand
                and cur_dir == "/var/tmp"
                and (dst.st_mode & stat_mod.S_ISVTX) != 0
            )
            if (dst.st_mode & 0o002) != 0 and not allow_sticky_var_tmp:
                raise ValueError(f"Refusing world-writable directory in python path: {cur_dir!r}")
        parent = os.path.dirname(cur_dir)
        if parent == cur_dir:
            break
        cur_dir = parent
    real = os.path.realpath(abs_cmd)
    if is_dev_shm_path(real):
        raise ValueError(f"Refusing SHM-backed python executable: {raw_bin!r} -> {real!r}")
    try:
        st = os.stat(real)
    except OSError as exc:
        raise ValueError(f"Cannot stat python executable {raw_bin!r}: {exc}") from exc
    if not stat_mod.S_ISREG(st.st_mode) or not os.access(real, os.X_OK):
        raise ValueError(f"Python executable is not an executable regular file: {real!r}")
    if (st.st_mode & 0o022) != 0:
        raise ValueError(f"Refusing group/world-writable python executable: {real!r}")
    if st.st_uid not in (0, os.geteuid()):
        raise ValueError(f"Refusing untrusted-owner python executable: {real!r} (uid={st.st_uid})")
    is_exact_wrapper = is_exact_wrapper_cand and real == abs_cmd
    if not is_exact_wrapper and not _ALLOWED_PYTHON_BASENAME_RE.match(os.path.basename(real)):
        raise ValueError(f"Executable basename must be a Python interpreter, got {os.path.basename(real)!r}")
    sys_real = os.path.realpath(sys.executable)
    allowed = (
        is_exact_wrapper
        or real.startswith(_ALLOWED_PYTHON_PREFIXES)
        or (sys_real.startswith(_ALLOWED_PYTHON_PREFIXES) and real == sys_real)
    )
    if not allowed:
        raise ValueError(
            f"Python executable {real!r} is outside allowlisted system/cluster roots {_ALLOWED_PYTHON_PREFIXES}"
        )
    return real


def extract_validated_hardware_fields(
    hw_json_str: str,
    *,
    dlc_job_id: str | None = None,
    mountinfo_path: str = "/proc/self/mountinfo",
) -> list[str]:
    """Extract NUL-exportable verified hardware provenance fields with canonical full mountinfo proof (P1-01)."""
    d = json.loads(hw_json_str)
    if not isinstance(d, dict) or not d.get("ok"):
        raise ValueError("Hardware validation output is not ok")
    gpu_type = normalize_gpu_type(str(d["gpu_type"]))
    prov = d.get("yinhe_reason") if gpu_type == "H200" else "nvidia_smi:rtx_pro_5000"
    eff_dlc = (os.environ.get("DLC_JOB_ID", "") if dlc_job_id is None else str(dlc_job_id)).strip()
    mount_proof = str(d.get("scheduler_mount_proof") or "").strip()
    if not mount_proof:
        try:
            with open(mountinfo_path, "r", encoding="utf-8", errors="replace") as f:
                for ln in f:
                    if _parse_yinhe_mountinfo_line(ln):
                        mount_proof = ln.strip()
                        break
        except OSError:
            pass
    if gpu_type == "H200" and not mount_proof.startswith("{"):
        nh = str(d.get("node_host") or "").strip()
        raw_uuids = d.get("gpu_uuids")
        if isinstance(raw_uuids, str):
            uuids_list = [u.strip() for u in raw_uuids.split(",") if u.strip()]
        elif isinstance(raw_uuids, (list, tuple)):
            uuids_list = [str(u).strip() for u in raw_uuids if str(u).strip()]
        else:
            uuids_list = []
        if nh and uuids_list:
            mount_proof = build_yinhe_scheduler_proof(
                node_host=nh,
                gpu_uuids=uuids_list,
                mountinfo_row=mount_proof if _parse_yinhe_mountinfo_line(mount_proof) else "",
            )
    if gpu_type == "H200" and not mount_proof:
        raise ValueError("H200 requires a complete validated Yinhe /proc/self/mountinfo or scheduler JSON proof")
    if not mount_proof:
        mount_proof = "local_non_yinhe"
    return [gpu_type, str(d["cluster"]), str(prov), eff_dlc, mount_proof]


def check_pod_resource_guard(
    *,
    max_shm_bytes: int | None = None,
    max_ram_bytes: int | None = None,
    meminfo_path: str = "/proc/meminfo",
    shm_path: str = "/dev/shm",
    cgroup_root: str = "/sys/fs/cgroup",
    proc_cgroup_path: str = "/proc/self/cgroup",
) -> tuple[str, str]:
    """Evaluate Pod RAM and ``/dev/shm`` occupancy against 85%/95% KML thresholds, failing closed on read errors (P1-05)."""
    def _read_strict_text(path: str) -> str:
        with open(path, "r", encoding="utf-8") as f:
            return f.read().strip()

    meminfo: dict[str, int] = {}
    try:
        with open(meminfo_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split(":")
                if len(parts) == 2:
                    num = parts[1].strip().split()[0]
                    meminfo[parts[0].strip()] = int(num) * 1024
    except Exception as exc:
        raise RuntimeError(f"Failed reading {meminfo_path}: {exc}") from exc

    host_mem_total = meminfo.get("MemTotal", 0)
    if host_mem_total <= 0:
        raise RuntimeError(f"Missing MemTotal in {meminfo_path}")
    if "MemAvailable" not in meminfo or meminfo["MemAvailable"] < 0:
        raise RuntimeError(f"Missing MemAvailable in {meminfo_path}")
    host_mem_avail = meminfo["MemAvailable"]
    ram_used = max(0, host_mem_total - host_mem_avail)
    ram_limit = host_mem_total

    v2_rel = ""
    v1_mem_rel = ""
    if os.path.isfile(proc_cgroup_path):
        try:
            for ln in _read_strict_text(proc_cgroup_path).splitlines():
                cols = ln.split(":", 2)
                if len(cols) != 3:
                    continue
                if cols[0] == "0" and cols[1] == "":
                    v2_rel = cols[2].strip()
                elif "memory" in cols[1].split(","):
                    v1_mem_rel = cols[2].strip()
        except Exception as exc:
            raise RuntimeError(f"Failed reading {proc_cgroup_path}: {exc}") from exc

    def _cg_dir(sub_base: str, rel: str) -> str:
        rel_clean = rel.lstrip("/")
        if rel_clean:
            cand = os.path.join(sub_base, rel_clean)
            if os.path.isdir(cand):
                return cand
        return sub_base

    cg2_dir = _cg_dir(cgroup_root, v2_rel)
    cg2_cur_path = os.path.join(cg2_dir, "memory.current")
    cg2_max_path = os.path.join(cg2_dir, "memory.max")
    cg1_dir = _cg_dir(os.path.join(cgroup_root, "memory"), v1_mem_rel)
    cg1_cur_path = os.path.join(cg1_dir, "memory.usage_in_bytes")
    cg1_max_path = os.path.join(cg1_dir, "memory.limit_in_bytes")

    found_cgroup = False
    if os.path.exists(cg2_cur_path) or os.path.exists(cg2_max_path):
        try:
            ram_used = int(_read_strict_text(cg2_cur_path))
            raw_max = _read_strict_text(cg2_max_path)
        except Exception as exc:
            raise RuntimeError(f"Failed reading cgroup v2 memory files ({cg2_dir}): {exc}") from exc
        if raw_max != "max":
            try:
                cg2_max = int(raw_max)
            except ValueError as exc:
                raise RuntimeError(f"Unparseable cgroup v2 memory.max={raw_max!r}") from exc
            if cg2_max <= 0:
                raise RuntimeError(f"Invalid non-positive cgroup v2 memory.max={cg2_max}")
            ram_limit = min(ram_limit, cg2_max)
        found_cgroup = True
    elif os.path.exists(cg1_cur_path) or os.path.exists(cg1_max_path):
        try:
            ram_used = int(_read_strict_text(cg1_cur_path))
            cg1_max = int(_read_strict_text(cg1_max_path))
        except Exception as exc:
            raise RuntimeError(f"Failed reading cgroup v1 memory files ({cg1_dir}): {exc}") from exc
        if cg1_max <= 0:
            raise RuntimeError(f"Invalid non-positive cgroup v1 memory.limit_in_bytes={cg1_max}")
        if cg1_max < (1 << 60):
            ram_limit = min(ram_limit, cg1_max)
        found_cgroup = True

    if not found_cgroup and max_ram_bytes is None:
        raise RuntimeError(f"No readable cgroup v1/v2 memory controller under {cgroup_root!r}")

    if max_ram_bytes is None:
        ram_cap_env = os.environ.get("SERVE_MAX_RAM_BYTES", "").strip()
        if ram_cap_env:
            if not ram_cap_env.isdigit() or int(ram_cap_env) <= 0:
                raise RuntimeError(f"Invalid SERVE_MAX_RAM_BYTES={ram_cap_env!r}")
            max_ram_bytes = int(ram_cap_env)
    if max_ram_bytes is not None and max_ram_bytes > 0:
        ram_limit = min(ram_limit, int(max_ram_bytes))

    shm_used = 0
    shm_limit = 8_000_000_000
    if not os.path.isdir(shm_path):
        raise RuntimeError(f"Missing shm directory {shm_path!r}")
    try:
        st = os.statvfs(shm_path)
    except OSError as exc:
        raise RuntimeError(f"statvfs failed on {shm_path!r}: {exc}") from exc
    tmpfs_total = int(st.f_frsize) * int(st.f_blocks)
    tmpfs_free = int(st.f_frsize) * int(st.f_bfree)
    if tmpfs_total <= 0:
        raise RuntimeError(f"Invalid zero tmpfs total on {shm_path!r}")
    shm_limit = min(8_000_000_000, tmpfs_total)
    shm_used = max(0, tmpfs_total - tmpfs_free)

    if max_shm_bytes is None:
        shm_cap_env = os.environ.get("SERVE_MAX_SHM_BYTES", "").strip()
        if shm_cap_env:
            if not shm_cap_env.isdigit() or int(shm_cap_env) <= 0:
                raise RuntimeError(f"Invalid SERVE_MAX_SHM_BYTES={shm_cap_env!r}")
            max_shm_bytes = int(shm_cap_env)
    if max_shm_bytes is not None and max_shm_bytes > 0:
        shm_limit = min(shm_limit, int(max_shm_bytes))

    shm_pct = shm_used / shm_limit * 100.0
    ram_pct = ram_used / ram_limit * 100.0
    detail = f"ram={ram_pct:.1f}% ({ram_used}/{ram_limit}B), shm={shm_pct:.1f}% ({shm_used}/{shm_limit}B)"
    if shm_pct >= 95.0 or ram_pct >= 95.0:
        return "CRITICAL", detail
    if shm_pct >= 85.0 or ram_pct >= 85.0:
        return "WARN", detail
    return "OK", detail


def assert_port_free(host: str, port: int, *, timeout_s: float = 1.0) -> None:
    """Raise ``RuntimeError`` if TCP port ``host:port`` is already occupied."""
    probe_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    try:
        with socket.create_connection((probe_host, int(port)), timeout=timeout_s):
            raise RuntimeError(f"ABORT: port {probe_host}:{port} is already occupied before launch")
    except OSError:
        return


def probe_vllm_ready(host: str, port: int, expected_model: str, *, timeout_s: float = 2.0) -> bool:
    """Return True iff ``/health`` is 200 and ``/v1/models`` serves ``expected_model``."""
    try:
        r1 = urllib.request.urlopen(f"http://{host}:{int(port)}/health", timeout=timeout_s)
        if r1.status != 200:
            return False
        r2 = urllib.request.urlopen(f"http://{host}:{int(port)}/v1/models", timeout=timeout_s)
        if r2.status != 200:
            return False
        data = json.loads(r2.read().decode("utf-8"))
        ids = [m.get("id") for m in (data.get("data") or []) if isinstance(m, dict)]
        return expected_model in ids
    except Exception:
        return False


def probe_http_ok(url: str, *, timeout_s: float = 2.0) -> bool:
    """Return True iff HTTP GET ``url`` returns status 200."""
    try:
        r = urllib.request.urlopen(url, timeout=timeout_s)
        return r.status == 200
    except Exception:
        return False


def write_verified_serving_profile_atomic(
    out_path: str | Path,
    payload: Mapping[str, Any],
) -> Path:
    """Atomically persist ``verified_serving_profile.json`` outside ``/dev/shm`` via mkstemp."""
    raw_out = os.fspath(out_path)
    real_parent = os.path.realpath(os.path.dirname(os.path.abspath(raw_out)))
    real_out = os.path.join(real_parent, os.path.basename(raw_out))
    if is_dev_shm_path(real_parent) or is_dev_shm_path(os.path.realpath(real_out)) or os.path.islink(raw_out):
        raise RuntimeError(f"ABORT: unsafe SERVING_PROFILE_OUT destination: {raw_out} -> {real_out}")
    fd, tmp_path = tempfile.mkstemp(prefix=".verified_profile_", suffix=".tmp", dir=real_parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(dict(payload), f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, real_out)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise
    return Path(real_out)


def collect_pid_and_descendants(root_pid: int) -> list[int]:
    """Return ``[root_pid, ...descendants]`` in deterministic BFS order from ``/proc``."""
    children: dict[int, list[int]] = {}
    try:
        names = os.listdir("/proc")
    except OSError:
        return [int(root_pid)]
    for name in names:
        if not name.isdigit():
            continue
        pid = int(name)
        try:
            with open(f"/proc/{pid}/stat", "r", encoding="utf-8", errors="replace") as f:
                st = f.read()
            rp = st.rfind(")")
            if rp < 0:
                continue
            fields = st[rp + 2 :].split()
            if len(fields) >= 2:
                ppid = int(fields[1])
                children.setdefault(ppid, []).append(pid)
        except OSError:
            continue
    seen: set[int] = {int(root_pid)}
    order: list[int] = [int(root_pid)]
    idx = 0
    while idx < len(order):
        cur = order[idx]
        idx += 1
        for ch in sorted(children.get(cur, ())):
            if ch not in seen:
                seen.add(ch)
                order.append(ch)
    return order


def _collect_proc_tree_pids(root_pid: int) -> set[int]:
    return set(collect_pid_and_descendants(root_pid))


def read_proc_cuda_visible_devices(pid: int) -> str | None:
    """Read ``CUDA_VISIBLE_DEVICES`` from ``/proc/<pid>/environ`` if readable."""
    try:
        with open(f"/proc/{pid}/environ", "rb") as f:
            raw = f.read()
    except OSError:
        return None
    for item in raw.split(b"\x00"):
        if item.startswith(b"CUDA_VISIBLE_DEVICES="):
            return item.split(b"=", 1)[1].decode("utf-8", "replace").strip()
    return None


def _read_proc_cuda_visible_devices(pid: int) -> str | None:
    return read_proc_cuda_visible_devices(pid)


def collect_listening_socket_inodes_and_uids(port: int) -> tuple[set[str], set[int]]:
    """Return ``(inodes, uids)`` for listening sockets on ``port`` from ``/proc/net/tcp{,6}``."""
    inodes: set[str] = set()
    uids: set[int] = set()
    for net_path in ("/proc/net/tcp", "/proc/net/tcp6"):
        if not os.path.isfile(net_path):
            continue
        try:
            with open(net_path, "r", encoding="utf-8", errors="replace") as f:
                lines = f.read().splitlines()
        except OSError:
            continue
        for line in lines[1:]:
            parts = line.split()
            if len(parts) < 10:
                continue
            local_addr, state, uid_raw, inode = parts[1], parts[3], parts[7], parts[9]
            if state != "0A" or ":" not in local_addr:
                continue
            try:
                p_val = int(local_addr.rsplit(":", 1)[1], 16)
            except ValueError:
                continue
            if p_val == int(port) and inode and inode != "0":
                inodes.add(inode)
                try:
                    uids.add(int(uid_raw))
                except ValueError:
                    pass
    return inodes, uids


def _collect_listening_socket_inodes_for_port(port: int) -> set[str]:
    inodes, _ = collect_listening_socket_inodes_and_uids(port)
    return inodes


def query_local_gpu_inventory() -> tuple[dict[str, str], dict[str, str]]:
    """Return ``(uuid_to_name, index_to_uuid)`` from ``nvidia-smi --query-gpu=index,uuid,name``."""
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,name", "--format=csv,noheader"],
        text=True,
        timeout=5,
    )
    uuid_to_name: dict[str, str] = {}
    idx_to_uuid: dict[str, str] = {}
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            idx, uuid, name = parts[0], parts[1], ",".join(parts[2:]).strip()
            if uuid:
                uuid_to_name[uuid] = name
                if idx:
                    idx_to_uuid[idx] = uuid
    return uuid_to_name, idx_to_uuid


def check_live_vllm_gpu_and_socket_binding(
    vllm_pid: int,
    *,
    expected_uuids: Sequence[str],
    gpu_type: str,
    vllm_port: int | None = None,
) -> tuple[bool, str, list[str], str | None]:
    """Verify live vLLM process tree on expected GPUs and require positive socket FD ownership (P1-03)."""
    try:
        canon_expected_gpu = normalize_gpu_type(gpu_type)
    except ValueError as exc:
        return False, f"Invalid expected gpu_type {gpu_type!r}: {exc}", [], None

    try:
        os.kill(vllm_pid, 0)
    except OSError as exc:
        return False, f"vllm_pid {vllm_pid} not running: {exc}", [], None

    tree_pids = collect_pid_and_descendants(vllm_pid)
    proc_vis = read_proc_cuda_visible_devices(vllm_pid)
    if proc_vis is not None and proc_vis:
        if "a800" in proc_vis.lower() or proc_vis == "NoDevFiles":
            return False, f"Invalid CUDA_VISIBLE_DEVICES={proc_vis!r} on vllm_pid={vllm_pid}", [], None
        vis_parts = [p.strip() for p in proc_vis.split(",") if p.strip()]
        if any(p.startswith("GPU-") and p not in expected_uuids for p in vis_parts):
            return False, f"CUDA_VISIBLE_DEVICES={proc_vis!r} mismatches expected {list(expected_uuids)}", [], None

    try:
        live, _idx_map = query_local_gpu_inventory()
    except Exception as exc:
        return False, f"nvidia-smi failed: {exc}", [], None

    for u in expected_uuids:
        name = live.get(u)
        if not name:
            return False, f"expected GPU UUID {u} missing from live nvidia-smi", [], None
        try:
            canon = normalize_gpu_type(name)
        except ValueError as exc:
            return False, f"live GPU validation failed at {u}: {exc}", [], None
        if canon != canon_expected_gpu:
            return False, f"live GPU type mismatch at {u}: {canon} != {canon_expected_gpu}", [], None

    try:
        apps_out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader"],
            text=True,
            timeout=5,
        )
    except Exception as exc:
        return False, f"nvidia-smi --query-compute-apps failed: {exc}", [], None

    tree_pid_set = set(tree_pids)
    active_tree_uuids: list[str] = []
    for line in apps_out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2 or not parts[0].isdigit():
            continue
        app_pid = int(parts[0])
        app_uuid = parts[1]
        if app_pid in tree_pid_set:
            if app_uuid not in expected_uuids:
                return False, f"vLLM process tree pid={app_pid} running on unauthorized GPU {app_uuid}", [], None
            app_name = live.get(app_uuid, "")
            try:
                if normalize_gpu_type(app_name) != canon_expected_gpu:
                    return False, f"vLLM process tree pid={app_pid} GPU type mismatch on {app_uuid}: {app_name}", [], None
            except ValueError as exc:
                return False, f"vLLM process tree pid={app_pid} GPU invalid on {app_uuid}: {exc}", [], None
            if app_uuid not in active_tree_uuids:
                active_tree_uuids.append(app_uuid)

    if not active_tree_uuids:
        return False, f"No active compute-app GPU binding found for vLLM process tree pid={vllm_pid}", [], None

    matched_inode: str | None = None
    if vllm_port is not None:
        if not os.path.isdir("/proc"):
            return False, f"/proc unavailable; cannot prove socket ownership on port {vllm_port}", [], None
        listen_inodes, _ = collect_listening_socket_inodes_and_uids(int(vllm_port))
        if not listen_inodes:
            return False, f"No listening socket on vllm_port={vllm_port} for pid={vllm_pid}", [], None
        saw_fd_read = False
        for tpid in tree_pids:
            fd_dir = f"/proc/{tpid}/fd"
            try:
                entries = os.listdir(fd_dir)
                saw_fd_read = True
            except OSError:
                continue
            for name in entries:
                try:
                    target = os.readlink(os.path.join(fd_dir, name))
                except OSError:
                    continue
                if target.startswith("socket:[") and target.endswith("]"):
                    ino = target[8:-1]
                    if ino in listen_inodes:
                        matched_inode = ino
                        break
            if matched_inode is not None:
                break
        if not saw_fd_read or matched_inode is None:
            return (
                False,
                f"vLLM process tree pid={vllm_pid} does not positively own listening socket on port {vllm_port}",
                [],
                None,
            )

    return True, "ok", active_tree_uuids, matched_inode


def check_live_vllm_gpu_binding(
    vllm_pid: int,
    *,
    expected_uuids: Sequence[str],
    gpu_type: str,
    vllm_port: int | None = None,
) -> tuple[bool, str, list[str]]:
    """Verify live vLLM process tree on expected GPUs and positive listening-socket ownership."""
    ok, reason, uuids, _inode = check_live_vllm_gpu_and_socket_binding(
        vllm_pid,
        expected_uuids=expected_uuids,
        gpu_type=gpu_type,
        vllm_port=vllm_port,
    )
    return ok, reason, uuids


def run_provenance_sidecar(
    *,
    bind_host: str,
    prov_port: int,
    base_meta: Mapping[str, Any],
    vllm_pid: int,
    gpu_type: str,
    expected_uuids: Sequence[str],
    vllm_port: int | None = None,
) -> int:
    """Serve live ``GET /provenance`` and ``GET /health`` bound to active vLLM PID and GPUs."""
    uuid_list = [str(u) for u in expected_uuids if str(u)]
    eff_vllm_port = int(vllm_port) if vllm_port is not None else (
        int(base_meta["port"]) if "port" in base_meta and base_meta["port"] is not None else None
    )

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path not in ("/provenance", "/health"):
                self.send_response(404)
                self.end_headers()
                return
            ok, reason, active_tree_uuids, matched_inode = check_live_vllm_gpu_and_socket_binding(
                vllm_pid, expected_uuids=uuid_list, gpu_type=gpu_type, vllm_port=eff_vllm_port
            )
            if not ok or (eff_vllm_port is not None and not matched_inode):
                err_msg = reason if not ok else f"Missing verified socket inode for port {eff_vllm_port}"
                body = json.dumps({"ok": False, "error": err_msg}).encode("utf-8")
                self.send_response(503)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            payload = dict(base_meta)
            payload["ok"] = True
            payload["active_gpu_uuids"] = active_tree_uuids
            if eff_vllm_port is not None:
                payload["vllm_port_socket_bound"] = True
                payload["vllm_socket_inode"] = matched_inode
            payload["generated_at"] = datetime.now(timezone.utc).isoformat()
            body = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: Any) -> None:
            pass

    srv = ThreadingHTTPServer((bind_host, int(prov_port)), Handler)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    srv.serve_forever()
    return 0


_OPTIONAL_VLLM_PROBE_FLAGS: tuple[str, ...] = ("--mamba-cache-mode", "--mm-tensor-ipc")
_VLLM_HELP_FLAG_RE = re.compile(r"--[a-z0-9][a-z0-9-]*")


def probe_vllm_api_server_flags(python_bin: str) -> frozenset[str] | None:
    """Probe ``python_bin -B -m vllm.entrypoints.openai.api_server --help`` for supported CLI flags."""
    try:
        proc = subprocess.run(
            [str(python_bin), "-B", "-m", "vllm.entrypoints.openai.api_server", "--help"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    combined = f"{proc.stdout or ''}\n{proc.stderr or ''}"
    flags = frozenset(_VLLM_HELP_FLAG_RE.findall(combined))
    return flags if flags else None


def build_vllm_command(
    model_path: str,
    profile: ServingProfile | str = "fp8_kvfp8_ngram",
    *,
    port: int = 8000,
    host: str = "0.0.0.0",
    tp_size: int = 1,
    served_model_name: str | None = None,
    python_bin: str = "python3",
    chat_template: str | None = None,
    gpu_memory_utilization: float | None = None,
    mem_fraction_static: float | None = None,
    max_model_len: int | None = None,
    max_num_seqs: int | None = None,
    limit_mm_images: int | None = None,
    disable_custom_all_reduce: bool = False,
    supported_flags: AbstractSet[str] | None = None,
    extra_args: Sequence[str] | None = None,
) -> list[str]:
    """Construct an exact ``vllm.entrypoints.openai.api_server`` CLI command."""
    prof = get_serving_profile(profile) if isinstance(profile, str) else profile
    validate_serving_profile_policy(prof)
    combined_extra = validate_extra_args(tuple(prof.extra_args) + tuple(extra_args or ()))
    disables_prefix_caching = any(
        tok.split("=", 1)[0] in ("--disable-prefix-caching", "--no-enable-prefix-caching")
        for tok in combined_extra
    )

    # Map either --gpu-memory-utilization or --mem-fraction-static alias cleanly to vLLM's flag.
    util = prof.gpu_memory_utilization
    if gpu_memory_utilization is not None:
        util = float(gpu_memory_utilization)
    elif mem_fraction_static is not None:
        util = float(mem_fraction_static)
    util = normalize_gpu_memory_utilization(util)

    model_len = int(max_model_len) if max_model_len is not None else prof.max_model_len
    num_seqs = int(max_num_seqs) if max_num_seqs is not None else prof.max_num_seqs
    eff_limit_mm_images = int(limit_mm_images) if limit_mm_images is not None else int(prof.limit_mm_images)

    cmd: list[str] = [
        python_bin,
        "-u",
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--host",
        str(host),
        "--port",
        str(int(port)),
        "--model",
        str(model_path),
    ]
    if served_model_name:
        cmd.extend(["--served-model-name", str(served_model_name)])

    if chat_template:
        cmd.extend(["--chat-template", str(chat_template)])
    else:
        tpl = Path(model_path) / "chat_template.jinja"
        if tpl.is_file():
            cmd.extend(["--chat-template", str(tpl)])

    gen_cfg = Path(model_path) / "generation_config.json"
    cmd.extend(["--generation-config", "auto" if gen_cfg.is_file() else "vllm"])

    cmd.extend(
        [
            "--tensor-parallel-size",
            str(int(tp_size)),
            "--seed",
            "0",
            "--dtype",
            prof.dtype,
            "--max-model-len",
            str(model_len),
            "--max-num-seqs",
            str(num_seqs),
            "--gpu-memory-utilization",
            f"{util:g}",
        ]
    )

    if prof.quantization:
        cmd.extend(["--quantization", prof.quantization])
    if prof.kv_cache_dtype:
        cmd.extend(["--kv-cache-dtype", prof.kv_cache_dtype])

    if prof.mamba_cache_mode and (supported_flags is None or "--mamba-cache-mode" in supported_flags):
        cmd.extend(["--mamba-cache-mode", prof.mamba_cache_mode])
    if prof.enable_prefix_caching and not disables_prefix_caching:
        cmd.append("--enable-prefix-caching")
        if (
            supported_flags is not None
            and "--enable-mamba-shared-prefix-checkpoint" in supported_flags
            and os.environ.get("FLASHCUA_ENABLE_MAMBA_PREFIX_CKPT", "1").strip() != "0"
            and "--enable-mamba-shared-prefix-checkpoint"
            not in {tok.split("=", 1)[0] for tok in combined_extra}
        ):
            cmd.append("--enable-mamba-shared-prefix-checkpoint")

    if prof.enable_chunked_prefill:
        cmd.extend(["--enable-chunked-prefill", "--max-num-batched-tokens", str(prof.max_num_batched_tokens)])
    else:
        cmd.append("--no-enable-chunked-prefill")

    cmd.extend(["--mm-processor-cache-gb", str(prof.mm_processor_cache_gb)])
    if prof.mm_processor_cache_gb > 0:
        cmd.extend(["--mm-processor-cache-type", prof.mm_processor_cache_type])

    if prof.speculative_config:
        cmd.extend(["--speculative-config", json.dumps(dict(prof.speculative_config), separators=(",", ":"))])

    if prof.enforce_eager:
        cmd.append("--enforce-eager")

    if disable_custom_all_reduce and tp_size > 1:
        cmd.append("--disable-custom-all-reduce")

    cmd.extend(
        [
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            "qwen3_coder",
            "--reasoning-parser",
            "qwen3",
            "--structured-outputs-config",
            '{"backend":"xgrammar","disable_any_whitespace":true}',
        ]
    )
    if supported_flags is None or "--mm-tensor-ipc" in supported_flags:
        cmd.extend(["--mm-tensor-ipc", "direct_rpc"])
    cmd.extend(
        [
            "--skip-mm-profiling",
            "--limit-mm-per-prompt",
            json.dumps({"image": eff_limit_mm_images, "video": 0}, separators=(",", ":")),
        ]
    )

    if combined_extra:
        cmd.extend(combined_extra)

    return cmd


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="FlashCUA-RUA vLLM serving profile helper")
    sub = parser.add_subparsers(dest="subcmd", required=True)

    p_list = sub.add_parser("list-ladder", help="Print profile names in fallback ladder order")
    p_list.add_argument("--start", default=None, help="Starting profile name")

    p_vpy = sub.add_parser("validate-python-bin", help="Verify --python-bin / HELPER_PY against allowlist")
    p_vpy.add_argument("--python-bin", required=True)

    p_build = sub.add_parser("build-cmd", help="Print JSON array of vLLM CLI arguments")
    p_build.add_argument("--model", required=True)
    p_build.add_argument("--profile", default="fp8_kvfp8_ngram")
    p_build.add_argument("--port", type=int, default=8000)
    p_build.add_argument("--host", default="0.0.0.0")
    p_build.add_argument("--tp-size", type=int, default=1)
    p_build.add_argument("--served-model-name", default=None)
    p_build.add_argument("--python-bin", default="python3")
    p_build.add_argument("--gpu-memory-utilization", type=float, default=None)
    p_build.add_argument("--mem-fraction-static", type=float, default=None)
    p_build.add_argument("--max-model-len", type=int, default=None)
    p_build.add_argument("--max-num-seqs", type=int, default=None)
    p_build.add_argument("--limit-mm-images", type=int, default=DEFAULT_LIMIT_MM_IMAGES)
    p_build.add_argument("--disable-custom-all-reduce", action="store_true")
    p_build.add_argument("--probe-supported-flags", action="store_true")
    p_build.add_argument("--extra-arg", action="append", default=[])
    p_build.add_argument("--vllm-extra-args", default="")
    p_build.add_argument("--nul", action="store_true", help="Emit NUL-delimited argv instead of JSON")

    p_probe_flags = sub.add_parser("probe-unsupported-flags", help="Print comma-separated unsupported optional vLLM flags")
    p_probe_flags.add_argument("--python-bin", required=True)

    p_sel = sub.add_parser("select-gpus")
    p_sel.add_argument("--gpu-csv", required=True)
    p_sel.add_argument("--tp-size", type=int, required=True)
    p_sel.add_argument("--with-node-host", action="store_true")

    p_hw = sub.add_parser("extract-hw-fields")
    p_hw.add_argument("--hw-json", required=True)

    sub.add_parser("check-resource-guard")

    p_port = sub.add_parser("assert-port-free")
    p_port.add_argument("--host", required=True)
    p_port.add_argument("--port", type=int, required=True)

    p_ready = sub.add_parser("probe-vllm-ready")
    p_ready.add_argument("--host", required=True)
    p_ready.add_argument("--port", type=int, required=True)
    p_ready.add_argument("--expected-model", required=True)

    p_http = sub.add_parser("probe-http")
    p_http.add_argument("--url", required=True)

    p_write = sub.add_parser("write-verified-profile")
    p_write.add_argument("--out-path", required=True)
    p_write.add_argument("--profile", required=True)
    p_write.add_argument("--served-model", required=True)
    p_write.add_argument("--model-path", required=True)
    p_write.add_argument("--listen-host", required=True)
    p_write.add_argument("--node-host", required=True)
    p_write.add_argument("--cluster", required=True)
    p_write.add_argument("--provenance-verified-by", required=True)
    p_write.add_argument("--dlc-job-id", default="")
    p_write.add_argument("--port", type=int, required=True)
    p_write.add_argument("--provenance-port", type=int, required=True)
    p_write.add_argument("--tp-size", type=int, required=True)
    p_write.add_argument("--gpu-memory-utilization", default="")
    p_write.add_argument("--max-model-len", default="")
    p_write.add_argument("--max-num-seqs", default="")
    p_write.add_argument("--limit-mm-images", type=int, required=True)
    p_write.add_argument("--gpu-type", required=True)
    p_write.add_argument("--gpu-uuids", required=True)
    p_write.add_argument("--disable-custom-all-reduce", type=int, default=0)
    p_write.add_argument("--scheduler-mount-proof", required=True)
    p_write.add_argument("--vllm-pid", type=int, required=True)
    p_write.add_argument("--mamba-cache-mode", default="")
    p_write.add_argument("--unsupported-vllm-flags", default="")

    p_sidecar = sub.add_parser("provenance-sidecar")
    p_sidecar.add_argument("--bind-host", required=True)
    p_sidecar.add_argument("--provenance-port", type=int, required=True)
    p_sidecar.add_argument("--vllm-port", type=int, required=True)
    p_sidecar.add_argument("--vllm-pid", type=int, required=True)
    p_sidecar.add_argument("--profile", required=True)
    p_sidecar.add_argument("--served-model", required=True)
    p_sidecar.add_argument("--model-path", required=True)
    p_sidecar.add_argument("--node-host", required=True)
    p_sidecar.add_argument("--cluster", required=True)
    p_sidecar.add_argument("--gpu-type", required=True)
    p_sidecar.add_argument("--gpu-uuids", required=True)
    p_sidecar.add_argument("--provenance-verified-by", required=True)
    p_sidecar.add_argument("--dlc-job-id", default="")
    p_sidecar.add_argument("--scheduler-mount-proof", required=True)
    p_sidecar.add_argument("--tp-size", type=int, required=True)
    p_sidecar.add_argument("--gpu-memory-utilization", default="")
    p_sidecar.add_argument("--max-model-len", default="")
    p_sidecar.add_argument("--max-num-seqs", default="")
    p_sidecar.add_argument("--limit-mm-images", type=int, required=True)
    p_sidecar.add_argument("--disable-custom-all-reduce", type=int, default=0)
    p_sidecar.add_argument("--mamba-cache-mode", default="")
    p_sidecar.add_argument("--unsupported-vllm-flags", default="")

    args = parser.parse_args(argv)
    if args.subcmd == "list-ladder":
        for p in ladder_from(args.start):
            print(p.name)
        return 0

    if args.subcmd == "validate-python-bin":
        try:
            print(validate_serving_python_executable(args.python_bin))
            return 0
        except Exception as exc:
            sys.stderr.write(f"ABORT: {exc}\n")
            return 1

    if args.subcmd == "select-gpus":
        try:
            gtype, uuids, eff_cluster = select_verified_gpus(args.gpu_csv, args.tp_size)
        except Exception as exc:
            sys.stderr.write(f"{exc}\n")
            return 1
        if args.with_node_host:
            nh = socket.getfqdn() or socket.gethostname()
            print(f"{gtype}\t{','.join(uuids)}\t{eff_cluster}\t{nh}")
        else:
            print(f"{gtype}\t{','.join(uuids)}\t{eff_cluster}")
        return 0

    if args.subcmd == "extract-hw-fields":
        try:
            fields_out = extract_validated_hardware_fields(args.hw_json)
        except Exception as exc:
            sys.stderr.write(f"{exc}\n")
            return 1
        sys.stdout.buffer.write(b"\0".join(x.encode("utf-8") for x in fields_out) + b"\0")
        sys.stdout.buffer.flush()
        return 0

    if args.subcmd == "check-resource-guard":
        try:
            status, detail = check_pod_resource_guard()
        except Exception as exc:
            sys.stderr.write(f"ERROR\t{exc}\n")
            print(f"ERROR\t{exc}")
            return 2
        print(f"{status}\t{detail}")
        if status == "CRITICAL":
            return 4
        if status == "WARN":
            return 10
        return 0

    if args.subcmd == "assert-port-free":
        try:
            assert_port_free(args.host, args.port)
            return 0
        except Exception as exc:
            sys.stderr.write(f"{exc}\n")
            return 1

    if args.subcmd == "probe-vllm-ready":
        return 0 if probe_vllm_ready(args.host, args.port, args.expected_model) else 1

    if args.subcmd == "probe-http":
        return 0 if probe_http_ok(args.url) else 1

    if args.subcmd == "write-verified-profile":
        meta = build_effective_serving_metadata(
            args.profile,
            served_model=args.served_model,
            model_path=args.model_path,
            listen_host=args.listen_host,
            node_host=args.node_host,
            port=args.port,
            tp_size=args.tp_size,
            gpu_memory_utilization=(float(args.gpu_memory_utilization) if args.gpu_memory_utilization else None),
            max_model_len=(int(args.max_model_len) if args.max_model_len else None),
            max_num_seqs=(int(args.max_num_seqs) if args.max_num_seqs else None),
            limit_mm_images=args.limit_mm_images,
            disable_custom_all_reduce=bool(args.disable_custom_all_reduce),
            provenance_port=args.provenance_port,
            cluster=args.cluster,
            gpu_type=args.gpu_type,
            gpu_uuids=[u for u in args.gpu_uuids.split(",") if u],
            provenance_verified_by=args.provenance_verified_by,
            scheduler_mount_proof=args.scheduler_mount_proof,
            dlc_job_id=args.dlc_job_id,
            vllm_pid=args.vllm_pid,
            mamba_cache_mode=(args.mamba_cache_mode or None),
            unsupported_vllm_flags=[u for u in args.unsupported_vllm_flags.split(",") if u.strip()],
        )
        write_verified_serving_profile_atomic(args.out_path, meta)
        return 0

    if args.subcmd == "provenance-sidecar":
        uuids = [u for u in args.gpu_uuids.split(",") if u]
        base_meta = build_effective_serving_metadata(
            args.profile,
            served_model=args.served_model,
            model_path=args.model_path,
            listen_host=args.bind_host,
            node_host=args.node_host,
            port=args.vllm_port,
            tp_size=args.tp_size,
            gpu_memory_utilization=(float(args.gpu_memory_utilization) if args.gpu_memory_utilization else None),
            max_model_len=(int(args.max_model_len) if args.max_model_len else None),
            max_num_seqs=(int(args.max_num_seqs) if args.max_num_seqs else None),
            limit_mm_images=args.limit_mm_images,
            disable_custom_all_reduce=bool(args.disable_custom_all_reduce),
            provenance_port=args.provenance_port,
            cluster=args.cluster,
            gpu_type=args.gpu_type,
            gpu_uuids=uuids,
            provenance_verified_by=args.provenance_verified_by,
            scheduler_mount_proof=args.scheduler_mount_proof,
            dlc_job_id=args.dlc_job_id,
            vllm_pid=args.vllm_pid,
            mamba_cache_mode=(args.mamba_cache_mode or None),
            unsupported_vllm_flags=[u for u in args.unsupported_vllm_flags.split(",") if u.strip()],
        )
        return run_provenance_sidecar(
            bind_host=args.bind_host,
            prov_port=args.provenance_port,
            base_meta=base_meta,
            vllm_pid=args.vllm_pid,
            gpu_type=args.gpu_type,
            expected_uuids=uuids,
            vllm_port=args.vllm_port,
        )

    if args.subcmd == "probe-unsupported-flags":
        supported = probe_vllm_api_server_flags(args.python_bin)
        if supported is None:
            print("")
        else:
            missing = [f for f in _OPTIONAL_VLLM_PROBE_FLAGS if f not in supported]
            print(",".join(missing))
        return 0

    if args.subcmd == "build-cmd":
        supported = probe_vllm_api_server_flags(args.python_bin) if args.probe_supported_flags else None
        cli_extra: list[str] = list(args.extra_arg or [])
        if str(args.vllm_extra_args or "").strip():
            cli_extra.extend(shlex.split(str(args.vllm_extra_args)))
        cmd = build_vllm_command(
            args.model,
            args.profile,
            port=args.port,
            host=args.host,
            tp_size=args.tp_size,
            served_model_name=args.served_model_name,
            python_bin=args.python_bin,
            gpu_memory_utilization=args.gpu_memory_utilization,
            mem_fraction_static=args.mem_fraction_static,
            max_model_len=args.max_model_len,
            max_num_seqs=args.max_num_seqs,
            limit_mm_images=args.limit_mm_images,
            disable_custom_all_reduce=args.disable_custom_all_reduce,
            supported_flags=supported,
            extra_args=cli_extra or None,
        )
        if args.nul:
            if cmd:
                sys.stdout.buffer.write(b"\0".join(str(part).encode("utf-8") for part in cmd) + b"\0")
            sys.stdout.buffer.flush()
        else:
            print(json.dumps(cmd))
        return 0

    return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(_main())
