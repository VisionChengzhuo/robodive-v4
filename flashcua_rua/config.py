"""Configuration schema, ablation presets, and safety validation for flashcua_rua."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import socket
import sys
import types
from typing import Any, Iterable, Literal, Mapping, Sequence

from ._bootstrap import (
    FORBIDDEN_SHM_ENV_PATH_VARS,
    SHM_MOUNT_ALIASES,
    SHM_PREFIX,
    is_dev_shm_path,
    reject_dev_shm_path,
    require_bytecode_disabled_for_cli as verify_clean_bytecode_bootstrap,
    sanitize_shm_env_vars,
)

BenchName = Literal["robodojo", "liberopro2"]
ThinkingMode = Literal["off", "low", "medium", "adaptive_turn1"]
R2Mode = Literal["full", "naive_diff", "homography_delta", "foveated_roi", "adaptive_keyframe"]

VALID_BENCHES: tuple[BenchName, ...] = ("robodojo", "liberopro2")
VALID_THINKING_MODES: tuple[ThinkingMode, ...] = ("off", "low", "medium", "adaptive_turn1")
VALID_R2_MODES: tuple[R2Mode, ...] = ("full", "naive_diff", "homography_delta", "foveated_roi", "adaptive_keyframe")
VALID_ABLATION_IDS: tuple[str, ...] = ("A0_serial", "A1", "A2", "A3", "A4", "A5", "A6", "A7")

_NGRAM_SPEC_BASE: Mapping[str, Any] = types.MappingProxyType(
    {
        "method": "ngram",
        "num_speculative_tokens": 5,
        "prompt_lookup_max": 4,
    }
)
_MTP_SPEC_BASE: Mapping[str, Any] = types.MappingProxyType(
    {
        "method": "qwen3_5_mtp",
        "num_speculative_tokens": 3,
    }
)
FALLBACK_PROFILE_ORDER: tuple[str, ...] = (
    "fp8_kvfp8_ngram",
    "fp8_ngram",
    "bf16_ngram",
    "bf16_plain",
    "bf16_eager",
)
PROFILE_ALIASES: Mapping[str, str] = types.MappingProxyType(
    {
        "baseline_bf16": "bf16_plain",
        "clean_bf16": "bf16_plain",
        "fast_fp8_ngram": "fp8_kvfp8_ngram",
    }
)
_PROFILE_COMMON: Mapping[str, Any] = types.MappingProxyType(
    {
        "mamba_cache_mode": "align",
        "enable_prefix_caching": True,
        "mm_processor_cache_gb": 4.0,
    }
)


def _make_profile_spec(
    name: str,
    *,
    quantization: str | None = None,
    kv_cache_dtype: str | None = None,
    speculative: bool = False,
    speculative_config: Mapping[str, Any] | None = None,
    enforce_eager: bool = False,
) -> Mapping[str, Any]:
    eff_spec = (
        types.MappingProxyType(dict(speculative_config))
        if speculative_config is not None
        else (types.MappingProxyType(dict(_NGRAM_SPEC_BASE)) if speculative else None)
    )
    return types.MappingProxyType(
        {
            "name": name,
            "quantization": quantization,
            "kv_cache_dtype": kv_cache_dtype,
            "speculative_config": eff_spec,
            **_PROFILE_COMMON,
            "enforce_eager": enforce_eager,
        }
    )


EXTRA_SERVING_PROFILES: tuple[str, ...] = (
    "fp8_kvfp8_plain",
    "fp8_plain",
    "bf16_mtp",
    "fp8_calib_mtp",
)

SERVING_PROFILE_REGISTRY: Mapping[str, Mapping[str, Any]] = types.MappingProxyType(
    {
        "fp8_kvfp8_ngram": _make_profile_spec(
            "fp8_kvfp8_ngram", quantization="fp8", kv_cache_dtype="fp8", speculative=True
        ),
        "fp8_kvfp8_plain": _make_profile_spec(
            "fp8_kvfp8_plain", quantization="fp8", kv_cache_dtype="fp8", speculative=False
        ),
        "fp8_ngram": _make_profile_spec(
            "fp8_ngram", quantization="fp8", speculative=True
        ),
        "fp8_plain": _make_profile_spec(
            "fp8_plain", quantization="fp8", speculative=False
        ),
        "bf16_ngram": _make_profile_spec("bf16_ngram", speculative=True),
        "bf16_mtp": _make_profile_spec("bf16_mtp", speculative_config=_MTP_SPEC_BASE),
        "fp8_calib_mtp": _make_profile_spec(
            "fp8_calib_mtp",
            quantization="compressed-tensors",
            kv_cache_dtype="fp8",
            speculative_config=_MTP_SPEC_BASE,
        ),
        "bf16_plain": _make_profile_spec("bf16_plain"),
        "bf16_eager": _make_profile_spec("bf16_eager", enforce_eager=True),
    }
)
VALID_SERVING_PROFILES: tuple[str, ...] = (
    *FALLBACK_PROFILE_ORDER,
    *EXTRA_SERVING_PROFILES,
    *PROFILE_ALIASES.keys(),
)

CANONICAL_PYTHON_CODE_KEYS: frozenset[str] = frozenset({"code"})
DISALLOWED_PYTHON_CODE_ALIASES: frozenset[str] = frozenset(
    {"script", "python", "command", "source"}
)
TOOL_ERROR_RE = re.compile(
    r"(?:^|\b)(?:NotExecuted|Blocked|Dropped|CallFailed|RIL compile error|RIL guard failed|"
    r"Invalid python tool arguments|Traceback(?: \(most recent call last\))?|"
    r"SyntaxError|RuntimeError|ValueError|NameError|TypeError|AttributeError|KeyError|"
    r"IndexError|ZeroDivisionError|AssertionError)\b"
)
ALLOWED_CLUSTERS: tuple[str, ...] = ("yinhe_dlc", "kml_5kpro")
ALLOWED_GPU_TYPES: tuple[str, ...] = ("RTX PRO 5000", "H200")

_FORBIDDEN_A800_RE = re.compile(r"(?:^|[^a-z0-9])a800(?:$|[^a-z0-9])", re.IGNORECASE)
_GPU_UUID_RE = re.compile(
    r"^GPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
_RTX_5000_GPU_RE = re.compile(
    r"(?<![a-z0-9_])(?:nvidia\s+)?rtx\s+pro\s+5000(?![a-z0-9_])",
    re.IGNORECASE,
)
_H200_GPU_RE = re.compile(
    r"(?<![a-z0-9_])(?:nvidia\s+)?(?:h200(?:[\s-]+(?:sxm\d*|nvl|pcie|141gb))?|l20x(?:\s+141gb)?)(?![a-z0-9_])",
    re.IGNORECASE,
)
_YINHE_STRICT_HOST_RE = re.compile(
    r"(?:^(?:dsw-\d{5,}-[0-9a-z]+-[0-9a-z]+|dlc[0-9a-z]{6,}-(?:master|worker)-\d+)(?:\.|$)|\.yinhe(?:\.|$))",
    re.IGNORECASE,
)
_YINHE_ALLOWED_FSTYPES: tuple[str, ...] = ("fuse.aliyun-alinas-efc", "fuse.ossfs2")
_YINHE_CPFS_SOURCE_RE = re.compile(
    r"^(?:rund:[0-9a-z]+:)?cpfs-[0-9a-z]+-[0-9a-z]+\.cn-hangzhou\.cpfs\.aliyuncs\.com:/project/humanoid-vla/?$",
    re.IGNORECASE,
)
_YINHE_PROJECT_MOUNT_MARKER = "/mnt/project/humanoid-vla"
_YINHE_WORKSPACE_ID = "696563"
_YINHE_RESOURCE_ID = "quotam1od1nmgo75"
_PROVENANCE_HMAC_ENV = "FLASHCUA_PROVENANCE_HMAC_SECRET"
_PROVENANCE_KEY_PATH_ENV = "FLASHCUA_PROVENANCE_KEY_PATH"
_PLACEHOLDER_HOSTS: frozenset[str] = frozenset(
    {"localhost", "127.0.0.1", "::1", "0.0.0.0", "::", "*", "0.0.0.0/0", "localhost.localdomain"}
)

# Forbidden legacy async / speculative-branch / decision-model / training flags and terms.
_FORBIDDEN_MULTI_CHAR_TOKENS: tuple[str, ...] = (
    "v3_async",
    "v3-async",
    "async_rtc",
    "async-rtc",
    "decision2",
    "cag_enabled",
    "cag-enabled",
    "cag_engine",
    "cag-engine",
    "continuous_s1",
    "continuous-s1",
    "continuous_s2",
    "continuous-s2",
    "s2_stagger",
    "s2-stagger",
    "s1_consumer",
    "s1-consumer",
    "best_of_k",
    "best-of-k",
    "k_bok",
    "k-bok",
    "swift_sft",
    "swift-sft",
)
_FORBIDDEN_SHORT_TOKENS: tuple[str, ...] = (
    "cag",
    "s1",
    "s2",
    "mc",
    "bok",
    "jev",
    "sft",
    "rl",
    "lora",
    "fsq",
    "verl",
    "trl",
    "deepspeed",
    "a800",
)
FORBIDDEN_FLAG_TOKENS: tuple[str, ...] = (
    *_FORBIDDEN_MULTI_CHAR_TOKENS,
    *_FORBIDDEN_SHORT_TOKENS,
    "train.py",
    "swift sft",
)

_K_GT_ONE_PAT = r"(?:[2-9]|[1-9][0-9]+)"
_K_GT_ONE_TOKEN_PAT = rf"(?:k_?0*{_K_GT_ONE_PAT}|k\s*[=:]\s*0*{_K_GT_ONE_PAT})"
_CLI_FORBIDDEN_FLAG_PAT = "|".join(
    re.escape(tok)
    for tok in (
        "v3-async",
        "v3_async",
        "best-of-k",
        "best_of_k",
        "bok",
        "decision2",
        "cag",
        "mc",
        "s1",
        "s2",
        "jev",
        "sft",
        "rl",
        "lora",
        "fsq",
    )
)

_FORBIDDEN_WORD_RE = re.compile(
    r"(?:^|[_\-.\s/=:,])(?:"
    + "|".join(re.escape(tok) for tok in FORBIDDEN_FLAG_TOKENS)
    + rf"|{_K_GT_ONE_TOKEN_PAT}"
    + r")(?:$|[_\-.\s/=:,])",
    re.IGNORECASE,
)

FORBIDDEN_ENV_VALUE_RE = re.compile(
    r"(?:"
    + "|".join(re.escape(tok) for tok in _FORBIDDEN_MULTI_CHAR_TOKENS)
    + r"|\b(?:bok|jev|a800)\b|"
    + r"(?:^|[^a-z0-9_])(?:k|mc|s1|s2|jev)\s*=\s*[^\s]+|"
    + rf"(?:^|[^a-z0-9_])k\s*=\s*{_K_GT_ONE_PAT}\b"
    + r")",
    re.IGNORECASE,
)

FORBIDDEN_SCRIPT_CONTENT_RE = re.compile(
    r"(?:"
    + "|".join(re.escape(tok) for tok in _FORBIDDEN_MULTI_CHAR_TOKENS)
    + rf"|(?:^|[\s\"'=;])--(?:{_CLI_FORBIDDEN_FLAG_PAT})(?=$|[\s\"'=;])"
    + rf"|(?:^|[\s\"'=;])--?k(?:=|\s+){_K_GT_ONE_PAT}(?=$|[\s\"';])"
    + rf"|(?:^|[^a-z0-9_])(?:k|bok)\s*=\s*{_K_GT_ONE_PAT}\b"
    + r"|\btrain(?:_[a-z0-9_-]+)?\.py\b|\bswift\s+(?:sft|rl|rlhf|pt|dpo|grpo)\b"
    + r"|\b(?:verl|trl|deepspeed|jev|a800)\b"
    + r")",
    re.IGNORECASE,
)


def _is_k_gt_one_pair(key: str, value: Any) -> bool:
    norm_key = key.strip().lstrip("-").lower()
    if norm_key not in ("k", "bok", "k_bok", "best_of_k"):
        return False
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return value > 1
    if isinstance(value, str):
        try:
            return int(value.strip()) > 1
        except ValueError:
            return False
    return False


def is_forbidden_flag_or_value(key: str, value: Any = None) -> bool:
    """Return True if a flag name, token, or key=value pair violates forbidden-mode policy."""
    key_str = str(key)
    if _FORBIDDEN_WORD_RE.search(key_str) or _is_k_gt_one_pair(key_str, value):
        return True
    if FORBIDDEN_ENV_VALUE_RE.search(key_str):
        return True
    if isinstance(value, str) and (
        _FORBIDDEN_WORD_RE.search(value) or FORBIDDEN_ENV_VALUE_RE.search(value)
    ):
        return True
    return False


def contains_forbidden_mode_text(text: str, *, include_script_rules: bool = True) -> bool:
    """Return True if raw script/profile/command text references any forbidden legacy/training mode."""
    s = str(text or "")
    if _FORBIDDEN_WORD_RE.search(s) or FORBIDDEN_ENV_VALUE_RE.search(s):
        return True
    if include_script_rules and FORBIDDEN_SCRIPT_CONTENT_RE.search(s):
        return True
    return False


def validate_serving_profile_name(profile: str) -> str:
    """Canonicalize and strictly validate an internal or external serving profile name."""
    if not isinstance(profile, str):
        raise ValueError(
            f"serving_profile must be a non-empty string, got {type(profile).__name__}"
        )
    cleaned = profile.strip()
    if not cleaned:
        raise ValueError("serving_profile must be a non-empty string")
    if is_forbidden_flag_or_value("serving_profile", cleaned) or contains_forbidden_mode_text(
        cleaned
    ):
        raise ValueError(
            f"serving_profile {cleaned!r} references forbidden async/decision/cag mode"
        )
    if cleaned not in VALID_SERVING_PROFILES:
        raise ValueError(
            f"serving_profile must be one of {VALID_SERVING_PROFILES}, got {cleaned!r}"
        )
    return cleaned


def resolve_serving_profile_alias(profile: str) -> str:
    """Validate serving profile name/alias and return canonical registry key."""
    cleaned = validate_serving_profile_name(profile)
    return PROFILE_ALIASES.get(cleaned, cleaned)


def get_serving_profile_spec(profile: str) -> Mapping[str, Any]:
    """Return canonical serving profile spec dict from the authoritative registry."""
    return SERVING_PROFILE_REGISTRY[resolve_serving_profile_alias(profile)]


def profiles_equivalent(profile_a: str, profile_b: str) -> bool:
    """Return True if two validated serving profile names/aliases resolve identically."""
    return resolve_serving_profile_alias(profile_a) == resolve_serving_profile_alias(
        profile_b
    )


def _strict_object_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if not isinstance(k, str) or not k:
            raise ValueError("empty JSON key is not allowed in python tool arguments")
        if k in out:
            raise ValueError(f"duplicate JSON key {k!r} in python tool arguments")
        out[k] = v
    return out


def strict_json_loads(raw_text: str) -> Any:
    """Parse JSON while rejecting empty or duplicate object keys."""
    return json.loads(raw_text, object_pairs_hook=_strict_object_pairs_hook)


def extract_canonical_python_code(
    raw_args: Any,
    *,
    allow_extra_keys: bool = True,
) -> str:
    """Enforce a single canonical string-valued `code` field for python tool arguments."""
    if isinstance(raw_args, Mapping):
        parsed = dict(raw_args)
    elif isinstance(raw_args, str):
        decoded = strict_json_loads(raw_args)
        if not isinstance(decoded, Mapping):
            raise ValueError("python tool arguments must decode to a JSON object")
        parsed = dict(decoded)
    else:
        raise ValueError("python tool arguments must be a JSON object")
    if "" in parsed:
        raise ValueError("empty JSON key is not allowed in python tool arguments")
    bad_aliases = sorted(k for k in parsed if k in DISALLOWED_PYTHON_CODE_ALIASES)
    if bad_aliases:
        raise ValueError(
            f"ambiguous/unsupported python tool argument fields {bad_aliases}; only canonical 'code' is allowed"
        )
    if not allow_extra_keys:
        unexpected = sorted(k for k in parsed if k not in CANONICAL_PYTHON_CODE_KEYS)
        if unexpected:
            raise ValueError(
                f"unexpected python tool argument fields {unexpected}; only canonical 'code' is allowed"
            )
    if "code" not in parsed or not isinstance(parsed["code"], str):
        raise ValueError("python tool arguments must contain string field 'code'")
    return parsed["code"]


def is_tool_error_output(text: Any) -> bool:
    """Return True if a tool execution output string signals an error or blocked call."""
    return bool(text) and bool(TOOL_ERROR_RE.search(str(text)))


def normalize_gpu_type(name: str) -> str:
    """Normalize allowed GPU type names to 'RTX PRO 5000' or 'H200', rejecting A800/GH200/unknown."""
    raw = str(name or "").strip()
    if not raw:
        raise ValueError("gpu_type must be a non-empty string")
    if _FORBIDDEN_A800_RE.search(raw):
        raise ValueError(f"Forbidden A800 GPU type detected: {name!r}")
    has_5kpro = bool(_RTX_5000_GPU_RE.search(raw))
    has_h200 = bool(_H200_GPU_RE.search(raw))
    if has_5kpro and not has_h200:
        return "RTX PRO 5000"
    if has_h200 and not has_5kpro:
        return "H200"
    raise ValueError(
        f"Disallowed or unknown gpu_type {name!r}; only 'RTX PRO 5000' and 'H200' are allowed"
    )


def is_valid_gpu_uuid(uuid_str: str) -> bool:
    """Validate GPU UUID format (`GPU-...`) while rejecting forbidden A800 markers."""
    if not isinstance(uuid_str, str):
        return False
    u = uuid_str.strip()
    return bool(_GPU_UUID_RE.match(u)) and not _FORBIDDEN_A800_RE.search(u)


def _parse_yinhe_mountinfo_line(raw_ln: str) -> bool:
    """Parse one Linux /proc/self/mountinfo line structurally for the Yinhe CPFS mount."""
    pre, sep, post = str(raw_ln or "").strip().partition(" - ")
    if not sep:
        return False
    pre_cols = pre.split()
    post_cols = post.split()
    if len(pre_cols) < 6 or len(post_cols) < 2:
        return False
    mount_point = pre_cols[4]
    fs_type = post_cols[0].lower()
    mount_source = post_cols[1]
    return (
        mount_point == _YINHE_PROJECT_MOUNT_MARKER
        and fs_type in _YINHE_ALLOWED_FSTYPES
        and bool(_YINHE_CPFS_SOURCE_RE.match(mount_source))
    )


def _find_matching_yinhe_mountinfo_line(mountinfo_path: str) -> str:
    """Return first matching /proc/self/mountinfo line for the Yinhe CPFS mount, else ''."""
    p_str = str(mountinfo_path or "").strip()
    if not p_str:
        return ""
    try:
        content = Path(p_str).read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""
    for raw_ln in content.splitlines():
        if _parse_yinhe_mountinfo_line(raw_ln):
            return raw_ln.strip()
    return ""


def _verify_yinhe_mountinfo(mountinfo_path: str) -> bool:
    """Confirm Yinhe Hangzhou CPFS/EFC/OSSFS2 project mount via structured mountinfo columns."""
    return bool(_find_matching_yinhe_mountinfo_line(mountinfo_path))


def _resolve_provenance_hmac_secret(hmac_secret: str = "") -> str:
    """Resolve optional per-run provenance HMAC secret from parameter, env, or key file."""
    explicit = str(hmac_secret or "").strip()
    if explicit:
        return explicit
    env_secret = os.environ.get(_PROVENANCE_HMAC_ENV, "").strip()
    if env_secret:
        return env_secret
    key_path = os.environ.get(_PROVENANCE_KEY_PATH_ENV, "").strip()
    if key_path:
        checked = reject_dev_shm_path(key_path, label="FLASHCUA_PROVENANCE_KEY_PATH")
        try:
            return Path(checked).read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise ValueError(f"Failed reading provenance HMAC key file {checked!r}: {exc}") from exc
    return ""


def _canonical_proof_signing_bytes(payload: Mapping[str, Any]) -> bytes:
    """Deterministic canonical JSON payload (excluding signature) for HMAC signing."""
    unsigned = {k: v for k, v in payload.items() if k != "hmac_sha256"}
    return json.dumps(unsigned, sort_keys=True, separators=(",", ":")).encode("utf-8")


def build_yinhe_scheduler_proof(
    *,
    node_host: str,
    gpu_uuids: Sequence[str],
    workspace_id: str = _YINHE_WORKSPACE_ID,
    resource_id: str = _YINHE_RESOURCE_ID,
    mountinfo_row: str = "",
    auth_source: str = "pai_dlc_scheduler",
    hmac_secret: str = "",
) -> str:
    """Build canonical JSON scheduler attestation bound to Yinhe pod host and GPU UUIDs."""
    nh = str(node_host or "").strip()
    if not nh or not _YINHE_STRICT_HOST_RE.search(nh):
        raise ValueError(f"Invalid Yinhe node_host for scheduler proof: {node_host!r}")
    norm_uuids = [str(u).strip() for u in gpu_uuids if str(u).strip()]
    if not norm_uuids or not all(is_valid_gpu_uuid(u) for u in norm_uuids):
        raise ValueError(f"Invalid GPU UUIDs for Yinhe scheduler proof: {gpu_uuids!r}")
    if len(set(norm_uuids)) != len(norm_uuids):
        raise ValueError(f"Duplicate GPU UUIDs in Yinhe scheduler proof: {gpu_uuids!r}")
    payload: dict[str, Any] = {
        "workspace_id": str(workspace_id).strip(),
        "resource_id": str(resource_id).strip(),
        "node_host": nh,
        "gpu_uuids": norm_uuids,
        "auth_source": str(auth_source or "pai_dlc_scheduler").strip(),
    }
    row_s = str(mountinfo_row or "").strip()
    if row_s:
        if not _parse_yinhe_mountinfo_line(row_s):
            raise ValueError(f"Invalid Yinhe mountinfo_row in scheduler proof: {row_s!r}")
        payload["mountinfo_row"] = row_s
    secret = _resolve_provenance_hmac_secret(hmac_secret)
    if secret:
        sig = hmac.new(
            secret.encode("utf-8"),
            _canonical_proof_signing_bytes(payload),
            hashlib.sha256,
        ).hexdigest()
        payload["hmac_sha256"] = sig
    return json.dumps(payload, sort_keys=True)


def _verify_yinhe_scheduler_proof(
    proof: str | Mapping[str, Any],
    *,
    expected_node_host: str = "",
    expected_gpu_uuids: Sequence[str] = (),
    require_remote_binding: bool = True,
    hmac_secret: str = "",
    require_hmac: bool = False,
) -> bool:
    """Structurally verify Yinhe scheduler JSON attestation (requiring node_host + gpu_uuids remotely)."""
    obj: Mapping[str, Any] | None = None
    if isinstance(proof, Mapping):
        obj = proof
    else:
        raw = str(proof or "").strip()
        if not raw:
            return False
        if raw.startswith("{"):
            try:
                parsed = strict_json_loads(raw)
            except Exception:
                return False
            if not isinstance(parsed, Mapping):
                return False
            obj = parsed
        elif not require_remote_binding:
            # Bare mountinfo lines lack node_host/gpu_uuids and are only permitted locally.
            return _parse_yinhe_mountinfo_line(raw)
        else:
            return False

    ws_id = str(obj.get("workspace_id", "")).strip()
    res_id = str(obj.get("resource_id", "")).strip()
    if ws_id != _YINHE_WORKSPACE_ID or res_id != _YINHE_RESOURCE_ID:
        return False

    proof_host = str(obj.get("node_host", "")).strip()
    if not proof_host or not _YINHE_STRICT_HOST_RE.search(proof_host):
        return False
    if expected_node_host and proof_host != expected_node_host:
        return False

    raw_uuids = obj.get("gpu_uuids")
    if not isinstance(raw_uuids, Sequence) or isinstance(raw_uuids, (str, bytes)) or not raw_uuids:
        return False
    proof_uuids = [str(u).strip() for u in raw_uuids]
    if not all(is_valid_gpu_uuid(u) for u in proof_uuids):
        return False
    if len(set(proof_uuids)) != len(proof_uuids):
        return False
    if expected_gpu_uuids:
        exp_set = {str(u).strip() for u in expected_gpu_uuids if str(u).strip()}
        if not exp_set.issubset(set(proof_uuids)):
            return False

    if "mountinfo_row" in obj and str(obj["mountinfo_row"]).strip():
        if not _parse_yinhe_mountinfo_line(str(obj["mountinfo_row"]).strip()):
            return False
    if "mount_point" in obj and str(obj["mount_point"]).strip() != _YINHE_PROJECT_MOUNT_MARKER:
        return False
    if "fs_type" in obj and str(obj["fs_type"]).strip().lower() not in _YINHE_ALLOWED_FSTYPES:
        return False
    if "mount_source" in obj and not _YINHE_CPFS_SOURCE_RE.match(
        str(obj["mount_source"]).strip()
    ):
        return False

    try:
        secret = _resolve_provenance_hmac_secret(hmac_secret)
    except ValueError:
        return False
    provided_sig = str(obj.get("hmac_sha256", "")).strip().lower()
    if secret or require_hmac or provided_sig:
        if not secret or not provided_sig:
            return False
        expected_sig = hmac.new(
            secret.encode("utf-8"),
            _canonical_proof_signing_bytes(obj),
            hashlib.sha256,
        ).hexdigest()
        if not hmac.compare_digest(provided_sig, expected_sig):
            return False
    return True


verify_yinhe_scheduler_proof = _verify_yinhe_scheduler_proof


def has_yinhe_dlc_runtime_provenance(
    node_host: str = "",
    env: Mapping[str, str] | None = None,
    *,
    mountinfo_path: str = "/proc/self/mountinfo",
    scheduler_proof: str | Mapping[str, Any] = "",
    scheduler_mount_proof: str | Mapping[str, Any] = "",
    gpu_uuids: Sequence[str] = (),
    require_remote_binding: bool = True,
    hmac_secret: str = "",
    require_hmac: bool = False,
) -> tuple[bool, str]:
    """Return (True, reason) only when strict Yinhe pod host AND structural/authenticated proof exist."""
    _ = env  # hints only; kernel mountinfo / structured scheduler attestation are authoritative
    nh = str(node_host or "").strip()
    local_hn = ""
    if not nh or nh.lower() in ("localhost", "127.0.0.1", "::1"):
        try:
            local_hn = socket.gethostname().strip()
        except Exception:
            local_hn = ""
    host_to_check = nh or local_hn
    if not host_to_check or not _YINHE_STRICT_HOST_RE.search(host_to_check):
        return False, ""

    eff_proof: str | Mapping[str, Any] = scheduler_proof or scheduler_mount_proof or ""
    if isinstance(eff_proof, str):
        eff_proof = eff_proof.strip()
    if eff_proof:
        if _verify_yinhe_scheduler_proof(
            eff_proof,
            expected_node_host=host_to_check,
            expected_gpu_uuids=gpu_uuids,
            require_remote_binding=require_remote_binding,
            hmac_secret=hmac_secret,
            require_hmac=require_hmac,
        ):
            return True, f"host:{host_to_check}+scheduler_proof"
        return False, ""

    if _verify_yinhe_mountinfo(mountinfo_path):
        return True, f"host:{host_to_check}+mountinfo"

    return False, ""


def validate_gpu_cluster_pairing(
    *,
    gpu_type: str,
    cluster: str = "",
    node_host: str = "",
    gpu_uuids: Sequence[str] = (),
    require_cluster: bool = True,
    require_uuids: bool = True,
    is_local: bool = False,
    env: Mapping[str, str] | None = None,
    mountinfo_path: str = "/proc/self/mountinfo",
    scheduler_proof: str | Mapping[str, Any] = "",
    scheduler_mount_proof: str | Mapping[str, Any] = "",
    hmac_secret: str = "",
    require_hmac: bool = False,
) -> tuple[str, str]:
    """Validate canonical GPU/cluster pairing, node_host, unique GPU UUIDs, and Yinhe H200 provenance."""
    nh = str(node_host or "").strip()
    if nh:
        if _FORBIDDEN_A800_RE.search(nh):
            raise ValueError(f"Forbidden A800 node_host detected: {node_host!r}")
        if nh.lower() in _PLACEHOLDER_HOSTS:
            raise ValueError(f"Placeholder/localhost/wildcard node_host rejected: {node_host!r}")

    canon_gpu = normalize_gpu_type(gpu_type)
    expected_cluster = "kml_5kpro" if canon_gpu == "RTX PRO 5000" else "yinhe_dlc"

    cl = str(cluster or "").strip().lower()
    if cl and cl not in ALLOWED_CLUSTERS:
        raise ValueError(f"Unsupported cluster {cluster!r}; expected one of {ALLOWED_CLUSTERS}")
    if require_cluster and not cl:
        raise ValueError(f"Missing required cluster for gpu_type {canon_gpu!r}")
    if cl and cl != expected_cluster:
        raise ValueError(
            f"GPU/cluster mismatch: {canon_gpu!r} requires cluster {expected_cluster!r}, got {cl!r}"
        )
    canon_cluster = cl or expected_cluster

    if canon_gpu == "H200":
        try:
            local_hn = socket.gethostname().strip()
        except Exception:
            local_hn = ""
        is_remote_host = bool(nh and not is_local and nh != local_hn)
        eff_mountinfo = (
            ""
            if (is_remote_host and mountinfo_path == "/proc/self/mountinfo")
            else mountinfo_path
        )
        ok_yinhe, _ = has_yinhe_dlc_runtime_provenance(
            node_host=nh,
            env=env,
            mountinfo_path=eff_mountinfo,
            scheduler_proof=scheduler_proof,
            scheduler_mount_proof=scheduler_mount_proof,
            gpu_uuids=gpu_uuids,
            require_remote_binding=not is_local,
            hmac_secret=hmac_secret,
            require_hmac=require_hmac,
        )
        if not ok_yinhe:
            raise ValueError(
                f"H200 requires verified Yinhe DLC host + kernel/scheduler provenance (got node_host={node_host!r})"
            )

    clean_uuids = [str(u or "").strip() for u in gpu_uuids if str(u or "").strip()]
    if require_uuids and not clean_uuids:
        raise ValueError(f"Missing required gpu_uuids for {canon_gpu!r}")
    seen_uuids: set[str] = set()
    for uid in clean_uuids:
        if not is_valid_gpu_uuid(uid):
            raise ValueError(f"Invalid or forbidden GPU UUID {uid!r}")
        uid_low = uid.lower()
        if uid_low in seen_uuids:
            raise ValueError(f"Duplicate GPU UUID detected in gpu_uuids: {uid!r}")
        seen_uuids.add(uid_low)

    return canon_gpu, canon_cluster


def validate_no_forbidden_flags(
    flags: Mapping[str, Any] | Iterable[str] | None,
) -> None:
    """Reject any forbidden v3_async / decision2 / cag / mc / s1 / k>1 / BoK / JEV flags."""
    if flags is None:
        return
    if isinstance(flags, Mapping):
        for key, value in flags.items():
            key_str = str(key)
            if is_forbidden_flag_or_value(key_str, value):
                raise ValueError(
                    f"Forbidden legacy async/decision flag {key_str!r}={value!r}: "
                    "v3_async, decision2, cag, mc, s1, k>1, BoK, and JEV are removed in flashcua_rua."
                )
    else:
        items = [str(item) for item in flags]
        for idx, item_str in enumerate(items):
            if is_forbidden_flag_or_value(item_str):
                raise ValueError(
                    f"Forbidden legacy async/decision flag {item_str!r}: "
                    "v3_async, decision2, cag, mc, s1, k>1, BoK, and JEV are removed in flashcua_rua."
                )
            if idx + 1 < len(items) and _is_k_gt_one_pair(item_str, items[idx + 1]):
                raise ValueError(
                    f"Forbidden legacy async/decision flag {item_str!r} {items[idx + 1]!r}: "
                    "k>1 Best-of-K is removed in flashcua_rua."
                )


_BASE_PRESET: dict[str, Any] = {
    "thinking_mode": "medium",
    "history_reasoning": True,
    "compact_prompt": False,
    "enable_ril_dsl": False,
    "stream_exec": False,
    "idle_compress": False,
    "images_max": 90,
    "images_low": 60,
    "r2_mode": "full",
    "jpeg_quality": 90,
    "max_tokens": 2048,
    "serving_profile": "bf16_plain",
    "use_upstream_baseline": False,
    "raw_flashcua_no_tools": False,
    "duplex_tail_prefill": False,
    "ast_lookahead": True,
    "code_as_guard": False,
    "tri_speed_router": False,
}

_ABLATION_DELTAS: dict[str, dict[str, Any]] = {
    "A0_serial": {"use_upstream_baseline": True},
    "A1": {},
    "A2": {
        "thinking_mode": "adaptive_turn1",
        "history_reasoning": False,
        "compact_prompt": True,
        "max_tokens": 1024,
    },
    "A3": {"enable_ril_dsl": True},
    "A4": {"serving_profile": "fp8_kvfp8_ngram"},
    "A5": {"stream_exec": True},
    "A6": {"idle_compress": True, "images_max": 16, "images_low": 8},
    "A7": {"r2_mode": "homography_delta", "jpeg_quality": 80},
}

_ABLATION_CHAIN: tuple[str, ...] = ("A1", "A2", "A3", "A4", "A5", "A6", "A7")


def _resolve_ablation_preset(ablation_id: str) -> dict[str, Any]:
    resolved = dict(_BASE_PRESET)
    if ablation_id == "A0_serial":
        resolved.update(_ABLATION_DELTAS["A0_serial"])
        return resolved
    for step_id in _ABLATION_CHAIN:
        resolved.update(_ABLATION_DELTAS[step_id])
        if step_id == ablation_id:
            return resolved
    raise ValueError(f"Unknown ablation_id {ablation_id!r}")


@dataclass
class HarnessConfig:
    """Pure-harness acceleration configuration matching SPEC.md §4.2."""

    bench: BenchName = "liberopro2"
    dual_arm: bool = False
    thinking_mode: ThinkingMode = "adaptive_turn1"
    history_reasoning: bool = False
    compact_prompt: bool = True
    enable_ril_dsl: bool = True
    stream_exec: bool = True
    idle_compress: bool = True
    images_max: int = 16
    images_low: int = 8
    r2_mode: R2Mode = "homography_delta"
    jpeg_quality: int = 80
    max_tokens: int = 1024
    serving_profile: str = "fp8_kvfp8_ngram"
    use_upstream_baseline: bool = False
    raw_flashcua_no_tools: bool = False
    duplex_tail_prefill: bool = False
    ast_lookahead: bool = True
    code_as_guard: bool = False
    tri_speed_router: bool = False

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.bench not in VALID_BENCHES:
            raise ValueError(f"bench must be one of {VALID_BENCHES}, got {self.bench!r}")
        for bool_field in (
            "dual_arm",
            "history_reasoning",
            "compact_prompt",
            "enable_ril_dsl",
            "stream_exec",
            "idle_compress",
            "use_upstream_baseline",
            "raw_flashcua_no_tools",
            "duplex_tail_prefill",
            "ast_lookahead",
            "code_as_guard",
            "tri_speed_router",
        ):
            val = getattr(self, bool_field)
            if not isinstance(val, bool):
                raise TypeError(f"{bool_field} must be bool, got {type(val).__name__}")
        if self.thinking_mode not in VALID_THINKING_MODES:
            raise ValueError(
                f"thinking_mode must be one of {VALID_THINKING_MODES}, got {self.thinking_mode!r}"
            )
        if self.r2_mode not in VALID_R2_MODES:
            raise ValueError(f"r2_mode must be one of {VALID_R2_MODES}, got {self.r2_mode!r}")
        for int_field in ("images_low", "images_max", "jpeg_quality", "max_tokens"):
            val = getattr(self, int_field)
            if isinstance(val, bool) or not isinstance(val, int):
                raise TypeError(
                    f"{int_field} must be int (not bool), got {type(val).__name__}"
                )
        if self.images_low < 1:
            raise ValueError(f"images_low must be >= 1, got {self.images_low}")
        if self.images_max < self.images_low:
            raise ValueError(
                f"images_max ({self.images_max}) must be >= images_low ({self.images_low})"
            )
        if not (1 <= self.jpeg_quality <= 100):
            raise ValueError(f"jpeg_quality must be in [1, 100], got {self.jpeg_quality}")
        if self.max_tokens < 1:
            raise ValueError(f"max_tokens must be >= 1, got {self.max_tokens}")
        validate_serving_profile_name(self.serving_profile)

    @property
    def preserve_thinking(self) -> bool:
        """Always keep preserve_thinking=True so empty <think> shells preserve vLLM KV prefixes."""
        return True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> HarnessConfig:
        validate_no_forbidden_flags(data)
        known_fields = set(cls.__dataclass_fields__.keys())
        unknown = sorted(set(data.keys()) - known_fields)
        if unknown:
            raise ValueError(f"Unknown HarnessConfig fields: {unknown}")
        return cls(**dict(data))

    @classmethod
    def _apply_validated_overrides(
        cls,
        base_dict: Mapping[str, Any],
        overrides: Mapping[str, Any] | None,
    ) -> HarnessConfig:
        """Apply overrides while enforcing forbidden flags, schema keys, and bench/dual_arm invariants."""
        merged = dict(base_dict)
        if not overrides:
            return cls(**merged)
        validate_no_forbidden_flags(overrides)
        known_fields = set(cls.__dataclass_fields__.keys())
        unknown = sorted(set(overrides.keys()) - known_fields)
        if unknown:
            raise ValueError(f"Unknown HarnessConfig override fields: {unknown}")
        if "bench" in overrides and overrides["bench"] != merged["bench"]:
            raise ValueError(
                f"Conflicting bench override {overrides['bench']!r} != base bench {merged['bench']!r}"
            )
        if "dual_arm" in overrides and overrides["dual_arm"] != merged["dual_arm"]:
            raise ValueError(
                f"Conflicting dual_arm override {overrides['dual_arm']!r} != base dual_arm {merged['dual_arm']!r}"
            )
        merged.update(overrides)
        return cls(**merged)

    @classmethod
    def merge_overrides(
        cls,
        base_cfg: HarnessConfig,
        overrides: Mapping[str, Any] | None,
    ) -> HarnessConfig:
        """Merge overrides onto base_cfg while rejecting forbidden flags and bench/dual_arm conflicts."""
        return cls._apply_validated_overrides(base_cfg.to_dict(), overrides)

    @classmethod
    def from_ablation_id(
        cls,
        ablation_id: str,
        bench: BenchName = "liberopro2",
        **overrides: Any,
    ) -> HarnessConfig:
        """Build a validated preset for ablation IDs A0_serial and A1..A7."""
        validate_no_forbidden_flags(overrides)
        if ablation_id == "A0_s2rua":
            raise ValueError(
                "A0_s2rua is the legacy external S2/RUA reference (CAG+D2+K5) and cannot be "
                "instantiated inside the pure-harness flashcua_rua runtime."
            )
        if ablation_id not in VALID_ABLATION_IDS:
            raise ValueError(
                f"Unknown ablation_id {ablation_id!r}; expected one of {VALID_ABLATION_IDS}"
            )
        if bench not in VALID_BENCHES:
            raise ValueError(f"bench must be one of {VALID_BENCHES}, got {bench!r}")

        default_dual_arm = bench == "robodojo"
        base_dict: dict[str, Any] = {
            "bench": bench,
            "dual_arm": default_dual_arm,
            **_resolve_ablation_preset(ablation_id),
        }
        return cls._apply_validated_overrides(base_dict, overrides)



_EVAL_LAYOUT_L0_RE = re.compile(r"(?:^|[_\-/])l0(?:$|[_\-/])", re.IGNORECASE)


def is_heldout_eval_episode(
    *,
    eval_mode: bool = False,
    layout: int | str | None = None,
    seed: int | None = None,
    episode_id: str = "",
) -> tuple[bool, str]:
    """Return ``(True, reason)`` if an episode belongs to held-out eval (`_l0`/`layout=0`/`seed=0`)."""
    if eval_mode:
        return True, "eval_mode=True"
    if seed is not None and int(seed) == 0:
        return True, "seed=0"
    if layout is not None:
        if isinstance(layout, int) and not isinstance(layout, bool) and layout == 0:
            return True, "layout=0"
        lstr = str(layout).strip()
        if lstr == "0" or _EVAL_LAYOUT_L0_RE.search(lstr):
            return True, f"layout={lstr}"
    if episode_id and _EVAL_LAYOUT_L0_RE.search(str(episode_id)):
        return True, f"episode_id={episode_id}"
    return False, ""


def _cli_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m flashcua_rua.config",
        description="Canonical policy checks for flashcua_rua.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    hw = sub.add_parser("validate-hardware", help="Validate GPU/cluster/Yinhe provenance.")
    hw.add_argument("--gpu-type", required=True)
    hw.add_argument("--cluster", default="")
    hw.add_argument("--node-host", default="")
    hw.add_argument("--gpu-uuid", action="append", default=[])
    hw.add_argument("--gpu-uuids", default="")
    hw.add_argument("--no-require-cluster", action="store_true")
    hw.add_argument("--no-require-uuids", action="store_true")
    hw.add_argument("--is-local", action="store_true")
    hw.add_argument("--mountinfo-path", default="/proc/self/mountinfo")
    hw.add_argument("--scheduler-proof", default="")
    hw.add_argument("--scheduler-mount-proof", default="")

    prof = sub.add_parser("validate-profile", help="Validate canonical serving profile.")
    prof.add_argument("--profile", required=True)

    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.command == "validate-hardware":
            uuids: list[str] = list(args.gpu_uuid or [])
            if args.gpu_uuids:
                uuids.extend(u.strip() for u in str(args.gpu_uuids).split(",") if u.strip())
            canon_gpu, canon_cluster = validate_gpu_cluster_pairing(
                gpu_type=args.gpu_type,
                cluster=args.cluster,
                node_host=args.node_host,
                gpu_uuids=uuids,
                require_cluster=not args.no_require_cluster,
                require_uuids=not args.no_require_uuids,
                is_local=bool(args.is_local),
                mountinfo_path=args.mountinfo_path,
                scheduler_proof=args.scheduler_proof,
                scheduler_mount_proof=args.scheduler_mount_proof,
            )
            yinhe_ok, yinhe_reason = (
                has_yinhe_dlc_runtime_provenance(
                    node_host=args.node_host,
                    mountinfo_path=args.mountinfo_path,
                    scheduler_proof=args.scheduler_proof,
                    scheduler_mount_proof=args.scheduler_mount_proof,
                    gpu_uuids=uuids,
                    require_remote_binding=not bool(args.is_local),
                )
                if canon_gpu == "H200"
                else (False, "")
            )
            eff_node_host = str(args.node_host or "").strip() or socket.gethostname().strip()
            cli_proof = ""
            if canon_gpu == "H200":
                supplied = str(args.scheduler_proof or args.scheduler_mount_proof or "").strip()
                if supplied and supplied.startswith("{"):
                    cli_proof = supplied
                elif uuids and _YINHE_STRICT_HOST_RE.search(eff_node_host):
                    cli_proof = build_yinhe_scheduler_proof(
                        node_host=eff_node_host,
                        gpu_uuids=uuids,
                        mountinfo_row=_find_matching_yinhe_mountinfo_line(args.mountinfo_path),
                    )
            print(
                json.dumps(
                    {
                        "ok": True,
                        "gpu_type": canon_gpu,
                        "cluster": canon_cluster,
                        "node_host": eff_node_host,
                        "gpu_uuids": uuids,
                        "yinhe_provenance": yinhe_ok,
                        "yinhe_reason": yinhe_reason,
                        "scheduler_mount_proof": cli_proof,
                    }
                )
            )
            return 0

        if args.command == "validate-profile":
            canon_profile = validate_serving_profile_name(args.profile)
            print(
                json.dumps(
                    {
                        "ok": True,
                        "profile": canon_profile,
                        "canonical": resolve_serving_profile_alias(canon_profile),
                    }
                )
            )
            return 0
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 1


if __name__ == "__main__":
    raise SystemExit(_cli_main())
