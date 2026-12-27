"""Pure-harness FlashCUA-style RUA acceleration prototype."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

# P0-02/P2-01: load dependency-light bootstrap first (disables bytecode, validates SHM aliases).
from ._bootstrap import (
    FORBIDDEN_SHM_ENV_PATH_VARS,
    SHM_MOUNT_ALIASES,
    SHM_PREFIX,
    is_dev_shm_path,
    reject_dev_shm_path,
    require_bytecode_disabled_for_cli,
    sanitize_shm_env_vars,
)

if TYPE_CHECKING:
    from .action_dsl import (
        build_compact_system_prompt,
        compile_cumulative_statements,
        compile_ril_or_python,
        contains_flashcua_blocks,
        count_flashcua_actions,
        extract_flashcua_blocks,
        is_closing_gripper_value,
        is_flashcua_perception_action,
    )
    from .config import (
        ALLOWED_CLUSTERS,
        ALLOWED_GPU_TYPES,
        CANONICAL_PYTHON_CODE_KEYS,
        DISALLOWED_PYTHON_CODE_ALIASES,
        FALLBACK_PROFILE_ORDER,
        PROFILE_ALIASES,
        SERVING_PROFILE_REGISTRY,
        TOOL_ERROR_RE,
        HarnessConfig,
        build_yinhe_scheduler_proof,
        contains_forbidden_mode_text,
        extract_canonical_python_code,
        get_serving_profile_spec,
        has_yinhe_dlc_runtime_provenance,
        is_forbidden_flag_or_value,
        is_tool_error_output,
        is_valid_gpu_uuid,
        normalize_gpu_type,
        profiles_equivalent,
        resolve_serving_profile_alias,
        strict_json_loads,
        validate_gpu_cluster_pairing,
        validate_no_forbidden_flags,
        validate_serving_profile_name,
        verify_clean_bytecode_bootstrap,
        verify_yinhe_scheduler_proof,
    )
    from .context_compressor import CompactionStats, ContextCompressor

__version__ = "0.1.0"

_EXPORT_TO_MODULE: dict[str, str] = {
    "build_compact_system_prompt": ".action_dsl",
    "compile_cumulative_statements": ".action_dsl",
    "compile_ril_or_python": ".action_dsl",
    "contains_flashcua_blocks": ".action_dsl",
    "count_flashcua_actions": ".action_dsl",
    "extract_flashcua_blocks": ".action_dsl",
    "is_closing_gripper_value": ".action_dsl",
    "is_flashcua_perception_action": ".action_dsl",
    "ALLOWED_CLUSTERS": ".config",
    "ALLOWED_GPU_TYPES": ".config",
    "CANONICAL_PYTHON_CODE_KEYS": ".config",
    "DISALLOWED_PYTHON_CODE_ALIASES": ".config",
    "FALLBACK_PROFILE_ORDER": ".config",
    "PROFILE_ALIASES": ".config",
    "SERVING_PROFILE_REGISTRY": ".config",
    "TOOL_ERROR_RE": ".config",
    "HarnessConfig": ".config",
    "build_yinhe_scheduler_proof": ".config",
    "contains_forbidden_mode_text": ".config",
    "extract_canonical_python_code": ".config",
    "get_serving_profile_spec": ".config",
    "has_yinhe_dlc_runtime_provenance": ".config",
    "is_dev_shm_path": ".config",
    "is_forbidden_flag_or_value": ".config",
    "is_tool_error_output": ".config",
    "is_valid_gpu_uuid": ".config",
    "normalize_gpu_type": ".config",
    "profiles_equivalent": ".config",
    "resolve_serving_profile_alias": ".config",
    "sanitize_shm_env_vars": ".config",
    "strict_json_loads": ".config",
    "validate_gpu_cluster_pairing": ".config",
    "validate_no_forbidden_flags": ".config",
    "validate_serving_profile_name": ".config",
    "verify_clean_bytecode_bootstrap": ".config",
    "verify_yinhe_scheduler_proof": ".config",
    "CompactionStats": ".context_compressor",
    "ContextCompressor": ".context_compressor",
}


def __getattr__(name: str) -> Any:
    mod_name = _EXPORT_TO_MODULE.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(mod_name, __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = (
    "__version__",
    "FORBIDDEN_SHM_ENV_PATH_VARS",
    "SHM_MOUNT_ALIASES",
    "SHM_PREFIX",
    "is_dev_shm_path",
    "reject_dev_shm_path",
    "require_bytecode_disabled_for_cli",
    "sanitize_shm_env_vars",
    *_EXPORT_TO_MODULE.keys(),
)
