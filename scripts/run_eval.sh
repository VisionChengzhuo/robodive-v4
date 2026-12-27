#!/usr/bin/env bash
set -euo pipefail

# Pre-interpreter zero-/dev/shm & bytecode-free bootstrap wrapper for flashcua_rua.eval_runner (P0-01).
export PYTHONDONTWRITEBYTECODE=1

_resolve_native_path() {
  local target="$1"
  local resolved=""
  if command -v realpath >/dev/null 2>&1; then
    resolved="$(realpath "$target" 2>/dev/null || true)"
  elif command -v readlink >/dev/null 2>&1; then
    resolved="$(readlink -f "$target" 2>/dev/null || true)"
  fi
  if [[ -z "$resolved" ]]; then
    echo "[run_eval] ERROR: failed to resolve path (${target})" >&2
    return 1
  fi
  printf '%s\n' "$resolved"
}

_assert_safe_path() {
  local label="$1"
  local raw="$2"
  local resolved shm_real
  if ! resolved="$(_resolve_native_path "$raw")"; then
    exit 1
  fi
  shm_real="$(_resolve_native_path "/dev/shm" 2>/dev/null || printf '/dev/shm')"
  if [[ "$raw" == "/dev/shm" || "$raw" == /dev/shm/* || "$raw" == "/run/shm" || "$raw" == /run/shm/* || "$resolved" == "/dev/shm" || "$resolved" == /dev/shm/* || "$resolved" == "/run/shm" || "$resolved" == /run/shm/* || "$resolved" == "$shm_real" || "$resolved" == "$shm_real"/* ]]; then
    echo "[run_eval] ERROR: ${label} resolves inside shared memory (${raw} -> ${resolved})" >&2
    exit 1
  fi
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
_assert_safe_path "REPO_ROOT" "${REPO_ROOT}"

for _var in TMPDIR TEMP TMP XDG_CACHE_HOME XDG_CONFIG_HOME XDG_DATA_HOME XDG_STATE_HOME \
    XDG_RUNTIME_DIR HF_HOME HF_HUB_CACHE HF_DATASETS_CACHE TRANSFORMERS_CACHE TRITON_CACHE_DIR \
    TORCHINDUCTOR_CACHE_DIR VLLM_CACHE_ROOT VLLM_RPC_BASE_PATH CUDA_CACHE_PATH \
    PYTORCH_KERNEL_CACHE_PATH PYTHONPYCACHEPREFIX TORCH_HOME MPLCONFIGDIR TORCH_EXTENSIONS_DIR \
    FLASHCUA_SEM_DIR; do
  _val="${!_var:-}"
  if [[ -n "${_val}" ]]; then
    _assert_safe_path "${_var}" "${_val}"
  fi
done
if [[ -n "${LD_PRELOAD:-}" ]]; then
  IFS=':' read -r -a _ld_entries <<< "${LD_PRELOAD}"
  for _ld_ent in "${_ld_entries[@]}"; do
    if [[ -n "${_ld_ent}" ]]; then
      _assert_safe_path "LD_PRELOAD" "${_ld_ent}"
    fi
  done
fi

_SAFE_TMP="/tmp"
if [[ -d /var/tmp ]]; then
  _SAFE_TMP="/var/tmp"
fi
export TMPDIR="${TMPDIR:-${_SAFE_TMP}}"
export PYTHONPYCACHEPREFIX="${PYTHONPYCACHEPREFIX:-${_SAFE_TMP}/flashcua_eval_pycache}"
_SHM_ISO_CACHE="${FLASHCUA_SHM_CACHE_ROOT:-${_SAFE_TMP}/flashcua_shm_iso}"
_assert_safe_path "TMPDIR" "${TMPDIR}"
_assert_safe_path "PYTHONPYCACHEPREFIX" "${PYTHONPYCACHEPREFIX}"
_assert_safe_path "FLASHCUA_SHM_CACHE_ROOT" "${_SHM_ISO_CACHE}"

_PY="${FLASHCUA_PYTHON:-python3}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
exec "${_PY}" -B -m flashcua_rua.shm_isolation wrap \
  --cache-root "${_SHM_ISO_CACHE}" -- \
  "${_PY}" -B -m flashcua_rua.eval_runner "$@"
