#!/usr/bin/env bash
set -euo pipefail

_script_src="${BASH_SOURCE[0]}"
if [[ "${_script_src}" == */* ]]; then
  _script_dir="${_script_src%/*}"
  [[ -z "${_script_dir}" ]] && _script_dir="/"
else
  _script_dir="."
fi
SCRIPT_DIR="$(cd "${_script_dir}" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
ORIG_ARGV=("$@")

# P0-4 / P0-8: Immediately purge ALL inherited temp/cache variables and pin PYTHONPATH before ANY Python startup.
for _bad_shm_var in TMPDIR TEMP TMP XDG_CACHE_HOME XDG_RUNTIME_DIR HF_HOME HUGGINGFACE_HUB_CACHE \
    HF_HUB_CACHE HF_ASSETS_CACHE TRANSFORMERS_CACHE TRITON_CACHE_DIR \
    TORCHINDUCTOR_CACHE_DIR TORCH_EXTENSIONS_DIR VLLM_CACHE_ROOT VLLM_RPC_BASE_PATH \
    CUDA_CACHE_PATH PYTORCH_KERNEL_CACHE_PATH PYTHONPYCACHEPREFIX MPLCONFIGDIR PYTHONPATH; do
  unset "${_bad_shm_var}"
done
export PYTHONDONTWRITEBYTECODE="1"
export PYTHONPATH="${REPO_ROOT}"

MODEL_PATH="${MODEL_PATH:-}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-SenseNova-RoboRSI-27B}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
TP_SIZE="${TP_SIZE:-1}"
START_PROFILE="${SERVING_PROFILE:-fp8_kvfp8_ngram}"
PYTHON_BIN="${VLLM_PYTHON:-python3}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-}"
MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-}"
LIMIT_MM_IMAGES="${LIMIT_MM_IMAGES:-96}"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-300}"
SERVE_WATCH_INTERVAL_S="${SERVE_WATCH_INTERVAL_S:-2}"
CACHE_ROOT="${CACHE_ROOT:-}"
LOG_FILE="${LOG_FILE:-}"
SERVING_PROFILE_OUT="${SERVING_PROFILE_OUT:-}"
DRY_RUN=0
DISABLE_CUSTOM_ALL_REDUCE=0
EXTRA_VLLM_ARGS_LINES=""
VLLM_EXTRA_ARGS_STR="${VLLM_EXTRA_ARGS:-}"

usage() {
  cat <<'EOF'
Usage: serve_fast_vllm.sh --model <path> [options]

Options:
  --model <path>                  Path to model weights (required)
  --served-model-name <name>      Served OpenAI model name
  --host <host>                   Bind host (default: 0.0.0.0)
  --port <port>                   Bind port (default: 8000)
  --tp-size <n>                   Tensor parallel size (default: 1)
  --profile <name>                Starting profile in FALLBACK_LADDER (default: fp8_kvfp8_ngram)
  --python-bin <path>             Python interpreter with vLLM installed (default: python3)
  --gpu-memory-utilization <f>    vLLM --gpu-memory-utilization value
  --mem-fraction-static <f>       Alias mapped cleanly to --gpu-memory-utilization
  --max-model-len <n>             Override max model length
  --max-num-seqs <n>              Override max concurrent sequences
  --limit-mm-images <n>           Max images per prompt (default: 96)
  --startup-timeout <s>           Health-check timeout per fallback rung (default: 300)
  --cache-root <dir>              Local non-/dev/shm cache dir (default: /var/tmp/flashcua_vllm_<port>)
  --log-file <path>               Log file path (default: <cache-root>/vllm.log)
  --serving-profile-out <path>    Verified effective profile JSON (default: <cache-root>/verified_serving_profile.json)
  --disable-custom-all-reduce     Pass --disable-custom-all-reduce when tp-size > 1
  --extra-arg <tok>               Repeatable allowlisted extra vLLM CLI token
  --vllm-extra-args <str>         Space-separated allowlisted extra vLLM CLI args
  --dry-run                       Print primary command from ServingProfile and exit
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL_PATH="$2"; shift 2 ;;
    --served-model-name) SERVED_MODEL_NAME="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --tp-size) TP_SIZE="$2"; shift 2 ;;
    --profile) START_PROFILE="$2"; shift 2 ;;
    --python-bin) PYTHON_BIN="$2"; shift 2 ;;
    --gpu-memory-utilization) GPU_MEM_UTIL="$2"; shift 2 ;;
    --mem-fraction-static) MEM_FRACTION_STATIC="$2"; shift 2 ;;
    --max-model-len) MAX_MODEL_LEN="$2"; shift 2 ;;
    --max-num-seqs) MAX_NUM_SEQS="$2"; shift 2 ;;
    --limit-mm-images) LIMIT_MM_IMAGES="$2"; shift 2 ;;
    --startup-timeout) STARTUP_TIMEOUT="$2"; shift 2 ;;
    --cache-root) CACHE_ROOT="$2"; shift 2 ;;
    --log-file) LOG_FILE="$2"; shift 2 ;;
    --serving-profile-out) SERVING_PROFILE_OUT="$2"; shift 2 ;;
    --disable-custom-all-reduce) DISABLE_CUSTOM_ALL_REDUCE=1; shift ;;
    --extra-arg) EXTRA_VLLM_ARGS_LINES+="$2"$'\n'; shift 2 ;;
    --vllm-extra-args) VLLM_EXTRA_ARGS_STR="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ -z "${MODEL_PATH}" ]]; then
  echo "ERROR: --model is required" >&2
  usage
  exit 2
fi

# P0-08: Pin HELPER_PY strictly to verified system Python (never --python-bin / $VLLM_PYTHON).
HELPER_PY=""
for _sys_py in /usr/bin/python3 /usr/local/bin/python3 /opt/sglang/bin/python3; do
  if [[ -x "${_sys_py}" && ! -L "${_sys_py%/*}" ]]; then
    HELPER_PY="${_sys_py}"
    break
  fi
done
if [[ -z "${HELPER_PY}" ]]; then
  echo "ABORT: no allowlisted system Python helper found" >&2
  exit 1
fi
if ! PYTHON_BIN="$("${HELPER_PY}" -B -m flashcua_rua.serving_profile validate-python-bin --python-bin "${PYTHON_BIN}")"; then
  exit 1
fi

if [[ -z "${CACHE_ROOT}" ]]; then
  CACHE_ROOT="/var/tmp/flashcua_vllm_${PORT}"
fi

# P0-1 / P0-2: Canonicalize and validate CACHE_ROOT (expanduser + /run/shm alias) BEFORE any mkdir or sandbox bootstrap.
CACHE_ROOT="$(PYTHONPATH="${REPO_ROOT}" "${HELPER_PY}" -B -m flashcua_rua.shm_isolation canonicalize-cache-root "${CACHE_ROOT}")"

# Outermost kernel RO-/dev/shm sandbox before ANY serving/GPU/dry-run/sidecar action.
if ! PYTHONPATH="${REPO_ROOT}" "${HELPER_PY}" -B -m flashcua_rua.shm_isolation check >/dev/null 2>&1; then
  if [[ "${_FLASHCUA_UNSHARE_ATTEMPTED:-0}" == "1" ]]; then
    echo "ABORT: unshare RO /dev/shm re-exec failed to verify ro_mount" >&2
    exit 3
  fi
  if command -v unshare >/dev/null 2>&1; then
    _ro_shm_sh='mount --make-rprivate / && mount --rbind /dev/shm /dev/shm && mount -o remount,ro,bind /dev/shm && { while IFS=" " read -r _id _pid _dev _root _mp _rest; do case "${_mp:-}" in /dev/shm/*|/run/shm/*) mount -o remount,ro,bind "${_mp}" || exit 1 ;; esac; done < /proc/self/mountinfo; } && exec "$@"'
    _probe_py='import sys; from flashcua_rua.shm_isolation import check_kernel_shm_readonly; ok, _ = check_kernel_shm_readonly(); sys.exit(0 if (ok and sys.argv[1:] == ["a", "b c"]) else 1)'
    if PYTHONPATH="${REPO_ROOT}" unshare -m /bin/sh -c "${_ro_shm_sh}" flashcua_ro_shm_probe "${HELPER_PY}" -B -c "${_probe_py}" a "b c" >/dev/null 2>&1; then
      export _FLASHCUA_UNSHARE_ATTEMPTED=1
      exec unshare -m /bin/sh -c "${_ro_shm_sh}" flashcua_ro_shm "${BASH}" "${BASH_SOURCE[0]}" "${ORIG_ARGV[@]}"
    elif PYTHONPATH="${REPO_ROOT}" unshare -U -r -m /bin/sh -c "${_ro_shm_sh}" flashcua_ro_shm_probe "${HELPER_PY}" -B -c "${_probe_py}" a "b c" >/dev/null 2>&1; then
      export _FLASHCUA_UNSHARE_ATTEMPTED=1
      exec unshare -U -r -m /bin/sh -c "${_ro_shm_sh}" flashcua_ro_shm "${BASH}" "${BASH_SOURCE[0]}" "${ORIG_ARGV[@]}"
    fi
  fi
  export MODEL_PATH SERVED_MODEL_NAME HOST PORT TP_SIZE START_PROFILE PYTHON_BIN HELPER_PY \
    GPU_MEM_UTIL MEM_FRACTION_STATIC MAX_MODEL_LEN MAX_NUM_SEQS LIMIT_MM_IMAGES \
    STARTUP_TIMEOUT SERVE_WATCH_INTERVAL_S CACHE_ROOT LOG_FILE \
    SERVING_PROFILE_OUT DRY_RUN DISABLE_CUSTOM_ALL_REDUCE EXTRA_VLLM_ARGS_LINES VLLM_EXTRA_ARGS_STR \
    REPO_ROOT SCRIPT_DIR
  export PYTHONPATH="${REPO_ROOT}"
  _SUPERVISOR_CODE=""
  _SUPERVISOR_IN=0
  while IFS= read -r _s_ln || [[ -n "${_s_ln}" ]]; do
    if [[ "${_SUPERVISOR_IN}" -eq 1 ]]; then
      _SUPERVISOR_CODE+="${_s_ln}"$'\n'
    elif [[ "${_s_ln}" == "# === FLASHCUA_ISOLATED_SUPERVISOR ===" ]]; then
      _SUPERVISOR_IN=1
    fi
  done < "${BASH_SOURCE[0]}"
  if [[ -z "${_SUPERVISOR_CODE}" ]]; then
    echo "ABORT: missing isolated supervisor section in ${BASH_SOURCE[0]}" >&2
    exit 3
  fi
  exec "${HELPER_PY}" -B -m flashcua_rua.shm_isolation wrap --cache-root "${CACHE_ROOT}/shm_iso" -- "${BASH}" -c "${_SUPERVISOR_CODE}"
fi

# === FLASHCUA_ISOLATED_SUPERVISOR ===
set -euo pipefail

resolve_realpath() {
  PYTHONPATH="${REPO_ROOT}" "${HELPER_PY}" -B -m flashcua_rua.shm_isolation assert-not-shm --label "path" "$1"
}

assert_not_dev_shm_batch() {
  PYTHONPATH="${REPO_ROOT}" "${HELPER_PY}" -B -m flashcua_rua.shm_isolation assert-not-shm --batch-env "$@"
}

is_dev_shm_path() {
  local resolved="$1"
  [[ "${resolved}" == "/dev/shm" || "${resolved}" == /dev/shm/* ]]
}

assert_not_dev_shm() {
  local label="$1"
  local raw="$2"
  PYTHONPATH="${REPO_ROOT}" "${HELPER_PY}" -B -m flashcua_rua.shm_isolation assert-not-shm --label "${label}" "${raw}" >/dev/null
}

assert_no_shm_symlinks_under() {
  local root_dir="$1"
  if [[ -e "${root_dir}" ]]; then
    PYTHONPATH="${REPO_ROOT}" "${HELPER_PY}" -B -m flashcua_rua.shm_isolation assert-no-shm-symlinks "${root_dir}"
  fi
}

populate_array_nul() {
  local _dest_var="$1"
  shift
  local -a _items=()
  if (( BASH_VERSINFO[0] >= 4 )) && (( BASH_VERSINFO[0] > 4 || BASH_VERSINFO[1] >= 4 )); then
    mapfile -d '' -t _items < <(
      _rc=0
      PYTHONPATH="${REPO_ROOT}" "$@" || _rc=$?
      printf '__FLASHCUA_STATUS__:%d\0' "${_rc}"
    )
  else
    local _tok
    while IFS= read -r -d '' _tok; do
      _items+=("${_tok}")
    done < <(
      _rc=0
      PYTHONPATH="${REPO_ROOT}" "$@" || _rc=$?
      printf '__FLASHCUA_STATUS__:%d\0' "${_rc}"
    )
  fi
  if [[ ${#_items[@]} -eq 0 ]]; then
    eval "${_dest_var}=()"
    return 1
  fi
  local _last_idx=$(( ${#_items[@]} - 1 ))
  local _status_tok="${_items[${_last_idx}]}"
  unset '_items[${_last_idx}]'
  if [[ "${_status_tok}" != __FLASHCUA_STATUS__:* ]]; then
    eval "${_dest_var}=()"
    return 1
  fi
  local _sub_rc="${_status_tok#__FLASHCUA_STATUS__:}"
  eval "${_dest_var}=(\"\${_items[@]}\")"
  return "${_sub_rc}"
}

VERIFIED_GPU_TYPE=""
VERIFIED_GPU_UUIDS=""
CLUSTER_TAG=""
NODE_HOST=""
PROVENANCE_VERIFIED_BY=""
DLC_JOB_ID_VAL=""
SCHEDULER_MOUNT_PROOF=""

enforce_gpu_allowlist() {
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "ABORT: nvidia-smi unavailable; cannot verify GPU allowlist (RTX PRO 5000 / H200 only)" >&2
    exit 1
  fi
  local gpu_csv
  if ! gpu_csv="$(nvidia-smi --query-gpu=index,uuid,name --format=csv,noheader 2>/dev/null)" || [[ -z "${gpu_csv}" ]]; then
    echo "ABORT: nvidia-smi returned no GPUs; failing closed" >&2
    exit 1
  fi
  local gpu_sel
  gpu_sel="$(PYTHONPATH="${REPO_ROOT}" "${HELPER_PY}" -B -m flashcua_rua.serving_profile select-gpus \
    --gpu-csv "${gpu_csv}" --tp-size "${TP_SIZE}" --with-node-host)"
  local sel_type sel_uuids sel_cluster node_host_cand
  IFS=$'\t' read -r sel_type sel_uuids sel_cluster node_host_cand <<< "${gpu_sel}"

  local hw_json
  if ! hw_json="$(PYTHONPATH="${REPO_ROOT}" "${HELPER_PY}" -B -W ignore::RuntimeWarning -m flashcua_rua.config validate-hardware \
      --gpu-type "${sel_type}" \
      --cluster "${sel_cluster}" \
      --node-host "${node_host_cand}" \
      --gpu-uuids "${sel_uuids}" \
      --is-local)"; then
    echo "ABORT: hardware/cluster validation failed" >&2
    exit 1
  fi

  local -a _hw_fields=()
  if ! populate_array_nul _hw_fields "${HELPER_PY}" -B -m flashcua_rua.serving_profile extract-hw-fields --hw-json "${hw_json}" || [[ ${#_hw_fields[@]} -lt 5 ]]; then
    echo "ABORT: failed parsing validated hardware fields" >&2
    exit 1
  fi
  VERIFIED_GPU_TYPE="${_hw_fields[0]}"
  CLUSTER_TAG="${_hw_fields[1]}"
  PROVENANCE_VERIFIED_BY="${_hw_fields[2]}"
  DLC_JOB_ID_VAL="${_hw_fields[3]}"
  SCHEDULER_MOUNT_PROOF="${_hw_fields[4]}"
  VERIFIED_GPU_UUIDS="${sel_uuids}"
  if [[ -z "${VERIFIED_GPU_UUIDS}" || -z "${CLUSTER_TAG}" || -z "${PROVENANCE_VERIFIED_BY}" ]]; then
    echo "ABORT: empty verified GPU UUID list, cluster tag, or provenance" >&2
    exit 1
  fi
  NODE_HOST="${node_host_cand}"
  export CUDA_VISIBLE_DEVICES="${VERIFIED_GPU_UUIDS}"
}

if [[ -z "${CACHE_ROOT}" ]]; then
  CACHE_ROOT="/var/tmp/flashcua_vllm_${PORT}"
fi
if [[ -z "${LOG_FILE}" ]]; then
  LOG_FILE="${CACHE_ROOT}/vllm.log"
fi
if [[ -z "${SERVING_PROFILE_OUT}" ]]; then
  SERVING_PROFILE_OUT="${CACHE_ROOT}/verified_serving_profile.json"
fi

if [[ -L "${SERVING_PROFILE_OUT}" ]]; then
  echo "ABORT: SERVING_PROFILE_OUT must not be a symlink: ${SERVING_PROFILE_OUT}" >&2
  exit 3
fi
assert_not_dev_shm_batch \
  "CACHE_ROOT=${CACHE_ROOT}" \
  "LOG_FILE=${LOG_FILE}" \
  "SERVING_PROFILE_OUT=${SERVING_PROFILE_OUT}"

_RESOLVED_TOP=()
while IFS= read -r _rp_ln; do
  _RESOLVED_TOP+=("${_rp_ln}")
done < <(PYTHONPATH="${REPO_ROOT}" "${HELPER_PY}" -B -m flashcua_rua.shm_isolation assert-not-shm --label "path" "${CACHE_ROOT}" "${LOG_FILE}" "${SERVING_PROFILE_OUT}")
[[ ${#_RESOLVED_TOP[@]} -eq 3 ]] || exit 3
CACHE_ROOT="${_RESOLVED_TOP[0]}"
LOG_FILE="${_RESOLVED_TOP[1]}"
SERVING_PROFILE_OUT="${_RESOLVED_TOP[2]}"

# Zero /dev/shm writes: route all caches, temp files, and RPC sockets under CACHE_ROOT (/var/tmp).
export CUDA_DEVICE_ORDER="PCI_BUS_ID"
export NCCL_SHM_DISABLE="1"
export VLLM_DISABLE_SHM="1"
export TORCH_NCCL_AVOID_RECORD_STREAMS="1"
export HF_HUB_OFFLINE="1"
export TRANSFORMERS_OFFLINE="1"
export PYTHONDONTWRITEBYTECODE="1"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export TOKENIZERS_PARALLELISM="false"
export VLLM_DEEP_GEMM_WARMUP="${VLLM_DEEP_GEMM_WARMUP:-skip}"
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-900}"

export TMPDIR="${CACHE_ROOT}/tmp"
export TEMP="${TMPDIR}"
export TMP="${TMPDIR}"
export XDG_CACHE_HOME="${CACHE_ROOT}/xdg_cache"
export XDG_RUNTIME_DIR="${CACHE_ROOT}/xdg"
export HF_HOME="${CACHE_ROOT}/cache/hf"
export TRITON_CACHE_DIR="${CACHE_ROOT}/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="${CACHE_ROOT}/cache/inductor"
export VLLM_CACHE_ROOT="${CACHE_ROOT}/cache/vllm"
export CUDA_CACHE_PATH="${CACHE_ROOT}/cache/cuda"
export VLLM_RPC_BASE_PATH="${CACHE_ROOT}/rpc"
export PYTORCH_KERNEL_CACHE_PATH="${CACHE_ROOT}/cache/torch_kernels"
export PYTHONPYCACHEPREFIX="${CACHE_ROOT}/pycache"

_env_pairs=()
for _env_name in TMPDIR TEMP TMP XDG_CACHE_HOME XDG_RUNTIME_DIR HF_HOME TRITON_CACHE_DIR \
    TORCHINDUCTOR_CACHE_DIR VLLM_CACHE_ROOT CUDA_CACHE_PATH VLLM_RPC_BASE_PATH \
    PYTORCH_KERNEL_CACHE_PATH PYTHONPYCACHEPREFIX; do
  _env_pairs+=("${_env_name}=${!_env_name}")
done
assert_not_dev_shm_batch "${_env_pairs[@]}"
assert_no_shm_symlinks_under "${CACHE_ROOT}"

if [[ "${DRY_RUN}" -eq 0 ]]; then
  enforce_gpu_allowlist
  mkdir -p "${TMPDIR}" "${XDG_CACHE_HOME}" "${XDG_RUNTIME_DIR}" "${HF_HOME}" "${TRITON_CACHE_DIR}" \
    "${TORCHINDUCTOR_CACHE_DIR}" "${VLLM_CACHE_ROOT}" "${CUDA_CACHE_PATH}" "${VLLM_RPC_BASE_PATH}" \
    "${PYTORCH_KERNEL_CACHE_PATH}" "${PYTHONPYCACHEPREFIX}" \
    "$(dirname "${LOG_FILE}")" "$(dirname "${SERVING_PROFILE_OUT}")"
  chmod 700 "${VLLM_RPC_BASE_PATH}" "${XDG_RUNTIME_DIR}"
  assert_no_shm_symlinks_under "${CACHE_ROOT}"
  if [[ "${FLASHCUA_SEM_REDIRECT:-1}" != "0" ]]; then
    _sem_pairs=()
    populate_array_nul _sem_pairs "${HELPER_PY}" -B -m flashcua_rua.shm_isolation sem-env --cache-root "${CACHE_ROOT}/shm_iso" --nul
    for _sp in "${_sem_pairs[@]}"; do
      export "${_sp}"
    done
    if [[ -n "${FLASHCUA_SEM_DIR:-}" ]]; then
      assert_not_dev_shm "FLASHCUA_SEM_DIR" "${FLASHCUA_SEM_DIR}"
    fi
  fi
fi

LADDER=()
while IFS= read -r _prof_line; do
  [[ -n "${_prof_line}" ]] && LADDER+=("${_prof_line}")
done < <(PYTHONPATH="${REPO_ROOT}" "${HELPER_PY}" -B -m flashcua_rua.serving_profile list-ladder --start "${START_PROFILE}")
if [[ ${#LADDER[@]} -eq 0 ]]; then
  echo "ERROR: empty serving profile ladder for start='${START_PROFILE}'" >&2
  exit 2
fi

build_vllm_args_for_profile() {
  local _dest_var="$1"
  local profile_name="$2"
  local args=(
    --model "${MODEL_PATH}"
    --profile "${profile_name}"
    --port "${PORT}"
    --host "${HOST}"
    --tp-size "${TP_SIZE}"
    --served-model-name "${SERVED_MODEL_NAME}"
    --python-bin "${PYTHON_BIN}"
    --limit-mm-images "${LIMIT_MM_IMAGES}"
    --nul
  )
  if [[ -n "${GPU_MEM_UTIL}" ]]; then
    args+=(--gpu-memory-utilization "${GPU_MEM_UTIL}")
  elif [[ -n "${MEM_FRACTION_STATIC}" ]]; then
    args+=(--mem-fraction-static "${MEM_FRACTION_STATIC}")
  fi
  if [[ -n "${MAX_MODEL_LEN}" ]]; then
    args+=(--max-model-len "${MAX_MODEL_LEN}")
  fi
  if [[ -n "${MAX_NUM_SEQS}" ]]; then
    args+=(--max-num-seqs "${MAX_NUM_SEQS}")
  fi
  if [[ "${DISABLE_CUSTOM_ALL_REDUCE}" -eq 1 ]]; then
    args+=(--disable-custom-all-reduce)
  fi
  if [[ "${DRY_RUN}" -eq 0 ]]; then
    args+=(--probe-supported-flags)
  fi
  if [[ -n "${EXTRA_VLLM_ARGS_LINES:-}" ]]; then
    while IFS= read -r _x_arg; do
      [[ -n "${_x_arg}" ]] && args+=("--extra-arg=${_x_arg}")
    done <<< "${EXTRA_VLLM_ARGS_LINES}"
  fi
  if [[ -n "${VLLM_EXTRA_ARGS_STR:-}" ]]; then
    args+=("--vllm-extra-args=${VLLM_EXTRA_ARGS_STR}")
  fi

  populate_array_nul "${_dest_var}" "${HELPER_PY}" -B -m flashcua_rua.serving_profile build-cmd "${args[@]}"
}

if [[ "${DRY_RUN}" -eq 1 ]]; then
  primary="${LADDER[0]}"
  VLLM_ARGS=()
  if ! build_vllm_args_for_profile VLLM_ARGS "${primary}" || [[ ${#VLLM_ARGS[@]} -eq 0 ]]; then
    echo "ERROR: failed to build vLLM command for profile '${primary}'" >&2
    exit 2
  fi
  echo "[DRY-RUN serve_fast_vllm] profile=${primary} ladder=(${LADDER[*]})"
  printf '  %q' "${VLLM_ARGS[@]}"
  echo
  exit 0
fi

ACTIVE_PID=""
ACTIVE_PGID=""
PROVENANCE_PID=""
TERM_GRACE_SECONDS="${TERM_GRACE_SECONDS:-10}"
PROFILE_INVALIDATION_ARMED=0
SHM_BEFORE_JSON=""
SHM_AFTER_STOP_CHECKED=0
_CLEANED_UP=0
_LAST_RESOURCE_WARN_TS=0

snapshot_dev_shm() {
  PYTHONPATH="${REPO_ROOT}" "${HELPER_PY}" -B -m flashcua_rua.shm_isolation snapshot-shm
}

check_no_new_dev_shm_writes() {
  local before_json="${1:-}"
  [[ -n "${before_json}" ]] || return 0
  PYTHONPATH="${REPO_ROOT}" "${HELPER_PY}" -B -m flashcua_rua.shm_isolation check-new-shm-writes "${before_json}"
}

check_resource_guard() {
  local warn_rc=0
  local guard_out
  guard_out="$(PYTHONPATH="${REPO_ROOT}" "${HELPER_PY}" -B -m flashcua_rua.serving_profile check-resource-guard 2>&1)" || warn_rc=$?
  local status="${guard_out%%$'\t'*}"
  local detail="${guard_out#*$'\t'}"
  if [[ "${warn_rc}" -eq 0 && "${status}" == "OK" ]]; then
    return 0
  fi
  if [[ "${warn_rc}" -eq 10 && "${status}" == "WARN" ]]; then
    local now_ts
    now_ts="$(date +%s)"
    if (( now_ts - _LAST_RESOURCE_WARN_TS >= 30 )); then
      _LAST_RESOURCE_WARN_TS="${now_ts}"
      echo "WARNING: resource guard >=85% (${detail})" | tee -a "${LOG_FILE}" >&2
    fi
    return 0
  fi
  echo "ABORT: resource guard failure (rc=${warn_rc}, status=${status}, detail=${detail}); terminating vLLM server" | tee -a "${LOG_FILE}" >&2
  return 4
}

invalidate_serving_profile() {
  [[ -n "${SERVING_PROFILE_OUT:-}" ]] || return 0
  PYTHONPATH="${REPO_ROOT}" "${HELPER_PY}" -B -m flashcua_rua.shm_isolation unlink-non-shm "${SERVING_PROFILE_OUT}" >/dev/null 2>&1 || true
}

terminate_provenance_sidecar() {
  local ppid="${PROVENANCE_PID}"
  if [[ -z "${ppid}" ]]; then
    return 0
  fi
  if kill -0 "${ppid}" 2>/dev/null; then
    kill -TERM "${ppid}" 2>/dev/null || true
    local waited=0
    while (( waited < 25 )); do
      if ! kill -0 "${ppid}" 2>/dev/null; then
        break
      fi
      sleep 0.1
      waited=$(( waited + 1 ))
    done
    if kill -0 "${ppid}" 2>/dev/null; then
      kill -KILL "${ppid}" 2>/dev/null || true
    fi
  fi
  wait "${ppid}" 2>/dev/null || true
  PROVENANCE_PID=""
}

terminate_active_server() {
  terminate_provenance_sidecar
  local pid="${ACTIVE_PID}"
  local pgid="${ACTIVE_PGID:-${pid}}"
  if [[ -z "${pid}" && -z "${pgid}" ]]; then
    return 0
  fi
  if ([[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null) || ([[ -n "${pgid}" ]] && kill -0 -- "-${pgid}" 2>/dev/null); then
    [[ -n "${pgid}" ]] && kill -TERM -- "-${pgid}" 2>/dev/null || true
    [[ -n "${pid}" ]] && kill -TERM "${pid}" 2>/dev/null || true
    local waited=0
    local max_ticks=$(( TERM_GRACE_SECONDS * 5 ))
    while (( waited < max_ticks )); do
      if ([[ -z "${pid}" ]] || ! kill -0 "${pid}" 2>/dev/null) && ([[ -z "${pgid}" ]] || ! kill -0 -- "-${pgid}" 2>/dev/null); then
        break
      fi
      sleep 0.2
      waited=$(( waited + 1 ))
    done
    if ([[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null) || ([[ -n "${pgid}" ]] && kill -0 -- "-${pgid}" 2>/dev/null); then
      [[ -n "${pgid}" ]] && kill -KILL -- "-${pgid}" 2>/dev/null || true
      [[ -n "${pid}" ]] && kill -KILL "${pid}" 2>/dev/null || true
      sleep 0.1
    fi
  fi
  if [[ -n "${pid}" ]]; then
    wait "${pid}" 2>/dev/null || true
  fi
  if [[ -n "${pgid}" ]] && kill -0 -- "-${pgid}" 2>/dev/null; then
    kill -KILL -- "-${pgid}" 2>/dev/null || true
    sleep 0.1
  fi
  ACTIVE_PID=""
  ACTIVE_PGID=""
}

cleanup() {
  if [[ "${_CLEANED_UP}" -eq 1 ]]; then
    return 0
  fi
  _CLEANED_UP=1
  terminate_active_server
  if [[ "${PROFILE_INVALIDATION_ARMED}" -eq 1 ]]; then
    invalidate_serving_profile
  fi
  if [[ "${SHM_AFTER_STOP_CHECKED}" -eq 0 ]] && [[ -n "${SHM_BEFORE_JSON:-}" ]]; then
    SHM_AFTER_STOP_CHECKED=1
    check_no_new_dev_shm_writes "${SHM_BEFORE_JSON}" || true
  fi
}
trap 'cleanup; exit 130' INT
trap 'cleanup; exit 143' TERM
trap cleanup EXIT

assert_port_free() {
  local probe_port="${1:-${PORT}}"
  PYTHONPATH="${REPO_ROOT}" "${HELPER_PY}" -B -m flashcua_rua.serving_profile assert-port-free \
    --host "${HOST}" --port "${probe_port}"
}

PROVENANCE_PORT="${FLASHCUA_PROVENANCE_PORT:-$((PORT + 1000))}"

verify_kernel_shm_isolation() {
  local probe_json
  if ! probe_json="$(PYTHONPATH="${REPO_ROOT}" "${HELPER_PY}" -B -m flashcua_rua.shm_isolation wrap --cache-root "${CACHE_ROOT}/shm_iso" --json -- true 2>&1)"; then
    echo "ABORT: kernel /dev/shm read-only isolation unavailable: ${probe_json}" >&2
    exit 3
  fi
}

start_provenance_sidecar() {
  local vllm_pid="$1"
  local profile_name="$2"
  assert_port_free "${PROVENANCE_PORT}"
  local -a sidecar_args=(
    --bind-host "${HOST}"
    --provenance-port "${PROVENANCE_PORT}"
    --vllm-port "${PORT}"
    --vllm-pid "${vllm_pid}"
    --profile "${profile_name}"
    --served-model "${SERVED_MODEL_NAME}"
    --model-path "${MODEL_PATH}"
    --node-host "${NODE_HOST}"
    --cluster "${CLUSTER_TAG}"
    --gpu-type "${VERIFIED_GPU_TYPE}"
    --gpu-uuids "${VERIFIED_GPU_UUIDS}"
    --provenance-verified-by "${PROVENANCE_VERIFIED_BY}"
    --dlc-job-id "${DLC_JOB_ID_VAL}"
    --scheduler-mount-proof "${SCHEDULER_MOUNT_PROOF}"
    --tp-size "${TP_SIZE}"
    --limit-mm-images "${LIMIT_MM_IMAGES}"
    --disable-custom-all-reduce "${DISABLE_CUSTOM_ALL_REDUCE}"
  )
  local gpu_util_ovr="${GPU_MEM_UTIL:-${MEM_FRACTION_STATIC:-}}"
  if [[ -n "${gpu_util_ovr}" ]]; then
    sidecar_args+=(--gpu-memory-utilization "${gpu_util_ovr}")
  fi
  if [[ -n "${MAX_MODEL_LEN}" ]]; then
    sidecar_args+=(--max-model-len "${MAX_MODEL_LEN}")
  fi
  if [[ -n "${MAX_NUM_SEQS}" ]]; then
    sidecar_args+=(--max-num-seqs "${MAX_NUM_SEQS}")
  fi
  if [[ -n "${UNSUPPORTED_VLLM_FLAGS:-}" ]]; then
    sidecar_args+=("--unsupported-vllm-flags=${UNSUPPORTED_VLLM_FLAGS}")
  fi
  if [[ -n "${MAMBA_CACHE_MODE_OVR:-}" ]]; then
    sidecar_args+=(--mamba-cache-mode "${MAMBA_CACHE_MODE_OVR}")
  fi
  PYTHONPATH="${REPO_ROOT}" "${HELPER_PY}" -B -m flashcua_rua.serving_profile provenance-sidecar \
    "${sidecar_args[@]}" >>"${LOG_FILE}" 2>&1 &
  PROVENANCE_PID=$!
  local prov_probe_host="${HOST}"
  if [[ "${prov_probe_host}" == "0.0.0.0" || "${prov_probe_host}" == "::" || -z "${prov_probe_host}" ]]; then
    prov_probe_host="127.0.0.1"
  fi
  local prov_ready=0
  for _ in $(seq 1 30); do
    if ! kill -0 "${PROVENANCE_PID}" 2>/dev/null; then
      break
    fi
    if PYTHONPATH="${REPO_ROOT}" "${HELPER_PY}" -B -m flashcua_rua.serving_profile probe-http \
        --url "http://${prov_probe_host}:${PROVENANCE_PORT}/provenance" >/dev/null 2>&1; then
      prov_ready=1
      break
    fi
    sleep 0.1
  done
  if [[ "${prov_ready}" -ne 1 ]]; then
    echo "ABORT: provenance sidecar failed to become ready on ${prov_probe_host}:${PROVENANCE_PORT}" >&2
    terminate_active_server
    invalidate_serving_profile
    exit 1
  fi
}

assert_port_free "${PORT}"
assert_port_free "${PROVENANCE_PORT}"
PROFILE_INVALIDATION_ARMED=1
invalidate_serving_profile
verify_kernel_shm_isolation
check_resource_guard || exit 4

UNSUPPORTED_VLLM_FLAGS="$(PYTHONPATH="${REPO_ROOT}" "${HELPER_PY}" -B -m flashcua_rua.serving_profile probe-unsupported-flags --python-bin "${PYTHON_BIN}" 2>/dev/null || true)"
MAMBA_CACHE_MODE_OVR=""
if [[ ",${UNSUPPORTED_VLLM_FLAGS}," == *",--mamba-cache-mode,"* ]]; then
  MAMBA_CACHE_MODE_OVR="unsupported"
fi

for profile in "${LADDER[@]}"; do
  check_resource_guard || exit 4
  assert_port_free "${PORT}"
  VLLM_ARGS=()
  if ! build_vllm_args_for_profile VLLM_ARGS "${profile}" || [[ ${#VLLM_ARGS[@]} -eq 0 ]]; then
    echo "ERROR: failed to build vLLM command for profile '${profile}'" >&2
    exit 2
  fi
  WRAPPED_CMD=()
  if ! populate_array_nul WRAPPED_CMD "${HELPER_PY}" -B -m flashcua_rua.shm_isolation wrap --cache-root "${CACHE_ROOT}/shm_iso" --nul -- "${VLLM_ARGS[@]}" || [[ ${#WRAPPED_CMD[@]} -eq 0 ]]; then
    echo "ABORT: empty wrapped vLLM command from shm_isolation" >&2
    exit 3
  fi
  SHM_BEFORE_JSON="$(snapshot_dev_shm)"
  echo "[serve_fast_vllm] Launching profile=${profile} on ${HOST}:${PORT} (node=${NODE_HOST}, cluster=${CLUSTER_TAG}, tp=${TP_SIZE}, gpus=${CUDA_VISIBLE_DEVICES:-}, shm_iso=kernel)" | tee -a "${LOG_FILE}"
  if command -v setsid >/dev/null 2>&1; then
    setsid "${WRAPPED_CMD[@]}" >>"${LOG_FILE}" 2>&1 &
  else
    set -m
    "${WRAPPED_CMD[@]}" >>"${LOG_FILE}" 2>&1 &
    set +m
  fi
  ACTIVE_PID=$!
  ACTIVE_PGID="${ACTIVE_PID}"

  deadline=$(( $(date +%s) + STARTUP_TIMEOUT ))
  ready=0
  probe_host="${HOST}"
  if [[ "${probe_host}" == "0.0.0.0" || "${probe_host}" == "::" || -z "${probe_host}" ]]; then
    probe_host="127.0.0.1"
  fi
  while kill -0 "${ACTIVE_PID}" 2>/dev/null; do
    if PYTHONPATH="${REPO_ROOT}" "${HELPER_PY}" -B -m flashcua_rua.serving_profile probe-vllm-ready \
        --host "${probe_host}" --port "${PORT}" --expected-model "${SERVED_MODEL_NAME}" >/dev/null 2>&1; then
      if kill -0 "${ACTIVE_PID}" 2>/dev/null; then
        ready=1
        break
      fi
    fi
    if ! check_no_new_dev_shm_writes "${SHM_BEFORE_JSON}"; then
      terminate_active_server
      invalidate_serving_profile
      SHM_AFTER_STOP_CHECKED=1
      exit 3
    fi
    if ! check_resource_guard; then
      terminate_active_server
      invalidate_serving_profile
      SHM_AFTER_STOP_CHECKED=1
      exit 4
    fi
    if [[ $(date +%s) -ge ${deadline} ]]; then
      echo "[serve_fast_vllm] Timeout waiting for profile=${profile} after ${STARTUP_TIMEOUT}s" | tee -a "${LOG_FILE}"
      terminate_active_server
      break
    fi
    sleep "${SERVE_WATCH_INTERVAL_S}"
  done

  if [[ "${ready}" -eq 1 ]] && kill -0 "${ACTIVE_PID}" 2>/dev/null; then
    if ! check_no_new_dev_shm_writes "${SHM_BEFORE_JSON}"; then
      terminate_active_server
      invalidate_serving_profile
      SHM_AFTER_STOP_CHECKED=1
      exit 3
    fi
    start_provenance_sidecar "${ACTIVE_PID}" "${profile}"
    local_gpu_util="${GPU_MEM_UTIL:-${MEM_FRACTION_STATIC:-}}"
    write_args=(
      --out-path "${SERVING_PROFILE_OUT}"
      --profile "${profile}"
      --served-model "${SERVED_MODEL_NAME}"
      --model-path "${MODEL_PATH}"
      --listen-host "${HOST}"
      --node-host "${NODE_HOST}"
      --cluster "${CLUSTER_TAG}"
      --provenance-verified-by "${PROVENANCE_VERIFIED_BY}"
      --dlc-job-id "${DLC_JOB_ID_VAL}"
      --port "${PORT}"
      --provenance-port "${PROVENANCE_PORT}"
      --tp-size "${TP_SIZE}"
      --limit-mm-images "${LIMIT_MM_IMAGES}"
      --gpu-type "${VERIFIED_GPU_TYPE}"
      --gpu-uuids "${VERIFIED_GPU_UUIDS}"
      --disable-custom-all-reduce "${DISABLE_CUSTOM_ALL_REDUCE}"
      --scheduler-mount-proof "${SCHEDULER_MOUNT_PROOF}"
      --vllm-pid "${ACTIVE_PID}"
    )
    if [[ -n "${local_gpu_util}" ]]; then
      write_args+=(--gpu-memory-utilization "${local_gpu_util}")
    fi
    if [[ -n "${MAX_MODEL_LEN}" ]]; then
      write_args+=(--max-model-len "${MAX_MODEL_LEN}")
    fi
    if [[ -n "${MAX_NUM_SEQS}" ]]; then
      write_args+=(--max-num-seqs "${MAX_NUM_SEQS}")
    fi
    if [[ -n "${UNSUPPORTED_VLLM_FLAGS:-}" ]]; then
      write_args+=("--unsupported-vllm-flags=${UNSUPPORTED_VLLM_FLAGS}")
    fi
    if [[ -n "${MAMBA_CACHE_MODE_OVR:-}" ]]; then
      write_args+=(--mamba-cache-mode "${MAMBA_CACHE_MODE_OVR}")
    fi
    PYTHONPATH="${REPO_ROOT}" "${HELPER_PY}" -B -m flashcua_rua.serving_profile write-verified-profile \
      "${write_args[@]}"
    echo "[serve_fast_vllm] Ready with profile=${profile} (pid=${ACTIVE_PID}) wrote ${SERVING_PROFILE_OUT}" | tee -a "${LOG_FILE}"
    while kill -0 "${ACTIVE_PID}" 2>/dev/null; do
      if [[ -n "${PROVENANCE_PID}" ]] && ! kill -0 "${PROVENANCE_PID}" 2>/dev/null; then
        echo "ABORT: provenance sidecar (pid=${PROVENANCE_PID}) exited unexpectedly" | tee -a "${LOG_FILE}" >&2
        terminate_active_server
        invalidate_serving_profile
        SHM_AFTER_STOP_CHECKED=1
        exit 1
      fi
      if ! check_no_new_dev_shm_writes "${SHM_BEFORE_JSON}"; then
        terminate_active_server
        invalidate_serving_profile
        SHM_AFTER_STOP_CHECKED=1
        exit 3
      fi
      if ! check_resource_guard; then
        terminate_active_server
        invalidate_serving_profile
        SHM_AFTER_STOP_CHECKED=1
        exit 4
      fi
      sleep "${SERVE_WATCH_INTERVAL_S}"
    done
    server_rc=0
    wait "${ACTIVE_PID}" || server_rc=$?
    ACTIVE_PID=""
    # P1-07: Retain ACTIVE_PGID until all surviving server descendants are terminated and verified absent.
    terminate_active_server
    invalidate_serving_profile
    SHM_AFTER_STOP_CHECKED=1
    if ! check_no_new_dev_shm_writes "${SHM_BEFORE_JSON}"; then
      exit 3
    fi
    exit "${server_rc}"
  fi

  terminate_active_server
  invalidate_serving_profile
  echo "[serve_fast_vllm] Profile=${profile} failed during startup; trying next rung..." | tee -a "${LOG_FILE}"
done

echo "ERROR: all profiles in FALLBACK_LADDER failed (${LADDER[*]})" >&2
exit 1
