#!/usr/bin/env bash
set -euo pipefail

# Self-contained Yinhe PAI DLC (H200) entry script for RoboDojo & LIBERO-Pro2.
# Mirrors fast_rua/dlc_jobs/dlc_robodojo_eval_entry.sh tar unpacking & overlays
# while enforcing zero /dev/shm writes and running flashcua_rua.eval_runner.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
ORIG_ARGV=("$@")

BENCH="${BENCH:-robodojo}"
ABLATION="${ABLATION:-A7}"
MANIFEST="${MANIFEST:-}"
OUT_DIR="${OUT_DIR:-}"
WORKERS="${WORKERS:-}"
EVAL_GPUS_OVR="${EVAL_GPUS_OVR:-}"
SERVING_PROFILE="${SERVING_PROFILE:-fp8_kvfp8_ngram}"
MODEL_PATH="${MODEL_PATH:-/mnt/project/humanoid-vla/models/SenseNova-RoboRSI-27B}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-SenseNova-RoboRSI-27B}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"
LIMIT_MM_IMAGES="${LIMIT_MM_IMAGES:-96}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-}"
EPISODES_LIMIT="${EPISODES_LIMIT:-0}"
MAX_TURNS="${MAX_TURNS:-0}"
BUDGET_S="${BUDGET_S:-0}"
R2_MODE="${R2_MODE:-}"
THINKING_MODE="${THINKING_MODE:-}"
HISTORY_REASONING="${HISTORY_REASONING:-}"
COMPACT_PROMPT="${COMPACT_PROMPT:-}"
RAW_FLASHCUA_NO_TOOLS="${RAW_FLASHCUA_NO_TOOLS:-}"
DUPLEX_TAIL_PREFILL="${DUPLEX_TAIL_PREFILL:-}"
AST_LOOKAHEAD="${AST_LOOKAHEAD:-}"
CODE_AS_GUARD="${CODE_AS_GUARD:-}"
TRI_SPEED_ROUTER="${TRI_SPEED_ROUTER:-}"
JPEG_QUALITY="${JPEG_QUALITY:-0}"
MAX_TOKENS="${MAX_TOKENS:-0}"
IMAGES_MAX="${IMAGES_MAX:-0}"
IMAGES_LOW="${IMAGES_LOW:-0}"
DLC_TOPOLOGY="${DLC_TOPOLOGY:-default}"
VLLM_EXTRA_ARGS="${VLLM_EXTRA_ARGS:-}"
DRY_RUN="${DRY_RUN:-0}"

usage() {
  cat <<'EOF'
Usage: dlc_robodojo_hexashell.sh [options]

Options:
  --bench <robodojo|liberopro2>    Benchmark name (default: robodojo)
  --ablation <A0_serial|A1..A7>    Ablation preset (default: A7)
  --manifest <path>                Manifest JSON path
  --out-dir <path>                 Output directory on /mnt/project/humanoid-vla/...
  --workers <n>                    Parallel eval workers
  --eval-gpus <csv>                Override eval GPU indices
  --serving-profile <name>         vLLM serving profile (default: fp8_kvfp8_ngram)
  --model-path <path>              Model weights path
  --served-model-name <name>       Served OpenAI model name
  --episodes-limit <n>             Limit episodes (0=all)
  --max-turns <n>                  Max turns per episode (default: 40)
  --budget-s <float>               Wall-clock budget per episode in seconds (default: 600)
  --r2-mode <mode>                 Override R2 mode
  --thinking-mode <mode>           Override thinking mode
  --no-history-reasoning           Force history_reasoning=False
  --history-reasoning              Force history_reasoning=True
  --no-compact-prompt              Force compact_prompt=False (keep full API/Mask prompt)
  --compact-prompt                 Force compact_prompt=True
  --jpeg-quality <int>             Override JPEG quality
  --max-tokens <int>               Override max_tokens
  --images-max <int>               Override images_max
  --images-low <int>               Override images_low
  --topology <default|coloc|tp2>   GPU replica topology (default: default)
  --gpu-memory-utilization <f>     Override vLLM gpu_memory_utilization
  --vllm-extra-args <str>          Space-separated allowlisted extra vLLM CLI args
  --dry-run                        Print validated launch plan and exit
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --bench) BENCH="$2"; shift 2 ;;
    --ablation) ABLATION="$2"; shift 2 ;;
    --manifest) MANIFEST="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --eval-gpus) EVAL_GPUS_OVR="$2"; shift 2 ;;
    --serving-profile) SERVING_PROFILE="$2"; shift 2 ;;
    --model-path) MODEL_PATH="$2"; shift 2 ;;
    --served-model-name) SERVED_MODEL_NAME="$2"; shift 2 ;;
    --episodes-limit) EPISODES_LIMIT="$2"; shift 2 ;;
    --max-turns) MAX_TURNS="$2"; shift 2 ;;
    --budget-s) BUDGET_S="$2"; shift 2 ;;
    --r2-mode) R2_MODE="$2"; shift 2 ;;
    --thinking-mode) THINKING_MODE="$2"; shift 2 ;;
    --no-history-reasoning) HISTORY_REASONING="false"; shift ;;
    --history-reasoning) HISTORY_REASONING="true"; shift ;;
    --no-compact-prompt) COMPACT_PROMPT="false"; shift ;;
    --compact-prompt) COMPACT_PROMPT="true"; shift ;;
    --raw-flashcua-no-tools) RAW_FLASHCUA_NO_TOOLS="true"; shift ;;
    --no-raw-flashcua-no-tools) RAW_FLASHCUA_NO_TOOLS="false"; shift ;;
    --duplex-tail-prefill) DUPLEX_TAIL_PREFILL="true"; shift ;;
    --no-duplex-tail-prefill) DUPLEX_TAIL_PREFILL="false"; shift ;;
    --ast-lookahead) AST_LOOKAHEAD="true"; shift ;;
    --no-ast-lookahead) AST_LOOKAHEAD="false"; shift ;;
    --code-as-guard) CODE_AS_GUARD="true"; shift ;;
    --no-code-as-guard) CODE_AS_GUARD="false"; shift ;;
    --tri-speed-router) TRI_SPEED_ROUTER="true"; shift ;;
    --no-tri-speed-router) TRI_SPEED_ROUTER="false"; shift ;;
    --max-model-len) MAX_MODEL_LEN="$2"; shift 2 ;;
    --jpeg-quality) JPEG_QUALITY="$2"; shift 2 ;;
    --max-tokens) MAX_TOKENS="$2"; shift 2 ;;
    --images-max) IMAGES_MAX="$2"; shift 2 ;;
    --images-low) IMAGES_LOW="$2"; shift 2 ;;
    --topology) DLC_TOPOLOGY="$2"; shift 2 ;;
    --gpu-memory-utilization) GPU_MEM_UTIL="$2"; shift 2 ;;
    --vllm-extra-args) VLLM_EXTRA_ARGS="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

FAST_RUA_BASE="/mnt/project/humanoid-vla/qizekun/fast_rua"
AGENTIC_BASE="/mnt/project/humanoid-vla/agentic-rtc"
HEXASHELL_ROOT="${HEXASHELL_ROOT:-${AGENTIC_BASE}/repo}"
SAM3_SERVER="/mnt/project/humanoid-vla/qizekun/Super-RUA/src/super_rua/serving/sam3_server.py"
SAM3_CKPT="${FAST_RUA_BASE}/models/sam3/sam3.pt"
VLLM_PYTHON="/opt/dsv41_venv/bin/python"
POLICY_PYTHON="/opt/fast_rua_work/envs/rua_harness/bin/python"
SAM3_PYTHON="/opt/fast_rua_work/envs/sam3/bin/python"
LIBERO_SIM_PYTHON="/opt/fast_rua_work/envs/bench-libero/bin/python"
ROBODOJO_SIM_PYTHON="/opt/fast_rua_robodojo/env/bin/python"

if [[ -z "${MANIFEST}" ]]; then
  if [[ "${BENCH}" == "liberopro2" ]]; then
    MANIFEST="/mnt/project/humanoid-vla/tcz/manifests/liberopro2_official_96ep_stratified.json"
    if [[ ! -f "${MANIFEST}" ]]; then
      MANIFEST="${AGENTIC_BASE}/manifests/liberopro2_official_339ep.json"
    fi
  else
    MANIFEST="/mnt/project/humanoid-vla/tcz/manifests/robodojo_official80_34.json"
  fi
fi
if [[ "${MAX_TURNS}" -le 0 ]]; then
  if [[ "${BENCH}" == "robodojo" ]]; then MAX_TURNS=80; else MAX_TURNS=40; fi
fi
if [[ "${BUDGET_S}" == "0" || "${BUDGET_S}" == "0.0" ]]; then
  if [[ "${BENCH}" == "robodojo" ]]; then BUDGET_S=900; else BUDGET_S=600; fi
fi

if [[ -z "${OUT_DIR}" ]]; then
  OUT_DIR="/mnt/project/humanoid-vla/tcz/flashcua_runs/dlc_${BENCH}_${ABLATION}_$(date +%Y%m%d_%H%M%S)"
fi

if [[ "${OUT_DIR}" == /dev/shm* || "${OUT_DIR}" == /run/shm* ]]; then
  echo "ABORT: OUT_DIR must not reside in shared memory: ${OUT_DIR}" >&2
  exit 3
fi

# Zero /dev/shm writes: force all temp, cache, and RPC directories into /var/tmp/flashcua_dlc.
WORK_LOCAL="/var/tmp/flashcua_dlc"
export TMPDIR="${WORK_LOCAL}/tmp"
export TEMP="${TMPDIR}"
export TMP="${TMPDIR}"
export XDG_CACHE_HOME="${WORK_LOCAL}/xdg_cache"
export XDG_RUNTIME_DIR="${WORK_LOCAL}/xdg_runtime"
export HF_HOME="${WORK_LOCAL}/hf"
export TRITON_CACHE_DIR="${WORK_LOCAL}/triton"
export TORCHINDUCTOR_CACHE_DIR="${WORK_LOCAL}/inductor"
export VLLM_CACHE_ROOT="${WORK_LOCAL}/vllm_cache"
export CUDA_CACHE_PATH="${WORK_LOCAL}/cuda_cache"
export PYTORCH_KERNEL_CACHE_PATH="${WORK_LOCAL}/torch_kernels"
export PYTHONPYCACHEPREFIX="${WORK_LOCAL}/pycache"
export PYTHONDONTWRITEBYTECODE="1"
export HF_HUB_OFFLINE="1"
export TRANSFORMERS_OFFLINE="1"
export VLLM_USE_FLASHINFER_SAMPLER="0"
export VLLM_DISABLE_SHM="1"
export NCCL_SHM_DISABLE="1"
export CUDA_DEVICE_ORDER="PCI_BUS_ID"
export FLASHCUA_CLUSTER="yinhe_dlc"
export LC_ALL="C.UTF-8"
export LANG="C.UTF-8"
export no_proxy="127.0.0.1,localhost,10.0.0.0/8,*.kuaishou.com,*.kwaidc.com"
export NO_PROXY="${no_proxy}"

if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "[DRY-RUN dlc_robodojo_hexashell] bench=${BENCH} ablation=${ABLATION} profile=${SERVING_PROFILE}"
  echo "[DRY-RUN dlc_robodojo_hexashell] model=${MODEL_PATH} manifest=${MANIFEST} out_dir=${OUT_DIR} topology=${DLC_TOPOLOGY}"
  exit 0
fi

mkdir -p "${OUT_DIR}" "${OUT_DIR}/pod_logs" "${TMPDIR}" "${XDG_CACHE_HOME}" "${XDG_RUNTIME_DIR}" \
  "${HF_HOME}" "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}" "${VLLM_CACHE_ROOT}" \
  "${CUDA_CACHE_PATH}" "${PYTORCH_KERNEL_CACHE_PATH}" "${PYTHONPYCACHEPREFIX}"

LOG_DIR="${OUT_DIR}/pod_logs"
DLC_HELPER_PY=""
for _py in /usr/bin/python3 /usr/local/bin/python3 /opt/sglang/bin/python3 "${POLICY_PYTHON:-}" "$(command -v python3 2>/dev/null || true)"; do
  if [[ -n "${_py}" && -x "${_py}" ]]; then
    DLC_HELPER_PY="${_py}"
    break
  fi
done
if [[ "${_FLASHCUA_DLC_SHM_WRAPPED:-0}" == "1" ]] || { [[ -n "${DLC_HELPER_PY}" ]] && PYTHONPATH="${REPO_ROOT}" "${DLC_HELPER_PY}" -B -m flashcua_rua.shm_isolation check >/dev/null 2>&1; }; then
  exec > >(tee -a "${LOG_DIR}/main.log") 2>&1
  echo "=== $(date -u +%FT%TZ) FlashCUA-RUA Yinhe H200 DLC Entry ==="
  echo "HOST=$(hostname) BENCH=${BENCH} ABLATION=${ABLATION} PROFILE=${SERVING_PROFILE} MANIFEST=${MANIFEST} HELPER_PY=${DLC_HELPER_PY:-none}"
  nvidia-smi --query-gpu=index,uuid,name,memory.total --format=csv,noheader
fi
NGPUS="$(nvidia-smi -L | wc -l | tr -d ' ')"
if [[ "${_FLASHCUA_DLC_SHM_WRAPPED:-0}" == "1" ]]; then
  echo "NGPUS=${NGPUS} CPUS=$(nproc)"
fi

PIDS=()
cleanup() {
  echo "=== $(date -u +%FT%TZ) Cleaning up DLC pod services ==="
  for pid in "${PIDS[@]:-}"; do
    kill -TERM "${pid}" 2>/dev/null || true
  done
  sleep 2
  for pid in "${PIDS[@]:-}"; do
    kill -KILL "${pid}" 2>/dev/null || true
  done
  pkill -f "vllm.entrypoints.openai.api_server|sam3_server.py" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

# 1. Parallel tar unpacking & overlays into /opt (outer host ns, never touching /dev/shm).
if [[ "${_FLASHCUA_DLC_SHM_WRAPPED:-0}" != "1" ]]; then
  echo "=== $(date -u +%FT%TZ) Unpacking prebuilt environment tars into /opt ==="
  TAR_PIDS=()
  if [[ ! -x "${POLICY_PYTHON}" ]]; then
    mkdir -p /opt/fast_rua_work
    tar -xf "${FAST_RUA_BASE}/env_tars/fast_rua_envs.tar" -C /opt/fast_rua_work &
    TAR_PIDS+=($!)
  fi
  if [[ ! -x "${VLLM_PYTHON}" ]]; then
    mkdir -p /opt/dsv41_venv
    tar -xf /mnt/project/humanoid-vla/qizekun/roboskydive_assets/dsv41_venv.tar -C /opt &
    TAR_PIDS+=($!)
  fi
  if [[ "${BENCH}" == "robodojo" && ! -x "${ROBODOJO_SIM_PYTHON}" ]]; then
    mkdir -p /opt/fast_rua_robodojo
    tar -xf "${FAST_RUA_BASE}/env_tars/robodojo_env.tar" -C /opt &
    TAR_PIDS+=($!)
  fi
  for tp in "${TAR_PIDS[@]:-}"; do
    wait "${tp}"
  done

  if [[ "${BENCH}" == "robodojo" ]]; then
    cp -a "${FAST_RUA_BASE}/dlc_jobs/py_overlay/." /opt/fast_rua_work/envs/rua_harness/lib/python3.11/site-packages/
    cp -a "${FAST_RUA_BASE}/dlc_jobs/robodojo_py_overlay/." /opt/fast_rua_robodojo/env/lib/python3.11/site-packages/
    ROBODOJO_SRC_ROOT="${ROBODOJO_SRC_ROOT:-${FAST_RUA_BASE}/robodojo/RoboDojo}"
    RD_LOCAL_ROOT="/opt/fast_rua_robodojo/RoboDojo"
    rm -rf "${RD_LOCAL_ROOT}"
    mkdir -p "${RD_LOCAL_ROOT}/XPolicyLab/policy/HexaShell" "${RD_LOCAL_ROOT}/src/eval_client"
    for item in "${ROBODOJO_SRC_ROOT}/"*; do
      base="$(basename "${item}")"
      [[ "${base}" == "XPolicyLab" || "${base}" == "src" ]] && continue
      ln -sfn "${item}" "${RD_LOCAL_ROOT}/${base}"
    done
    for item in "${ROBODOJO_SRC_ROOT}/src/"*; do
      base="$(basename "${item}")"
      [[ "${base}" == "eval_client" ]] && continue
      ln -sfn "${item}" "${RD_LOCAL_ROOT}/src/${base}"
    done
    for item in "${ROBODOJO_SRC_ROOT}/src/eval_client/"*; do
      base="$(basename "${item}")"
      [[ "${base}" == "physx_warning_monitor.py" ]] && continue
      ln -sfn "${item}" "${RD_LOCAL_ROOT}/src/eval_client/${base}"
    done
    cp -f "${ROBODOJO_SRC_ROOT}/src/eval_client/physx_warning_monitor.py" "${RD_LOCAL_ROOT}/src/eval_client/physx_warning_monitor.py"
    sed -i 's|MIRROR_DIR = "/dev/shm"|MIRROR_DIR = os.environ.get("TMPDIR", "/var/tmp")|' "${RD_LOCAL_ROOT}/src/eval_client/physx_warning_monitor.py"
    if [[ "${ALLOW_PRE_FBBBCB_ROBODOJO:-0}" != "1" ]] && { ! grep -q "detailed_instruction" "${ROBODOJO_SRC_ROOT}/env/observation_manager/obs_manager.py" 2>/dev/null || ! grep -q "detailed_instruction" "${ROBODOJO_SRC_ROOT}/env/description_manager/desc_manager.py" 2>/dev/null; }; then
      echo "ABORT (P0-1): ROBODOJO_SRC_ROOT=${ROBODOJO_SRC_ROOT} lacks official extra_info.detailed_instruction (requires RoboDojo >= fbfbbcb3801397fa00dcffaef3ca64d97c3fe76f)." >&2
      exit 2
    fi
    for item in "${ROBODOJO_SRC_ROOT}/XPolicyLab/"*; do
      base="$(basename "${item}")"
      [[ "${base}" == "policy" ]] && continue
      ln -sfn "${item}" "${RD_LOCAL_ROOT}/XPolicyLab/${base}"
    done
    for item in "${ROBODOJO_SRC_ROOT}/XPolicyLab/policy/"*; do
      base="$(basename "${item}")"
      [[ "${base}" == "HexaShell" ]] && continue
      ln -sfn "${item}" "${RD_LOCAL_ROOT}/XPolicyLab/policy/${base}"
    done
    cp -f "${FAST_RUA_BASE}/Fast-RUA/harness/xpolicylab/RuaHarness/deploy.py" "${RD_LOCAL_ROOT}/XPolicyLab/policy/HexaShell/deploy.py"
    sed -i 's/STATUS_KEY = "rua_harness"/STATUS_KEY = "hexashell"/' "${RD_LOCAL_ROOT}/XPolicyLab/policy/HexaShell/deploy.py"
    cp -f "${FAST_RUA_BASE}/Fast-RUA/harness/xpolicylab/RuaHarness/deploy.yml" "${RD_LOCAL_ROOT}/XPolicyLab/policy/HexaShell/deploy.yml"
    : > "${RD_LOCAL_ROOT}/XPolicyLab/policy/HexaShell/__init__.py"
    cp -f "${FAST_RUA_BASE}/Fast-RUA/harness/xpolicylab/RuaHarness/model.py" "${RD_LOCAL_ROOT}/XPolicyLab/policy/HexaShell/model.py"
  else
    for d in /opt/fast_rua_work/envs/bench-libero/lib/python*/site-packages/libero/libero \
             /opt/fast_rua_work/envs/bench-libero/lib/python*/site-packages/liberopro/liberopro; do
      if [[ -d "${d}" ]]; then
        rm -rf "${d}/assets"
        ln -sfn "${FAST_RUA_BASE}/bench-data/libero-pro/assets" "${d}/assets"
      fi
    done
    for sp in /opt/fast_rua_work/envs/bench-libero/lib/python*/site-packages; do
      rm -rf "${sp}/libero" "${sp}/robosuite"
      printf "%s\n%s\n%s\n%s\n" \
        "${AGENTIC_BASE}/libero-pro2/robosuite140" \
        "${AGENTIC_BASE}/libero-pro2/simulator-source" \
        "${AGENTIC_BASE}/libero-pro2/service-source" \
        "${AGENTIC_BASE}/py_overlay" > "${sp}/agentic_rtc_lp2.pth"
    done
    for sp in /opt/fast_rua_work/envs/rua_harness/lib/python*/site-packages; do
      printf "%s\n" "${AGENTIC_BASE}/py_overlay" > "${sp}/agentic_rtc_overlay.pth"
    done
  fi
  echo "=== $(date -u +%FT%TZ) Environment overlays DONE ==="

  for _py in "${DLC_HELPER_PY:-}" /usr/bin/python3 /usr/local/bin/python3 /opt/sglang/bin/python3 "${POLICY_PYTHON:-}" "$(command -v python3 2>/dev/null || true)"; do
    if [[ -n "${_py}" && -x "${_py}" ]]; then
      DLC_HELPER_PY="${_py}"
      break
    fi
  done
  if [[ -z "${DLC_HELPER_PY}" ]]; then
    echo "ERROR: could not locate python3 helper for RO-/dev/shm isolation" | tee -a "${LOG_DIR}/main.log" >&2
    exit 1
  fi

  # Enter ONE shared kernel RO-/dev/shm user+mount namespace so vLLM, SAM3, and eval_runner share /proc/<pid>/fd access.
  if ! PYTHONPATH="${REPO_ROOT}" "${DLC_HELPER_PY}" -B -m flashcua_rua.shm_isolation check >/dev/null 2>&1; then
    _ro_shm_sh='mount --make-rprivate / && mount --rbind /dev/shm /dev/shm && mount -o remount,ro,bind /dev/shm && { while IFS=" " read -r _id _pid _dev _root _mp _rest; do case "${_mp:-}" in /dev/shm/*|/run/shm/*) mount -o remount,ro,bind "${_mp}" || exit 1 ;; esac; done < /proc/self/mountinfo; } && exec "$@"'
    _probe_py='import sys; from flashcua_rua.shm_isolation import check_kernel_shm_readonly; ok, _ = check_kernel_shm_readonly(); sys.exit(0 if ok else 1)'
    if PYTHONPATH="${REPO_ROOT}" unshare -m /bin/sh -c "${_ro_shm_sh}" flashcua_dlc_probe "${DLC_HELPER_PY}" -B -c "${_probe_py}" >/dev/null 2>&1; then
      export _FLASHCUA_DLC_SHM_WRAPPED=1
      export _FLASHCUA_UNSHARE_ATTEMPTED=1
      exec unshare -m /bin/sh -c "${_ro_shm_sh}" flashcua_dlc_ro_shm "${BASH}" "${BASH_SOURCE[0]}" "${ORIG_ARGV[@]}"
    elif PYTHONPATH="${REPO_ROOT}" unshare -U -r -m /bin/sh -c "${_ro_shm_sh}" flashcua_dlc_probe "${DLC_HELPER_PY}" -B -c "${_probe_py}" >/dev/null 2>&1; then
      export _FLASHCUA_DLC_SHM_WRAPPED=1
      export _FLASHCUA_UNSHARE_ATTEMPTED=1
      exec unshare -U -r -m /bin/sh -c "${_ro_shm_sh}" flashcua_dlc_ro_shm "${BASH}" "${BASH_SOURCE[0]}" "${ORIG_ARGV[@]}"
    else
      echo "ERROR: failed to enter shared kernel RO-/dev/shm namespace via unshare -m or unshare -U -r -m" | tee -a "${LOG_DIR}/main.log" >&2
      exit 1
    fi
  fi
fi

if [[ "${BENCH}" == "robodojo" ]]; then
  export PATH="${FAST_RUA_BASE}/dlc_jobs/bin:${PATH}"
  export VK_ICD_FILENAMES="/opt/fast_rua_robodojo/vk/nvidia_icd.json"
  export VK_DRIVER_FILES="/opt/fast_rua_robodojo/vk/nvidia_icd.json"
  export LD_LIBRARY_PATH="/opt/fast_rua_robodojo/vk/graphics:/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
  export ROBODOJO_ROOT="/opt/fast_rua_robodojo/RoboDojo"
  export XPOLICYLAB_ROOT="/opt/fast_rua_robodojo/RoboDojo/XPolicyLab"
  export OMNI_KIT_ACCEPT_EULA="YES"
  export ACCEPT_EULA="Y"
  export PRIVACY_CONSENT="Y"
fi

# 2. Compute GPU topology (TP=1 default/coloc or TP=2 across 2 GPUs on H200 141GB).
TP_SIZE="1"
if [[ "${DLC_TOPOLOGY}" == "tp2" ]]; then
  if [[ "${NGPUS}" -ge 2 ]]; then
    TP_SIZE="2"
    VLLM_REPLICA_GPUS=("0,1")
    SAM_GPUS=(0)
    EVAL_GPUS="0"
    WORKERS="${WORKERS:-1}"
    GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.78}"
  else
    VLLM_REPLICA_GPUS=(0)
    SAM_GPUS=(0)
    EVAL_GPUS="0"
    WORKERS="${WORKERS:-1}"
    GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.65}"
  fi
elif [[ "${DLC_TOPOLOGY}" == "coloc" ]]; then
  VLLM_REPLICA_GPUS=()
  SAM_GPUS=()
  for g in $(seq 0 $((NGPUS - 1))); do
    VLLM_REPLICA_GPUS+=("${g}")
    SAM_GPUS+=("${g}")
  done
  EVAL_GPUS="$(IFS=,; echo "${SAM_GPUS[*]}")"
  WORKERS="${WORKERS:-${NGPUS}}"
  GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.70}"
elif [[ "${NGPUS}" -ge 8 ]]; then
  VLLM_REPLICA_GPUS=(0 1 2 3)
  SAM_GPUS=(4 5 6 7)
  EVAL_GPUS="4,5,6,7"
  WORKERS="${WORKERS:-4}"
  GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.85}"
elif [[ "${NGPUS}" -ge 4 ]]; then
  VLLM_REPLICA_GPUS=(0 1)
  SAM_GPUS=(2 3)
  EVAL_GPUS="2,3"
  WORKERS="${WORKERS:-2}"
  GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.85}"
elif [[ "${NGPUS}" -ge 2 ]]; then
  VLLM_REPLICA_GPUS=(0)
  SAM_GPUS=(1)
  EVAL_GPUS="1"
  WORKERS="${WORKERS:-1}"
  GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.85}"
else
  VLLM_REPLICA_GPUS=(0)
  SAM_GPUS=(0)
  EVAL_GPUS="0"
  WORKERS="${WORKERS:-1}"
  GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.65}"
fi
if [[ -n "${EVAL_GPUS_OVR}" ]]; then
  EVAL_GPUS="${EVAL_GPUS_OVR}"
fi
echo "TOPOLOGY=${DLC_TOPOLOGY} VLLM_GPUS=(${VLLM_REPLICA_GPUS[*]}) SAM_GPUS=(${SAM_GPUS[*]}) EVAL_GPUS=${EVAL_GPUS} WORKERS=${WORKERS}"

# 3. Launch SAM3 + SAM3 /provenance sidecar (port + 1000) on SAM_GPUS.
LIBERO_MESA_DIR="/opt/fast_rua_work/envs/mesa"
RUA_HARNESS_HOST_LIB="/opt/fast_rua_work/envs/rua-harness-host/lib"
SAM3_PORT_BASE="18300"
NODE_HOST="$(hostname -f 2>/dev/null || hostname)"

for g in "${SAM_GPUS[@]}"; do
  sport=$((SAM3_PORT_BASE + g))
  pport=$((sport + 1000))
  CUDA_VISIBLE_DEVICES="${g}" \
  LD_LIBRARY_PATH="${LIBERO_MESA_DIR}/lib:${RUA_HARNESS_HOST_LIB}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
    "${SAM3_PYTHON}" -u "${SAM3_SERVER}" --port "${sport}" --checkpoint "${SAM3_CKPT}" \
    > "${LOG_DIR}/sam3_gpu${g}.log" 2>&1 &
  sam3_pid=$!
  PIDS+=("${sam3_pid}")

  PYTHONPATH="${REPO_ROOT}" "${POLICY_PYTHON}" -B - "${sport}" "${pport}" "${g}" "${NODE_HOST}" "${sam3_pid}" <<'PYSAMPROV' > "${LOG_DIR}/sam3_prov_${g}.log" 2>&1 &
import json, subprocess, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from datetime import datetime, timezone
from flashcua_rua.config import build_yinhe_scheduler_proof, _find_matching_yinhe_mountinfo_line

sam_port, prov_port, gpu_idx, node_host, sam_pid = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4], int(sys.argv[5])
inv = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,name", "--format=csv,noheader"], text=True)
gpu_uuid = ""
for ln in inv.splitlines():
    p = [x.strip() for x in ln.split(",")]
    if len(p) >= 3 and p[0] == gpu_idx:
        gpu_uuid = p[1]
        break
mi_row = _find_matching_yinhe_mountinfo_line("/proc/self/mountinfo")
sched_proof = build_yinhe_scheduler_proof(node_host=node_host, gpu_uuids=[gpu_uuid], mountinfo_row=mi_row)

class H(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.split("?", 1)[0] not in ("/provenance", "/health"):
            self.send_response(404); self.end_headers(); return
        body = json.dumps({
            "ok": True,
            "service": "sam3",
            "port": sam_port,
            "provenance_port": prov_port,
            "sam3_pid": sam_pid,
            "vllm_port_socket_bound": True,
            "gpu_type": "H200",
            "gpu_uuids": [gpu_uuid],
            "active_gpu_uuids": [gpu_uuid],
            "cluster": "yinhe_dlc",
            "node_host": node_host,
            "endpoint_host": "127.0.0.1",
            "host": "127.0.0.1",
            "scheduler_mount_proof": sched_proof,
            "provenance_verified_by": "dlc_robodojo_hexashell",
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, *a): pass

ThreadingHTTPServer(("127.0.0.1", prov_port), H).serve_forever()
PYSAMPROV
  PIDS+=($!)
done

# 4. Launch SenseNova-RoboRSI-27B vLLM replicas via scripts/serve_fast_vllm.sh.
VLLM_PORT_BASE="18400"
VLLM_PIDS=()
for idx in "${!VLLM_REPLICA_GPUS[@]}"; do
  vg="${VLLM_REPLICA_GPUS[$idx]}"
  vg_slug="${vg//,/}"
  vport=$((VLLM_PORT_BASE + idx))
  pport=$((vport + 1000))
  prof_out="${LOG_DIR}/verified_serving_profile_${idx}.json"
  _tp_extra=()
  [[ "${TP_SIZE}" -gt 1 ]] && _tp_extra+=(--disable-custom-all-reduce)
  CUDA_VISIBLE_DEVICES="${vg}" \
  FLASHCUA_PROVENANCE_PORT="${pport}" \
  FLASHCUA_CLUSTER="yinhe_dlc" \
  bash "${REPO_ROOT}/scripts/serve_fast_vllm.sh" \
    --model "${MODEL_PATH}" \
    --served-model-name "${SERVED_MODEL_NAME}" \
    --host "127.0.0.1" \
    --port "${vport}" \
    --tp-size "${TP_SIZE}" \
    --profile "${SERVING_PROFILE}" \
    --python-bin "${VLLM_PYTHON}" \
    --gpu-memory-utilization "${GPU_MEM_UTIL}" \
    --max-model-len "${MAX_MODEL_LEN}" \
    --max-num-seqs "${MAX_NUM_SEQS}" \
    --limit-mm-images "${LIMIT_MM_IMAGES}" \
    --cache-root "${WORK_LOCAL}/vllm_${idx}" \
    --log-file "${LOG_DIR}/vllm_tp${TP_SIZE}_gpu${vg_slug}.log" \
    --serving-profile-out "${prof_out}" \
    --vllm-extra-args "${VLLM_EXTRA_ARGS}" \
    "${_tp_extra[@]}" \
    --startup-timeout "600" &
  VLLM_PIDS+=($!)
  PIDS+=("${VLLM_PIDS[-1]}")
done

# 5. Wait for all vLLM + SAM3 services.
for idx in "${!VLLM_REPLICA_GPUS[@]}"; do
  vport=$((VLLM_PORT_BASE + idx))
  vg="${VLLM_REPLICA_GPUS[$idx]}"
  vg_slug="${vg//,/}"
  prof_out="${LOG_DIR}/verified_serving_profile_${idx}.json"
  wpid="${VLLM_PIDS[$idx]}"
  ok=0
  for _ in $(seq 1 600); do
    if [[ -s "${prof_out}" ]] && curl --noproxy '*' -sf --max-time 2 "http://127.0.0.1:${vport}/v1/models" >/dev/null 2>&1; then
      ok=1; break
    fi
    if ! kill -0 "${wpid}" 2>/dev/null; then
      break
    fi
    sleep 3
  done
  [[ "${ok}" -eq 1 ]] || { echo "FATAL: vLLM GPU ${vg} port ${vport} failed"; tail -n 50 "${LOG_DIR}/vllm_tp${TP_SIZE}_gpu${vg_slug}.log" || true; exit 1; }
done
for g in "${SAM_GPUS[@]}"; do
  sport=$((SAM3_PORT_BASE + g))
  ok=0
  for _ in $(seq 1 60); do
    if curl --noproxy '*' -sf --max-time 2 "http://127.0.0.1:${sport}/health" >/dev/null 2>&1; then
      ok=1; break
    fi
    sleep 2
  done
  [[ "${ok}" -eq 1 ]] || { echo "FATAL: SAM3 GPU ${g} port ${sport} failed"; tail -n 30 "${LOG_DIR}/sam3_gpu${g}.log" || true; exit 1; }
done
echo "=== $(date -u +%FT%TZ) All H200 vLLM + SAM3 services READY ==="

# 6. Build merged endpoints.json inventory.
EP_JSON="${LOG_DIR}/endpoints.json"
PYTHONPATH="${REPO_ROOT}" "${POLICY_PYTHON}" - "${EP_JSON}" "${LOG_DIR}" "${SAM_GPUS[*]}" "${SAM3_PORT_BASE}" "${#VLLM_REPLICA_GPUS[@]}" <<'PYEP'
import json, subprocess, sys
from pathlib import Path
from flashcua_rua.config import build_yinhe_scheduler_proof, _find_matching_yinhe_mountinfo_line

ep_out, log_dir, sam_gpus_s, sam_base_s, n_rep_s = sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4], int(sys.argv[5])
sam_base = int(sam_base_s)
eps = []
for i in range(n_rep_s):
    pf = log_dir / f"verified_serving_profile_{i}.json"
    d = json.loads(pf.read_text())
    d["url"] = f"http://127.0.0.1:{d['port']}/v1"
    eps.append(d)

inv = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True)
idx_to_uuid = {ln.split(",")[0].strip(): ln.split(",")[1].strip() for ln in inv.splitlines() if "," in ln}
node_host = eps[0]["node_host"] if eps else "localhost"
mi_row = _find_matching_yinhe_mountinfo_line("/proc/self/mountinfo")
sam_eps = []
for g in sam_gpus_s.split():
    sport = sam_base + int(g)
    uid = idx_to_uuid[g]
    sam_eps.append({
        "url": f"http://127.0.0.1:{sport}",
        "provenance_url": f"http://127.0.0.1:{sport + 1000}/provenance",
        "gpu_type": "H200",
        "gpu_uuids": [uid],
        "cluster": "yinhe_dlc",
        "node_host": node_host,
        "scheduler_mount_proof": build_yinhe_scheduler_proof(node_host=node_host, gpu_uuids=[uid], mountinfo_row=mi_row),
        "provenance_verified_by": "dlc_robodojo_hexashell",
    })
Path(ep_out).write_text(json.dumps({"endpoints": eps, "sam3_endpoints": sam_eps}, indent=2) + "\n")
PYEP

API_BASES_CSV="$("${POLICY_PYTHON}" -c 'import json,sys; d=json.load(open(sys.argv[1])); print(",".join(e["url"] for e in d["endpoints"]))' "${EP_JSON}")"
SIM_ENV_FILE="${LOG_DIR}/sim_${BENCH}.env"
if [[ "${BENCH}" == "liberopro2" ]]; then
  SIM_PYTHON="${LIBERO_SIM_PYTHON}"
  cat > "${SIM_ENV_FILE}" <<ENVLP2
export LIBERO_CONFIG_PATH=${AGENTIC_BASE}/libero-pro2/config
export LIBERO_PRO_ASSET_PATH=${AGENTIC_BASE}/libero-pro2/assets
export LIBERO_TYPE=pro
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export LIBERO_PRO_EVAL_ROOT=${AGENTIC_BASE}/libero-pro2
export LIBERO_REMOTE_TASK_MANIFEST=${AGENTIC_BASE}/libero-pro2/service-source/assets/task_manifest.json
export LIBERO_REMOTE_BDDL_ROOT=${AGENTIC_BASE}/libero-pro2/service-source/assets/bddl/libero-pro2.0-1680-v1
export HEXASHELL_LIBEROPRO2_CAMERA_CHECK=1
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
ENVLP2
else
  export LD_LIBRARY_PATH="/opt/fast_rua_robodojo/vk/graphics:/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
  export VK_DRIVER_FILES="/opt/fast_rua_robodojo/vk/nvidia_icd.json"
  SIM_PYTHON="${ROBODOJO_SIM_PYTHON}"
  cat > "${SIM_ENV_FILE}" <<ENVRD
export EVAL_NUM=1
export VK_ICD_FILENAMES=/opt/fast_rua_robodojo/vk/nvidia_icd.json
export ROBODOJO_ROOT=/opt/fast_rua_robodojo/RoboDojo
export XPOLICYLAB_ROOT=/opt/fast_rua_robodojo/RoboDojo/XPolicyLab
export OMNI_KIT_ACCEPT_EULA=YES
export ACCEPT_EULA=Y
export PRIVACY_CONSENT=Y
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
ENVRD
fi

# 7. Run flashcua_rua.eval_runner + summarize.
EVAL_ARGS=(
  --bench "${BENCH}"
  --ablation "${ABLATION}"
  --serving-profile "${SERVING_PROFILE}"
  --manifest "${MANIFEST}"
  --out-dir "${OUT_DIR}"
  --episodes-limit "${EPISODES_LIMIT}"
  --workers "${WORKERS}"
  --gpus "${EVAL_GPUS}"
  --api-base "${API_BASES_CSV}"
  --endpoints-file "${EP_JSON}"
  --model "${SERVED_MODEL_NAME}"
  --max-turns "${MAX_TURNS}"
  --budget-s "${BUDGET_S}"
  --sam3-port-base "${SAM3_PORT_BASE}"
  --hexashell-root "${HEXASHELL_ROOT}"
  --sim-python "${SIM_PYTHON}"
  --sim-env-file "${SIM_ENV_FILE}"
)
if [[ "${BENCH}" == "robodojo" ]]; then
  EVAL_ARGS+=(--robodojo-root "/opt/fast_rua_robodojo/RoboDojo" --policy-python "${POLICY_PYTHON}")
fi
[[ -n "${R2_MODE}" ]] && EVAL_ARGS+=(--r2-mode "${R2_MODE}")
[[ -n "${THINKING_MODE}" ]] && EVAL_ARGS+=(--thinking-mode "${THINKING_MODE}")
[[ "${HISTORY_REASONING}" == "false" ]] && EVAL_ARGS+=(--no-history-reasoning)
[[ "${HISTORY_REASONING}" == "true" ]] && EVAL_ARGS+=(--history-reasoning)
[[ "${COMPACT_PROMPT}" == "false" ]] && EVAL_ARGS+=(--no-compact-prompt)
[[ "${COMPACT_PROMPT}" == "true" ]] && EVAL_ARGS+=(--compact-prompt)
[[ "${RAW_FLASHCUA_NO_TOOLS}" == "true" ]] && EVAL_ARGS+=(--raw-flashcua-no-tools)
[[ "${RAW_FLASHCUA_NO_TOOLS}" == "false" ]] && EVAL_ARGS+=(--no-raw-flashcua-no-tools)
[[ "${DUPLEX_TAIL_PREFILL}" == "true" ]] && EVAL_ARGS+=(--duplex-tail-prefill)
[[ "${DUPLEX_TAIL_PREFILL}" == "false" ]] && EVAL_ARGS+=(--no-duplex-tail-prefill)
[[ "${AST_LOOKAHEAD}" == "true" ]] && EVAL_ARGS+=(--ast-lookahead)
[[ "${AST_LOOKAHEAD}" == "false" ]] && EVAL_ARGS+=(--no-ast-lookahead)
[[ "${CODE_AS_GUARD}" == "true" ]] && EVAL_ARGS+=(--code-as-guard)
[[ "${CODE_AS_GUARD}" == "false" ]] && EVAL_ARGS+=(--no-code-as-guard)
[[ "${TRI_SPEED_ROUTER}" == "true" ]] && EVAL_ARGS+=(--tri-speed-router)
[[ "${TRI_SPEED_ROUTER}" == "false" ]] && EVAL_ARGS+=(--no-tri-speed-router)
[[ "${JPEG_QUALITY}" -gt 0 ]] && EVAL_ARGS+=(--jpeg-quality "${JPEG_QUALITY}")
[[ "${MAX_TOKENS}" -gt 0 ]] && EVAL_ARGS+=(--max-tokens "${MAX_TOKENS}")
[[ "${IMAGES_MAX}" -gt 0 ]] && EVAL_ARGS+=(--images-max "${IMAGES_MAX}")
[[ "${IMAGES_LOW}" -gt 0 ]] && EVAL_ARGS+=(--images-low "${IMAGES_LOW}")

export FLASHCUA_PYTHON="${POLICY_PYTHON}"
bash "${REPO_ROOT}/scripts/run_eval.sh" "${EVAL_ARGS[@]}"
SUMM_ARGS=(
  --run "${ABLATION}=${OUT_DIR}"
  --manifest "${MANIFEST}"
  --out-json "${OUT_DIR}/summary_${ABLATION}.json"
  --out-md "${OUT_DIR}/summary_${ABLATION}.md"
)
[[ "${EPISODES_LIMIT}" -gt 0 ]] && SUMM_ARGS+=(--allow-incomplete)
bash "${REPO_ROOT}/scripts/run_summarize.sh" "${SUMM_ARGS[@]}" || true
[[ -f "${OUT_DIR}/summary_${ABLATION}.md" ]] && cat "${OUT_DIR}/summary_${ABLATION}.md" || true
echo "=== $(date -u +%FT%TZ) FLASHCUA_DLC_DONE ==="
