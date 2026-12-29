#!/usr/bin/env bash
set -euo pipefail

# Pure-harness 5000 Pro (RTX PRO 5000 72GB, cluster=kml_5kpro) deployment script.
# Enforces KML server & GPU keepalive rules:
# - Targets RTX PRO 5000 (kml_5kpro) GPUs only; never touches foreign GPU workloads/locks.
# - Never kills 5kpro-{res,guard,cpu}-500065364 or any res_balloon/res_guard.
# - Stops gpu_workload ONLY on claimed GPUs and restores it on completion/abort.
# - Zero /dev/shm writes: all caches/logs/RPCs live under /var/tmp or persistent /ytech_m2v8_hdd|/m2v_intern.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

BENCH="liberopro2"
ABLATION="A7"
MANIFEST=""
OUT_DIR=""
GPUS="0,1,2,3,4,5,6,7"
VLLM_GPUS=""
EVAL_GPUS=""
TP_SIZE="1"
WORKERS="4"
SERVING_PROFILE="fp8_kvfp8_ngram"
MODEL_PATH="/ytech_m2v8_hdd/tcz/agentic-rtc/models/SenseNova-RoboRSI-27B"
SERVED_MODEL_NAME="SenseNova-RoboRSI-27B"
VLLM_PYTHON="/ytech_m2v5_hdd/tcz/pear-repro/envs/train-cu129-py312/bin/python"
FLASHCUA_PY="/ytech_m2v8_hdd/tcz/agentic-rtc/envs/rtc-policy/bin/python"
HEXASHELL_ROOT="/ytech_m2v8_hdd/tcz/agentic-rtc/work"
LIBERO_SIM_PY="/m2v_intern/tcz/robodive-v2/venv-liberopro2/bin/python"
ROBODOJO_SIM_PY="/var/tmp/nvidia590_userlibs/python_isaac_5kpro.sh"
ROBODOJO_ROOT_DIR="/ytech_m2v8_hdd/tcz/robodive-v2/robodojo-repo"
ROBODOJO_POLICY_PY="/ytech_m2v5_hdd/tcz/VLA-harness/.envs/robodojo/bin/python"
SAM3_PY="/ytech_m2v5_hdd/tcz/VLA-harness/.envs/perception/bin/python"
SAM3_SERVER="/ytech_m2v8_hdd/tcz/robodive-v2/upstream-hexashell/services/sam3_server.py"
SAM3_CKPT="/m2v_intern/_public_models/facebook/sam3/sam3.pt"
SAM3_VENDOR="/ytech_m2v5_hdd/tcz/VLA-harness/VLA-harness/vendor/sam3"
GPUW_BIN="/ytech_m2v5_hdd/tcz/gpu-workload-v2/gpu-workload"
GPUW_NAME="reserve"
VLLM_PORT_BASE="18400"
SAM3_PORT_BASE="18300"
MAX_MODEL_LEN="65536"
MAX_NUM_SEQS="8"
GPU_MEM_UTIL=""
LIMIT_MM_IMAGES="96"
EPISODES_LIMIT="0"
MAX_TURNS="40"
BUDGET_S="600"
R2_MODE=""
THINKING_MODE=""
HISTORY_REASONING=""
COMPACT_PROMPT=""
RAW_FLASHCUA_NO_TOOLS=""
DUPLEX_TAIL_PREFILL=""
AST_LOOKAHEAD=""
CODE_AS_GUARD=""
TRI_SPEED_ROUTER=""
VLLM_EXTRA_ARGS=""
JPEG_QUALITY="0"
MAX_TOKENS="0"
IMAGES_MAX="0"
IMAGES_LOW="0"
SSH_HOST="5kpro"
LOCAL_EXEC=0
TMUX_SESSION=""
SERVICE_DIR=""
SERVE_ONLY=0
EVAL_ONLY=0
STOP_ONLY=0
KEEP_SERVERS=0
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: deploy_5kpro.sh [options]

Options:
  --bench <liberopro2|robodojo>    Benchmark name (default: liberopro2)
  --ablation <A0_serial|A1..A7>    Ablation preset (default: A7)
  --manifest <path>                Manifest JSON path
  --out-dir <path>                 Persistent output directory (under /ytech_m2v8_hdd/tcz or /m2v_intern/tcz)
  --gpus <csv>                     Claimed 5kpro GPU indices (default: 0,1,2,3,4,5,6,7)
  --vllm-gpus <csv>                Subset of GPUs for vLLM replicas (default: auto-split by tp-size)
  --eval-gpus <csv>                Subset of GPUs for SAM3 + simulator workers (default: remaining or shared)
  --tp-size <1|2>                  Tensor parallel size per vLLM replica (default: 1)
  --workers <n>                    Parallel single-episode eval workers (default: 4)
  --serving-profile <name>         vLLM profile (default: fp8_kvfp8_ngram)
  --model-path <path>              Model weights path
  --served-model-name <name>       Served model name (default: SenseNova-RoboRSI-27B)
  --episodes-limit <n>             Limit episodes (0=all)
  --max-turns <n>                  Max turns per episode (default: 40)
  --budget-s <float>               Per-episode wall-clock budget in seconds (default: 600)
  --r2-mode <mode>                 Override R2 mode (full|naive_diff|homography_delta|foveated_roi)
  --thinking-mode <mode>           Override thinking mode (off|low|medium|adaptive_turn1)
  --no-history-reasoning           Force history_reasoning=False
  --history-reasoning              Force history_reasoning=True
  --compact-prompt                 Force compact_prompt=True
  --no-compact-prompt              Force compact_prompt=False
  --vllm-extra-args <str>          Extra space-separated flags passed to serve_fast_vllm.sh
  --jpeg-quality <int>             Override JPEG quality
  --max-tokens <int>               Override max_tokens
  --images-max <int>               Override images_max
  --images-low <int>               Override images_low
  --gpu-memory-utilization <f>     Override vLLM gpu_memory_utilization
  --max-model-len <n>              Override vLLM max_model_len (default: 65536)
  --max-num-seqs <n>               Override vLLM max_num_seqs (default: 8)
  --vllm-port-base <port>          Base port for vLLM replicas (default: 18400)
  --sam3-port-base <port>          Base port for SAM3 servers (default: 18300)
  --ssh-host <alias>               Remote SSH target from kml-dev (default: 5kpro)
  --local                          Run directly on the target 5kpro host (inside tmux)
  --tmux-session <name>            Tmux session name on 5kpro
  --service-dir <dir>              Shared state directory for running vLLM/SAM3 endpoints
  --serve-only                     Start vLLM + SAM3 services in tmux and exit (leave running)
  --eval-only                      Run eval against existing --service-dir endpoints
  --stop-only                      Stop services in --service-dir and restore gpu_workload
  --keep-servers                   Do not tear down vLLM/SAM3 or restore gpu_workload after eval
  --dry-run                        Print validated plan and exit without touching GPUs
EOF
}

ORIG_ARGS=("$@")
while [[ $# -gt 0 ]]; do
  case "$1" in
    --bench) BENCH="$2"; shift 2 ;;
    --ablation) ABLATION="$2"; shift 2 ;;
    --manifest) MANIFEST="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --gpus) GPUS="$2"; shift 2 ;;
    --vllm-gpus) VLLM_GPUS="$2"; shift 2 ;;
    --eval-gpus) EVAL_GPUS="$2"; shift 2 ;;
    --tp-size) TP_SIZE="$2"; shift 2 ;;
    --workers) WORKERS="$2"; shift 2 ;;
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
    --compact-prompt) COMPACT_PROMPT="true"; shift ;;
    --no-compact-prompt) COMPACT_PROMPT="false"; shift ;;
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
    --vllm-extra-args) VLLM_EXTRA_ARGS="$2"; shift 2 ;;
    --jpeg-quality) JPEG_QUALITY="$2"; shift 2 ;;
    --max-tokens) MAX_TOKENS="$2"; shift 2 ;;
    --images-max) IMAGES_MAX="$2"; shift 2 ;;
    --images-low) IMAGES_LOW="$2"; shift 2 ;;
    --gpu-memory-utilization) GPU_MEM_UTIL="$2"; shift 2 ;;
    --max-model-len) MAX_MODEL_LEN="$2"; shift 2 ;;
    --max-num-seqs) MAX_NUM_SEQS="$2"; shift 2 ;;
    --vllm-port-base) VLLM_PORT_BASE="$2"; shift 2 ;;
    --sam3-port-base) SAM3_PORT_BASE="$2"; shift 2 ;;
    --ssh-host) SSH_HOST="$2"; shift 2 ;;
    --local) LOCAL_EXEC=1; shift ;;
    --tmux-session) TMUX_SESSION="$2"; shift 2 ;;
    --service-dir) SERVICE_DIR="$2"; shift 2 ;;
    --serve-only) SERVE_ONLY=1; shift ;;
    --eval-only) EVAL_ONLY=1; shift ;;
    --stop-only) STOP_ONLY=1; shift ;;
    --keep-servers) KEEP_SERVERS=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

# Reject any forbidden /dev/shm or m2v5 outputs before running anything.
assert_safe_persistent_dir() {
  local label="$1"
  local val="$2"
  [[ -z "${val}" ]] && return 0
  if [[ "${val}" == /dev/shm* || "${val}" == /run/shm* ]]; then
    echo "ABORT: ${label} must not be inside shared memory: ${val}" >&2
    exit 3
  fi
  if [[ "${val}" == /ytech_m2v5_hdd/* ]]; then
    echo "ABORT: ${label} must use /ytech_m2v8_hdd/tcz or /m2v_intern/tcz, never m2v5: ${val}" >&2
    exit 3
  fi
}

if [[ -z "${MANIFEST}" ]]; then
  if [[ "${BENCH}" == "liberopro2" ]]; then
    MANIFEST="/ytech_m2v8_hdd/tcz/agentic-rtc/ops/manifests/liberopro2_official_96ep_stratified.json"
  else
    MANIFEST="/ytech_m2v8_hdd/tcz/robodive-v2/manifests/robodojo_baseline_34.json"
  fi
fi

TAG="fc_${BENCH}_${ABLATION}_$(date +%Y%m%d_%H%M%S)"
if [[ -z "${OUT_DIR}" ]]; then
  OUT_DIR="/ytech_m2v8_hdd/tcz/flashcua_runs/${TAG}"
fi
if [[ -z "${SERVICE_DIR}" ]]; then
  SERVICE_DIR="/var/tmp/flashcua_5kpro_svc"
fi
if [[ -z "${TMUX_SESSION}" ]]; then
  TMUX_SESSION="flashcua_${BENCH}_${ABLATION}"
fi

assert_safe_persistent_dir "OUT_DIR" "${OUT_DIR}"
assert_safe_persistent_dir "SERVICE_DIR" "${SERVICE_DIR}"

# Default GPU topology on 5kpro:
# - TP=1 (FP8): split claimed GPUs evenly (first half vLLM replicas, second half eval+SAM3, or shared if <=2 GPUs)
# - TP=2 (BF16): pairs for vLLM replicas, remaining for eval+SAM3
if [[ -z "${VLLM_GPUS}" || -z "${EVAL_GPUS}" ]]; then
  IFS=',' read -r -a _ALL_GPUS <<< "${GPUS}"
  _N_GPUS=${#_ALL_GPUS[@]}
  if [[ "${TP_SIZE}" -eq 2 ]]; then
    if [[ "${_N_GPUS}" -ge 8 ]]; then
      VLLM_GPUS="${VLLM_GPUS:-${_ALL_GPUS[0]},${_ALL_GPUS[1]},${_ALL_GPUS[2]},${_ALL_GPUS[3]}}"
      EVAL_GPUS="${EVAL_GPUS:-${_ALL_GPUS[4]},${_ALL_GPUS[5]},${_ALL_GPUS[6]},${_ALL_GPUS[7]}}"
    elif [[ "${_N_GPUS}" -ge 4 ]]; then
      VLLM_GPUS="${VLLM_GPUS:-${_ALL_GPUS[0]},${_ALL_GPUS[1]}}"
      EVAL_GPUS="${EVAL_GPUS:-${_ALL_GPUS[2]},${_ALL_GPUS[3]}}"
    elif [[ "${_N_GPUS}" -ge 2 ]]; then
      VLLM_GPUS="${VLLM_GPUS:-${_ALL_GPUS[0]},${_ALL_GPUS[1]}}"
      EVAL_GPUS="${EVAL_GPUS:-${_ALL_GPUS[0]},${_ALL_GPUS[1]}}"
      GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.78}"
    else
      echo "ABORT: TP_SIZE=2 requires at least 2 GPUs (got ${GPUS})" >&2
      exit 2
    fi
  else
    if [[ "${_N_GPUS}" -ge 8 ]]; then
      VLLM_GPUS="${VLLM_GPUS:-${_ALL_GPUS[0]},${_ALL_GPUS[1]},${_ALL_GPUS[2]},${_ALL_GPUS[3]}}"
      EVAL_GPUS="${EVAL_GPUS:-${_ALL_GPUS[4]},${_ALL_GPUS[5]},${_ALL_GPUS[6]},${_ALL_GPUS[7]}}"
    elif [[ "${_N_GPUS}" -ge 4 ]]; then
      VLLM_GPUS="${VLLM_GPUS:-${_ALL_GPUS[0]},${_ALL_GPUS[1]}}"
      EVAL_GPUS="${EVAL_GPUS:-${_ALL_GPUS[2]},${_ALL_GPUS[3]}}"
    elif [[ "${_N_GPUS}" -ge 2 ]]; then
      VLLM_GPUS="${VLLM_GPUS:-${_ALL_GPUS[0]}}"
      EVAL_GPUS="${EVAL_GPUS:-${_ALL_GPUS[1]}}"
    else
      VLLM_GPUS="${VLLM_GPUS:-${_ALL_GPUS[0]}}"
      EVAL_GPUS="${EVAL_GPUS:-${_ALL_GPUS[0]}}"
      GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.72}"
    fi
  fi
fi

# Validate configuration cleanly with flashcua_rua.config before touching any remote host.
PYTHONPATH="${REPO_ROOT}" python3 -B - <<PY
from flashcua_rua.config import HarnessConfig, validate_no_forbidden_flags, validate_serving_profile_name
validate_no_forbidden_flags(["${BENCH}", "${ABLATION}", "${SERVING_PROFILE}", "${R2_MODE}", "${THINKING_MODE}"])
validate_serving_profile_name("${SERVING_PROFILE}")
cfg = HarnessConfig.from_ablation_id("${ABLATION}", bench="${BENCH}")
print(f"[deploy_5kpro] validated ablation=${ABLATION} bench=${BENCH} default_r2={cfg.r2_mode} profile=${SERVING_PROFILE}")
PY

if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "[DRY-RUN deploy_5kpro] ssh_host=${SSH_HOST} local=${LOCAL_EXEC} tmux=${TMUX_SESSION} bench=${BENCH} ablation=${ABLATION}"
  echo "[DRY-RUN deploy_5kpro] gpus=${GPUS} vllm_gpus=${VLLM_GPUS} eval_gpus=${EVAL_GPUS} tp_size=${TP_SIZE} workers=${WORKERS}"
  echo "[DRY-RUN deploy_5kpro] model=${MODEL_PATH} profile=${SERVING_PROFILE} manifest=${MANIFEST} out_dir=${OUT_DIR} service_dir=${SERVICE_DIR}"
  echo "[DRY-RUN deploy_5kpro] keepalive_stop=${GPUW_BIN} stop --name ${GPUW_NAME} --gpus ${GPUS}"
  echo "[DRY-RUN deploy_5kpro] keepalive_restore=${GPUW_BIN} start --name ${GPUW_NAME} --gpus ${GPUS} --fraction 0.995 --reserve-gib 1"
  exit 0
fi

# When invoked from kml-dev (not --local), launch inside an independent tmux session on 5kpro.
if [[ "${LOCAL_EXEC}" -eq 0 ]]; then
  # Pre-flight verify SSH target & clean host state before creating tmux session.
  ssh -n -o BatchMode=yes "${SSH_HOST}" bash -s <<EOF
set -euo pipefail
echo "[deploy_5kpro] Host=\$(hostname) RECORD_ID=\${RECORD_ID:-unknown}"
ls -la /var/tmp/*.lock 2>/dev/null && { echo "ABORT: foreign /var/tmp/*.lock present" >&2; exit 14; } || true
nvidia-smi --query-gpu=index,uuid,name,utilization.gpu,memory.used,memory.total --format=csv,noheader
tmux ls || true
python3 - <<'PYCHECK'
import shutil
from pathlib import Path
info = {}
for ln in Path("/proc/meminfo").read_text().splitlines():
    p = ln.split()
    if len(p) >= 2:
        info[p[0].rstrip(":")] = int(p[1])
ram_pct = 100.0 * (info["MemTotal"] - info["MemAvailable"]) / max(1, info["MemTotal"])
st = shutil.disk_usage("/dev/shm")
shm_pct = 100.0 * st.used / max(1, min(8_000_000_000, st.total))
print(f"[deploy_5kpro] Pre-flight RAM={ram_pct:.1f}% SHM={shm_pct:.1f}%")
if ram_pct >= 85.0 or shm_pct >= 85.0:
    raise SystemExit(f"ABORT: RAM={ram_pct:.1f}% or SHM={shm_pct:.1f}% >= 85%")
PYCHECK
EOF

  REMOTE_CMD=(
    bash "${REPO_ROOT}/scripts/deploy_5kpro.sh" --local
    --bench "${BENCH}"
    --ablation "${ABLATION}"
    --manifest "${MANIFEST}"
    --out-dir "${OUT_DIR}"
    --gpus "${GPUS}"
    --vllm-gpus "${VLLM_GPUS}"
    --eval-gpus "${EVAL_GPUS}"
    --tp-size "${TP_SIZE}"
    --workers "${WORKERS}"
    --serving-profile "${SERVING_PROFILE}"
    --model-path "${MODEL_PATH}"
    --served-model-name "${SERVED_MODEL_NAME}"
    --episodes-limit "${EPISODES_LIMIT}"
    --max-turns "${MAX_TURNS}"
    --budget-s "${BUDGET_S}"
    --max-model-len "${MAX_MODEL_LEN}"
    --max-num-seqs "${MAX_NUM_SEQS}"
    --vllm-port-base "${VLLM_PORT_BASE}"
    --sam3-port-base "${SAM3_PORT_BASE}"
    --service-dir "${SERVICE_DIR}"
    --tmux-session "${TMUX_SESSION}"
  )
  [[ -n "${R2_MODE}" ]] && REMOTE_CMD+=(--r2-mode "${R2_MODE}")
  [[ -n "${THINKING_MODE}" ]] && REMOTE_CMD+=(--thinking-mode "${THINKING_MODE}")
  [[ "${HISTORY_REASONING}" == "false" ]] && REMOTE_CMD+=(--no-history-reasoning)
  [[ "${HISTORY_REASONING}" == "true" ]] && REMOTE_CMD+=(--history-reasoning)
  [[ "${COMPACT_PROMPT}" == "true" ]] && REMOTE_CMD+=(--compact-prompt)
  [[ "${COMPACT_PROMPT}" == "false" ]] && REMOTE_CMD+=(--no-compact-prompt)
  [[ "${RAW_FLASHCUA_NO_TOOLS}" == "true" ]] && REMOTE_CMD+=(--raw-flashcua-no-tools)
  [[ "${RAW_FLASHCUA_NO_TOOLS}" == "false" ]] && REMOTE_CMD+=(--no-raw-flashcua-no-tools)
  [[ "${DUPLEX_TAIL_PREFILL}" == "true" ]] && REMOTE_CMD+=(--duplex-tail-prefill)
  [[ "${DUPLEX_TAIL_PREFILL}" == "false" ]] && REMOTE_CMD+=(--no-duplex-tail-prefill)
  [[ "${AST_LOOKAHEAD}" == "true" ]] && REMOTE_CMD+=(--ast-lookahead)
  [[ "${AST_LOOKAHEAD}" == "false" ]] && REMOTE_CMD+=(--no-ast-lookahead)
  [[ "${CODE_AS_GUARD}" == "true" ]] && REMOTE_CMD+=(--code-as-guard)
  [[ "${CODE_AS_GUARD}" == "false" ]] && REMOTE_CMD+=(--no-code-as-guard)
  [[ "${TRI_SPEED_ROUTER}" == "true" ]] && REMOTE_CMD+=(--tri-speed-router)
  [[ "${TRI_SPEED_ROUTER}" == "false" ]] && REMOTE_CMD+=(--no-tri-speed-router)
  [[ -n "${VLLM_EXTRA_ARGS}" ]] && REMOTE_CMD+=(--vllm-extra-args "${VLLM_EXTRA_ARGS}")
  [[ "${JPEG_QUALITY}" -gt 0 ]] && REMOTE_CMD+=(--jpeg-quality "${JPEG_QUALITY}")
  [[ "${MAX_TOKENS}" -gt 0 ]] && REMOTE_CMD+=(--max-tokens "${MAX_TOKENS}")
  [[ "${IMAGES_MAX}" -gt 0 ]] && REMOTE_CMD+=(--images-max "${IMAGES_MAX}")
  [[ "${IMAGES_LOW}" -gt 0 ]] && REMOTE_CMD+=(--images-low "${IMAGES_LOW}")
  [[ -n "${GPU_MEM_UTIL}" ]] && REMOTE_CMD+=(--gpu-memory-utilization "${GPU_MEM_UTIL}")
  [[ "${SERVE_ONLY}" -eq 1 ]] && REMOTE_CMD+=(--serve-only)
  [[ "${EVAL_ONLY}" -eq 1 ]] && REMOTE_CMD+=(--eval-only)
  [[ "${STOP_ONLY}" -eq 1 ]] && REMOTE_CMD+=(--stop-only)
  [[ "${KEEP_SERVERS}" -eq 1 ]] && REMOTE_CMD+=(--keep-servers)

  REMOTE_CMD_STR="$(printf '%q ' "${REMOTE_CMD[@]}")"
  ssh -n -o BatchMode=yes "${SSH_HOST}" "
    set -euo pipefail
    mkdir -p '${OUT_DIR}' '${SERVICE_DIR}'
    tmux kill-session -t '${TMUX_SESSION}' 2>/dev/null || true
    tmux new-session -d -s '${TMUX_SESSION}' -c '${REPO_ROOT}' \"bash -lc '${REMOTE_CMD_STR} 2>&1 | tee -a ${OUT_DIR}/deploy_5kpro.log'\"
  "
  echo "[HANDOFF] server=${SSH_HOST} | tmux=${TMUX_SESSION} | cwd=${REPO_ROOT} | user=root | out_dir=${OUT_DIR} | service_dir=${SERVICE_DIR}"
  exit 0
fi

# === LOCAL EXECUTION ON 5KPRO HOST ===
export CUDA_DEVICE_ORDER="PCI_BUS_ID"
export NCCL_NET="Socket"
export NCCL_IB_DISABLE="1"
export NCCL_SOCKET_IFNAME="lo"
export GLOO_SOCKET_IFNAME="lo"
export NCCL_SHM_DISABLE="1"
export HF_HUB_OFFLINE="1"
export TRANSFORMERS_OFFLINE="1"
export PYTHONDONTWRITEBYTECODE="1"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export no_proxy="127.0.0.1,localhost,klink.internal,10.0.0.0/8,10.82.0.0/16,10.83.0.0/16,*.kuaishou.com,*.kwaidc.com"
export NO_PROXY="${no_proxy}"

mkdir -p "${SERVICE_DIR}" "${OUT_DIR}" /var/tmp/flashcua_5kpro_cache

restore_keepalive() {
  echo "[deploy_5kpro] Waiting for NVML compute apps on claimed GPUs (${GPUS}) to clear..."
  python3 - "${GPUS}" <<'PYWAIT' || true
import subprocess, sys, time
claimed = {g.strip() for g in sys.argv[1].split(",") if g.strip()}
inv = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True)
uuid_to_idx = {ln.split(",")[1].strip(): ln.split(",")[0].strip() for ln in inv.splitlines() if "," in ln}
for _ in range(30):
    apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader"], text=True)
    busy = [uuid_to_idx.get(ln.split(",")[1].strip(), "?") for ln in apps.splitlines() if "," in ln and uuid_to_idx.get(ln.split(",")[1].strip(), "?") in claimed]
    if not busy:
        break
    time.sleep(1.0)
PYWAIT
  echo "[deploy_5kpro] Restoring gpu_workload --name ${GPUW_NAME} on GPUs ${GPUS}..."
  GPUW_PY="${VLLM_PYTHON}" "${GPUW_BIN}" start --name "${GPUW_NAME}" --gpus "${GPUS}" --fraction 0.995 --reserve-gib 1 || true
  sleep 3
  nvidia-smi --query-gpu=index,uuid,utilization.gpu,memory.used,memory.total --format=csv,noheader || true
}

stop_services_in_dir() {
  python3 - "${SERVICE_DIR}" <<'PYSTOP' || true
import json, os, signal, subprocess, time
from pathlib import Path
sdir = Path(__import__("sys").argv[1])
roots = set()
for pf in sdir.glob("verified_serving_profile_*.json"):
    try:
        d = json.loads(pf.read_text())
        for k in ("vllm_pid", "pid", "provenance_pid"):
            if d.get(k):
                roots.add(int(d[k]))
    except Exception:
        pass
pids_f = sdir / "pids.txt"
if pids_f.exists():
    for ln in pids_f.read_text().splitlines():
        if ln.strip().isdigit():
            roots.add(int(ln.strip()))

def collect_tree(root_pids):
    children = {}
    try:
        out = subprocess.check_output(["ps", "-eo", "pid=,ppid="], text=True)
        for ln in out.splitlines():
            parts = ln.split()
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                c, p = int(parts[0]), int(parts[1])
                children.setdefault(p, []).append(c)
    except Exception:
        pass
    seen = set()
    stack = list(root_pids)
    while stack:
        cur = stack.pop()
        if cur <= 1 or cur in seen:
            continue
        seen.add(cur)
        stack.extend(children.get(cur, []))
    return seen

for sig in (signal.SIGTERM, signal.SIGKILL):
    targets = collect_tree(roots)
    for p in targets:
        try:
            os.killpg(os.getpgid(p), sig)
        except Exception:
            pass
        try:
            os.kill(p, sig)
        except Exception:
            pass
    time.sleep(1.5)
if pids_f.exists():
    pids_f.unlink()
PYSTOP
}

if [[ "${STOP_ONLY}" -eq 1 ]]; then
  stop_services_in_dir
  restore_keepalive
  exit 0
fi

_DID_CLEANUP=0
cleanup_local() {
  if [[ "${_DID_CLEANUP}" -eq 1 ]]; then
    return 0
  fi
  _DID_CLEANUP=1
  if [[ "${KEEP_SERVERS}" -eq 0 && "${SERVE_ONLY}" -eq 0 ]]; then
    stop_services_in_dir
    restore_keepalive
  fi
}
trap cleanup_local EXIT INT TERM

if [[ "${EVAL_ONLY}" -eq 0 ]]; then
  # 1. Verify no foreign GPU processes exist on claimed GPUs before stopping keepalive.
  python3 - "${GPUS}" <<'PYGPU'
import subprocess, sys
claimed = {g.strip() for g in sys.argv[1].split(",") if g.strip()}
inv = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True)
uuid_to_idx = {line.split(",")[1].strip(): line.split(",")[0].strip() for line in inv.splitlines() if "," in line}
apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,process_name", "--format=csv,noheader"], text=True)
for ln in apps.splitlines():
    if not ln.strip():
        continue
    parts = [p.strip() for p in ln.split(",")]
    idx = uuid_to_idx.get(parts[1], "?")
    if idx in claimed and "gpu_workload" not in parts[2] and "train-cu129-py312" not in parts[2]:
        cmd = open(f"/proc/{parts[0]}/cmdline", "rb").read().replace(b"\x00", b" ").decode("utf-8", "replace")
        if "gpu_workload" not in cmd:
            raise SystemExit(f"ABORT: foreign GPU process on claimed GPU {idx}: pid={parts[0]} cmd={cmd}")
print("[deploy_5kpro] Claimed GPUs clean of foreign processes.")
PYGPU

  # 2. Stop gpu_workload ONLY on claimed GPUs (never touch 5kpro-{res,guard,cpu}-500065364).
  GPUW_PY="${VLLM_PYTHON}" "${GPUW_BIN}" stop --name "${GPUW_NAME}" --gpus "${GPUS}"
  sleep 2

  rm -f "${SERVICE_DIR}/pids.txt"
  touch "${SERVICE_DIR}/pids.txt"
  NODE_HOST="$(hostname -f 2>/dev/null || hostname)"

  # 3. Start SAM3 + SAM3 /provenance sidecars on each EVAL_GPU.
  IFS=',' read -r -a _EVAL_GPU_ARR <<< "${EVAL_GPUS}"
  for eg in "${_EVAL_GPU_ARR[@]}"; do
    eg_trimmed="${eg// /}"
    sport=$((SAM3_PORT_BASE + eg_trimmed))
    pport=$((sport + 1000))
    sam3_log="${SERVICE_DIR}/sam3_gpu${eg_trimmed}.log"
    if ! curl --noproxy '*' -sf "http://127.0.0.1:${sport}/health" >/dev/null 2>&1; then
      CUDA_VISIBLE_DEVICES="${eg_trimmed}" \
      PYTHONPATH="${SAM3_VENDOR}${PYTHONPATH:+:${PYTHONPATH}}" \
      PYTHONNOUSERSITE=1 \
      "${SAM3_PY}" -u "${SAM3_SERVER}" --port "${sport}" --checkpoint "${SAM3_CKPT}" \
        >"${sam3_log}" 2>&1 &
      sam3_pid=$!
      echo "${sam3_pid}" >> "${SERVICE_DIR}/pids.txt"
      for _ in $(seq 1 90); do
        if curl --noproxy '*' -sf "http://127.0.0.1:${sport}/health" >/dev/null 2>&1; then
          break
        fi
        sleep 1
      done
      sam3_pid=""
      if command -v ss >/dev/null 2>&1; then
        sam3_pid="$(ss -ltnp 2>/dev/null | awk -v p=":${sport}" '$4 ~ p {print}' | sed -n 's/.*pid=\([0-9]*\).*/\1/p' | head -n1 || true)"
      fi
      if [[ -z "${sam3_pid}" ]]; then
        sam3_pid="$(pgrep -f "sam3_server.py.*--port ${sport}" | head -n1 || true)"
      fi
      if [[ -z "${sam3_pid}" ]]; then
        echo "ABORT: port ${sport} responds /health but cannot determine SAM3 PID" >&2
        exit 1
      fi
    fi

    # Lightweight /provenance sidecar for SAM3 on sport + 1000
    PYTHONPATH="${REPO_ROOT}" "${FLASHCUA_PY}" -B - "${sport}" "${pport}" "${eg_trimmed}" "${NODE_HOST}" "${sam3_pid}" <<'PYSAMPROV' >>"${SERVICE_DIR}/sam3_prov_${eg_trimmed}.log" 2>&1 &
import json, subprocess, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from datetime import datetime, timezone

sam_port, prov_port, gpu_idx, node_host, sam_pid = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4], int(sys.argv[5])
inv = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,name", "--format=csv,noheader"], text=True)
gpu_uuid = ""
for ln in inv.splitlines():
    p = [x.strip() for x in ln.split(",")]
    if len(p) >= 3 and p[0] == gpu_idx:
        gpu_uuid = p[1]
        break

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
            "gpu_type": "RTX PRO 5000",
            "gpu_uuids": [gpu_uuid],
            "active_gpu_uuids": [gpu_uuid],
            "cluster": "kml_5kpro",
            "node_host": node_host,
            "endpoint_host": "127.0.0.1",
            "host": "127.0.0.1",
            "provenance_verified_by": "deploy_5kpro",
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
    echo "$!" >> "${SERVICE_DIR}/pids.txt"
  done

  # 4. Launch SenseNova-RoboRSI-27B vLLM replicas via scripts/serve_fast_vllm.sh.
  IFS=',' read -r -a _VLLM_GPU_ARR <<< "${VLLM_GPUS}"
  _N_VLLM=${#_VLLM_GPU_ARR[@]}
  _REPLICAS=$(( _N_VLLM / TP_SIZE ))
  if [[ "${_REPLICAS}" -lt 1 ]]; then
    echo "ABORT: not enough VLLM_GPUS (${VLLM_GPUS}) for TP_SIZE=${TP_SIZE}" >&2
    exit 2
  fi

  VLLM_URLS=()
  PROFILE_FILES=()
  VLLM_WRAPPER_PIDS=()
  for r_idx in $(seq 0 $((_REPLICAS - 1))); do
    start_i=$((r_idx * TP_SIZE))
    rep_gpus="${_VLLM_GPU_ARR[${start_i}]}"
    for k in $(seq 1 $((TP_SIZE - 1))); do
      rep_gpus="${rep_gpus},${_VLLM_GPU_ARR[$((start_i + k))]}"
    done
    vport=$((VLLM_PORT_BASE + r_idx))
    pport=$((vport + 1000))
    prof_out="${SERVICE_DIR}/verified_serving_profile_${r_idx}.json"
    v_cache="/var/tmp/fc_vc_${vport}_${r_idx}"
    v_log="${SERVICE_DIR}/vllm_${r_idx}.log"
    VLLM_URLS+=("http://127.0.0.1:${vport}/v1")
    PROFILE_FILES+=("${prof_out}")

    serve_args=(
      --model "${MODEL_PATH}"
      --served-model-name "${SERVED_MODEL_NAME}"
      --host "127.0.0.1"
      --port "${vport}"
      --tp-size "${TP_SIZE}"
      --profile "${SERVING_PROFILE}"
      --python-bin "${VLLM_PYTHON}"
      --max-model-len "${MAX_MODEL_LEN}"
      --max-num-seqs "${MAX_NUM_SEQS}"
      --limit-mm-images "${LIMIT_MM_IMAGES}"
      --cache-root "${v_cache}"
      --log-file "${v_log}"
      --serving-profile-out "${prof_out}"
      --startup-timeout "600"
    )
    [[ -n "${GPU_MEM_UTIL}" ]] && serve_args+=(--gpu-memory-utilization "${GPU_MEM_UTIL}")
    [[ "${TP_SIZE}" -gt 1 ]] && serve_args+=(--disable-custom-all-reduce)
    if [[ -n "${VLLM_EXTRA_ARGS}" ]]; then
      read -r -a _extra_vllm_arr <<< "${VLLM_EXTRA_ARGS}"
      for _ev_arg in "${_extra_vllm_arr[@]}"; do
        [[ -n "${_ev_arg}" ]] && serve_args+=(--extra-arg "${_ev_arg}")
      done
    fi

    CUDA_VISIBLE_DEVICES="${rep_gpus}" \
    FLASHCUA_PROVENANCE_PORT="${pport}" \
    FLASHCUA_CLUSTER="kml_5kpro" \
    bash "${REPO_ROOT}/scripts/serve_fast_vllm.sh" "${serve_args[@]}" &
    VLLM_WRAPPER_PIDS+=("$!")
    echo "${VLLM_WRAPPER_PIDS[-1]}" >> "${SERVICE_DIR}/pids.txt"
  done

  # Wait for all verified_serving_profile_*.json files to appear and respond.
  for r_idx in $(seq 0 $((_REPLICAS - 1))); do
    vport=$((VLLM_PORT_BASE + r_idx))
    prof_out="${SERVICE_DIR}/verified_serving_profile_${r_idx}.json"
    wpid="${VLLM_WRAPPER_PIDS[${r_idx}]}"
    ready=0
    for _ in $(seq 1 600); do
      if [[ -s "${prof_out}" ]] && curl --noproxy '*' -sf "http://127.0.0.1:${vport}/v1/models" >/dev/null 2>&1; then
        ready=1
        break
      fi
      if ! kill -0 "${wpid}" 2>/dev/null; then
        break
      fi
      sleep 2
    done
    if [[ "${ready}" -ne 1 ]]; then
      echo "ABORT: vLLM replica ${r_idx} failed readiness on port ${vport}; tail of ${SERVICE_DIR}/vllm_${r_idx}.log:" >&2
      tail -n 60 "${SERVICE_DIR}/vllm_${r_idx}.log" >&2 || true
      exit 1
    fi
  done

  # 5. Build merged endpoints.json inventory for eval_runner.py.
  EP_JSON="${SERVICE_DIR}/endpoints.json"
  python3 - "${EP_JSON}" "${SERVICE_DIR}" "${EVAL_GPUS}" "${SAM3_PORT_BASE}" "${_REPLICAS}" <<'PYEP'
import json, subprocess, sys
from pathlib import Path

ep_out, svc_dir, eval_gpus_csv, sam_base_s, n_rep_s = sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4], int(sys.argv[5])
sam_base = int(sam_base_s)
eps = []
for i in range(n_rep_s):
    pf = svc_dir / f"verified_serving_profile_{i}.json"
    d = json.loads(pf.read_text())
    d["url"] = f"http://127.0.0.1:{d['port']}/v1"
    eps.append(d)

inv = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True)
idx_to_uuid = {ln.split(",")[0].strip(): ln.split(",")[1].strip() for ln in inv.splitlines() if "," in ln}
node_host = eps[0]["node_host"] if eps else "5kpro"
sam_eps = []
for eg in [g.strip() for g in eval_gpus_csv.split(",") if g.strip()]:
    sport = sam_base + int(eg)
    sam_eps.append({
        "url": f"http://127.0.0.1:{sport}",
        "provenance_url": f"http://127.0.0.1:{sport + 1000}/provenance",
        "gpu_type": "RTX PRO 5000",
        "gpu_uuids": [idx_to_uuid[eg]],
        "cluster": "kml_5kpro",
        "node_host": node_host,
        "provenance_verified_by": "deploy_5kpro",
    })
Path(ep_out).write_text(json.dumps({"endpoints": eps, "sam3_endpoints": sam_eps}, indent=2) + "\n")
print(f"[deploy_5kpro] Wrote {ep_out}: {len(eps)} vLLM + {len(sam_eps)} SAM3 endpoints")
PYEP
fi

if [[ "${SERVE_ONLY}" -eq 1 ]]; then
  echo "[deploy_5kpro] --serve-only complete. Services running in ${SERVICE_DIR}."
  exit 0
fi

# 6. Prepare clean sim_env_file & runtime library paths (LD_LIBRARY_PATH stays in parent env, not sim_env_file).
EP_JSON="${SERVICE_DIR}/endpoints.json"
API_BASES_CSV="$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(",".join(e["url"] for e in d["endpoints"]))' "${EP_JSON}")"
SIM_ENV_FILE="${SERVICE_DIR}/sim_${BENCH}.env"
if [[ "${BENCH}" == "liberopro2" ]]; then
  export LD_LIBRARY_PATH="/var/tmp/nvidia590_userlibs/root/usr/lib/x86_64-linux-gnu:/ytech_m2v5_hdd/tcz/pear-repro/envs/mesa/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
  SIM_PYTHON="${LIBERO_SIM_PY}"
  cat > "${SIM_ENV_FILE}" <<'ENVLP2'
export LIBERO_PRO2_BUNDLE=/ytech_m2v8_hdd/tcz/robodive-v2/libero-pro2-install/LIBERO-Pro-evaluation
export LIBERO_PRO_ROOT=/ytech_m2v8_hdd/tcz/robodive-v2/libero-pro2-install/LIBERO-Pro-evaluation/simulator-source
export LIBERO_CONFIG_PATH=/ytech_m2v8_hdd/tcz/robodive-v2/libero-pro2-install/config
export LIBERO_REMOTE_TASK_MANIFEST=/ytech_m2v8_hdd/tcz/robodive-v2/libero-pro2-install/LIBERO-Pro-evaluation/service-source/assets/task_manifest.json
export LIBERO_REMOTE_BDDL_ROOT=/ytech_m2v8_hdd/tcz/robodive-v2/libero-pro2-install/LIBERO-Pro-evaluation/service-source/assets/bddl/libero-pro2.0-1680-v1
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export __EGL_VENDOR_LIBRARY_FILENAMES=/var/tmp/nvidia590_userlibs/10_nvidia_590.json
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export HEXASHELL_LIBEROPRO2_CAMERA_CHECK=1
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
ENVLP2
else
  RD_LOCAL_ROOT="${ROBODOJO_ROOT_DIR}"
  if [[ -d "${ROBODOJO_ROOT_DIR}" ]]; then
    RD_LOCAL_ROOT="${OUT_DIR}/.flashcua_bin/robodojo_repo"
    rm -rf "${RD_LOCAL_ROOT}"
    mkdir -p "${RD_LOCAL_ROOT}/src/eval_client"
    for item in "${ROBODOJO_ROOT_DIR}/"*; do
      base="$(basename "${item}")"
      [[ "${base}" == "src" ]] && continue
      ln -sfn "${item}" "${RD_LOCAL_ROOT}/${base}"
    done
    for item in "${ROBODOJO_ROOT_DIR}/src/"*; do
      base="$(basename "${item}")"
      [[ "${base}" == "eval_client" ]] && continue
      ln -sfn "${item}" "${RD_LOCAL_ROOT}/src/${base}"
    done
    for item in "${ROBODOJO_ROOT_DIR}/src/eval_client/"*; do
      base="$(basename "${item}")"
      [[ "${base}" == "physx_warning_monitor.py" ]] && continue
      ln -sfn "${item}" "${RD_LOCAL_ROOT}/src/eval_client/${base}"
    done
    if [[ -f "${ROBODOJO_ROOT_DIR}/src/eval_client/physx_warning_monitor.py" ]]; then
      cp -f "${ROBODOJO_ROOT_DIR}/src/eval_client/physx_warning_monitor.py" "${RD_LOCAL_ROOT}/src/eval_client/physx_warning_monitor.py"
      sed -i 's|MIRROR_DIR = "/dev/shm"|MIRROR_DIR = os.environ.get("TMPDIR", "/var/tmp")|' "${RD_LOCAL_ROOT}/src/eval_client/physx_warning_monitor.py"
    fi
  fi
  if [[ -f "${ROBODOJO_SIM_PY}" ]]; then
    mkdir -p "${OUT_DIR}/.flashcua_bin"
    SIM_WRAP="${OUT_DIR}/.flashcua_bin/python_isaac_5kpro_semwrap.sh"
    python3 - "${ROBODOJO_SIM_PY}" "${SIM_WRAP}" <<'PYWRAP'
import sys
from pathlib import Path
src = Path(sys.argv[1]).read_text(encoding="utf-8")
old = 'export LD_PRELOAD="$vendor/kit/libcarb.so"'
new = 'export LD_PRELOAD="${LD_PRELOAD:+${LD_PRELOAD}:}$vendor/kit/libcarb.so"'
if old in src:
    src = src.replace(old, new)
Path(sys.argv[2]).write_text(src, encoding="utf-8")
PYWRAP
    chmod +x "${SIM_WRAP}"
    SIM_PYTHON="${SIM_WRAP}"
  else
    SIM_PYTHON="${ROBODOJO_SIM_PY}"
  fi
  cat > "${SIM_ENV_FILE}" <<'ENVRD'
export ROBODOJO_ASSETS_DIR=/ytech_m2v8_hdd/tcz/robodojo_assets/Assets
export ROBODOJO_EXPERIENCE_KIT=/var/tmp/nvidia590_userlibs/isaaclab_5kpro.kit
export ACCEPT_EULA=Y
export OMNI_KIT_ACCEPT_EULA=YES
export PRIVACY_CONSENT=N
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export http_proxy=http://oversea-squid2.ko.txyun:11080
export https_proxy=http://oversea-squid2.ko.txyun:11080
export HTTP_PROXY=http://oversea-squid2.ko.txyun:11080
export HTTPS_PROXY=http://oversea-squid2.ko.txyun:11080
export no_proxy=127.0.0.1,localhost,klink.internal,10.0.0.0/8,*.kuaishou.com,*.kwaidc.com
export NO_PROXY=127.0.0.1,localhost,klink.internal,10.0.0.0/8,*.kuaishou.com,*.kwaidc.com
ENVRD
fi

# 7. Execute evaluation via scripts/run_eval.sh & summarize via scripts/run_summarize.sh.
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
  EVAL_ARGS+=(--robodojo-root "${RD_LOCAL_ROOT:-${ROBODOJO_ROOT_DIR}}" --policy-python "${ROBODOJO_POLICY_PY}")
fi
[[ -n "${R2_MODE}" ]] && EVAL_ARGS+=(--r2-mode "${R2_MODE}")
[[ -n "${THINKING_MODE}" ]] && EVAL_ARGS+=(--thinking-mode "${THINKING_MODE}")
[[ "${HISTORY_REASONING}" == "false" ]] && EVAL_ARGS+=(--no-history-reasoning)
[[ "${HISTORY_REASONING}" == "true" ]] && EVAL_ARGS+=(--history-reasoning)
[[ "${COMPACT_PROMPT}" == "true" ]] && EVAL_ARGS+=(--compact-prompt)
[[ "${COMPACT_PROMPT}" == "false" ]] && EVAL_ARGS+=(--no-compact-prompt)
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

export FLASHCUA_PYTHON="${FLASHCUA_PY}"
export FLASHCUA_CLUSTER="kml_5kpro"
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
