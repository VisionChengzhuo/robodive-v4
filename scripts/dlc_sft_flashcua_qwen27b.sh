#!/usr/bin/env bash
# Yinhe 1x8 H200 DLC entry script for 1-epoch FlashCUA-RUA compact action SFT on Qwen3.8-27B.
# Inherits the battle-tested Fast-RUA/sft DeepSpeed ZeRO-2 trainer (zero reinvention).
set -euo pipefail

TAG=${TAG:-q38_flashcua_v2_cotrain25_ep1}
MODEL_PATH=${MODEL_PATH:-/mnt/project/humanoid-vla/qizekun/fast_rua/models/Qwen3.8-27B_ms}
DATA_DIR=${DATA_DIR:-/mnt/project/humanoid-vla/tcz/flashcua_sft_data_v2}
TEACHER_DATA=${TEACHER_DATA:-/mnt/project/humanoid-vla/qizekun/fast_rua/sft_data/track_c_vqa_cotrain}
TEACHER_SAMPLE_PERCENT=${TEACHER_SAMPLE_PERCENT:-25}
OUTPUT_DIR=${OUTPUT_DIR:-/mnt/project/humanoid-vla/tcz/flashcua_sft_runs/${TAG}}
DS_CONFIG=${DS_CONFIG:-/mnt/project/humanoid-vla/qizekun/fast_rua/dlc_jobs/zero2_qwen27b_4gpu_offload.json}
SFT_SCRIPT=${SFT_SCRIPT:-/mnt/project/humanoid-vla/qizekun/fast_rua/Fast-RUA/sft/scripts/run_sft_qwen27b.sh}
ENV_TAR=${ENV_TAR:-/mnt/project/humanoid-vla/qizekun/fast_rua/env_tars/fast_rua_envs.tar}
EXTRA_TAR=${EXTRA_TAR:-/mnt/project/humanoid-vla/qizekun/fast_rua/env_tars/sft_extra.tar}

EPOCHS=${EPOCHS:-1}
GRAD_ACCUM=${GRAD_ACCUM:-8}
LR=${LR:-1e-5}
MAX_LENGTH=${MAX_LENGTH:-65536}
RANK=${RANK:-0}
WORLD_SIZE=${WORLD_SIZE:-1}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-29518}

mkdir -p "$OUTPUT_DIR/logs"
LOG_FILE="$OUTPUT_DIR/logs/rank${RANK}.log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "=== $(date '+%Y-%m-%d %H:%M:%S') FlashCUA-RUA Qwen3.8-27B SFT: tag=$TAG rank=$RANK/$WORLD_SIZE host=$(hostname) ==="
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv,noheader
NGPUS=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
NPROC_PER_NODE=${NPROC_PER_NODE:-$NGPUS}
NNODES=${NNODES:-$WORLD_SIZE}
NODE_RANK=${NODE_RANK:-$RANK}
echo "Visible GPUs: $NGPUS, NNODES=$NNODES, NODE_RANK=$NODE_RANK, CPUs: $(nproc), MASTER_ADDR=$MASTER_ADDR, MASTER_PORT=$MASTER_PORT"

if [[ ! -x /opt/fast_rua_work/envs/verl/bin/python ]]; then
    echo "=== Restoring envs from $ENV_TAR + $EXTRA_TAR into /opt/fast_rua_work ==="
    mkdir -p /opt/fast_rua_work
    tar -xf "$ENV_TAR" -C /opt/fast_rua_work
fi
if [[ ! -d /opt/fast_rua_work/sft_extra/deepspeed ]]; then
    mkdir -p /opt/fast_rua_work
    tar -xf "$EXTRA_TAR" -C /opt/fast_rua_work
fi

export PATH="/opt/fast_rua_work/envs/verl/bin:/opt/fast_rua_work/bin:$PATH"
export PYTHONPATH="/opt/fast_rua_work/sft_extra${PYTHONPATH:+:$PYTHONPATH}"
export PYTHON_BIN=/opt/fast_rua_work/envs/verl/bin/python
export MODEL_PATH DATA_DIR TEACHER_DATA TEACHER_SAMPLE_PERCENT OUTPUT_DIR DS_CONFIG EPOCHS GRAD_ACCUM MAX_LENGTH
export NNODES NODE_RANK NPROC_PER_NODE MASTER_ADDR MASTER_PORT
export TRAIN_LENGTH_INDEX="$DATA_DIR/train.index.jsonl"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
export PYTORCH_ALLOC_CONF=expandable_segments:True
export TMPDIR=/var/tmp/fc_sft_tmp
export TRITON_CACHE_DIR=/var/tmp/fc_sft_triton
mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR"

echo "=== Launching $SFT_SCRIPT (nnodes=$NNODES, nproc=$NPROC_PER_NODE, epochs=$EPOCHS, gbs=$((NNODES * NPROC_PER_NODE * GRAD_ACCUM)), lr=$LR, max_len=$MAX_LENGTH, vqa_pct=$TEACHER_SAMPLE_PERCENT) ==="
exec bash "$SFT_SCRIPT" --lr "$LR"
