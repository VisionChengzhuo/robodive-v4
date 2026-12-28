#!/usr/bin/env bash
# KML 5kpro (8x RTX PRO 5000 72GB) launch script for 1-epoch Qwen3.8-27B FlashCUA-RUA LoRA SFT.
# Complies strictly with KML 5000P spec: lo socket NCCL, IB/SHM disabled, offline HF, /var/tmp caches,
# persistent outputs on /ytech_m2v8_hdd/tcz/.
set -euo pipefail

PY=${PY:-/ytech_m2v5_hdd/tcz/pear-repro/envs/train-cu129-py312/bin/python}
MODEL=${MODEL:-/ytech_m2v8_hdd/workspace/kling_mm/Models/Qwen3.8-27B}
DATA=${DATA:-/ytech_m2v8_hdd/tcz/flashcua_sft_data_v2}
FAST_RUA_SFT=${FAST_RUA_SFT:-/ytech_m2v8_hdd/tcz/flashcua_sft_code/fast_rua_sft}
SCRIPT=${SCRIPT:-/ytech_m2v8_hdd/tcz/flashcua_sft_code/train_flashcua_lora_5kpro.py}
OUT=${OUT:-/ytech_m2v8_hdd/tcz/flashcua_sft_runs/q38_flashcua_v2_lora64_ep1}
NGPUS=${NGPUS:-8}
GRAD_ACCUM=${GRAD_ACCUM:-8}
LR=${LR:-1e-4}
MAX_LENGTH=${MAX_LENGTH:-32768}
EPOCHS=${EPOCHS:-1.0}
LORA_R=${LORA_R:-64}
LORA_ALPHA=${LORA_ALPHA:-128}
ATTN_IMPL=${ATTN_IMPL:-sdpa}

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export NCCL_NET=Socket
export NCCL_IB_DISABLE=1
export NCCL_SOCKET_IFNAME=lo
export NCCL_SHM_DISABLE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TMPDIR=/var/tmp/fc_lora_tmp
export HF_HOME=/var/tmp/fc_lora_hf
export TRITON_CACHE_DIR=/var/tmp/fc_lora_triton
export TORCHINDUCTOR_CACHE_DIR=/var/tmp/fc_lora_inductor
export PYTORCH_KERNEL_CACHE_PATH=/var/tmp/fc_lora_kernels
mkdir -p "$TMPDIR" "$HF_HOME" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$PYTORCH_KERNEL_CACHE_PATH" "$OUT"

if [[ "${1:-}" == "--check-data" ]]; then
    exec env CUDA_VISIBLE_DEVICES= "$PY" "$SCRIPT" \
        --model "$MODEL" --data "$DATA" --fast-rua-sft-dir "$FAST_RUA_SFT" \
        --output "$OUT" --max-length "$MAX_LENGTH" --check-data
fi

exec "$PY" -m torch.distributed.run \
    --standalone \
    --nproc-per-node="$NGPUS" \
    "$SCRIPT" \
    --model "$MODEL" \
    --data "$DATA" \
    --fast-rua-sft-dir "$FAST_RUA_SFT" \
    --output "$OUT" \
    --max-length "$MAX_LENGTH" \
    --epochs "$EPOCHS" \
    --grad-accum "$GRAD_ACCUM" \
    --lr "$LR" \
    --lora-r "$LORA_R" \
    --lora-alpha "$LORA_ALPHA" \
    --attn-impl "$ATTN_IMPL" \
    "$@"
