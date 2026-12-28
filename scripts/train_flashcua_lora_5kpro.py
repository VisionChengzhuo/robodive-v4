#!/usr/bin/env python3
"""8-GPU BF16 LoRA SFT for FlashCUA-RUA compact action protocol on Qwen3.8-27B (KML 5kpro).

Directly inherits Fast-RUA/sft/data.py (`Decisions` + `RandomLengthGroupSampler`) for:
  - exact `enable_thinking=False` chat template (`<think>\n\n</think>\n\n` boundary check)
  - final-turn-only assistant supervision (`tools=[]`, `<state>` + `«...»`)
  - lazy image loading & length-grouped batching
Uses PyTorch DDP + PEFT LoRA (r=64, alpha=128) on all Qwen3.8-27B LLM linear projections
(full attention + GatedDeltaNet linear_attn + MLP), keeping the vision encoder frozen and
avoiding PCIe CPU-offload bottlenecks on 8x RTX PRO 5000 72GB.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
from peft import LoraConfig, get_peft_model
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset
from transformers import AutoModelForImageTextToText, AutoProcessor, get_cosine_schedule_with_warmup


# Exact regex targeting ONLY Qwen3.8-27B language_model linear layers (full attn + GatedDeltaNet + MLP),
# strictly excluding vision encoder (`visual.*`), `lm_head`, and `mtp.*`.
DEFAULT_LORA_TARGET_REGEX = (
    r"^model\.language_model\.layers\.\d+\."
    r"(self_attn\.(q|k|v|o)_proj|linear_attn\.(in_proj_(qkv|z|a|b)|out_proj)|mlp\.(gate|up|down)_proj)$"
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--fast-rua-sft-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--max-length", type=int, default=32768)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--lora-alpha", type=int, default=128)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log-every", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=0, help=">0 for short smoke test")
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--attn-impl", default="sdpa")
    ap.add_argument("--act-offload-above", type=int, default=1, help="Offload grad-ckpt activations to pinned CPU RAM when seq_len > threshold")
    ap.add_argument("--check-data", action="store_true")
    return ap.parse_args()


def _filter_by_max_length(ds, max_length: int):
    lengths = ds.grouping_lengths
    keep = [i for i, tok in enumerate(lengths) if tok <= max_length]
    kept_lengths = [lengths[i] for i in keep]
    return Subset(ds, keep), kept_lengths, len(lengths) - len(keep)


def _collate_single(batch):
    # micro_batch_size == 1: unwrap list of 1 dict
    assert len(batch) == 1
    return batch[0]


def _move_batch(batch: dict, device: torch.device) -> dict:
    out = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out


def _tail_only_ce_loss(model, batch: dict):
    """Run forward with `logits_to_keep` covering only the supervised assistant tail.

    Avoids materializing [1, seq_len, 248320] full-sequence logits (~32 GB at 32k ctx)
    while remaining bit-for-bit identical to standard shifted cross-entropy on `labels`.
    """
    labels = batch["labels"]
    pos = (labels[0] != -100).nonzero(as_tuple=False)
    if pos.numel() == 0:
        raise ValueError("Batch has zero supervised tokens (all labels == -100)")
    first_sup = int(pos[0].item())
    seq_len = int(labels.shape[1])
    assert first_sup > 0, "Expected prompt tokens before supervised assistant turn"
    n_keep = seq_len - first_sup + 1

    fwd_inputs = {k: v for k, v in batch.items() if k != "labels"}
    out = model(**fwd_inputs, logits_to_keep=n_keep)
    shift_logits = out.logits[:, :-1, :].float()
    shift_labels = labels[:, -n_keep:][:, 1:]
    mask = shift_labels != -100
    masked_logits = shift_logits[mask]
    masked_labels = shift_labels[mask]
    loss = torch.nn.functional.cross_entropy(masked_logits, masked_labels, reduction="mean")
    with torch.no_grad():
        ntok = int(masked_labels.numel())
        n_correct = int((masked_logits.argmax(dim=-1) == masked_labels).sum().item())
    return loss, ntok, n_correct


@torch.no_grad()
def evaluate(model, val_ds, device: torch.device, rank: int, world_size: int) -> dict:
    model.eval()
    total_loss = torch.zeros(1, device=device, dtype=torch.float64)
    total_tokens = torch.zeros(1, device=device, dtype=torch.float64)
    total_correct = torch.zeros(1, device=device, dtype=torch.float64)
    for idx in range(rank, len(val_ds), world_size):
        try:
            batch = _move_batch(val_ds[idx], device)
        except ValueError:
            continue
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, ntok, n_correct = _tail_only_ce_loss(model, batch)
        if ntok > 0:
            total_loss += float(loss.item()) * ntok
            total_tokens += float(ntok)
            total_correct += float(n_correct)
    if world_size > 1:
        dist.all_reduce(total_loss, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_tokens, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_correct, op=dist.ReduceOp.SUM)
    model.train()
    tok = max(1.0, total_tokens.item())
    return {
        "eval_loss": total_loss.item() / tok,
        "eval_token_acc": total_correct.item() / tok,
        "eval_tokens": int(total_tokens.item()),
    }


def save_adapter(ddp_model, processor, save_dir: Path, meta: dict) -> None:
    save_dir.mkdir(parents=True, exist_ok=True)
    raw = ddp_model.module if isinstance(ddp_model, DDP) else ddp_model
    raw.save_pretrained(save_dir)
    processor.save_pretrained(save_dir)
    (save_dir / "train_meta.json").write_text(json.dumps(meta, indent=2) + "\n")


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(Path(args.fast_rua_sft_dir).resolve()))
    from data import Decisions, RandomLengthGroupSampler

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    if args.check_data:
        processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
        train_raw = Decisions(Path(args.data) / "train.jsonl", processor, max_length=args.max_length)
        val_raw = Decisions(Path(args.data) / "val.jsonl", processor, max_length=args.max_length)
        train_sub, _, dropped = _filter_by_max_length(train_raw, args.max_length)
        s0 = train_sub[0]
        v0 = val_raw[0]
        print(
            f"[check-data OK] train={len(train_sub)}/{len(train_raw)} (dropped>{args.max_length}: {dropped}), "
            f"val={len(val_raw)}, sample0_len={s0['input_ids'].shape[1]}, "
            f"sup_toks={(s0['labels'] != -100).sum().item()}, val0_len={v0['input_ids'].shape[1]}"
        )
        return

    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if world_size > 1:
        dist.init_process_group(backend="nccl")

    torch.manual_seed(args.seed + rank)
    out_dir = Path(args.output)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)

    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    # Give Decisions() a +512 headroom over the index filter so minor est_tokens vs actual len(ids) drift never raises ValueError
    train_raw = Decisions(Path(args.data) / "train.jsonl", processor, max_length=args.max_length + 512)
    val_raw = Decisions(Path(args.data) / "val.jsonl", processor, max_length=args.max_length + 512)
    train_ds, kept_lengths, dropped = _filter_by_max_length(train_raw, max(1024, args.max_length - 512))

    if rank == 0:
        print(
            f"[init] model={args.model} world_size={world_size} train={len(train_ds)}/{len(train_raw)} "
            f"(dropped>{args.max_length}: {dropped}) val={len(val_raw)} gbs={world_size * args.grad_accum}",
            flush=True,
        )

    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        attn_implementation=args.attn_impl,
        low_cpu_mem_usage=True,
        device_map={"": device},
        trust_remote_code=True,
    )
    model.config.use_cache = False

    # Freeze vision encoder & all base weights; enable gradient checkpointing BEFORE wrapping with PEFT
    for name, p in model.named_parameters():
        p.requires_grad = False

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=DEFAULT_LORA_TARGET_REGEX,
    )
    model = get_peft_model(model, lora_cfg)
    for p in model.parameters():
        if p.requires_grad and p.dtype != torch.bfloat16:
            p.data = p.data.to(torch.bfloat16)

    # Explicitly verify gradient checkpointing is active on language_model layers
    lm = model.get_base_model().model.language_model
    gc_on = getattr(lm, "gradient_checkpointing", False)
    layer0_gc = getattr(lm.layers[0], "gradient_checkpointing", False)
    if not (gc_on or layer0_gc):
        lm.gradient_checkpointing = True
        for layer in lm.layers:
            layer.gradient_checkpointing = True
        gc_on = True
    model.to(device)

    if rank == 0:
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        print(
            f"[lora] trainable={trainable:,} / {total:,} ({100.0 * trainable / total:.2f}%), "
            f"gc_lm={getattr(lm, 'gradient_checkpointing', None)} gc_l0={getattr(lm.layers[0], 'gradient_checkpointing', None)}, "
            f"vram_after_load={torch.cuda.memory_allocated(device)/1e9:.2f} GB",
            flush=True,
        )

    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
    model.train()

    sampler = RandomLengthGroupSampler(kept_lengths, group_size=world_size, seed=args.seed)
    steps_per_epoch = math.ceil(len(sampler) / (world_size * args.grad_accum))
    total_steps = int(math.ceil(steps_per_epoch * args.epochs))
    if args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)
    half_step = max(1, total_steps // 2)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay, fused=True
    )
    warmup_steps = max(5, int(total_steps * args.warmup_ratio)) if total_steps > 10 else 0
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, max(1, total_steps))

    metrics_path = out_dir / "metrics.jsonl"

    # Initial baseline eval (only for full run, skip for quick smoke if desired; fast enough on 8 GPUs: ~18 samples/rank)
    if args.max_steps == 0:
        t_ev = time.time()
        ev0 = evaluate(model, val_raw, device, rank, world_size)
        if rank == 0:
            rec = {"step": 0, "epoch": 0.0, **ev0, "eval_s": round(time.time() - t_ev, 1)}
            print(f"[eval step=0] {json.dumps(rec)}", flush=True)
            with metrics_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

    global_step = 0
    num_epochs_ceil = max(1, int(math.ceil(args.epochs)))
    t_train_start = time.time()

    for epoch_idx in range(num_epochs_ceil):
        sampler.set_epoch(epoch_idx)
        full_order = list(iter(sampler))
        my_indices = full_order[rank::world_size]

        # Build microbatch iterator via DataLoader on this rank's exact slice
        rank_subset = Subset(train_ds, my_indices)
        loader = DataLoader(
            rank_subset,
            batch_size=1,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
            collate_fn=_collate_single,
            prefetch_factor=2 if args.num_workers > 0 else None,
        )

        optimizer.zero_grad(set_to_none=True)
        accum_loss_sum = 0.0
        accum_tok_sum = 0.0
        accum_in_toks = 0
        micro_in_step = 0
        t_step = time.time()

        for micro_idx, batch in enumerate(loader):
            if global_step >= total_steps:
                break
            batch = _move_batch(batch, device)
            is_last_micro = ((micro_in_step + 1) == args.grad_accum) or ((micro_idx + 1) == len(loader))
            sync_ctx = model.no_sync() if (world_size > 1 and not is_last_micro) else contextlib.nullcontext()
            use_act_offload = args.act_offload_above > 0 and int(batch["input_ids"].shape[1]) > args.act_offload_above
            act_ctx = torch.autograd.graph.save_on_cpu(pin_memory=True) if use_act_offload else contextlib.nullcontext()

            with sync_ctx, act_ctx:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss, ntok, _ = _tail_only_ce_loss(model, batch)
                    scaled_loss = loss / float(args.grad_accum)
                scaled_loss.backward()

            accum_loss_sum += float(loss.detach().item()) * max(1, ntok)
            accum_tok_sum += max(1, ntok)
            seq_in = int(batch["input_ids"].numel())
            accum_in_toks += seq_in
            del batch, loss, scaled_loss
            if seq_in > 12000:
                torch.cuda.empty_cache()
            micro_in_step += 1

            if is_last_micro:
                grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                # All-reduce step stats across ranks
                stats = torch.tensor(
                    [accum_loss_sum, accum_tok_sum, float(accum_in_toks)],
                    device=device,
                    dtype=torch.float64,
                )
                if world_size > 1:
                    dist.all_reduce(stats, op=dist.ReduceOp.SUM)
                mean_loss = stats[0].item() / max(1.0, stats[1].item())
                step_dt = time.time() - t_step
                peak_gb = torch.cuda.max_memory_allocated(device) / 1e9
                torch.cuda.reset_peak_memory_stats(device)

                if rank == 0 and (global_step % args.log_every == 0 or global_step == total_steps):
                    rec = {
                        "step": global_step,
                        "total_steps": total_steps,
                        "epoch": round(global_step / max(1, steps_per_epoch), 4),
                        "loss": round(mean_loss, 5),
                        "grad_norm": round(float(grad_norm), 4),
                        "lr": round(float(scheduler.get_last_lr()[0]), 8),
                        "step_s": round(step_dt, 2),
                        "sup_toks": int(stats[1].item()),
                        "in_toks": int(stats[2].item()),
                        "peak_vram_gb": round(peak_gb, 2),
                        "elapsed_s": round(time.time() - t_train_start, 1),
                    }
                    print(f"[step {global_step}/{total_steps}] {json.dumps(rec)}", flush=True)
                    with metrics_path.open("a") as f:
                        f.write(json.dumps(rec) + "\n")

                # Save & eval at 0.5 epoch and 1.0 epoch
                if args.max_steps == 0 and (global_step == half_step or global_step == total_steps):
                    t_ev = time.time()
                    ev = evaluate(model, val_raw, device, rank, world_size)
                    if rank == 0:
                        ep_tag = "half" if (global_step == half_step and global_step != total_steps) else "final"
                        ckpt_dir = out_dir / f"checkpoint-{global_step}"
                        meta = {
                            "step": global_step,
                            "epoch": round(global_step / max(1, steps_per_epoch), 4),
                            "tag": ep_tag,
                            **ev,
                            "model": args.model,
                            "data": args.data,
                            "lora_r": args.lora_r,
                            "lora_alpha": args.lora_alpha,
                            "lr": args.lr,
                        }
                        save_adapter(model, processor, ckpt_dir, meta)
                        ev_rec = {"step": global_step, "ckpt": str(ckpt_dir), **ev, "eval_s": round(time.time() - t_ev, 1)}
                        print(f"[eval+save step={global_step}] {json.dumps(ev_rec)}", flush=True)
                        with metrics_path.open("a") as f:
                            f.write(json.dumps(ev_rec) + "\n")
                    if world_size > 1:
                        dist.barrier()

                accum_loss_sum = 0.0
                accum_tok_sum = 0.0
                accum_in_toks = 0
                micro_in_step = 0
                t_step = time.time()

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()
    if rank == 0:
        print(f"[done] finished {global_step} steps in {time.time() - t_train_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
