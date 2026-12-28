#!/usr/bin/env python3
"""Merge FlashCUA-RUA PEFT LoRA adapter into base Qwen3.8-27B while preserving all MTP weights.

Preserving the 15 `mtp.*` tensors from the base Qwen3.8-27B checkpoint ensures the merged SFT
model supports native `bf16_mtp` (`qwen3_5_mtp`, `k=3`) lossless speculative decoding in vLLM!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch
from peft import PeftModel
from safetensors.torch import load_file, save_file
from transformers import AutoModelForImageTextToText, AutoProcessor


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def graft_mtp_weights(base_model_dir: Path, merged_dir: Path) -> int:
    base_idx_path = base_model_dir / "model.safetensors.index.json"
    merged_idx_path = merged_dir / "model.safetensors.index.json"
    base_idx = json.loads(base_idx_path.read_text())
    merged_idx = json.loads(merged_idx_path.read_text())

    base_wmap = base_idx["weight_map"]
    mtp_by_shard: dict[str, list[str]] = {}
    for k, shard in base_wmap.items():
        if k.startswith("mtp."):
            mtp_by_shard.setdefault(shard, []).append(k)

    if not mtp_by_shard:
        return 0

    mtp_tensors: dict[str, torch.Tensor] = {}
    for shard, keys in mtp_by_shard.items():
        st = load_file(str(base_model_dir / shard), device="cpu")
        for k in keys:
            mtp_tensors[k] = st[k]

    mtp_shard_name = "model-mtp-grafted.safetensors"
    save_file(mtp_tensors, str(merged_dir / mtp_shard_name))

    for k in sorted(mtp_tensors):
        merged_idx["weight_map"][k] = mtp_shard_name
    extra_bytes = sum(t.numel() * t.element_size() for t in mtp_tensors.values())
    if "metadata" in merged_idx and "total_size" in merged_idx["metadata"]:
        merged_idx["metadata"]["total_size"] = int(merged_idx["metadata"]["total_size"]) + int(extra_bytes)
    merged_idx_path.write_text(json.dumps(merged_idx, indent=2) + "\n")
    return len(mtp_tensors)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    base_dir = Path(args.base_model)
    adapter_dir = Path(args.adapter)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[merge] loading base model from {base_dir} ...", flush=True)
    base = AutoModelForImageTextToText.from_pretrained(
        str(base_dir),
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        device_map="cpu",
        trust_remote_code=True,
    )
    print(f"[merge] applying & merging LoRA adapter from {adapter_dir} ...", flush=True)
    peft_model = PeftModel.from_pretrained(base, str(adapter_dir), device_map="cpu")
    merged = peft_model.merge_and_unload()
    print(f"[merge] saving merged HF safetensors to {out_dir} ...", flush=True)
    merged.save_pretrained(str(out_dir), safe_serialization=True, max_shard_size="4GB")

    processor = AutoProcessor.from_pretrained(str(base_dir), trust_remote_code=True)
    processor.save_pretrained(str(out_dir))
    for extra in ("chat_template.jinja", "generation_config.json"):
        src = base_dir / extra
        if src.is_file() and not (out_dir / extra).exists():
            shutil.copy2(src, out_dir / extra)

    n_mtp = graft_mtp_weights(base_dir, out_dir)
    print(f"[merge] grafted {n_mtp} base mtp.* tensors into {out_dir}", flush=True)

    manifest = {
        "base_model": str(base_dir),
        "adapter": str(adapter_dir),
        "mtp_tensors_grafted": n_mtp,
        "sha256": {
            p.name: sha256_file(p)
            for p in sorted(out_dir.iterdir())
            if p.is_file() and (p.suffix in (".json", ".jinja", ".safetensors"))
        },
    }
    (out_dir / "merge_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[merge] DONE! manifest written to {out_dir / 'merge_manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
