#!/usr/bin/env python3
"""Graft base Qwen3.8-27B `mtp.*` tensors onto a full-parameter SFT checkpoint via symlinks.

Takes ~15s and ~1.2 GB disk (no copying of the 51 GB safetensors shards), enabling native
vLLM `bf16_mtp` (`qwen3_5_mtp`, `k=3`) lossless speculative decoding on full-param SFT ckpts.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil

import torch
from safetensors.torch import load_file, save_file


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="", help="Output dir (omit or match --ckpt with --in-place)")
    ap.add_argument(
        "--in-place",
        action="store_true",
        help="Graft model-mtp-grafted.safetensors directly into --ckpt (zero 51GB copy on OSSFS)",
    )
    args = ap.parse_args()

    base_dir = Path(args.base_model).resolve()
    ckpt_dir = Path(args.ckpt).resolve()
    out_dir = ckpt_dir if args.in_place or not args.out else Path(args.out).resolve()
    in_place = out_dir == ckpt_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if not in_place:
        # Symlink all safetensors shards (falling back to copy on filesystems without symlink support)
        for item in sorted(ckpt_dir.iterdir()):
            dst = out_dir / item.name
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            if item.name == "model.safetensors.index.json":
                shutil.copy2(item, dst)
            elif item.suffix == ".safetensors":
                try:
                    os.symlink(item, dst)
                except OSError:
                    shutil.copy2(item, dst)
            elif item.is_file():
                shutil.copy2(item, dst)
    else:
        for bname in ("config.json", "model.safetensors.index.json"):
            src_b = ckpt_dir / bname
            bak_b = ckpt_dir / f"{bname}.pre_mtp.bak"
            if src_b.is_file() and not bak_b.exists():
                shutil.copy2(src_b, bak_b)

    # Ensure base chat_template / generation_config exist if absent in ckpt
    for extra in ("chat_template.jinja", "generation_config.json"):
        src = base_dir / extra
        dst = out_dir / extra
        if src.is_file() and not dst.exists():
            shutil.copy2(src, dst)

    # Preserve MTP config fields from base config.json if trainer stripped them
    base_cfg = json.loads((base_dir / "config.json").read_text())
    out_cfg_path = out_dir / "config.json"
    out_cfg = json.loads(out_cfg_path.read_text())
    for section in (None, "text_config"):
        src_d = base_cfg if section is None else base_cfg.get(section, {})
        dst_d = out_cfg if section is None else out_cfg.get(section, {})
        if isinstance(src_d, dict) and isinstance(dst_d, dict):
            for k, v in src_d.items():
                if "mtp" in k and k not in dst_d:
                    dst_d[k] = v
    out_cfg_path.write_text(json.dumps(out_cfg, indent=2) + "\n")

    # Graft all `mtp.*` tensors from base model into a single extra shard
    base_idx = json.loads((base_dir / "model.safetensors.index.json").read_text())
    out_idx_path = out_dir / "model.safetensors.index.json"
    out_idx = json.loads(out_idx_path.read_text())

    mtp_by_shard: dict[str, list[str]] = {}
    for k, shard in base_idx["weight_map"].items():
        if k.startswith("mtp."):
            mtp_by_shard.setdefault(shard, []).append(k)

    mtp_tensors: dict[str, torch.Tensor] = {}
    for shard, keys in mtp_by_shard.items():
        st = load_file(str(base_dir / shard), device="cpu")
        for k in keys:
            mtp_tensors[k] = st[k]

    mtp_shard = "model-mtp-grafted.safetensors"
    save_file(mtp_tensors, str(out_dir / mtp_shard))
    for k in sorted(mtp_tensors):
        out_idx["weight_map"][k] = mtp_shard
    extra_bytes = sum(t.numel() * t.element_size() for t in mtp_tensors.values())
    if "metadata" in out_idx and "total_size" in out_idx["metadata"]:
        out_idx["metadata"]["total_size"] = int(out_idx["metadata"]["total_size"]) + int(extra_bytes)
    out_idx_path.write_text(json.dumps(out_idx, indent=2) + "\n")

    print(
        json.dumps(
            {
                "ok": True,
                "base_model": str(base_dir),
                "ckpt": str(ckpt_dir),
                "out": str(out_dir),
                "mtp_tensors_grafted": len(mtp_tensors),
                "mtp_bytes": extra_bytes,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
