#!/usr/bin/env python3
"""Calibrated FP8 Weight + FP8 KV-Cache Exporter for Qwen3.8-27B (FlashCUA Mixed-Precision Rule).

Directly attacks the 69%-79% LLM-decode memory-bandwidth bottleneck without the SR drop of
uncalibrated FP8 (`k_scale=v_scale=1.0`):
  - Quantizes ONLY LLM linear projections to FP8 (`compressed-tensors`) and calibrates per-layer
    FP8 E4M3 KV-cache scales (`k_scale`, `v_scale`) on 128-256 real RUA training traces.
  - Keeps sensitive layers (`visual.*`, `lm_head`, `embed_tokens`, `mtp.*`) in BF16 so visual
    grounding and lossless native `qwen3_5_mtp k=3` speculative decoding remain intact.
  - Enforces strict eval isolation (rejects `_l0`/`layout=0`/`seed=0` calibration records),
    forbids `sft` in the exported model directory name (avoiding vLLM/HexaShell naming pitfalls),
    and writes zero files to `/dev/shm`.

Serve exported checkpoints directly via `--profile fp8_calib_mtp`.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from flashcua_rua._bootstrap import reject_dev_shm_path
from flashcua_rua.stage2_perturbation import is_heldout_eval_episode

FP8_E4M3_MAX: float = 448.0

# FlashCUA mixed-precision exclusion patterns: preserve ViT grounding, embeddings, LM head, and MTP k=3 head in BF16.
DEFAULT_IGNORE_PATTERNS: tuple[str, ...] = (
    "lm_head",
    "re:.*visual.*",
    "re:.*embed_tokens.*",
    "re:.*mtp.*",
)
_FORBIDDEN_SFT_DIR_RE = re.compile(r"(?:^|[_\-/])sft(?:$|[_\-/])", re.IGNORECASE)


def validate_export_dir_path(out_dir: Path) -> None:
    """Reject `/dev/shm` paths and directory names containing the forbidden `sft` token."""
    reject_dev_shm_path(str(out_dir), label="output_dir")
    if _FORBIDDEN_SFT_DIR_RE.search(out_dir.name):
        raise ValueError(
            f"Export model directory name must not contain 'sft' (got {out_dir.name!r}); "
            "use e.g. 'q38_fc_v4_fp8_calib_mtp'."
        )


def compute_fp8_e4m3_scale(
    samples: Sequence[np.ndarray],
    *,
    percentile: float = 99.9,
    min_scale: float = 1e-6,
) -> float:
    """Compute a robust FP8 E4M3 quantization scale (`amax / 448.0`) from calibration tensors."""
    if not samples:
        raise ValueError("samples must be non-empty")
    if not (50.0 <= float(percentile) <= 100.0):
        raise ValueError(f"percentile must be in [50, 100], got {percentile!r}")
    peaks: list[float] = []
    for arr in samples:
        a = np.abs(np.asarray(arr, dtype=np.float32)).reshape(-1)
        a = a[np.isfinite(a)]
        if a.size == 0:
            continue
        peaks.append(float(np.percentile(a, percentile)))
    if not peaks:
        return float(min_scale)
    amax = max(peaks)
    scale = amax / FP8_E4M3_MAX
    return float(max(min_scale, scale))


def load_clean_calibration_texts(
    calib_jsonl: Path,
    *,
    max_samples: int = 256,
    forbid_eval_leak: bool = True,
) -> tuple[list[str], dict[str, int]]:
    """Load calibration texts from a RUA JSONL while strictly filtering out `_l0`/`seed=0` leaks."""
    texts: list[str] = []
    stats = {"scanned": 0, "kept": 0, "skipped_eval_leak": 0, "skipped_empty": 0}
    with Path(calib_jsonl).open("r", encoding="utf-8") as fin:
        for ln in fin:
            if len(texts) >= max_samples:
                break
            ln = ln.strip()
            if not ln:
                continue
            rec = json.loads(ln)
            stats["scanned"] += 1
            meta = rec.get("meta") if isinstance(rec.get("meta"), Mapping) else {}
            if forbid_eval_leak:
                blocked, _ = is_heldout_eval_episode(
                    eval_mode=False,
                    layout=meta.get("layout"),
                    seed=meta.get("seed"),
                    episode_id=str(rec.get("id") or meta.get("episode_dir") or ""),
                )
                if blocked:
                    stats["skipped_eval_leak"] += 1
                    continue
            parts: list[str] = []
            for m in rec.get("messages") or []:
                role = str(m.get("role") or "")
                c = m.get("content")
                if isinstance(c, list):
                    txt = " ".join(
                        str(p.get("text") or "") for p in c if isinstance(p, Mapping) and p.get("type") == "text"
                    ).strip()
                else:
                    txt = str(c or "").strip()
                if txt:
                    parts.append(f"<{role}>\n{txt}")
            joined = "\n".join(parts).strip()
            if not joined:
                stats["skipped_empty"] += 1
                continue
            texts.append(joined)
            stats["kept"] += 1
    return texts, stats


def build_llmcompressor_recipe_spec(
    *,
    ignore_patterns: Sequence[str] = DEFAULT_IGNORE_PATTERNS,
    kv_quant_method: str = "tensor",
) -> dict[str, Any]:
    """Return canonical `QuantizationModifier` recipe dict for Qwen3.8-27B FP8 + FP8 KV calibration."""
    if kv_quant_method not in ("tensor", "head"):
        raise ValueError(f"kv_quant_method must be 'tensor' or 'head', got {kv_quant_method!r}")
    return {
        "targets": "Linear",
        "scheme": "FP8",
        "ignore": list(ignore_patterns),
        "kv_cache_scheme": {
            "dtype": "fp8_e4m3",
            "num_bits": 8,
            "symmetric": True,
            "quant_method": kv_quant_method,
        },
        "serving_profile": "fp8_calib_mtp",
        "preserve_mtp_bf16": True,
    }


def export_calibrated_fp8_model(
    *,
    model_dir: Path,
    calib_jsonl: Path,
    output_dir: Path,
    num_calibration_samples: int = 256,
    max_seq_len: int = 4096,
    kv_quant_method: str = "tensor",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run FP8 weight + KV-cache calibration via `llmcompressor` (or emit verified dry-run manifest)."""
    reject_dev_shm_path(str(model_dir), label="model_dir")
    reject_dev_shm_path(str(calib_jsonl), label="calib_jsonl")
    validate_export_dir_path(output_dir)

    texts, data_stats = load_clean_calibration_texts(
        calib_jsonl, max_samples=num_calibration_samples, forbid_eval_leak=True
    )
    if not texts:
        raise ValueError(f"No valid non-eval calibration samples loaded from {calib_jsonl}")

    recipe_spec = build_llmcompressor_recipe_spec(kv_quant_method=kv_quant_method)
    plan = {
        "model_dir": str(model_dir),
        "calib_jsonl": str(calib_jsonl),
        "output_dir": str(output_dir),
        "num_calibration_samples": len(texts),
        "max_seq_len": int(max_seq_len),
        "data_stats": data_stats,
        "recipe": recipe_spec,
        "dry_run": bool(dry_run),
    }
    if dry_run:
        return plan

    try:
        from datasets import Dataset  # type: ignore
        from llmcompressor import oneshot  # type: ignore
        from llmcompressor.modifiers.quantization import QuantizationModifier  # type: ignore
        from transformers import AutoModelForImageTextToText, AutoProcessor  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Live FP8 calibration requires `llmcompressor`, `datasets`, and `transformers` "
            f"installed in the GPU serving/SFT environment: {exc}"
        ) from exc

    model = AutoModelForImageTextToText.from_pretrained(
        str(model_dir), torch_dtype="auto", device_map="auto"
    )
    processor = AutoProcessor.from_pretrained(str(model_dir))
    ds = Dataset.from_dict({"text": texts})
    modifier = QuantizationModifier(
        targets=recipe_spec["targets"],
        scheme=recipe_spec["scheme"],
        ignore=recipe_spec["ignore"],
        kv_cache_scheme=recipe_spec["kv_cache_scheme"],
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    oneshot(
        model=model,
        dataset=ds,
        recipe=modifier,
        max_seq_length=int(max_seq_len),
        num_calibration_samples=len(texts),
        output_dir=str(output_dir),
    )
    processor.save_pretrained(str(output_dir))
    manifest_p = output_dir / "fp8_calibration_manifest.json"
    manifest_p.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
    return plan


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Calibrated FP8 Weight + FP8 KV-Cache Exporter for Qwen3.8-27B")
    ap.add_argument("--model", required=True, help="Source BF16+MTP model directory")
    ap.add_argument("--calib-jsonl", required=True, help="Calibration JSONL (eval _l0/seed=0 auto-excluded)")
    ap.add_argument("--output", required=True, help="Target FP8+MTP model directory (must not contain 'sft')")
    ap.add_argument("--num-samples", type=int, default=256)
    ap.add_argument("--max-seq-len", type=int, default=4096)
    ap.add_argument("--kv-quant-method", choices=("tensor", "head"), default="tensor")
    ap.add_argument("--dry-run", action="store_true", help="Validate data/isolation/recipe without GPU")
    args = ap.parse_args(argv)
    summary = export_calibrated_fp8_model(
        model_dir=Path(args.model),
        calib_jsonl=Path(args.calib_jsonl),
        output_dir=Path(args.output),
        num_calibration_samples=args.num_samples,
        max_seq_len=args.max_seq_len,
        kv_quant_method=args.kv_quant_method,
        dry_run=args.dry_run,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
