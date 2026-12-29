"""Unit tests for calibrated FP8+MTP serving profile & calibration exporter."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from flashcua_rua.config import SERVING_PROFILE_REGISTRY, validate_serving_profile_name
from flashcua_rua.serving_profile import build_vllm_command
from scripts.calibrate_fp8_kv_qwen38 import (
    DEFAULT_IGNORE_PATTERNS,
    FP8_E4M3_MAX,
    compute_fp8_e4m3_scale,
    export_calibrated_fp8_model,
    validate_export_dir_path,
)


def test_fp8_calib_mtp_profile_and_vllm_cmd() -> None:
    assert validate_serving_profile_name("fp8_calib_mtp") == "fp8_calib_mtp"
    spec = SERVING_PROFILE_REGISTRY["fp8_calib_mtp"]
    assert spec["quantization"] == "compressed-tensors"
    assert spec["kv_cache_dtype"] == "fp8"
    assert spec["speculative_config"]["method"] == "qwen3_5_mtp"
    assert spec["speculative_config"]["num_speculative_tokens"] == 3

    cmd = build_vllm_command("/tmp/q38_fc_v4_fp8_calib_mtp", "fp8_calib_mtp", port=8000, tp_size=1)
    cmd_s = " ".join(cmd)
    assert "--quantization compressed-tensors" in cmd_s
    assert "--kv-cache-dtype fp8" in cmd_s
    assert "qwen3_5_mtp" in cmd_s


def test_fp8_calibration_scale_isolation_and_dry_run(tmp_path: Path) -> None:
    # 1. Scale math check
    arr = np.linspace(-44.8, 44.8, 1001, dtype=np.float32)
    scale = compute_fp8_e4m3_scale([arr], percentile=100.0)
    assert abs(scale - (44.8 / FP8_E4M3_MAX)) < 1e-5

    # 2. Directory guards (no /dev/shm, no 'sft' token)
    with pytest.raises(RuntimeError):
        validate_export_dir_path(Path("/dev/shm/q38_fp8"))
    with pytest.raises(ValueError):
        validate_export_dir_path(tmp_path / "q38_sft_fp8_mtp")

    # 3. Calibration JSONL with 1 eval leak (_l0/seed=0) and 2 clean training samples
    calib_jsonl = tmp_path / "calib.jsonl"
    rows = [
        {"id": "rd/task_l0_s0", "meta": {"layout": 0, "seed": 0}, "messages": [{"role": "user", "content": "leak"}]},
        {"id": "rd/task_l2_s3", "meta": {"layout": 2, "seed": 3}, "messages": [{"role": "user", "content": "pick cup"}]},
        {"id": "lp2/task_s1", "meta": {"layout": 1, "seed": 1}, "messages": [{"role": "user", "content": "place book"}]},
    ]
    calib_jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    out_dir = tmp_path / "q38_fc_v4_fp8_calib_mtp"
    plan = export_calibrated_fp8_model(
        model_dir=tmp_path / "base_bf16_mtp",
        calib_jsonl=calib_jsonl,
        output_dir=out_dir,
        num_calibration_samples=16,
        dry_run=True,
    )
    assert plan["dry_run"] is True
    assert plan["data_stats"]["kept"] == 2
    assert plan["data_stats"]["skipped_eval_leak"] == 1
    assert plan["recipe"]["preserve_mtp_bf16"] is True
    for pat in DEFAULT_IGNORE_PATTERNS:
        assert pat in plan["recipe"]["ignore"]
