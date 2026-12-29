#!/usr/bin/env python3
"""Yinhe PAI DLC (H200) job submission wrapper for flashcua_rua.

Strictly enforces:
- Hard <= 16 concurrent H200 GPUs across workspace 696563 (resource quotam1od1nmgo75).
- Delegates authentication & submission to `/mnt/project/humanoid-vla/agentic-rtc/ops/yinhe_dlc_submit.py`.
- Strictly targets Yinhe H200 DLC pods; zero legacy async flags / zero /dev/shm paths.
"""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True

import argparse
from pathlib import Path
import shlex
import subprocess
from typing import Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from flashcua_rua.config import (
    VALID_ABLATION_IDS,
    VALID_BENCHES,
    VALID_R2_MODES,
    VALID_THINKING_MODES,
    is_dev_shm_path,
    validate_no_forbidden_flags,
    validate_serving_profile_name,
)

YINHE_SUBMIT_SCRIPT = Path("/mnt/project/humanoid-vla/agentic-rtc/ops/yinhe_dlc_submit.py")
DEFAULT_REMOTE_REPO = Path("/mnt/project/humanoid-vla/tcz/flashcua_rua")
DEFAULT_WORKSPACE_ID = "696563"
DEFAULT_RESOURCE_ID = "quotam1od1nmgo75"
HARD_MAX_H200_GPUS = 16


def _reject_shm(val: str, label: str) -> str:
    if val and is_dev_shm_path(val):
        raise ValueError(f"{label} must not resolve inside /dev/shm: {val!r}")
    return val


def build_entry_command(args: argparse.Namespace) -> str:
    repo_root = _reject_shm(args.remote_repo, "remote_repo")
    entry_sh = f"{repo_root.rstrip('/')}/scripts/dlc_robodojo_hexashell.sh"
    parts: list[str] = [
        "bash",
        entry_sh,
        "--bench",
        args.bench,
        "--ablation",
        args.ablation,
        "--serving-profile",
        validate_serving_profile_name(args.serving_profile),
        "--max-turns",
        str(args.max_turns),
        "--budget-s",
        str(args.budget_s),
        "--topology",
        args.topology,
    ]
    if args.manifest:
        parts.extend(["--manifest", _reject_shm(args.manifest, "manifest")])
    if args.out_dir:
        parts.extend(["--out-dir", _reject_shm(args.out_dir, "out_dir")])
    if args.workers > 0:
        parts.extend(["--workers", str(args.workers)])
    if args.episodes_limit > 0:
        parts.extend(["--episodes-limit", str(args.episodes_limit)])
    if args.r2_mode:
        parts.extend(["--r2-mode", args.r2_mode])
    if args.thinking_mode:
        parts.extend(["--thinking-mode", args.thinking_mode])
    if args.history_reasoning is True:
        parts.append("--history-reasoning")
    elif args.history_reasoning is False:
        parts.append("--no-history-reasoning")
    if args.compact_prompt is True:
        parts.append("--compact-prompt")
    elif args.compact_prompt is False:
        parts.append("--no-compact-prompt")
    if args.raw_flashcua_no_tools is True:
        parts.append("--raw-flashcua-no-tools")
    elif args.raw_flashcua_no_tools is False:
        parts.append("--no-raw-flashcua-no-tools")
    if args.duplex_tail_prefill is True:
        parts.append("--duplex-tail-prefill")
    elif args.duplex_tail_prefill is False:
        parts.append("--no-duplex-tail-prefill")
    if args.ast_lookahead is True:
        parts.append("--ast-lookahead")
    elif args.ast_lookahead is False:
        parts.append("--no-ast-lookahead")
    if args.code_as_guard is True:
        parts.append("--code-as-guard")
    elif args.code_as_guard is False:
        parts.append("--no-code-as-guard")
    if args.tri_speed_router is True:
        parts.append("--tri-speed-router")
    elif args.tri_speed_router is False:
        parts.append("--no-tri-speed-router")
    if args.model_path:
        parts.extend(["--model-path", _reject_shm(args.model_path, "model_path")])
    if args.served_model_name:
        parts.extend(["--served-model-name", args.served_model_name])
    if args.max_model_len > 0:
        parts.extend(["--max-model-len", str(args.max_model_len)])
    if args.jpeg_quality > 0:
        parts.extend(["--jpeg-quality", str(args.jpeg_quality)])
    if args.max_tokens > 0:
        parts.extend(["--max-tokens", str(args.max_tokens)])
    if args.images_max > 0:
        parts.extend(["--images-max", str(args.images_max)])
    if args.images_low > 0:
        parts.extend(["--images-low", str(args.images_low)])
    if args.gpu_memory_utilization > 0:
        parts.extend(["--gpu-memory-utilization", str(args.gpu_memory_utilization)])
    if args.vllm_extra_args:
        parts.extend(["--vllm-extra-args", args.vllm_extra_args])
    return " ".join(shlex.quote(p) for p in parts)


def _run_yinhe_cli(cli_args: Sequence[str]) -> int:
    if not YINHE_SUBMIT_SCRIPT.is_file():
        raise FileNotFoundError(
            f"Yinhe DLC wrapper not found at {YINHE_SUBMIT_SCRIPT}; run this command on dsw-8gpu."
        )
    cmd = [sys.executable, "-B", str(YINHE_SUBMIT_SCRIPT), *cli_args]
    return int(subprocess.call(cmd))


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="submit_yinhe_h200.py",
        description="Submit & manage flashcua_rua Yinhe H200 DLC jobs (hard <= 16 concurrent H200 cap)",
    )
    ap.add_argument("--workspace-id", default=DEFAULT_WORKSPACE_ID)
    ap.add_argument("--resource-id", default=DEFAULT_RESOURCE_ID)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("active", help="Check active H200 GPU usage vs 16-GPU cap")

    sp = sub.add_parser("submit", help="Submit a flashcua_rua H200 DLC job")
    sp.add_argument("--name", required=True, help="DLC job DisplayName")
    sp.add_argument("--gpus", type=int, default=4, choices=(1, 2, 4, 8))
    sp.add_argument("--pods", type=int, default=1)
    sp.add_argument("--bench", required=True, choices=VALID_BENCHES)
    sp.add_argument("--ablation", default="A7", choices=VALID_ABLATION_IDS)
    sp.add_argument("--manifest", default="")
    sp.add_argument("--out-dir", default="")
    sp.add_argument("--remote-repo", default=str(DEFAULT_REMOTE_REPO))
    sp.add_argument("--workers", type=int, default=0)
    sp.add_argument("--serving-profile", default="fp8_kvfp8_ngram")
    sp.add_argument("--episodes-limit", type=int, default=0)
    sp.add_argument("--max-turns", type=int, default=40)
    sp.add_argument("--budget-s", type=float, default=600.0)
    sp.add_argument("--r2-mode", default="", choices=("",) + VALID_R2_MODES)
    sp.add_argument("--thinking-mode", default="", choices=("",) + VALID_THINKING_MODES)
    sp.add_argument("--history-reasoning", dest="history_reasoning", action="store_true", default=None)
    sp.add_argument("--no-history-reasoning", dest="history_reasoning", action="store_false")
    sp.add_argument("--compact-prompt", dest="compact_prompt", action="store_true", default=None)
    sp.add_argument("--no-compact-prompt", dest="compact_prompt", action="store_false")
    sp.add_argument("--raw-flashcua-no-tools", dest="raw_flashcua_no_tools", action="store_true", default=None)
    sp.add_argument("--no-raw-flashcua-no-tools", dest="raw_flashcua_no_tools", action="store_false")
    sp.add_argument("--duplex-tail-prefill", dest="duplex_tail_prefill", action="store_true", default=None)
    sp.add_argument("--no-duplex-tail-prefill", dest="duplex_tail_prefill", action="store_false")
    sp.add_argument("--ast-lookahead", dest="ast_lookahead", action="store_true", default=None)
    sp.add_argument("--no-ast-lookahead", dest="ast_lookahead", action="store_false")
    sp.add_argument("--code-as-guard", dest="code_as_guard", action="store_true", default=None)
    sp.add_argument("--no-code-as-guard", dest="code_as_guard", action="store_false")
    sp.add_argument("--tri-speed-router", dest="tri_speed_router", action="store_true", default=None)
    sp.add_argument("--no-tri-speed-router", dest="tri_speed_router", action="store_false")
    sp.add_argument("--model-path", default="")
    sp.add_argument("--served-model-name", default="")
    sp.add_argument("--max-model-len", type=int, default=0)
    sp.add_argument("--jpeg-quality", type=int, default=0)
    sp.add_argument("--max-tokens", type=int, default=0)
    sp.add_argument("--images-max", type=int, default=0)
    sp.add_argument("--images-low", type=int, default=0)
    sp.add_argument("--topology", default="default", choices=("default", "coloc", "tp2"))
    sp.add_argument("--gpu-memory-utilization", type=float, default=0.0)
    sp.add_argument("--vllm-extra-args", default="")
    sp.add_argument("--max-runtime-min", type=int, default=180)
    sp.add_argument("--priority", type=int, default=9)
    sp.add_argument("--dry-run", action="store_true")
    sp.add_argument("--wait", action="store_true")
    sp.add_argument("--poll-s", type=int, default=15)

    st = sub.add_parser("status", help="Get DLC job status")
    st.add_argument("job_id")

    lg = sub.add_parser("logs", help="Fetch DLC job logs")
    lg.add_argument("job_id")
    lg.add_argument("--max-lines", type=int, default=120)

    wt = sub.add_parser("wait", help="Wait for DLC job completion")
    wt.add_argument("job_id")
    wt.add_argument("--poll-s", type=int, default=15)
    wt.add_argument("--logs", action="store_true")

    stp = sub.add_parser("stop", help="Stop a running DLC job")
    stp.add_argument("job_id")

    return ap


def main(argv: Sequence[str] | None = None) -> int:
    raw = list(argv) if argv is not None else sys.argv[1:]
    validate_no_forbidden_flags(raw)
    args = _build_parser().parse_args(raw)
    base_cli = ["--workspace-id", args.workspace_id, "--resource-id", args.resource_id]

    if args.cmd == "active":
        return _run_yinhe_cli([*base_cli, "active"])
    if args.cmd == "status":
        return _run_yinhe_cli([*base_cli, "status", args.job_id])
    if args.cmd == "logs":
        return _run_yinhe_cli([*base_cli, "logs", args.job_id, "--max-lines", str(args.max_lines)])
    if args.cmd == "wait":
        wt_args = [*base_cli, "wait", args.job_id, "--poll-s", str(args.poll_s)]
        if args.logs:
            wt_args.append("--logs")
        return _run_yinhe_cli(wt_args)
    if args.cmd == "stop":
        return _run_yinhe_cli([*base_cli, "stop", args.job_id])

    total_gpus = int(args.gpus) * int(args.pods)
    if total_gpus < 1 or total_gpus > HARD_MAX_H200_GPUS:
        raise SystemExit(
            f"ABORT: requested H200 GPUs ({total_gpus}) exceeds hard cap {HARD_MAX_H200_GPUS}"
        )

    entry_cmd = build_entry_command(args)
    submit_cli = [
        *base_cli,
        "submit",
        "--name",
        args.name,
        "--gpus",
        str(args.gpus),
        "--pods",
        str(args.pods),
        "--max-runtime-min",
        str(args.max_runtime_min),
        "--priority",
        str(args.priority),
        "--command",
        entry_cmd,
    ]
    if args.dry_run:
        if not YINHE_SUBMIT_SCRIPT.is_file():
            print(
                f"[DRY-RUN submit_yinhe_h200] workspace={args.workspace_id} resource={args.resource_id} "
                f"gpus={args.gpus} pods={args.pods} name={args.name}\ncommand: {entry_cmd}"
            )
            return 0
        submit_cli.append("--dry-run")
    if args.wait:
        submit_cli.extend(["--wait", "--poll-s", str(args.poll_s)])
    if not args.wait and args.poll_s != 15:
        submit_cli.extend(["--poll-s", str(args.poll_s)])
    return _run_yinhe_cli(submit_cli)


if __name__ == "__main__":
    raise SystemExit(main())
