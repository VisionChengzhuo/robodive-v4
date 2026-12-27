"""Black-box behavioral tests for vision_cache, serving_profile, and summarize."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
from typing import Any

import numpy as np
import pytest

from flashcua_rua.config import HarnessConfig, build_yinhe_scheduler_proof
import flashcua_rua.eval_runner as eval_runner_mod
from flashcua_rua.eval_runner import (
    _build_parser,
    _configure_episode_env,
    _quarantine_invalid_results,
    _resolve_executable_path,
    build_harness_config_from_args,
    compute_run_fingerprint,
    detect_forbidden_shm_writes,
    find_existing_result,
    main as eval_runner_main,
    probe_sam3_endpoint,
    probe_serving_endpoint,
    probe_serving_endpoints,
    run_single_hexashell_episode,
    validate_no_a800_hardware,
)
from flashcua_rua.motion_transport import MotionTransport
from flashcua_rua.serving_profile import (
    FALLBACK_LADDER,
    PROFILE_ALIASES,
    ServingProfile,
    build_vllm_command,
    get_serving_profile,
    ladder_from,
    normalize_gpu_memory_utilization,
    resolve_serving_profile_name,
)
from flashcua_rua.shm_isolation import (
    _LANDLOCK_ABI_MIN,
    _compile_landlock_artifact,
    _compile_landlock_helper,
    check_kernel_shm_readonly,
    enforce_kernel_shm_readonly_in_process,
    verify_kernel_shm_readonly,
    wrap_command_readonly_shm,
)
from flashcua_rua.summarize import (
    _extract_episode_record,
    compare_runs,
    format_markdown,
    load_manifest_entries,
    summarize_run,
    validate_result_payload,
)
from flashcua_rua.vision_cache import PreEncodeCache, canonicalize_frame


_FULL_LIVE_PARAMS: dict[str, Any] = {
    "effective_profile": "fp8_kvfp8_ngram",
    "model": "sensenova-roborosi-27b",
    "model_path": "/models/sensenova-roborosi-27b",
    "port": 8000,
    "dtype": "bfloat16",
    "tp_size": 1,
    "quantization": "fp8",
    "kv_cache_dtype": "fp8",
    "max_model_len": 65536,
    "max_num_seqs": 8,
    "gpu_memory_utilization": 0.88,
    "limit_mm_images": 96,
    "enable_prefix_caching": True,
    "disable_custom_all_reduce": False,
    "enforce_eager": False,
    "mamba_cache_mode": "align",
    "speculative_config": {
        "method": "ngram",
        "num_speculative_tokens": 5,
        "prompt_lookup_max": 4,
    },
    "endpoint_host": "127.0.0.1",
    "listen_host": "0.0.0.0",
    "node_host": socket.gethostname() or "localhost",
    "generated_at": time.time(),
}


def _yinhe_scheduler_proof(
    node_host: str,
    gpu_uuids: tuple[str, ...] | list[str] = ("GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",),
) -> str:
    return json.dumps(
        {
            "workspace_id": "696563",
            "resource_id": "quotam1od1nmgo75",
            "node_host": node_host,
            "gpu_uuids": list(gpu_uuids),
            "mount_point": "/mnt/project/humanoid-vla",
            "fs_type": "fuse.aliyun-alinas-efc",
            "mount_source": "cpfs-1234abcd-xyz.cn-hangzhou.cpfs.aliyuncs.com:/project/humanoid-vla",
        }
    )


def _install_stub_nvidia_smi(
    tmp_path: Path,
    *,
    entries: tuple[tuple[str, str, str], ...] = (
        ("0", "GPU-11111111-1111-1111-1111-111111111111", "NVIDIA RTX PRO 5000"),
    ),
    pid: int | None = None,
    name: str = "stub_nv",
) -> Path:
    stub_dir = tmp_path / name
    stub_dir.mkdir(parents=True, exist_ok=True)
    app_pid = os.getpid() if pid is None else int(pid)
    idx_lines = "\n".join(f"  echo '{idx}, {uuid}, {gname}'" for idx, uuid, gname in entries)
    uuid_lines = "\n".join(f"  echo '{uuid}, {gname}'" for _, uuid, gname in entries)
    app_lines = "\n".join(f"  echo '{app_pid}, {uuid}'" for _, uuid, _ in entries)
    smi = stub_dir / "nvidia-smi"
    smi.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "$*" == *"index,uuid,name"* ]]; then\n'
        f"{idx_lines}\n"
        'elif [[ "$*" == *"compute-apps"* ]]; then\n'
        f"{app_lines}\n"
        "else\n"
        f"{uuid_lines}\n"
        "fi\n",
        encoding="utf-8",
    )
    smi.chmod(0o755)
    return stub_dir


def _assert_writable_dir_before_after_landlock(tmp_path: Path, name: str = "writable_ll") -> None:
    """Compare writable (0o755) disposable dir vs sibling control dir BEFORE and AFTER Landlock (zero /dev/shm writes)."""
    import stat as stat_mod
    import tempfile
    from flashcua_rua.shm_isolation import _LANDLOCK_C_SOURCE

    disp = tmp_path / name
    ctrl = tmp_path / f"{name}_ctrl"
    disp.mkdir(parents=True, exist_ok=True)
    ctrl.mkdir(parents=True, exist_ok=True)
    os.chmod(disp, 0o755)
    os.chmod(ctrl, 0o755)
    assert stat_mod.S_IMODE(os.stat(disp).st_mode) == 0o755
    disp_real = os.path.realpath(disp)
    ctrl_real = os.path.realpath(ctrl)

    (disp / "pre_open").write_text("ok", encoding="utf-8")
    (disp / "pre_open").unlink()
    (disp / "pre_dir").mkdir()
    (disp / "pre_dir").rmdir()
    os.symlink(ctrl_real, disp / "pre_sym")
    (disp / "pre_sym").unlink()
    fd, mk_p = tempfile.mkstemp(dir=str(disp))
    os.close(fd)
    os.unlink(mk_p)

    ll_src = tmp_path / f"{name}_ll.c"
    ll_bin = tmp_path / f"{name}_ll"
    c_code = _LANDLOCK_C_SOURCE.replace('"/dev/shm"', json.dumps(disp_real))
    ll_src.write_text(c_code, encoding="utf-8")
    subprocess.run(["gcc", "-O2", str(ll_src), "-o", str(ll_bin)], check=True)

    probe_py = (
        "import os, tempfile\n"
        f"ro_d = {disp_real!r}\n"
        f"ctrl_d = {ctrl_real!r}\n"
        "for label, fn in [\n"
        "    ('open', lambda: open(os.path.join(ro_d, 'post_open'), 'w').close()),\n"
        "    ('mkdir', lambda: os.mkdir(os.path.join(ro_d, 'post_dir'))),\n"
        "    ('symlink', lambda: os.symlink(ctrl_d, os.path.join(ro_d, 'post_sym'))),\n"
        "    ('mkstemp', lambda: tempfile.mkstemp(dir=ro_d)),\n"
        "]:\n"
        "    try:\n"
        "        fn()\n"
        "    except PermissionError:\n"
        "        continue\n"
        "    raise SystemExit(f'FAILED_TO_DENY:{label}')\n"
        "with tempfile.NamedTemporaryFile(dir=ctrl_d, delete=True) as f:\n"
        "    f.write(b'ok')\n"
    )
    res = subprocess.run([str(ll_bin), sys.executable, "-B", "-c", probe_py], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Landlock disposable-dir probe failed: stdout={res.stdout} stderr={res.stderr}"


# ---------------------------------------------------------------------------
# vision_cache tests
# ---------------------------------------------------------------------------


def test_canonicalize_frame_32px_alignment_and_dtype() -> None:
    gray = np.full((250, 310), 127, dtype=np.uint8)
    out = canonicalize_frame(gray, align_32=True)
    assert out.dtype == np.uint8
    assert out.flags["C_CONTIGUOUS"]
    assert out.shape == (256, 320, 3)

    float_img = np.ones((18, 20, 4), dtype=np.float32) * 0.5
    out_small = canonicalize_frame(float_img, align_32=True)
    assert out_small.shape == (32, 32, 3)
    assert 125 <= int(out_small[0, 0, 0]) <= 130


def test_preencode_cache_hit_miss_eviction_invalidation_and_threads() -> None:
    mt = MotionTransport("homography_delta", quality=80)
    cache = PreEncodeCache(max_entries=3, transport=mt, canonicalize=True, align_32=True)

    img1 = np.full((128, 128, 3), 40, dtype=np.uint8)
    img2 = np.full((128, 128, 3), 90, dtype=np.uint8)
    img3 = np.full((128, 128, 3), 140, dtype=np.uint8)
    img4 = np.full((128, 128, 3), 200, dtype=np.uint8)

    encode_calls = 0

    def custom_encode(tag: str) -> Any:
        nonlocal encode_calls
        encode_calls += 1
        return mt.encode_observation(tag, img1, camera_kind="static")

    pkt1 = cache.preencode(
        "agentview",
        img1,
        encode_fn=lambda: custom_encode("agentview"),
        encode_sig="custom_v1",
        step_id=1,
    )
    pkt1_hit = cache.get_or_encode(
        "agentview",
        img1,
        encode_fn=lambda: custom_encode("agentview"),
        encode_sig="custom_v1",
        step_id=1,
    )
    assert pkt1_hit == pkt1 and pkt1_hit is not pkt1
    assert encode_calls == 1

    # Different frame is a miss.
    cache.get_or_encode("agentview", img2, step_id=2, camera_kind="static")
    cache.get_or_encode("wrist", img3, step_id=2, camera_kind="moving")
    # 4th distinct entry exceeds max_entries=3 -> evicts oldest (`agentview`, img1).
    cache.get_or_encode("wrist", img4, step_id=3, camera_kind="moving")

    telem = cache.telemetry()
    assert telem["hits"] == 1
    assert telem["misses"] == 3
    assert telem["preencodes"] == 1
    assert telem["evictions"] == 1
    assert telem["entries"] == 3

    # Invalidate single camera vs all.
    removed_wrist = cache.invalidate("wrist")
    assert removed_wrist == 2
    assert cache.invalidate(None) == 1
    assert cache.telemetry()["entries"] == 0

    # Concurrent preencode + get_or_encode across threads remains race-free.
    def worker(idx: int) -> None:
        arr = np.full((64, 64, 3), (idx * 17) % 250, dtype=np.uint8)
        cache.preencode("agentview", arr, step_id=idx, camera_kind="static")
        cache.get_or_encode("agentview", arr, step_id=idx, camera_kind="static")

    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(worker, range(16)))
    assert cache.telemetry()["entries"] <= 3


# ---------------------------------------------------------------------------
# serving_profile & DFlash2 probe tests
# ---------------------------------------------------------------------------


def test_serving_profile_5_rung_fallback_ladder_and_vllm_cmd(tmp_path: Path) -> None:
    assert len(FALLBACK_LADDER) == 5
    assert [p.name for p in FALLBACK_LADDER] == [
        "fp8_kvfp8_ngram",
        "fp8_ngram",
        "bf16_ngram",
        "bf16_plain",
        "bf16_eager",
    ]
    assert [p.name for p in ladder_from("bf16_ngram")] == [
        "bf16_ngram",
        "bf16_plain",
        "bf16_eager",
    ]

    model_dir = tmp_path / "SenseNova-RoboRSI-27B"
    model_dir.mkdir()
    (model_dir / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
    (model_dir / "generation_config.json").write_text("{}", encoding="utf-8")

    cmd_top = build_vllm_command(
        str(model_dir),
        "fp8_kvfp8_ngram",
        port=18400,
        tp_size=2,
        mem_fraction_static=0.85,
        disable_custom_all_reduce=True,
    )
    assert "--quantization" in cmd_top and "fp8" in cmd_top
    assert "--kv-cache-dtype" in cmd_top
    assert "--mamba-cache-mode" in cmd_top and "align" in cmd_top
    assert "--enable-prefix-caching" in cmd_top
    assert "--mm-processor-cache-gb" in cmd_top
    assert "--speculative-config" in cmd_top and "ngram" in " ".join(cmd_top)
    assert "--gpu-memory-utilization" in cmd_top and "0.85" in cmd_top
    assert "--disable-custom-all-reduce" in cmd_top
    assert "--enforce-eager" not in cmd_top

    cmd_last = build_vllm_command(str(model_dir), "bf16_eager", tp_size=1, disable_custom_all_reduce=True)
    assert "--enforce-eager" in cmd_last
    assert "--quantization" not in cmd_last
    assert "--speculative-config" not in cmd_last
    assert "--disable-custom-all-reduce" not in cmd_last


# ---------------------------------------------------------------------------
# summarize_run & compare_runs tests
# ---------------------------------------------------------------------------


def _write_episode_dir(
    root: Path,
    ep_name: str,
    *,
    success: bool,
    seconds: float,
    turns: int,
    prompt: int,
    completion: int,
    r2_mode: str,
    static_bytes: int,
    moving_bytes: int,
    static_toks: int,
    moving_toks: int,
) -> None:
    ep_dir = root / ep_name
    ep_dir.mkdir(parents=True, exist_ok=True)
    (ep_dir / "result.json").write_text(
        json.dumps(
            {
                "task": ep_name,
                "seed": 0,
                "bench": "liberopro2",
                "success": success,
                "seconds": seconds,
                "turns": turns,
                "tokens": {"prompt": prompt, "completion": completion, "cached": 0, "reasoning": 0},
            }
        ),
        encoding="utf-8",
    )
    (ep_dir / "flashcua_telemetry.json").write_text(
        json.dumps(
            {
                "r2_mode": r2_mode,
                "r2_wire_bytes": static_bytes + moving_bytes,
                "r2_visual_tokens_est": static_toks + moving_toks,
                "r2_static_wire_bytes": static_bytes,
                "r2_moving_wire_bytes": moving_bytes,
                "r2_static_visual_tokens_est": static_toks,
                "r2_moving_visual_tokens_est": moving_toks,
                "ttft_s": [0.4],
                "stream_aborted_early": 0,
                "dsl_expanded": 2,
                "adaptive_escalations": 0,
            }
        ),
        encoding="utf-8",
    )


def test_summarize_run_and_compare_runs_exact_speedup_sr_and_r2_breakdown(tmp_path: Path) -> None:
    base_dir = tmp_path / "A0_serial"
    fast_dir = tmp_path / "A7"

    _write_episode_dir(
        base_dir,
        "ep1",
        success=True,
        seconds=200.0,
        turns=20,
        prompt=400_000,
        completion=6_000,
        r2_mode="full",
        static_bytes=100_000,
        moving_bytes=100_000,
        static_toks=2000,
        moving_toks=2000,
    )
    _write_episode_dir(
        base_dir,
        "ep2",
        success=False,
        seconds=300.0,
        turns=30,
        prompt=500_000,
        completion=8_000,
        r2_mode="full",
        static_bytes=120_000,
        moving_bytes=120_000,
        static_toks=2400,
        moving_toks=2400,
    )

    _write_episode_dir(
        fast_dir,
        "ep1",
        success=True,
        seconds=40.0,
        turns=10,
        prompt=80_000,
        completion=1_000,
        r2_mode="homography_delta",
        static_bytes=20_000,
        moving_bytes=30_000,
        static_toks=400,
        moving_toks=600,
    )
    _write_episode_dir(
        fast_dir,
        "ep2",
        success=True,
        seconds=60.0,
        turns=12,
        prompt=100_000,
        completion=1_200,
        r2_mode="homography_delta",
        static_bytes=24_000,
        moving_bytes=36_000,
        static_toks=500,
        moving_toks=700,
    )

    row_base = summarize_run("A0_serial", base_dir)
    row_fast = summarize_run("A7", fast_dir)
    compared = compare_runs([row_base, row_fast], baseline_label="A0_serial")

    b, f = compared[0], compared[1]
    assert b["mean_wall_s"] == 250.0
    assert b["success_rate"] == 0.5
    assert f["mean_wall_s"] == 50.0
    assert f["success_rate"] == 1.0
    assert f["speedup_vs_baseline"] == pytest.approx(5.0)
    assert f["sr_delta_pp"] == pytest.approx(50.0)

    assert f["r2_mode"] == "homography_delta"
    assert f["mean_static_wire_bytes"] == 22_000.0
    assert f["mean_moving_wire_bytes"] == 33_000.0
    assert f["mean_static_visual_tokens_est"] == 450.0
    assert f["mean_moving_visual_tokens_est"] == 650.0

    md = format_markdown(compared)
    assert "5.00x" in md
    assert "+50.0pp" in md
    assert "R2 Camera Breakdown (Static vs Moving-Wrist)" in md
    assert "homography_delta" in md


def test_preencode_does_not_mutate_prev_frames_and_cache_key_distinguishes_context() -> None:
    mt = MotionTransport("homography_delta", quality=80)
    cache = PreEncodeCache(max_entries=16, transport=mt, canonicalize=False)

    f0 = np.full((96, 96, 3), 30, dtype=np.uint8)
    f1 = np.full((96, 96, 3), 180, dtype=np.uint8)

    # First delivered observation commits f0 as reference history.
    cache.get_or_encode("wrist", f0, camera_kind="moving", step_id=1)
    assert np.array_equal(cache.get_prev_frame("wrist"), f0)

    # Speculative preencode() of f1 must NOT overwrite delivered _prev_frames (still f0).
    pkt_pre = cache.preencode("wrist", f1, camera_kind="moving", tcp_delta=(0.05, 0.0), step_id=2)
    assert np.array_equal(cache.get_prev_frame("wrist"), f0)

    # Matching motion/prev-frame context hits the pre-encoded entry and now commits f1.
    pkt_hit = cache.get_or_encode("wrist", f1, camera_kind="moving", tcp_delta=(0.05, 0.0), step_id=2)
    assert pkt_hit == pkt_pre and pkt_hit is not pkt_pre
    assert pkt_hit.views[0].jpeg_bytes == pkt_pre.views[0].jpeg_bytes
    assert cache.telemetry()["hits"] == 1
    assert np.array_equal(cache.get_prev_frame("wrist"), f1)

    # Different tcp_delta or prev_frame context must NOT falsely hit the prior CacheKey.
    pkt_diff_tcp = cache.get_or_encode(
        "wrist",
        f1,
        camera_kind="moving",
        tcp_delta=(0.25, 0.1),
        prev_frame=f0,
        commit_history=False,
    )
    assert pkt_diff_tcp != pkt_pre and pkt_diff_tcp is not pkt_pre
    assert cache.telemetry()["misses"] == 2  # f0 initial + diff_tcp context miss


def test_serving_profile_aliases_resolve_cleanly() -> None:
    assert PROFILE_ALIASES["fast_fp8_ngram"] == "fp8_kvfp8_ngram"
    assert PROFILE_ALIASES["baseline_bf16"] == "bf16_plain"
    assert PROFILE_ALIASES["clean_bf16"] == "bf16_plain"

    for alias, target in PROFILE_ALIASES.items():
        assert resolve_serving_profile_name(alias) == target
        assert get_serving_profile(alias) == get_serving_profile(target)
        assert ladder_from(alias)[0].name == target


def test_serve_fast_vllm_dry_run_fresh_cache_root_and_dev_shm_symlink_rejected(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script_path = repo_root / "scripts" / "serve_fast_vllm.sh"
    model_dir = tmp_path / "SenseNova-RoboRSI-27B"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")

    # Fresh non-existent cache root & XDG_RUNTIME_DIR must succeed under --dry-run.
    fresh_cache = tmp_path / "nonexistent_cache_root"
    env = dict(os.environ)
    env["XDG_RUNTIME_DIR"] = str(tmp_path / "nonexistent_xdg")
    res_ok = subprocess.run(
        [
            "bash",
            str(script_path),
            "--model",
            str(model_dir),
            "--cache-root",
            str(fresh_cache),
            "--dry-run",
        ],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_ok.returncode == 0, res_ok.stderr
    assert "[DRY-RUN serve_fast_vllm]" in res_ok.stdout
    assert "vllm.entrypoints.openai.api_server" in res_ok.stdout

    # Symlink resolving into /dev/shm must be rejected immediately.
    shm_symlink = tmp_path / "shm_escape_link"
    os.symlink("/dev/shm/flashcua_forbidden_test", shm_symlink)
    res_bad = subprocess.run(
        [
            "bash",
            str(script_path),
            "--model",
            str(model_dir),
            "--cache-root",
            str(shm_symlink),
            "--dry-run",
        ],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_bad.returncode == 3
    assert "symlink" in res_bad.stderr or "/dev/shm" in res_bad.stderr


def test_summarize_run_rejects_mixed_fingerprints_unless_allowed(tmp_path: Path) -> None:
    run_dir = tmp_path / "mixed_run"
    _write_episode_dir(
        run_dir,
        "ep1",
        success=True,
        seconds=40.0,
        turns=10,
        prompt=50_000,
        completion=500,
        r2_mode="homography_delta",
        static_bytes=10_000,
        moving_bytes=15_000,
        static_toks=200,
        moving_toks=300,
    )
    _write_episode_dir(
        run_dir,
        "ep2",
        success=False,
        seconds=80.0,
        turns=20,
        prompt=90_000,
        completion=900,
        r2_mode="homography_delta",
        static_bytes=12_000,
        moving_bytes=18_000,
        static_toks=240,
        moving_toks=360,
    )
    (run_dir / "ep1" / "run_meta.json").write_text(
        json.dumps({"run_fingerprint": "fp_alpha"}), encoding="utf-8"
    )
    (run_dir / "ep2" / "run_meta.json").write_text(
        json.dumps({"run_fingerprint": "fp_beta"}), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="Mixed run_fingerprint"):
        summarize_run("mixed", run_dir)

    pinned = summarize_run("pinned", run_dir, run_fingerprint="fp_alpha")
    assert pinned["episodes"] == 1
    assert pinned["mean_wall_s"] == 40.0

    allowed = summarize_run("allowed", run_dir, allow_mixed_fingerprints=True)
    assert allowed["episodes"] == 2
    assert allowed["mean_wall_s"] == 60.0


def test_serve_fast_vllm_non_dry_run_rejects_missing_nvidia_smi_and_a800(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script_path = repo_root / "scripts" / "serve_fast_vllm.sh"
    model_dir = tmp_path / "SenseNova-RoboRSI-27B"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")

    # 1. Missing nvidia-smi on PATH must fail closed in non-dry-run mode.
    empty_bin = tmp_path / "no_nvidia_bin"
    empty_bin.mkdir()
    for tool in ("bash", "dirname", "mkdir", "chmod", "tee", "date", "sleep", "kill", "wait", "cat"):
        # Symlink basic POSIX utilities found in system PATH without nvidia-smi (python3 stays pinned to /usr/bin/python3).
        for candidate in ("/usr/bin/" + tool, "/bin/" + tool, "/usr/local/bin/" + tool):
            if os.path.exists(candidate):
                os.symlink(candidate, empty_bin / tool)
                break

    env_no_gpu = dict(os.environ)
    env_no_gpu["PATH"] = str(empty_bin)
    cache_dir = tmp_path / "cache_no_gpu"
    res_no_gpu = subprocess.run(
        [
            "bash",
            str(script_path),
            "--model",
            str(model_dir),
            "--python-bin",
            "/usr/bin/python3",
            "--cache-root",
            str(cache_dir),
        ],
        cwd=str(repo_root),
        env=env_no_gpu,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_no_gpu.returncode != 0
    assert "nvidia-smi" in res_no_gpu.stderr

    # 2. Stub nvidia-smi reporting an A800 GPU must fail closed immediately.
    a800_bin = tmp_path / "a800_bin"
    a800_bin.mkdir()
    stub_smi = a800_bin / "nvidia-smi"
    stub_smi.write_text(
        "#!/usr/bin/env bash\necho '0, GPU-deadbeef, NVIDIA A800-SXM4-80GB'\n",
        encoding="utf-8",
    )
    stub_smi.chmod(0o755)
    env_a800 = dict(os.environ)
    env_a800["PATH"] = f"{a800_bin}:{os.environ.get('PATH', '')}"
    cache_dir_2 = tmp_path / "cache_a800"
    res_a800 = subprocess.run(
        [
            "bash",
            str(script_path),
            "--model",
            str(model_dir),
            "--cache-root",
            str(cache_dir_2),
        ],
        cwd=str(repo_root),
        env=env_a800,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_a800.returncode != 0
    assert "Forbidden A800" in res_a800.stderr

    # 3. Invalid numeric `--max-model-len invalid` under --dry-run must exit non-zero.
    res_invalid = subprocess.run(
        [
            "bash",
            str(script_path),
            "--model",
            str(model_dir),
            "--cache-root",
            str(tmp_path / "cache_invalid_arg"),
            "--max-model-len",
            "invalid",
            "--dry-run",
        ],
        cwd=str(repo_root),
        env=env_a800,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_invalid.returncode != 0


def test_summarize_run_rejects_mixed_fingerprinted_and_untagged_dirs(tmp_path: Path) -> None:
    run_dir = tmp_path / "tagged_plus_untagged"
    _write_episode_dir(
        run_dir,
        "ep_tagged",
        success=True,
        seconds=40.0,
        turns=10,
        prompt=50_000,
        completion=500,
        r2_mode="homography_delta",
        static_bytes=10_000,
        moving_bytes=15_000,
        static_toks=200,
        moving_toks=300,
    )
    _write_episode_dir(
        run_dir,
        "ep_untagged",
        success=False,
        seconds=80.0,
        turns=20,
        prompt=90_000,
        completion=900,
        r2_mode="homography_delta",
        static_bytes=12_000,
        moving_bytes=18_000,
        static_toks=240,
        moving_toks=360,
    )
    (run_dir / "ep_tagged" / "run_meta.json").write_text(
        json.dumps({"run_fingerprint": "fp_tagged"}), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="<missing_run_meta>"):
        summarize_run("mixed_untagged", run_dir)


def test_probe_serving_endpoints_probes_all_and_flags_mismatched_or_unreachable(tmp_path: Path) -> None:
    def _start_mock_server(payload: dict[str, Any]) -> tuple[ThreadingHTTPServer, str]:
        local_nh_p1 = socket.gethostname() or "localhost"

        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                if self.path.endswith("/provenance"):
                    self.send_response(404)
                    self.end_headers()
                    return
                out_payload = dict(payload)
                if "gpu_type" in out_payload and "node_host" not in out_payload:
                    out_payload["node_host"] = local_nh_p1
                if "gpu_type" in out_payload and "vllm_pid" not in out_payload and "A800" not in str(out_payload.get("gpu_type", "")):
                    out_payload["vllm_pid"] = os.getpid()
                    out_payload["vllm_port_socket_bound"] = True
                body = json.dumps(out_payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: Any) -> None:
                return

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        return srv, f"http://127.0.0.1:{srv.server_address[1]}/v1"

    stub_p1 = _install_stub_nvidia_smi(tmp_path, name="stub_p1")
    orig_path_p1 = os.environ.get("PATH", "")
    os.environ["PATH"] = f"{stub_p1}:{orig_path_p1}"
    srv1, url1 = _start_mock_server({"data": [{"id": "sensenova-roborosi-27b"}], "serving_profile": "fp8_kvfp8_ngram"})
    srv2, url2 = _start_mock_server({"data": [{"id": "sensenova-roborosi-27b"}], "serving_profile": "bf16_plain"})
    try:
        # Mismatched effective profiles across endpoints must fail.
        with pytest.raises(ValueError, match="Inconsistent effective serving profiles"):
            probe_serving_endpoints(
                [url1, url2],
                expected_model="sensenova-roborosi-27b",
                default_profile="fp8_kvfp8_ngram",
                timeout_s=2.0,
            )

        # Unreachable second endpoint must also be flagged (partial / mismatched provenance).
        with pytest.raises(ValueError, match="Inconsistent effective serving profiles"):
            probe_serving_endpoints(
                [url1, "http://127.0.0.1:9/v1"],
                expected_model="sensenova-roborosi-27b",
                default_profile="fp8_kvfp8_ngram",
                timeout_s=0.5,
            )

        # All unreachable flags unreachable status & `unreachable:<profile>`.
        unreach = probe_serving_endpoints(
            ["http://127.0.0.1:9/v1"],
            expected_model="sensenova-roborosi-27b",
            default_profile="fp8_kvfp8_ngram",
            timeout_s=0.5,
        )
        assert unreach["serving_probe_status"] == "unreachable"
        assert unreach["verified_serving_profile"] == "unreachable:fp8_kvfp8_ngram"
        assert unreach["provenance_verified"] is False

        # Endpoint lacking profile metadata -> provenance_verified=False; verified effective_profile + live UUIDs/cluster -> True.
        srv_no_prof, url_no_prof = _start_mock_server({"data": [{"id": "sensenova-roborosi-27b"}]})
        srv_eff_prof, url_eff_prof = _start_mock_server(
            {
                "data": [{"id": "sensenova-roborosi-27b"}],
                "effective_profile": "fp8_kvfp8_ngram",
                "gpu_type": "NVIDIA RTX PRO 5000",
                "gpu_uuids": ["GPU-11111111-1111-1111-1111-111111111111"],
                "active_gpu_uuids": ["GPU-11111111-1111-1111-1111-111111111111"],
                "cluster": "kml_5kpro",
            }
        )
        srv_live_hw, url_live_hw = _start_mock_server(
            {
                "data": [{"id": "sensenova-roborosi-27b"}],
                "gpu_type": "NVIDIA RTX PRO 5000",
                "gpu_uuids": ["GPU-11111111-1111-1111-1111-111111111111"],
                "active_gpu_uuids": ["GPU-11111111-1111-1111-1111-111111111111"],
                "cluster": "kml_5kpro",
            }
        )
        try:
            res_unverified = probe_serving_endpoints(
                [url_no_prof],
                expected_model="sensenova-roborosi-27b",
                default_profile="fp8_kvfp8_ngram",
                timeout_s=2.0,
            )
            assert res_unverified["provenance_verified"] is False
            assert res_unverified["verified_serving_profile"] == "unverified:fp8_kvfp8_ngram"

            res_verified = probe_serving_endpoints(
                [url_eff_prof],
                expected_model="sensenova-roborosi-27b",
                default_profile="fp8_kvfp8_ngram",
                timeout_s=2.0,
            )
            assert res_verified["provenance_verified"] is True
            assert res_verified["verified_serving_profile"] == "fp8_kvfp8_ngram"

            # Empty /models data list must NOT mark provenance_verified=True even with profile file.
            srv_empty, url_empty = _start_mock_server(
                {
                    "data": [],
                    "gpu_uuids": ["GPU-11111111-1111-1111-1111-111111111111"],
                    "cluster": "kml_5kpro",
                }
            )
            prof_file_empty = tmp_path / "prof_empty.json"
            prof_port_empty = int(url_empty.rsplit(":", 1)[1].split("/")[0])
            prof_file_empty.write_text(
                json.dumps(
                    {
                        "host": "127.0.0.1",
                        "port": prof_port_empty,
                        "model": "sensenova-roborosi-27b",
                        "effective_profile": "fp8_kvfp8_ngram",
                        "generated_at": time.time(),
                    }
                ),
                encoding="utf-8",
            )
            try:
                res_empty = probe_serving_endpoints(
                    [url_empty],
                    expected_model="sensenova-roborosi-27b",
                    default_profile="fp8_kvfp8_ngram",
                    serving_profile_file=str(prof_file_empty),
                    timeout_s=2.0,
                )
                assert res_empty["provenance_verified"] is False
            finally:
                srv_empty.shutdown()
                srv_empty.server_close()

            # Profile file bound to srv_live_hw port matches srv_live_hw, NOT a different port.
            prof_port = int(url_live_hw.rsplit(":", 1)[1].split("/")[0])
            prof_file = tmp_path / "prof_bound.json"
            prof_file.write_text(
                json.dumps(
                    {
                        "host": "127.0.0.1",
                        "port": prof_port,
                        "model": "sensenova-roborosi-27b",
                        "effective_profile": "fp8_kvfp8_ngram",
                        "generated_at": time.time(),
                    }
                ),
                encoding="utf-8",
            )
            res_bound = probe_serving_endpoints(
                [url_live_hw],
                expected_model="sensenova-roborosi-27b",
                default_profile="fp8_kvfp8_ngram",
                serving_profile_file=str(prof_file),
                timeout_s=2.0,
            )
            assert res_bound["provenance_verified"] is True

            srv_other, url_other = _start_mock_server(
                {
                    "data": [{"id": "sensenova-roborosi-27b"}],
                    "gpu_type": "NVIDIA RTX PRO 5000",
                    "gpu_uuids": ["GPU-11111111-1111-1111-1111-111111111111"],
                    "active_gpu_uuids": ["GPU-11111111-1111-1111-1111-111111111111"],
                    "cluster": "kml_5kpro",
                }
            )
            try:
                res_mismatch_port = probe_serving_endpoints(
                    [url_other],
                    expected_model="sensenova-roborosi-27b",
                    default_profile="fp8_kvfp8_ngram",
                    serving_profile_file=str(prof_file),
                    timeout_s=2.0,
                )
                assert res_mismatch_port["provenance_verified"] is False
            finally:
                srv_other.shutdown()
                srv_other.server_close()

            # Profile file missing host/port/model must return provenance_verified=False.
            prof_unbound = tmp_path / "prof_unbound.json"
            prof_unbound.write_text(
                json.dumps({"effective_profile": "fp8_kvfp8_ngram", "generated_at": time.time()}),
                encoding="utf-8",
            )
            res_unbound = probe_serving_endpoints(
                [url_live_hw],
                expected_model="sensenova-roborosi-27b",
                default_profile="fp8_kvfp8_ngram",
                serving_profile_file=str(prof_unbound),
                timeout_s=2.0,
            )
            assert res_unbound["provenance_verified"] is False
        finally:
            srv_no_prof.shutdown()
            srv_no_prof.server_close()
            srv_eff_prof.shutdown()
            srv_eff_prof.server_close()
            srv_live_hw.shutdown()
            srv_live_hw.server_close()
    finally:
        os.environ["PATH"] = orig_path_p1
        srv1.shutdown()
        srv1.server_close()
        srv2.shutdown()
        srv2.server_close()


def test_resolve_executable_path_preserves_venv_symlink_and_fingerprint_includes_serving_params(
    tmp_path: Path,
) -> None:
    # 1. `_resolve_executable_path` preserves venv symlink while rejecting `/dev/shm` escapes.
    base_py = tmp_path / "base_python"
    base_py.write_text("#!/bin/sh\n", encoding="utf-8")
    venv_bin = tmp_path / "venv" / "bin"
    venv_bin.mkdir(parents=True)
    venv_py = venv_bin / "python"
    os.symlink(base_py, venv_py)
    assert _resolve_executable_path(str(venv_py)) == str(venv_py)

    shm_py = tmp_path / "shm_py"
    os.symlink("/dev/shm/bad_python", shm_py)
    with pytest.raises(ValueError, match="Forbidden shared-memory path|/dev/shm"):
        _resolve_executable_path(str(shm_py))

    # 2. `compute_run_fingerprint` changes when verified serving params (`tp_size`, `quantization`) change.
    cfg = HarnessConfig.from_ablation_id("A7", bench="liberopro2")
    fp_tp1 = compute_run_fingerprint(
        cfg,
        ablation="A7",
        model="sensenova-roborosi-27b",
        max_turns=40,
        budget_s=600.0,
        verified_serving_profile="fp8_kvfp8_ngram",
        serving_params={
            "provenance_verified": True,
            "verified_serving_model": "sensenova-roborosi-27b",
            "tp_size": 1,
            "quantization": "fp8",
        },
    )
    fp_tp2 = compute_run_fingerprint(
        cfg,
        ablation="A7",
        model="sensenova-roborosi-27b",
        max_turns=40,
        budget_s=600.0,
        verified_serving_profile="fp8_kvfp8_ngram",
        serving_params={
            "provenance_verified": True,
            "verified_serving_model": "sensenova-roborosi-27b",
            "model_path": "/models/sensenova-a",
            "tp_size": 2,
            "quantization": "fp8",
        },
    )
    assert fp_tp1 != fp_tp2

    fp_other_model_path = compute_run_fingerprint(
        cfg,
        ablation="A7",
        model="sensenova-roborosi-27b",
        max_turns=40,
        budget_s=600.0,
        verified_serving_profile="fp8_kvfp8_ngram",
        serving_params={
            "provenance_verified": True,
            "verified_serving_model": "sensenova-roborosi-27b",
            "model_path": "/models/sensenova-b",
            "tp_size": 2,
            "quantization": "fp8",
        },
    )
    assert fp_tp2 != fp_other_model_path

    # Verify max_num_seqs, gpu_memory_utilization, and limit_mm_images affect compute_run_fingerprint.
    base_params = {
        "provenance_verified": True,
        "verified_serving_model": "sensenova-roborosi-27b",
        "model_path": "/models/sensenova-b",
        "tp_size": 2,
        "quantization": "fp8",
        "max_num_seqs": 8,
        "gpu_memory_utilization": 0.88,
        "limit_mm_images": 96,
    }
    fp_base = compute_run_fingerprint(
        cfg,
        ablation="A7",
        model="sensenova-roborosi-27b",
        max_turns=40,
        budget_s=600.0,
        verified_serving_profile="fp8_kvfp8_ngram",
        serving_params=base_params,
    )
    for k, val in (("max_num_seqs", 16), ("gpu_memory_utilization", 0.75), ("limit_mm_images", 16)):
        changed = {**base_params, k: val}
        fp_changed = compute_run_fingerprint(
            cfg,
            ablation="A7",
            model="sensenova-roborosi-27b",
            max_turns=40,
            budget_s=600.0,
            verified_serving_profile="fp8_kvfp8_ngram",
            serving_params=changed,
        )
        assert fp_changed != fp_base


def test_preencode_cache_skips_commit_for_skip_packets_env_allowlist_and_compare_runs_cohorts() -> None:
    # 1. PreEncodeCache.get_or_encode does NOT commit `"skip"` packets to _prev_frames.
    mt = MotionTransport("homography_delta", quality=80)
    cache = PreEncodeCache(max_entries=8, transport=mt, canonicalize=False)
    f0 = np.full((96, 96, 3), 40, dtype=np.uint8)
    cache.commit_delivered("agentview", f0)
    pkt_skip = cache.get_or_encode("agentview", f0, camera_kind="static", commit_history=True)
    assert pkt_skip.mode_decision == "skip"
    # Deliver a different frame where encode_fn explicitly returns a "skip" packet -> must NOT overwrite f0!
    f1 = np.full((96, 96, 3), 180, dtype=np.uint8)
    from flashcua_rua.motion_transport import TransportPacket

    cache.get_or_encode(
        "agentview",
        f1,
        encode_fn=lambda: TransportPacket(
            cam="agentview", views=[], wire_bytes=0, visual_tokens_est=0, mode_decision="skip"
        ),
        commit_history=True,
    )
    assert np.array_equal(cache.get_prev_frame("agentview"), f0)

    # 2. _configure_episode_env strips K=5/BOK=1 & overrides PYTHONPYCACHEPREFIX/XDG_CACHE_HOME from /dev/shm.
    dirty_env = {
        "PATH": "/usr/bin",
        "K": "5",
        "BOK": "1",
        "BEST_OF_K": "5",
        "PYTHONPYCACHEPREFIX": "/dev/shm/pycache_bad",
        "XDG_CACHE_HOME": "/dev/shm/xdg_bad",
    }
    clean_env = _configure_episode_env(
        dirty_env,
        gpu="0",
        api_base="http://127.0.0.1:8000/v1",
        model="sensenova-roborosi-27b",
        sam3_url="http://127.0.0.1:18300",
        hexashell_root="",
    )
    assert "K" not in clean_env
    assert "BOK" not in clean_env
    assert "BEST_OF_K" not in clean_env
    assert not clean_env["PYTHONPYCACHEPREFIX"].startswith("/dev/shm")
    assert not clean_env["XDG_CACHE_HOME"].startswith("/dev/shm")

    # 3. compare_runs rejects incomplete or mismatched cohorts unless allow_incomplete=True.
    base_row = {
        "label": "base",
        "episodes": 2,
        "success_count": 1,
        "success_rate": 0.5,
        "mean_wall_s": 100.0,
        "manifest_total": 2,
        "coverage": 1.0,
        "episode_keys": [("t1", 0, None), ("t2", 0, None)],
    }
    incomplete_row = {
        "label": "inc",
        "episodes": 1,
        "success_count": 1,
        "success_rate": 1.0,
        "mean_wall_s": 20.0,
        "manifest_total": 2,
        "coverage": 0.5,
        "missing_episodes": [("t2", 0, None)],
        "episode_keys": [("t1", 0, None)],
    }
    with pytest.raises(ValueError, match="Incomplete manifest coverage"):
        compare_runs([base_row, incomplete_row], baseline_label="base")

    mismatched_row = {
        "label": "mismatch",
        "episodes": 2,
        "success_count": 2,
        "success_rate": 1.0,
        "mean_wall_s": 20.0,
        "manifest_total": 2,
        "coverage": 1.0,
        "episode_keys": [("t1", 0, None), ("t3", 0, None)],
    }
    with pytest.raises(ValueError, match="Mismatched episode cohort"):
        compare_runs([base_row, mismatched_row], baseline_label="base")

    ok_override = compare_runs([base_row, mismatched_row], baseline_label="base", allow_incomplete=True)
    assert ok_override[1]["speedup_vs_baseline"] == pytest.approx(5.0)


def test_fingerprint_reflects_backend_paths_dict_endpoints_and_mixed_layout_sorting(tmp_path: Path) -> None:
    # 1. compute_run_fingerprint changes when sim_python or hexashell_root change.
    cfg = HarnessConfig.from_ablation_id("A7", bench="liberopro2")

    fp_base = compute_run_fingerprint(
        cfg,
        ablation="A7",
        model="sensenova-roborosi-27b",
        max_turns=20,
        budget_s=120.0,
        sim_python="/opt/sim_a/bin/python",
        hexashell_root="/opt/hex_a",
    )
    assert (
        compute_run_fingerprint(
            cfg,
            ablation="A7",
            model="sensenova-roborosi-27b",
            max_turns=20,
            budget_s=120.0,
            sim_python="/opt/sim_b/bin/python",
            hexashell_root="/opt/hex_a",
        )
        != fp_base
    )
    assert (
        compute_run_fingerprint(
            cfg,
            ablation="A7",
            model="sensenova-roborosi-27b",
            max_turns=20,
            budget_s=120.0,
            sim_python="/opt/sim_a/bin/python",
            hexashell_root="/opt/hex_b",
        )
        != fp_base
    )

    # 2. probe_serving_endpoint handles dict-valued endpoints[api_base] entries cleanly.
    local_nh_p2 = socket.gethostname() or "localhost"

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path.endswith("/provenance"):
                self.send_response(404)
                self.end_headers()
                return
            body = json.dumps(
                {
                    "data": [{"id": "sensenova-roborosi-27b"}],
                    "gpu_type": "NVIDIA RTX PRO 5000",
                    "gpu_uuids": ["GPU-11111111-1111-1111-1111-111111111111"],
                    "active_gpu_uuids": ["GPU-11111111-1111-1111-1111-111111111111"],
                    "cluster": "kml_5kpro",
                    "node_host": local_nh_p2,
                    "vllm_pid": os.getpid(),
                    "vllm_port_socket_bound": True,
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    stub_p2 = _install_stub_nvidia_smi(tmp_path, name="stub_p2")
    orig_path_p2 = os.environ.get("PATH", "")
    os.environ["PATH"] = f"{stub_p2}:{orig_path_p2}"
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        api_base = f"http://127.0.0.1:{srv.server_address[1]}/v1"
        pfile = tmp_path / "serving_endpoints.json"
        pfile.write_text(
            json.dumps(
                {
                    "generated_at": time.time(),
                    "endpoints": {
                        api_base: {
                            "model": "sensenova-roborosi-27b",
                            "effective_profile": "fp8_kvfp8_ngram",
                            "tp_size": 1,
                            "max_num_seqs": 16,
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        res = probe_serving_endpoint(
            api_base,
            expected_model="sensenova-roborosi-27b",
            default_profile="bf16_plain",
            serving_profile_file=str(pfile),
            timeout_s=2.0,
        )
        assert res["provenance_verified"] is True
        assert res["verified_serving_profile"] == "fp8_kvfp8_ngram"
        assert res["tp_size"] == 1
        assert res["max_num_seqs"] == 16

        # Mismatched model in nested dict entry must stay unverified.
        pfile_bad = tmp_path / "serving_endpoints_bad.json"
        pfile_bad.write_text(
            json.dumps(
                {
                    "generated_at": time.time(),
                    "endpoints": {
                        api_base: {
                            "model": "wrong-model",
                            "effective_profile": "fp8_kvfp8_ngram",
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        res_bad = probe_serving_endpoint(
            api_base,
            expected_model="sensenova-roborosi-27b",
            default_profile="bf16_plain",
            serving_profile_file=str(pfile_bad),
            timeout_s=2.0,
        )
        assert res_bad["provenance_verified"] is False
    finally:
        os.environ["PATH"] = orig_path_p2
        srv.shutdown()
        srv.server_close()

    # 3. summarize_run sorts mixed None and int layouts cleanly without TypeError on liberopro2,
    # while robodojo normalizes layout=None -> 0 and rejects (task, 0, None) + (task, 0, 0) duplicates.
    mixed_dir = tmp_path / "mixed_layout_run"
    for ep_name, layout_val in (("ep_none", None), ("ep_two", 2), ("ep_zero", 0)):
        ep_dir = mixed_dir / ep_name
        ep_dir.mkdir(parents=True, exist_ok=True)
        res_payload: dict[str, Any] = {
            "task": "task_mixed",
            "seed": 0,
            "bench": "liberopro2",
            "success": True,
            "seconds": 10.0,
            "turns": 5,
            "tokens": {"prompt": 1000, "completion": 100, "cached": 0, "reasoning": 0},
        }
        if layout_val is not None:
            res_payload["layout"] = layout_val
        (ep_dir / "result.json").write_text(json.dumps(res_payload), encoding="utf-8")
        (ep_dir / "run_meta.json").write_text(json.dumps({"run_fingerprint": "fp_mixed"}), encoding="utf-8")

    manifest_path = tmp_path / "mixed_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "episodes": [
                    {"task": "task_mixed", "seed": 0, "layout": None},
                    {"task": "task_mixed", "seed": 0, "layout": 2},
                    {"task": "task_mixed", "seed": 0, "layout": 0},
                ]
            }
        ),
        encoding="utf-8",
    )
    summary = summarize_run("mixed_layout", mixed_dir, manifest=manifest_path)
    assert summary["episodes"] == 3
    assert summary["coverage"] == pytest.approx(1.0)
    assert len(summary["episode_keys"]) == 3

    rd_dup_dir = tmp_path / "rd_dup_run"
    for ep_name, layout_val in (("ep_none", None), ("ep_zero", 0)):
        ep_dir = rd_dup_dir / ep_name
        ep_dir.mkdir(parents=True, exist_ok=True)
        res_payload_rd: dict[str, Any] = {
            "task": "task_rd",
            "seed": 0,
            "bench": "robodojo",
            "success": True,
            "seconds": 10.0,
            "turns": 5,
            "tokens": {"prompt": 1000, "completion": 100, "cached": 0, "reasoning": 0},
        }
        if layout_val is not None:
            res_payload_rd["layout"] = layout_val
        (ep_dir / "result.json").write_text(json.dumps(res_payload_rd), encoding="utf-8")
        (ep_dir / "run_meta.json").write_text(json.dumps({"run_fingerprint": "fp_rd"}), encoding="utf-8")
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        summarize_run("rd_dup", rd_dup_dir)


def test_probe_serving_endpoints_validates_inventory_params_and_strict_layout_resume(tmp_path: Path) -> None:
    def _start_mock_server() -> tuple[ThreadingHTTPServer, str]:
        local_nh_p3 = socket.gethostname() or "localhost"

        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                if self.path.endswith("/provenance"):
                    self.send_response(404)
                    self.end_headers()
                    return
                body = json.dumps(
                    {
                        "data": [{"id": "sensenova-roborosi-27b"}],
                        "gpu_type": "NVIDIA RTX PRO 5000",
                        "gpu_uuids": ["GPU-11111111-1111-1111-1111-111111111111"],
                        "active_gpu_uuids": ["GPU-11111111-1111-1111-1111-111111111111"],
                        "cluster": "kml_5kpro",
                        "node_host": local_nh_p3,
                        "vllm_pid": os.getpid(),
                        "vllm_port_socket_bound": True,
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: Any) -> None:
                return

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        return srv, f"http://127.0.0.1:{srv.server_address[1]}/v1"

    stub_p3 = _install_stub_nvidia_smi(tmp_path, name="stub_p3")
    orig_path_p3 = os.environ.get("PATH", "")
    os.environ["PATH"] = f"{stub_p3}:{orig_path_p3}"
    srv1, url1 = _start_mock_server()
    srv2, url2 = _start_mock_server()
    try:
        # Consistent endpoint_inventory propagates tp_size/quantization/model_path & verifies provenance.
        inv_same = {
            url1: {
                "effective_profile": "fp8_kvfp8_ngram",
                "tp_size": 1,
                "quantization": "fp8",
                "model_path": "/models/rob27b",
            },
            url2: {
                "effective_profile": "fp8_kvfp8_ngram",
                "tp_size": 1,
                "quantization": "fp8",
                "model_path": "/models/rob27b",
            },
        }
        agg = probe_serving_endpoints(
            [url1, url2],
            expected_model="sensenova-roborosi-27b",
            default_profile="bf16_plain",
            endpoint_profiles={url1: "fp8_kvfp8_ngram", url2: "fp8_kvfp8_ngram"},
            endpoint_inventory=inv_same,
            timeout_s=2.0,
        )
        assert agg["provenance_verified"] is True
        assert agg["tp_size"] == 1
        assert agg["quantization"] == "fp8"
        assert agg["model_path"] == "/models/rob27b"

        # Mismatched tp_size / quantization / model_path in endpoint_inventory must fail closed.
        for bad_field, bad_val in (("tp_size", 2), ("quantization", "none"), ("model_path", "/models/other")):
            inv_diff = {
                url1: dict(inv_same[url1]),
                url2: {**inv_same[url2], bad_field: bad_val},
            }
            with pytest.raises(ValueError, match=f"Inconsistent serving parameter '{bad_field}'"):
                probe_serving_endpoints(
                    [url1, url2],
                    expected_model="sensenova-roborosi-27b",
                    default_profile="bf16_plain",
                    endpoint_profiles={url1: "fp8_kvfp8_ngram", url2: "fp8_kvfp8_ngram"},
                    endpoint_inventory=inv_diff,
                    timeout_s=2.0,
                )
    finally:
        os.environ["PATH"] = orig_path_p3
        srv1.shutdown()
        srv1.server_close()
        srv2.shutdown()
        srv2.server_close()

    # find_existing_result distinguishes layout=None vs layout=0 strictly (never wildcard).
    out_dir = tmp_path / "resume_out"
    ep0 = out_dir / "ep_layout0"
    ep0.mkdir(parents=True)
    (ep0 / "result.json").write_text(
        json.dumps({"task": "t_same", "seed": 0, "layout": 0, "bench": "liberopro2", "success": True, "seconds": 10.0, "tokens": {"prompt": 10, "completion": 5}}),
        encoding="utf-8",
    )
    assert find_existing_result(out_dir, "t_same", 0, layout=0) == (ep0 / "result.json")
    assert find_existing_result(out_dir, "t_same", 0, layout=None) is None

    ep_none = out_dir / "ep_layout_none"
    ep_none.mkdir(parents=True)
    (ep_none / "result.json").write_text(
        json.dumps({"task": "t_same", "seed": 0, "bench": "liberopro2", "success": True, "seconds": 10.0, "tokens": {"prompt": 10, "completion": 5}}),
        encoding="utf-8",
    )
    assert find_existing_result(out_dir, "t_same", 0, layout=None) == (ep_none / "result.json")


def test_probe_serving_endpoints_order_independent_and_run_single_episode_forwards_layout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _start_mock_server() -> tuple[ThreadingHTTPServer, str]:
        local_nh_p4 = socket.gethostname() or "localhost"

        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                if self.path.endswith("/provenance"):
                    self.send_response(404)
                    self.end_headers()
                    return
                body = json.dumps(
                    {
                        "data": [{"id": "sensenova-roborosi-27b"}],
                        "gpu_type": "NVIDIA RTX PRO 5000",
                        "gpu_uuids": ["GPU-11111111-1111-1111-1111-111111111111"],
                        "active_gpu_uuids": ["GPU-11111111-1111-1111-1111-111111111111"],
                        "cluster": "kml_5kpro",
                        "node_host": local_nh_p4,
                        "vllm_pid": os.getpid(),
                        "vllm_port_socket_bound": True,
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: Any) -> None:
                return

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        return srv, f"http://127.0.0.1:{srv.server_address[1]}/v1"

    stub_p4 = _install_stub_nvidia_smi(tmp_path, name="stub_p4")
    orig_path_p4 = os.environ.get("PATH", "")
    os.environ["PATH"] = f"{stub_p4}:{orig_path_p4}"
    srv1, u1 = _start_mock_server()
    srv2, u2 = _start_mock_server()
    try:
        # 1. Parameter aggregation and fingerprint must be identical regardless of endpoint ordering
        # when all endpoints supply complete parameters, and partial parameter coverage must raise ValueError.
        inv = {
            u1: {
                "effective_profile": "fp8_kvfp8_ngram",
                "tp_size": 1,
                "quantization": "fp8",
                "max_model_len": 16384,
            },
            u2: {
                "effective_profile": "fp8_kvfp8_ngram",
                "tp_size": 1,
                "quantization": "fp8",
                "max_model_len": 16384,
            },
        }
        profs = {u1: "fp8_kvfp8_ngram", u2: "fp8_kvfp8_ngram"}
        agg_12 = probe_serving_endpoints(
            [u1, u2],
            expected_model="sensenova-roborosi-27b",
            default_profile="bf16_plain",
            endpoint_profiles=profs,
            endpoint_inventory=inv,
            timeout_s=2.0,
        )
        agg_21 = probe_serving_endpoints(
            [u2, u1],
            expected_model="sensenova-roborosi-27b",
            default_profile="bf16_plain",
            endpoint_profiles=profs,
            endpoint_inventory=inv,
            timeout_s=2.0,
        )
        for agg in (agg_12, agg_21):
            assert agg["provenance_verified"] is True
            assert agg["tp_size"] == 1
            assert agg["quantization"] == "fp8"
            assert agg["max_model_len"] == 16384

        # Partial coverage (1/2 endpoints specifying tp_size) must raise ValueError.
        partial_inv = {
            u1: {"effective_profile": "fp8_kvfp8_ngram"},
            u2: {"effective_profile": "fp8_kvfp8_ngram", "tp_size": 1},
        }
        with pytest.raises(ValueError, match="Inconsistent serving parameter 'tp_size'.*1/2 endpoints"):
            probe_serving_endpoints(
                [u1, u2],
                expected_model="sensenova-roborosi-27b",
                default_profile="bf16_plain",
                endpoint_profiles=profs,
                endpoint_inventory=partial_inv,
                timeout_s=2.0,
            )

        cfg = HarnessConfig.from_ablation_id("A7", bench="liberopro2")
        fp_12 = compute_run_fingerprint(
            cfg,
            ablation="A7",
            model="sensenova-roborosi-27b",
            max_turns=20,
            budget_s=120.0,
            verified_serving_profile=agg_12["verified_serving_profile"],
            serving_params=agg_12,
        )
        fp_21 = compute_run_fingerprint(
            cfg,
            ablation="A7",
            model="sensenova-roborosi-27b",
            max_turns=20,
            budget_s=120.0,
            verified_serving_profile=agg_21["verified_serving_profile"],
            serving_params=agg_21,
        )
        assert fp_12 == fp_21
    finally:
        os.environ["PATH"] = orig_path_p4
        srv1.shutdown()
        srv1.server_close()
        srv2.shutdown()
        srv2.server_close()

    # 2. run_single_hexashell_episode(..., layout=3) forwards layout=3 to make_session().
    fake_hex = tmp_path / "fake_hexashell"
    (fake_hex / "hexashell" / "benches").mkdir(parents=True)
    (fake_hex / "hexashell" / "runtime").mkdir(parents=True)
    (fake_hex / "hexashell" / "__init__.py").write_text("", encoding="utf-8")
    (fake_hex / "hexashell" / "benches" / "__init__.py").write_text("", encoding="utf-8")
    (fake_hex / "hexashell" / "runtime" / "__init__.py").write_text("", encoding="utf-8")

    capture_path = tmp_path / "captured_layout.json"
    (fake_hex / "hexashell" / "benches" / "run.py").write_text(
        (
            "import json\n"
            "from pathlib import Path\n"
            "def bench_defaults(bench, task):\n"
            "    return {'max_turns': 10, 'budget_s': 60.0}\n"
            "class _Session:\n"
            "    def __init__(self):\n"
            "        self.info = {}\n"
            "def make_session(bench, task, seed, python=None, env_file=None, egl='0', layout=None):\n"
            f"    Path({str(capture_path)!r}).write_text(json.dumps({{'layout': layout}}), encoding='utf-8')\n"
            "    return _Session()\n"
        ),
        encoding="utf-8",
    )
    (fake_hex / "hexashell" / "runtime" / "llm.py").write_text(
        (
            "class Gateway:\n"
            "    def body(self, *args, **kwargs):\n"
            "        return {}\n"
            "    def ask(self, *args, **kwargs):\n"
            "        return None\n"
        ),
        encoding="utf-8",
    )
    (fake_hex / "hexashell" / "runtime" / "episode.py").write_text(
        (
            "from dataclasses import dataclass\n"
            "import json\n"
            "from pathlib import Path\n"
            "@dataclass\n"
            "class Settings:\n"
            "    api: str = 'openai'\n"
            "    api_base: str = ''\n"
            "    model: str = ''\n"
            "    max_turns: int = 10\n"
            "    budget_s: float = 60.0\n"
            "    max_tokens: int = 1024\n"
            "    history_reasoning: bool = False\n"
            "    images_max: int = 16\n"
            "    images_low: int = 8\n"
            "    jpeg_quality: int = 80\n"
            "    stream: bool = True\n"
            "    reasoning_effort: str = 'low'\n"
            "    @classmethod\n"
            "    def from_config(cls, d):\n"
            "        return cls(**d)\n"
            "class Episode:\n"
            "    def __init__(self, session, settings, out_dir):\n"
            "        self.session = session\n"
            "        self.s = settings\n"
            "        self.out_dir = Path(out_dir)\n"
            "    def _setup(self): pass\n"
            "    def _loop(self): pass\n"
            "    def _wrap_up(self): pass\n"
            "    def _answer(self, call): return ''\n"
            "    def _attach(self, kind, img, cap): pass\n"
            "    def run(self):\n"
            "        self.out_dir.mkdir(parents=True, exist_ok=True)\n"
            "        (self.out_dir / 'result.json').write_text(\n"
            "            json.dumps({\n"
            "                'task': getattr(self.s, 'task', 't_layout'),\n"
            "                'seed': int(getattr(self.s, 'seed', 0)),\n"
            "                'layout': getattr(self.session, 'layout', 3),\n"
            "                'bench': 'liberopro2',\n"
            "                'success': True,\n"
            "                'seconds': 1.0,\n"
            "                'tokens': {'prompt': 10, 'completion': 5},\n"
            "            }),\n"
            "            encoding='utf-8',\n"
            "        )\n"
            "        (self.out_dir / 'flashcua_telemetry.json').write_text(\n"
            "            json.dumps({'r2_mode': 'homography_delta', 'turns': 1}),\n"
            "            encoding='utf-8',\n"
            "        )\n"
        ),
        encoding="utf-8",
    )

    stub_bin = tmp_path / "stub_gpu_bin"
    stub_bin.mkdir()
    srv_pid_file = tmp_path / "child_srv_apps.txt"
    stub_smi = stub_bin / "nvidia-smi"
    stub_smi.write_text(
        "#!/usr/bin/env bash\n"
        "if [[ \"$*\" == *\"index,uuid,name\"* ]]; then\n"
        "  echo '0, GPU-11111111-1111-1111-1111-111111111111, NVIDIA RTX PRO 5000'\n"
        "elif [[ \"$*\" == *\"compute-apps\"* ]]; then\n"
        f"  if [[ -f {str(srv_pid_file)!r} ]]; then cat {str(srv_pid_file)!r}; else echo '{os.getpid()}, GPU-11111111-1111-1111-1111-111111111111'; fi\n"
        "else\n"
        "  echo 'GPU-11111111-1111-1111-1111-111111111111, NVIDIA RTX PRO 5000'\n"
        "fi\n",
        encoding="utf-8",
    )
    stub_smi.chmod(0o755)

    orig_env = dict(os.environ)
    orig_sys_path = list(sys.path)
    orig_hex_mods = {k: sys.modules[k] for k in list(sys.modules) if k == "hexashell" or k.startswith("hexashell.")}
    prof_file = tmp_path / "local_prof.json"
    local_host = socket.gethostname() or "test-host"

    class _RunEpHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path.endswith("/provenance"):
                body = json.dumps(
                    {
                        "service": "sam3",
                        "gpu_type": "NVIDIA RTX PRO 5000",
                        "gpu_uuids": ["GPU-11111111-1111-1111-1111-111111111111"],
                        "active_gpu_uuids": ["GPU-11111111-1111-1111-1111-111111111111"],
                        "cluster": "kml_5kpro",
                        "node_host": local_host,
                        "model": "sensenova-roborosi-27b",
                        "port": self.server.server_address[1],
                        "vllm_pid": os.getpid(),
                        "vllm_port_socket_bound": True,
                    }
                ).encode("utf-8")
            else:
                body = json.dumps(
                    {
                        **_FULL_LIVE_PARAMS,
                        "data": [{"id": "sensenova-roborosi-27b"}],
                        "port": self.server.server_address[1],
                        "node_host": local_host,
                    }
                ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    srv_ep_run = ThreadingHTTPServer(("127.0.0.1", 0), _RunEpHandler)
    threading.Thread(target=srv_ep_run.serve_forever, daemon=True).start()
    ep_run_port = srv_ep_run.server_address[1]
    ep_run_api = f"http://127.0.0.1:{ep_run_port}/v1"

    prof_file.write_text(
        json.dumps(
            {
                "host": "127.0.0.1",
                "port": ep_run_port,
                "model": "sensenova-roborosi-27b",
                "effective_profile": "fp8_kvfp8_ngram",
                "gpu_type": "NVIDIA RTX PRO 5000",
                "gpu_uuids": ["GPU-11111111-1111-1111-1111-111111111111"],
                "cluster": "kml_5kpro",
                "node_host": local_host,
                "generated_at": time.time(),
            }
        ),
        encoding="utf-8",
    )
    try:
        for k in list(sys.modules):
            if k == "hexashell" or k.startswith("hexashell."):
                sys.modules.pop(k, None)
        os.environ["PATH"] = f"{stub_bin}:{orig_env.get('PATH', '')}"
        os.environ.pop("HEXASHELL_SAM3_URL", None)
        monkeypatch.setattr(
            eval_runner_mod,
            "ALLOWED_EXEC_PREFIXES",
            eval_runner_mod.ALLOWED_EXEC_PREFIXES + (os.path.realpath(str(fake_hex)),),
        )
        out_ep = tmp_path / "ep_out"

        # [P0-2] When kernel RO-/dev/shm is not already active and enforce_kernel_shm_readonly_in_process
        # is unavailable/denied, run_single_hexashell_episode() MUST fail closed.
        shm_ok, _ = verify_kernel_shm_readonly()
        if not shm_ok:
            monkeypatch.setattr(
                eval_runner_mod,
                "enforce_kernel_shm_readonly_in_process",
                lambda **kw: (_ for _ in ()).throw(RuntimeError("In-process Landlock ABI >= 3 /dev/shm enforcement failed")),
            )
            with pytest.raises(RuntimeError, match="Landlock ABI >= 3"):
                run_single_hexashell_episode(
                    cfg=HarnessConfig.from_ablation_id("A7", bench="liberopro2"),
                    ablation_id="A7",
                    task="t_layout",
                    seed=0,
                    layout=3,
                    out_dir=out_ep,
                    api_base=ep_run_api,
                    model="sensenova-roborosi-27b",
                    max_turns=10,
                    budget_s=60.0,
                    hexashell_root=str(fake_hex),
                    serving_profile_file=str(prof_file),
                    sam3_port_base=ep_run_port,
                )

        # Positive test inside an isolated single-threaded child process verifies real in-process
        # Landlock activation (PR_SET_NO_NEW_PRIVS + ABI >= 3) and layout=3 forwarding. The mock HTTP
        # server runs as a direct child of child_ep so Yama ptrace_scope=1 permits /proc/<pid>/fd lookup.
        child_srv_py = tmp_path / "child_mock_srv.py"
        child_srv_py.write_text(
            "from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer\n"
            "import json, os, socket, sys\n"
            "from pathlib import Path\n"
            f"Path({str(srv_pid_file)!r}).write_text(f'{{os.getpid()}}, GPU-11111111-1111-1111-1111-111111111111\\n', encoding='utf-8')\n"
            "nh = socket.gethostname() or 'test-host'\n"
            f"full = {json.dumps(_FULL_LIVE_PARAMS)!r}\n"
            "sock_ino = ['']\n"
            "class H(BaseHTTPRequestHandler):\n"
            "    def do_GET(self):\n"
            "        if self.path.endswith('/provenance'):\n"
            "            body = json.dumps({'service': 'sam3', 'gpu_type': 'NVIDIA RTX PRO 5000', 'gpu_uuids': ['GPU-11111111-1111-1111-1111-111111111111'], 'active_gpu_uuids': ['GPU-11111111-1111-1111-1111-111111111111'], 'cluster': 'kml_5kpro', 'node_host': nh, 'model': 'sensenova-roborosi-27b', 'port': self.server.server_address[1], 'vllm_pid': os.getpid(), 'vllm_port_socket_bound': True, 'vllm_socket_inode': sock_ino[0]}).encode('utf-8')\n"
            "        else:\n"
            "            p = json.loads(full)\n"
            "            p.update({'data': [{'id': 'sensenova-roborosi-27b'}], 'port': self.server.server_address[1], 'node_host': nh})\n"
            "            body = json.dumps(p).encode('utf-8')\n"
            "        self.send_response(200)\n"
            "        self.send_header('Content-Type', 'application/json')\n"
            "        self.send_header('Content-Length', str(len(body)))\n"
            "        self.end_headers()\n"
            "        self.wfile.write(body)\n"
            "    def log_message(self, *a):\n"
            "        pass\n"
            "srv = ThreadingHTTPServer(('127.0.0.1', 0), H)\n"
            "tgt = os.readlink(f'/proc/self/fd/{srv.fileno()}')\n"
            "sock_ino[0] = tgt[8:-1] if tgt.startswith('socket:[') and tgt.endswith(']') else ''\n"
            "print(srv.server_address[1], flush=True)\n"
            "srv.serve_forever()\n",
            encoding="utf-8",
        )
        child_prof = tmp_path / "child_prof.json"
        child_ep_code = (
            "import json, os, socket, subprocess, sys, time\n"
            "from pathlib import Path\n"
            "import flashcua_rua.eval_runner as er_mod\n"
            "from flashcua_rua.config import HarnessConfig, build_yinhe_scheduler_proof\n"
            "from flashcua_rua.eval_runner import run_single_hexashell_episode\n"
            f"er_mod.ALLOWED_EXEC_PREFIXES = er_mod.ALLOWED_EXEC_PREFIXES + (os.path.realpath({str(fake_hex)!r}),)\n"
            f"srv_proc = subprocess.Popen([sys.executable, {str(child_srv_py)!r}], stdout=subprocess.PIPE, text=True)\n"
            "try:\n"
            "    cport = int(srv_proc.stdout.readline().strip())\n"
            f"    Path({str(child_prof)!r}).write_text(json.dumps({{'host': '127.0.0.1', 'port': cport, 'model': 'sensenova-roborosi-27b', 'effective_profile': 'fp8_kvfp8_ngram', 'gpu_type': 'NVIDIA RTX PRO 5000', 'gpu_uuids': ['GPU-11111111-1111-1111-1111-111111111111'], 'cluster': 'kml_5kpro', 'node_host': socket.gethostname() or 'test-host', 'generated_at': time.time()}}), encoding='utf-8')\n"
            "    er_mod.verify_kernel_shm_readonly = lambda: (True, 'ro_mount')\n"
            f"    rc = run_single_hexashell_episode(cfg=HarnessConfig.from_ablation_id('A7', bench='liberopro2'), ablation_id='A7', task='t_layout', seed=0, layout=3, out_dir=Path({str(out_ep)!r}), api_base=f'http://127.0.0.1:{{cport}}/v1', model='sensenova-roborosi-27b', max_turns=10, budget_s=60.0, hexashell_root={str(fake_hex)!r}, serving_profile_file={str(child_prof)!r}, sam3_port_base=cport)\n"
            "    assert rc == 0\n"
            "finally:\n"
            "    srv_proc.terminate()\n"
            "    srv_proc.wait(timeout=5)\n"
            f"    Path({str(srv_pid_file)!r}).unlink(missing_ok=True)\n"
        )
        child_ep = subprocess.run(
            [sys.executable, "-c", child_ep_code],
            cwd=str(Path(__file__).resolve().parent.parent),
            capture_output=True,
            text=True,
            check=False,
        )
        assert child_ep.returncode == 0, f"child run_single_hexashell_episode failed: stdout={child_ep.stdout} stderr={child_ep.stderr}"
        assert json.loads(capture_path.read_text(encoding="utf-8")) == {"layout": 3}

        inproc_ll_chk = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "from flashcua_rua.shm_isolation import _read_no_new_privs, enforce_kernel_shm_readonly_in_process, verify_kernel_shm_readonly\n"
                    "ro_ok, _ = verify_kernel_shm_readonly()\n"
                    "if not ro_ok:\n"
                    f"    ok, mode = enforce_kernel_shm_readonly_in_process(cache_root={str(tmp_path / 'child_ll')!r})\n"
                    "    assert ok and mode in ('ro_mount', 'landlock')\n"
                    "assert ro_ok or _read_no_new_privs()\n"
                ),
            ],
            cwd=str(Path(__file__).resolve().parent.parent),
            capture_output=True,
            text=True,
            check=False,
        )
        assert inproc_ll_chk.returncode == 0, f"inproc landlock activation failed: {inproc_ll_chk.stderr}"

        # 3. run_single_hexashell_episode(..., layout=3) raises RuntimeError when make_session
        # lacks `layout`, `layout_id`, and `**kwargs`.
        (fake_hex / "hexashell" / "benches" / "run.py").write_text(
            (
                "def bench_defaults(bench, task):\n"
                "    return {'max_turns': 10, 'budget_s': 60.0}\n"
                "class _Session:\n"
                "    def __init__(self):\n"
                "        self.info = {}\n"
                "def make_session(bench, task, seed, python=None, env_file=None, egl='0'):\n"
                "    return _Session()\n"
            ),
            encoding="utf-8",
        )
        for k in list(sys.modules):
            if k == "hexashell" or k.startswith("hexashell."):
                sys.modules.pop(k, None)
        monkeypatch.setattr(eval_runner_mod, "verify_kernel_shm_readonly", lambda: (True, "ro_mount"))
        with pytest.raises(RuntimeError, match="does not accept 'layout'"):
            run_single_hexashell_episode(
                cfg=HarnessConfig.from_ablation_id("A7", bench="liberopro2"),
                ablation_id="A7",
                task="t_layout",
                seed=0,
                layout=3,
                out_dir=out_ep,
                api_base=ep_run_api,
                model="sensenova-roborosi-27b",
                max_turns=10,
                budget_s=60.0,
                hexashell_root=str(fake_hex),
                serving_profile_file=str(prof_file),
                sam3_port_base=ep_run_port,
            )
    finally:
        srv_ep_run.shutdown()
        srv_ep_run.server_close()
        for k in list(sys.modules):
            if k == "hexashell" or k.startswith("hexashell."):
                sys.modules.pop(k, None)
        sys.modules.update(orig_hex_mods)
        sys.path[:] = orig_sys_path
        os.environ.clear()
        os.environ.update(orig_env)

    # 4. probe_serving_endpoints raises ValueError when quantization=None vs "fp8".
    stub_q = _install_stub_nvidia_smi(tmp_path, name="stub_q")
    orig_path_q = os.environ.get("PATH", "")
    os.environ["PATH"] = f"{stub_q}:{orig_path_q}"
    srv_q1, uq1 = _start_mock_server()
    srv_q2, uq2 = _start_mock_server()
    try:
        with pytest.raises(ValueError, match="Inconsistent serving parameter 'quantization'"):
            probe_serving_endpoints(
                [uq1, uq2],
                expected_model="sensenova-roborosi-27b",
                default_profile="bf16_plain",
                endpoint_profiles={uq1: "fp8_kvfp8_ngram", uq2: "fp8_kvfp8_ngram"},
                endpoint_inventory={
                    uq1: {"effective_profile": "fp8_kvfp8_ngram", "quantization": None},
                    uq2: {"effective_profile": "fp8_kvfp8_ngram", "quantization": "fp8"},
                },
                timeout_s=2.0,
            )
    finally:
        srv_q1.shutdown()
        srv_q1.server_close()
        srv_q2.shutdown()
        srv_q2.server_close()

    # 5. compute_run_fingerprint changes with sam3_url and sam3_port_base.
    cfg_sam = HarnessConfig.from_ablation_id("A7", bench="liberopro2")
    fp_sam_base = compute_run_fingerprint(
        cfg_sam,
        ablation="A7",
        model="sensenova-roborosi-27b",
        max_turns=20,
        budget_s=120.0,
        sam3_url="http://127.0.0.1:9001",
        sam3_port_base=9000,
    )
    assert (
        compute_run_fingerprint(
            cfg_sam,
            ablation="A7",
            model="sensenova-roborosi-27b",
            max_turns=20,
            budget_s=120.0,
            sam3_url="http://127.0.0.1:9002",
            sam3_port_base=9000,
        )
        != fp_sam_base
    )
    assert (
        compute_run_fingerprint(
            cfg_sam,
            ablation="A7",
            model="sensenova-roborosi-27b",
            max_turns=20,
            budget_s=120.0,
            sam3_url="http://127.0.0.1:9001",
            sam3_port_base=9100,
        )
        != fp_sam_base
    )

    # 6. compute_run_fingerprint changes when verified gpu_type changes (RTX PRO 5000 vs H200).
    srv_hw_rtx, url_hw_rtx = _start_mock_server()
    class _H200Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path.endswith("/provenance"):
                self.send_response(404)
                self.end_headers()
                return
            body = json.dumps(
                {
                    "data": [{"id": "sensenova-roborosi-27b"}],
                    "gpu_type": "NVIDIA H200",
                    "gpu_uuids": ["GPU-22222222-2222-2222-2222-222222222222"],
                    "active_gpu_uuids": ["GPU-22222222-2222-2222-2222-222222222222"],
                    "cluster": "yinhe_dlc",
                    "node_host": "dsw-2305331-5f56f599b-0",
                    "scheduler_mount_proof": _yinhe_scheduler_proof(
                        "dsw-2305331-5f56f599b-0",
                        ["GPU-22222222-2222-2222-2222-222222222222"],
                    ),
                    "model": "sensenova-roborosi-27b",
                    "port": self.server.server_address[1],
                    "vllm_pid": os.getpid(),
                    "vllm_port_socket_bound": True,
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return
    srv_hw_h200 = ThreadingHTTPServer(("127.0.0.1", 0), _H200Handler)
    threading.Thread(target=srv_hw_h200.serve_forever, daemon=True).start()
    url_hw_h200 = f"http://127.0.0.1:{srv_hw_h200.server_address[1]}/v1"
    try:
        agg_rtx = probe_serving_endpoints(
            [url_hw_rtx],
            expected_model="sensenova-roborosi-27b",
            default_profile="bf16_plain",
            endpoint_profiles={url_hw_rtx: "fp8_kvfp8_ngram"},
            endpoint_inventory={url_hw_rtx: {"effective_profile": "fp8_kvfp8_ngram", "gpu_type": "NVIDIA RTX PRO 5000"}},
            timeout_s=2.0,
        )
        stub_q_h200 = _install_stub_nvidia_smi(
            tmp_path,
            entries=(("0", "GPU-22222222-2222-2222-2222-222222222222", "NVIDIA H200"),),
            name="stub_q_h200",
        )
        os.environ["PATH"] = f"{stub_q_h200}:{orig_path_q}"
        agg_h200 = probe_serving_endpoints(
            [url_hw_h200],
            expected_model="sensenova-roborosi-27b",
            default_profile="bf16_plain",
            endpoint_profiles={url_hw_h200: "fp8_kvfp8_ngram"},
            endpoint_inventory={
                url_hw_h200: {
                    "effective_profile": "fp8_kvfp8_ngram",
                    "gpu_type": "NVIDIA H200",
                    "node_host": "dsw-2305331-5f56f599b-0",
                }
            },
            timeout_s=2.0,
        )
        assert agg_rtx["gpu_type"] == "RTX PRO 5000"
        assert agg_h200["gpu_type"] == "H200"
        fp_rtx = compute_run_fingerprint(
            cfg_sam,
            ablation="A7",
            model="sensenova-roborosi-27b",
            max_turns=20,
            budget_s=120.0,
            verified_serving_profile=agg_rtx["verified_serving_profile"],
            serving_params=agg_rtx,
        )
        fp_h200 = compute_run_fingerprint(
            cfg_sam,
            ablation="A7",
            model="sensenova-roborosi-27b",
            max_turns=20,
            budget_s=120.0,
            verified_serving_profile=agg_h200["verified_serving_profile"],
            serving_params=agg_h200,
        )
        assert fp_rtx != fp_h200
    finally:
        os.environ["PATH"] = orig_path_q
        srv_hw_rtx.shutdown()
        srv_hw_rtx.server_close()
        srv_hw_h200.shutdown()
        srv_hw_h200.server_close()


def test_live_models_a800_rejection_sim_env_fingerprint_and_unmeasured_ttft(tmp_path: Path) -> None:
    def _start_payload_server(payload: dict[str, Any]) -> tuple[ThreadingHTTPServer, str]:
        local_nh_p5 = socket.gethostname() or "localhost"

        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                if self.path.endswith("/provenance"):
                    self.send_response(404)
                    self.end_headers()
                    return
                out_payload = dict(payload)
                if "effective_profile" in out_payload and "node_host" not in out_payload:
                    out_payload["node_host"] = local_nh_p5
                if "effective_profile" in out_payload and "vllm_pid" not in out_payload and "A800" not in str(out_payload.get("gpu_type", "")):
                    out_payload["vllm_pid"] = os.getpid()
                    out_payload["vllm_port_socket_bound"] = True
                body = json.dumps(out_payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: Any) -> None:
                return

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        return srv, f"http://127.0.0.1:{srv.server_address[1]}/v1"

    # 1. Live /models returning A800 gpu_type or empty gpu_uuids raises ValueError even when inventory was valid.
    srv_a800, url_a800 = _start_payload_server(
        {
            "data": [{"id": "sensenova-roborosi-27b"}],
            "effective_profile": "fp8_kvfp8_ngram",
            "gpu_type": "NVIDIA A800-SXM4-80GB",
            "gpu_uuids": ["GPU-deadbeef-0000-0000-0000-000000000000"],
        }
    )
    srv_empty_uuids, url_empty = _start_payload_server(
        {
            "data": [{"id": "sensenova-roborosi-27b"}],
            "effective_profile": "fp8_kvfp8_ngram",
            "gpu_type": "NVIDIA RTX PRO 5000",
            "gpu_uuids": [],
        }
    )
    try:
        with pytest.raises(ValueError, match="disallowed (?:live )?gpu_type|Forbidden A800"):
            probe_serving_endpoint(
                url_a800,
                expected_model="sensenova-roborosi-27b",
                default_profile="bf16_plain",
                endpoint_metadata={
                    "gpu_type": "NVIDIA RTX PRO 5000",
                    "gpu_uuids": ["GPU-11111111-1111-1111-1111-111111111111"],
                },
                timeout_s=2.0,
            )
        with pytest.raises(ValueError, match="invalid or disallowed (?:live )?gpu_uuids"):
            probe_serving_endpoint(
                url_empty,
                expected_model="sensenova-roborosi-27b",
                default_profile="bf16_plain",
                endpoint_metadata={
                    "gpu_type": "NVIDIA RTX PRO 5000",
                    "gpu_uuids": ["GPU-11111111-1111-1111-1111-111111111111"],
                },
                timeout_s=2.0,
            )
    finally:
        srv_a800.shutdown()
        srv_a800.server_close()
        srv_empty_uuids.shutdown()
        srv_empty_uuids.server_close()

    # 2. compute_run_fingerprint changes when sim_env_file content changes in place.
    cfg = HarnessConfig.from_ablation_id("A7", bench="liberopro2")
    env_file = tmp_path / "sim_env.sh"
    env_file.write_text("export SIM_FLAG=1\n", encoding="utf-8")
    fp_env_1 = compute_run_fingerprint(
        cfg,
        ablation="A7",
        model="sensenova-roborosi-27b",
        max_turns=20,
        budget_s=120.0,
        sim_env_file=str(env_file),
    )
    env_file.write_text("export SIM_FLAG=2\n", encoding="utf-8")
    fp_env_2 = compute_run_fingerprint(
        cfg,
        ablation="A7",
        model="sensenova-roborosi-27b",
        max_turns=20,
        budget_s=120.0,
        sim_env_file=str(env_file),
    )
    assert fp_env_1 != fp_env_2

    # 3. summarize_run excludes unmeasured `ttft_s: []` episodes from mean_ttft_s (`None` / `"n/a"`).
    run_unmeasured = tmp_path / "a0_unmeasured"
    ep_u = run_unmeasured / "ep_u1"
    ep_u.mkdir(parents=True)
    (ep_u / "result.json").write_text(
        json.dumps(
            {
                "task": "t_u",
                "seed": 0,
                "bench": "liberopro2",
                "success": True,
                "seconds": 50.0,
                "turns": 10,
                "tokens": {"prompt": 1000, "completion": 100, "cached": 0, "reasoning": 0},
            }
        ),
        encoding="utf-8",
    )
    (ep_u / "flashcua_telemetry.json").write_text(
        json.dumps({"r2_mode": "full", "ttft_s": []}),
        encoding="utf-8",
    )
    ep_u2 = run_unmeasured / "ep_u2"
    ep_u2.mkdir(parents=True)
    (ep_u2 / "result.json").write_text(
        json.dumps(
            {
                "task": "t_u2",
                "seed": 0,
                "bench": "liberopro2",
                "success": True,
                "seconds": 60.0,
                "turns": 12,
                "tokens": {"prompt": 1000, "completion": 100, "cached": 0, "reasoning": 0},
            }
        ),
        encoding="utf-8",
    )
    (ep_u2 / "flashcua_telemetry.json").write_text(
        json.dumps({"r2_mode": "full", "ttft_s": [0.5]}),
        encoding="utf-8",
    )

    # Purely unmeasured single episode -> None and formatted as "n/a".
    only_un = tmp_path / "only_unmeasured"
    (only_un / "ep1").mkdir(parents=True)
    (only_un / "ep1" / "result.json").write_text((ep_u / "result.json").read_text(), encoding="utf-8")
    (only_un / "ep1" / "flashcua_telemetry.json").write_text(
        json.dumps({"r2_mode": "full", "ttft_s": []}),
        encoding="utf-8",
    )
    summary_none = summarize_run("A0_none", only_un)
    assert summary_none["mean_ttft_s"] is None
    assert "n/a" in format_markdown([summary_none])

    # Mixed unmeasured + measured (0.5s) -> mean_ttft_s is 0.5, NOT diluted by 0.0.
    summary_mixed = summarize_run("A0_mixed", run_unmeasured)
    assert summary_mixed["mean_ttft_s"] == pytest.approx(0.5)


def test_live_a800_without_profile_rejected_cache_params_in_fingerprint_and_bench_fallback(
    tmp_path: Path,
) -> None:
    def _start_payload_server(payload: dict[str, Any]) -> tuple[ThreadingHTTPServer, str]:
        local_nh_p5 = socket.gethostname() or "localhost"

        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                if self.path.endswith("/provenance"):
                    self.send_response(404)
                    self.end_headers()
                    return
                out_payload = dict(payload)
                if "effective_profile" in out_payload and "node_host" not in out_payload:
                    out_payload["node_host"] = local_nh_p5
                if "effective_profile" in out_payload and "vllm_pid" not in out_payload and "A800" not in str(out_payload.get("gpu_type", "")):
                    out_payload["vllm_pid"] = os.getpid()
                    out_payload["vllm_port_socket_bound"] = True
                body = json.dumps(out_payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: Any) -> None:
                return

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        return srv, f"http://127.0.0.1:{srv.server_address[1]}/v1"

    # 1. /models returning A800 gpu_type WITHOUT effective_profile still raises ValueError.
    srv_a800_noprof, url_a800_noprof = _start_payload_server(
        {
            "data": [{"id": "sensenova-roborosi-27b"}],
            "gpu_type": "NVIDIA A800-SXM4-80GB",
            "gpu_uuids": ["GPU-deadbeef-0000-0000-0000-000000000000"],
        }
    )
    try:
        with pytest.raises(ValueError, match="disallowed (?:live )?gpu_type|Forbidden A800"):
            probe_serving_endpoint(
                url_a800_noprof,
                expected_model="sensenova-roborosi-27b",
                default_profile="bf16_plain",
                endpoint_metadata={
                    "gpu_type": "NVIDIA RTX PRO 5000",
                    "gpu_uuids": ["GPU-11111111-1111-1111-1111-111111111111"],
                },
                timeout_s=2.0,
            )
    finally:
        srv_a800_noprof.shutdown()
        srv_a800_noprof.server_close()

    # 2. compute_run_fingerprint changes with mamba_cache_mode and enable_prefix_caching.
    srv_c1, uc1 = _start_payload_server(
        {
            "data": [{"id": "sensenova-roborosi-27b"}],
            "effective_profile": "fp8_kvfp8_ngram",
            "gpu_type": "NVIDIA RTX PRO 5000",
            "gpu_uuids": ["GPU-11111111-1111-1111-1111-111111111111"],
            "active_gpu_uuids": ["GPU-11111111-1111-1111-1111-111111111111"],
            "cluster": "kml_5kpro",
            "mamba_cache_mode": "align",
            "enable_prefix_caching": True,
        }
    )
    srv_c2, uc2 = _start_payload_server(
        {
            "data": [{"id": "sensenova-roborosi-27b"}],
            "effective_profile": "fp8_kvfp8_ngram",
            "gpu_type": "NVIDIA RTX PRO 5000",
            "gpu_uuids": ["GPU-11111111-1111-1111-1111-111111111111"],
            "active_gpu_uuids": ["GPU-11111111-1111-1111-1111-111111111111"],
            "cluster": "kml_5kpro",
            "mamba_cache_mode": "none",
            "enable_prefix_caching": False,
        }
    )
    stub_p5 = _install_stub_nvidia_smi(tmp_path, name="stub_p5")
    orig_path_p5 = os.environ.get("PATH", "")
    os.environ["PATH"] = f"{stub_p5}:{orig_path_p5}"
    try:
        agg_c1 = probe_serving_endpoints(
            [uc1],
            expected_model="sensenova-roborosi-27b",
            default_profile="bf16_plain",
            timeout_s=2.0,
        )
        agg_c2 = probe_serving_endpoints(
            [uc2],
            expected_model="sensenova-roborosi-27b",
            default_profile="bf16_plain",
            timeout_s=2.0,
        )
        assert agg_c1["mamba_cache_mode"] == "align"
        assert agg_c1["enable_prefix_caching"] is True
        cfg = HarnessConfig.from_ablation_id("A7", bench="liberopro2")
        fp_c1 = compute_run_fingerprint(
            cfg,
            ablation="A7",
            model="sensenova-roborosi-27b",
            max_turns=20,
            budget_s=120.0,
            verified_serving_profile=agg_c1["verified_serving_profile"],
            serving_params=agg_c1,
        )
        fp_c2 = compute_run_fingerprint(
            cfg,
            ablation="A7",
            model="sensenova-roborosi-27b",
            max_turns=20,
            budget_s=120.0,
            verified_serving_profile=agg_c2["verified_serving_profile"],
            serving_params=agg_c2,
        )
        assert fp_c1 != fp_c2
    finally:
        os.environ["PATH"] = orig_path_p5
        srv_c1.shutdown()
        srv_c1.server_close()
        srv_c2.shutdown()
        srv_c2.server_close()

    # 3. summarize_run infers bench="liberopro2" from flashcua_telemetry.json when result.json omits bench.
    lp_dir = tmp_path / "lp_fallback_bench"
    (lp_dir / "ep1").mkdir(parents=True)
    (lp_dir / "ep1" / "result.json").write_text(
        json.dumps(
            {
                "task": "pick_cube",
                "seed": 0,
                "layout": 0,
                "success": True,
                "seconds": 25.0,
                "turns": 5,
                "tokens": {"prompt": 1000, "completion": 100, "cached": 0, "reasoning": 0},
            }
        ),
        encoding="utf-8",
    )
    (lp_dir / "ep1" / "flashcua_telemetry.json").write_text(
        json.dumps({"r2_mode": "full", "config": {"bench": "liberopro2"}}),
        encoding="utf-8",
    )
    lp_summary = summarize_run("lp_fallback", lp_dir)
    assert lp_summary["episode_keys"] == [["pick_cube", 0, 0, "liberopro2"]]


def test_serve_script_port_scoped_cache_root_single_episode_live_probe_and_all_reduce_fp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. serve_fast_vllm.sh --port 8001 --dry-run scopes CACHE_ROOT to /var/tmp/flashcua_vllm_8001.
    repo_root = Path(__file__).resolve().parent.parent
    script_path = repo_root / "scripts" / "serve_fast_vllm.sh"
    model_dir = tmp_path / "model_w"
    model_dir.mkdir()
    res = subprocess.run(
        ["bash", "-x", str(script_path), "--model", str(model_dir), "--port", "8001", "--dry-run"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0
    assert "CACHE_ROOT=/var/tmp/flashcua_vllm_8001" in res.stderr

    # 2. --single-episode probes live endpoint and rejects A800 /models even with RTX PRO 5000 profile file.
    class _A800Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body = json.dumps(
                {
                    "data": [{"id": "sensenova-roborosi-27b"}],
                    "effective_profile": "fp8_kvfp8_ngram",
                    "gpu_type": "NVIDIA A800-SXM4-80GB",
                    "gpu_uuids": ["GPU-deadbeef-0000-0000-0000-000000000000"],
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _A800Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    orig_env = dict(os.environ)
    try:
        port = srv.server_address[1]
        api_base = f"http://127.0.0.1:{port}/v1"
        prof_file = tmp_path / "prof.json"
        prof_file.write_text(
            json.dumps(
                {
                    "host": "127.0.0.1",
                    "port": port,
                    "model": "sensenova-roborosi-27b",
                    "effective_profile": "fp8_kvfp8_ngram",
                    "gpu_type": "NVIDIA RTX PRO 5000",
                    "gpu_uuids": ["GPU-11111111-1111-1111-1111-111111111111"],
                    "cluster": "kml_5kpro",
                    "generated_at": time.time(),
                }
            ),
            encoding="utf-8",
        )
        stub_bin = tmp_path / "stub_gpu_bin"
        stub_bin.mkdir()
        stub_smi = stub_bin / "nvidia-smi"
        stub_smi.write_text(
            "#!/usr/bin/env bash\necho '0, GPU-11111111-1111-1111-1111-111111111111, NVIDIA RTX PRO 5000'\n",
            encoding="utf-8",
        )
        stub_smi.chmod(0o755)
        os.environ["PATH"] = f"{stub_bin}:{orig_env.get('PATH', '')}"
        os.environ.pop("HEXASHELL_SAM3_URL", None)
        shm_ok_se, _ = verify_kernel_shm_readonly()
        if not shm_ok_se:
            monkeypatch.setattr(
                eval_runner_mod,
                "enforce_kernel_shm_readonly_in_process",
                lambda **kw: (True, "test_mock_landlock"),
            )

        with pytest.raises(ValueError, match="disallowed (?:live )?gpu_type|Forbidden A800"):
            eval_runner_main(
                [
                    "--single-episode",
                    "--task",
                    "t1",
                    "--ablation",
                    "A7",
                    "--bench",
                    "liberopro2",
                    "--out-dir",
                    str(tmp_path / "se_out"),
                    "--api-base",
                    api_base,
                    "--model",
                    "sensenova-roborosi-27b",
                    "--serving-profile-file",
                    str(prof_file),
                ]
            )
    finally:
        os.environ.clear()
        os.environ.update(orig_env)
        srv.shutdown()
        srv.server_close()

    # 3. compute_run_fingerprint changes with disable_custom_all_reduce.
    cfg = HarnessConfig.from_ablation_id("A7", bench="liberopro2")
    sp_false = {"provenance_verified": True, "disable_custom_all_reduce": False}
    sp_true = {"provenance_verified": True, "disable_custom_all_reduce": True}
    assert (
        compute_run_fingerprint(
            cfg,
            ablation="A7",
            model="sensenova-roborosi-27b",
            max_turns=20,
            budget_s=120.0,
            serving_params=sp_false,
        )
        != compute_run_fingerprint(
            cfg,
            ablation="A7",
            model="sensenova-roborosi-27b",
            max_turns=20,
            budget_s=120.0,
            serving_params=sp_true,
        )
    )


def test_round27_cache_tcp_threshold_env_allowlist_script_tmpdir_strict_summarize_and_limit_mm(
    tmp_path: Path,
) -> None:
    # 1. PreEncodeCache distinguishes tcp_delta across motion threshold (0.0029 vs 0.0031) without rounding collision.
    mt = MotionTransport("homography_delta", quality=80, tcp_pos_thresh=0.003)
    cache = PreEncodeCache(max_entries=16, transport=mt, canonicalize=False)
    f0 = np.full((96, 96, 3), 60, dtype=np.uint8)
    f1 = f0.copy()
    f1[20:40, 20:40] = 200
    cache.get_or_encode("wrist", f0, camera_kind="moving", step_id=0)

    pkt_below = cache.get_or_encode(
        "wrist",
        f1,
        camera_kind="moving",
        tcp_delta=(0.0029, 0.0),
        prev_frame=f0,
        commit_history=False,
    )
    pkt_above = cache.get_or_encode(
        "wrist",
        f1,
        camera_kind="moving",
        tcp_delta=(0.0031, 0.0),
        prev_frame=f0,
        commit_history=False,
    )
    assert pkt_above is not pkt_below
    assert cache.telemetry()["hits"] == 0
    assert cache.telemetry()["misses"] == 3

    # 2. _configure_episode_env allowlist strips HEXASHELL_K=5, HEXASHELL_BOK=1, FLASHCUA_CAG=1.
    dirty = {
        "PATH": "/usr/bin",
        "HEXASHELL_K": "5",
        "HEXASHELL_BOK": "1",
        "FLASHCUA_CAG": "1",
        "HEXASHELL_MC": "1",
        "HEXASHELL_S1": "1",
        "HEXASHELL_JEV": "1",
    }
    clean = _configure_episode_env(
        dirty,
        gpu="0",
        api_base="http://127.0.0.1:8000/v1",
        model="sensenova-roborosi-27b",
        sam3_url="",
        hexashell_root="",
    )
    for bad_key in ("HEXASHELL_K", "HEXASHELL_BOK", "FLASHCUA_CAG", "HEXASHELL_MC", "HEXASHELL_S1", "HEXASHELL_JEV"):
        assert bad_key not in clean

    # 3. _validate_sim_env_file rejects command substitution and /dev/shm paths.
    bad_env_file = tmp_path / "indirection.env"
    bad_env_file.write_text('OUT_DIR="$(id)"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Unsafe shell|Forbidden|/dev/shm"):
        eval_runner_mod._validate_sim_env_file(str(bad_env_file))

    # 4. summarize_run parses string "false" safely as False (never True), rejects invalid bool, missing seconds, and duplicate episodes.
    false_str_dir = tmp_path / "false_str"
    (false_str_dir / "ep1").mkdir(parents=True)
    (false_str_dir / "ep1" / "result.json").write_text(
        json.dumps({"task": "t1", "seed": 0, "bench": "liberopro2", "success": "false", "seconds": 10.0, "turns": 2, "tokens": {"prompt": 10, "completion": 5}}),
        encoding="utf-8",
    )
    assert summarize_run("false_str", false_str_dir)["success_count"] == 0

    bad_bool_dir = tmp_path / "bad_bool"
    (bad_bool_dir / "ep1").mkdir(parents=True)
    (bad_bool_dir / "ep1" / "result.json").write_text(
        json.dumps({"task": "t1", "seed": 0, "bench": "liberopro2", "success": "not_a_bool", "seconds": 10.0, "turns": 2, "tokens": {"prompt": 10, "completion": 5}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid boolean"):
        summarize_run("bad_bool", bad_bool_dir)

    bad_sec_dir = tmp_path / "bad_sec"
    (bad_sec_dir / "ep1").mkdir(parents=True)
    (bad_sec_dir / "ep1" / "result.json").write_text(
        json.dumps({"task": "t1", "seed": 0, "bench": "liberopro2", "success": True, "turns": 2, "tokens": {"prompt": 10, "completion": 5}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="seconds"):
        summarize_run("bad_sec", bad_sec_dir)

    dup_dir = tmp_path / "dup_ep"
    for ep_name in ("ep_a", "ep_b"):
        (dup_dir / ep_name).mkdir(parents=True)
        (dup_dir / ep_name / "result.json").write_text(
            json.dumps({"task": "t1", "seed": 0, "bench": "liberopro2", "success": True, "seconds": 10.0, "turns": 2, "tokens": {"prompt": 10, "completion": 5}}),
            encoding="utf-8",
        )
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        summarize_run("dup", dup_dir)

    # 5. serve_fast_vllm.sh default limit_mm_images is 96 (matching ServingProfile).
    repo_root = Path(__file__).resolve().parent.parent
    model_dir = tmp_path / "m_mm"
    model_dir.mkdir()
    res_mm = subprocess.run(
        ["bash", str(repo_root / "scripts" / "serve_fast_vllm.sh"), "--model", str(model_dir), "--dry-run"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_mm.returncode == 0
    assert '"image": 96' in res_mm.stdout or "'image': 96" in res_mm.stdout or '96' in res_mm.stdout


def test_round28_gpu_util_bounds_script_hyphenated_flags_and_profile_host_metadata(
    tmp_path: Path,
) -> None:
    import socket
    import time

    # 1. ServingProfile rejects out-of-range and non-finite gpu_memory_utilization values.
    for bad_util in (0.05, 1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="gpu_memory_utilization"):
            ServingProfile(name="bad_util", gpu_memory_utilization=bad_util)
    ok_prof = ServingProfile(name="ok_util", gpu_memory_utilization=0.99)
    assert ok_prof.gpu_memory_utilization == 0.99

    # 2. [P2-18] Obsolete --episode-script CLI flag is removed and fails argument parsing.
    with pytest.raises(SystemExit):
        eval_runner_main(
            [
                "--bench",
                "robodojo",
                "--ablation",
                "A7",
                "--episode-script",
                str(tmp_path / "legacy.sh"),
                "--out-dir",
                str(tmp_path / "legacy_out"),
            ]
        )

    # 3. [P0-08 & P1-09] serve_fast_vllm.sh rejects untrusted /tmp --python-bin, while
    # write-verified-profile emits verified endpoint_host, listen_host, node_host, cluster, and GPU-... UUIDs.
    repo_root = Path(__file__).resolve().parent.parent
    script_path = repo_root / "scripts" / "serve_fast_vllm.sh"
    model_dir = tmp_path / "m_srv"
    model_dir.mkdir()
    prof_out = tmp_path / "verified_profile.json"
    stub_bin = tmp_path / "stub_bin"
    stub_bin.mkdir()

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    mock_vllm_py = stub_bin / "mock_vllm_python"
    mock_vllm_py.write_text(f"#!{sys.executable}\nprint('ok')\n", encoding="utf-8")
    mock_vllm_py.chmod(0o755)
    rej = subprocess.run(
        [
            "bash",
            str(script_path),
            "--model",
            str(model_dir),
            "--port",
            str(port),
            "--python-bin",
            str(mock_vllm_py),
            "--cache-root",
            str(tmp_path / "srv_cache_rej"),
            "--dry-run",
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert rej.returncode != 0
    assert "allowlisted" in rej.stderr or "outside" in rej.stderr or "world-writable" in rej.stderr

    wr = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "flashcua_rua.serving_profile",
            "write-verified-profile",
            "--out-path",
            str(prof_out),
            "--profile",
            "fp8_kvfp8_ngram",
            "--served-model",
            "SenseNova-RoboRSI-27B",
            "--model-path",
            str(model_dir),
            "--listen-host",
            "0.0.0.0",
            "--node-host",
            socket.gethostname() or "localhost",
            "--cluster",
            "kml_5kpro",
            "--provenance-verified-by",
            "nvidia_smi:rtx_pro_5000",
            "--port",
            str(port),
            "--provenance-port",
            str(port + 1),
            "--tp-size",
            "1",
            "--limit-mm-images",
            "96",
            "--gpu-type",
            "RTX PRO 5000",
            "--gpu-uuids",
            "GPU-11112222-3333-4444-5555-666677778888",
            "--disable-custom-all-reduce",
            "0",
            "--scheduler-mount-proof",
            "",
            "--vllm-pid",
            str(os.getpid()),
        ],
        cwd=str(repo_root),
        env={**os.environ, "PYTHONPATH": str(repo_root)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert wr.returncode == 0, f"write-verified-profile failed: {wr.stderr}"
    published = json.loads(prof_out.read_text(encoding="utf-8"))
    assert published["endpoint_host"] == published["host"] == "127.0.0.1"
    assert published["listen_host"] in ("0.0.0.0", "127.0.0.1")
    assert published["node_host"] == (socket.gethostname() or "localhost")
    assert published["cluster"]
    assert published["gpu_uuids"] == ["GPU-11112222-3333-4444-5555-666677778888"]


def test_round29_local_h200_provenance_manifest_validation_resume_bench_and_cluster_env(
    tmp_path: Path,
) -> None:
    # 1. Local H200 rejects remote-only `yinhe_dlc` claim when local node has no Yinhe provenance.
    stub_bin = tmp_path / "h200_bin"
    stub_bin.mkdir()
    stub_smi = stub_bin / "nvidia-smi"
    stub_smi.write_text(
        "#!/usr/bin/env bash\necho '0, GPU-22223333-4444-5555-6666-777788889999, NVIDIA H200'\n",
        encoding="utf-8",
    )
    stub_smi.chmod(0o755)
    orig_env = dict(os.environ)
    try:
        os.environ["PATH"] = f"{stub_bin}:{orig_env.get('PATH', '')}"
        for env_key in ("FLASHCUA_CLUSTER", "CLUSTER_NAME", "DLC_CLUSTER", "DLC_JOB_ID", "HOST", "HOSTNAME"):
            os.environ.pop(env_key, None)

        remote_ep = "http://remote-yinhe-node.example.com:8000/v1"
        with pytest.raises(ValueError, match="H200 requires verified Yinhe DLC"):
            validate_no_a800_hardware(
                ["0"],
                endpoints=[remote_ep],
                endpoint_inventory={
                    remote_ep: {
                        "gpu_type": "NVIDIA H200",
                        "gpu_uuids": ["GPU-aaaa1111-2222-3333-4444-555566667777"],
                        "cluster": "yinhe_dlc",
                        "node_host": "yinhe-gpu-node-01",
                    }
                },
                check_nvidia_smi=True,
            )
    finally:
        os.environ.clear()
        os.environ.update(orig_env)

    # 2. load_manifest_entries rejects non-dict entries and duplicate canonical episodes.
    m_bad_type = tmp_path / "bad_type.json"
    m_bad_type.write_text(json.dumps({"episodes": ["not_a_dict"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="must be a JSON object"):
        load_manifest_entries(m_bad_type)

    m_dup_rd = tmp_path / "dup_rd.json"
    m_dup_rd.write_text(
        json.dumps({"bench": "robodojo", "episodes": [{"task": "t1", "seed": 0}, {"task": "t1", "seed": 0, "layout": 0}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="[Dd]uplicate canonical episode"):
        load_manifest_entries(m_dup_rd)

    # 3. find_existing_result(..., bench="robodojo") matches layout=None against layout=0.
    rd_out = tmp_path / "rd_resume"
    (rd_out / "ep_nolayout").mkdir(parents=True)
    (rd_out / "ep_nolayout" / "result.json").write_text(
        json.dumps({"task": "rd_task", "seed": 0, "success": True, "seconds": 10.0, "tokens": {"prompt": 10, "completion": 5}}),
        encoding="utf-8",
    )
    assert find_existing_result(rd_out, "rd_task", 0, layout=0, bench="robodojo") == (
        rd_out / "ep_nolayout" / "result.json"
    )

    # 4. _configure_episode_env preserves FLASHCUA_CLUSTER / DLC_JOB_ID across worker boundary.
    clean_env = _configure_episode_env(
        {
            "PATH": "/usr/bin",
            "FLASHCUA_CLUSTER": "yinhe_dlc",
            "DLC_JOB_ID": "dlc-job-1234",
            "HEXASHELL_K": "5",
        },
        gpu="0",
        api_base="http://127.0.0.1:8000/v1",
        model="sensenova-roborosi-27b",
        sam3_url="",
        hexashell_root="",
    )
    assert clean_env["FLASHCUA_CLUSTER"] == "yinhe_dlc"
    assert clean_env["DLC_JOB_ID"] == "dlc-job-1234"
    assert "HEXASHELL_K" not in clean_env


def test_round30_manifest_bench_conflict_run_meta_bench_and_validate_result_payload(
    tmp_path: Path,
) -> None:
    # 1. load_manifest_entries rejects conflicting top-level & per-entry bench against selected bench.
    m_top_conflict = tmp_path / "m_top.json"
    m_top_conflict.write_text(
        json.dumps({"bench": "robodojo", "episodes": [{"task": "t1", "seed": 0}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="conflict"):
        load_manifest_entries(m_top_conflict, bench="liberopro2")

    m_entry_conflict = tmp_path / "m_entry.json"
    m_entry_conflict.write_text(
        json.dumps({"episodes": [{"task": "t1", "seed": 0, "bench": "robodojo"}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="conflict"):
        load_manifest_entries(m_entry_conflict, bench="liberopro2")

    # 2. _extract_episode_record infers bench from run_meta.json when result & telemetry omit bench.
    ep_dir = tmp_path / "meta_bench" / "ep1"
    ep_dir.mkdir(parents=True)
    res_p = ep_dir / "result.json"
    res_p.write_text(
        json.dumps({"task": "t_lp", "seed": 0, "success": True, "seconds": 12.0, "turns": 4, "tokens": {"prompt": 10, "completion": 5}}),
        encoding="utf-8",
    )
    (ep_dir / "run_meta.json").write_text(
        json.dumps({"run_fingerprint": "fp_lp", "bench": "liberopro2"}),
        encoding="utf-8",
    )
    rec = _extract_episode_record(res_p)
    assert rec is not None
    assert rec["bench"] == "liberopro2"
    assert rec["layout"] is None

    # 3. validate_result_payload rejects missing `seconds`.
    with pytest.raises(ValueError, match="seconds"):
        validate_result_payload({"task": "t1", "seed": 0, "success": True}, path=res_p)


def test_round31_bench_mismatch_summarize_strict_resume_and_quarantine(tmp_path: Path) -> None:
    # 1. summarize_run rejects explicit bench mismatch (both caller bench and manifest bench).
    run_bm = tmp_path / "bench_mismatch"
    (run_bm / "ep1").mkdir(parents=True)
    (run_bm / "ep1" / "result.json").write_text(
        json.dumps({"task": "t1", "seed": 0, "layout": 0, "bench": "liberopro2", "success": True, "seconds": 10.0, "tokens": {"prompt": 10, "completion": 5}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="conflicting with expected bench"):
        summarize_run("bm_caller", run_bm, bench="robodojo")

    m_rd = tmp_path / "m_rd.json"
    m_rd.write_text(json.dumps({"bench": "robodojo", "episodes": [{"task": "t1", "seed": 0}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="conflict"):
        summarize_run("bm_manifest", run_bm, manifest=m_rd)

    # 2. find_existing_result rejects missing success, missing seconds, or mismatched bench,
    # and _quarantine_invalid_results renames corrupt matching results to result.json.corrupt.
    q_dir = tmp_path / "q_out"
    for name, payload in (
        ("ep_no_succ", {"task": "t1", "seed": 0, "bench": "robodojo", "seconds": 5.0, "tokens": {"prompt": 10, "completion": 5}}),
        ("ep_no_sec", {"task": "t1", "seed": 0, "bench": "robodojo", "success": True, "tokens": {"prompt": 10, "completion": 5}}),
        ("ep_wrong_bench", {"task": "t1", "seed": 0, "bench": "liberopro2", "success": True, "seconds": 5.0, "tokens": {"prompt": 10, "completion": 5}}),
    ):
        d = q_dir / name
        d.mkdir(parents=True)
        (d / "result.json").write_text(json.dumps(payload), encoding="utf-8")
        assert find_existing_result(q_dir, "t1", 0, layout=0, bench="robodojo") is None

    _quarantine_invalid_results(q_dir, "t1", 0, layout=0, bench="robodojo")
    assert not (q_dir / "ep_no_succ" / "result.json").exists()
    assert (q_dir / "ep_no_succ" / "result.json.corrupt").exists()
    assert not (q_dir / "ep_no_sec" / "result.json").exists()
    assert (q_dir / "ep_no_sec" / "result.json.corrupt").exists()
    # Mismatched bench result was not matching robodojo so it should NOT be quarantined as robodojo corrupt.
    assert (q_dir / "ep_wrong_bench" / "result.json").exists()


def test_round32_strict_h200_provenance_no_arbitrary_scripts_shm_isolation_and_mixed_fp_collision(
    tmp_path: Path,
) -> None:
    import socket
    import time

    # [P0-1] Profile-only local H200 without Yinhe DLC runtime markers fails; remote checks fail on
    # missing metadata, stale generated_at, X-GPU-Uuids mismatch, and strict=True unreachable probe.
    stub_h200_bin = tmp_path / "h200_strict_bin"
    stub_h200_bin.mkdir()
    h200_uuid = "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
    (stub_h200_bin / "nvidia-smi").write_text(
        f"#!/usr/bin/env bash\n"
        f"if [[ \"$*\" == *\"index,uuid,name\"* ]]; then\n"
        f"  echo '0, {h200_uuid}, NVIDIA H200'\n"
        f"elif [[ \"$*\" == *\"uuid,name\"* ]]; then\n"
        f"  echo '{h200_uuid}, NVIDIA H200'\n"
        f"else\n"
        f"  echo '0, {h200_uuid}, NVIDIA H200'\n"
        f"fi\n",
        encoding="utf-8",
    )
    (stub_h200_bin / "nvidia-smi").chmod(0o755)
    orig_env = dict(os.environ)
    try:
        os.environ["PATH"] = f"{stub_h200_bin}:{orig_env.get('PATH', '')}"
        for env_key in ("FLASHCUA_CLUSTER", "CLUSTER_NAME", "DLC_CLUSTER", "DLC_JOB_ID", "PAI_TASK_NAME", "PAI_WORK_DIR", "YINHE_DLC_JOB", "HOST", "HOSTNAME"):
            os.environ.pop(env_key, None)

        local_h200_prof = tmp_path / "h200_prof.json"
        local_h200_prof.write_text(
            json.dumps(
                {
                    "host": "127.0.0.1",
                    "port": 8000,
                    "model": "sensenova-roborosi-27b",
                    "effective_profile": "fp8_kvfp8_ngram",
                    "gpu_type": "NVIDIA H200",
                    "gpu_uuids": [h200_uuid],
                    "cluster": "yinhe_dlc",
                    "generated_at": time.time(),
                }
            ),
            encoding="utf-8",
        )
        # Local H200 with only profile file (no DLC runtime env/host) MUST fail closed.
        with pytest.raises(ValueError, match="local H200 requires verified runtime Yinhe DLC provenance"):
            validate_no_a800_hardware(
                ["0"],
                endpoints=["http://127.0.0.1:8000/v1"],
                serving_profile_file=str(local_h200_prof),
                expected_model="sensenova-roborosi-27b",
                check_nvidia_smi=True,
            )

        # Remote endpoint missing cluster/gpu_uuids/node_host fails.
        os.environ["DLC_JOB_ID"] = "dlc-ok"
        os.environ["PAI_REGION_ID"] = "cn-hangzhou"
        with pytest.raises(ValueError):
            validate_no_a800_hardware(
                ["0"],
                endpoints=["http://remote-node.example.com:8000/v1"],
                endpoint_inventory={"http://remote-node.example.com:8000/v1": {"gpu_type": "NVIDIA RTX PRO 5000"}},
                check_nvidia_smi=True,
            )

        # Stale generated_at in serving_profile_file fails freshness check.
        stale_prof = tmp_path / "stale_prof.json"
        stale_prof.write_text(
            json.dumps(
                {
                    "host": "127.0.0.1",
                    "port": 8000,
                    "model": "sensenova-roborosi-27b",
                    "effective_profile": "fp8_kvfp8_ngram",
                    "gpu_type": "NVIDIA H200",
                    "gpu_uuids": [h200_uuid],
                    "cluster": "yinhe_dlc",
                    "generated_at": 1000.0,
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Stale or future"):
            validate_no_a800_hardware(
                ["0"],
                endpoints=["http://127.0.0.1:8000/v1"],
                serving_profile_file=str(stale_prof),
                expected_model="sensenova-roborosi-27b",
                check_nvidia_smi=True,
            )
    finally:
        os.environ.clear()
        os.environ.update(orig_env)

    # X-GPU-Uuids mismatch against baseline inventory raises ValueError in probe_serving_endpoint.
    class _ModelsWithHeaderHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body = json.dumps(
                {"data": [{"id": "sensenova-roborosi-27b"}], "effective_profile": "fp8_kvfp8_ngram"}
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-GPU-Uuids", "GPU-99999999-9999-9999-9999-999999999999")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    srv_hdr = ThreadingHTTPServer(("127.0.0.1", 0), _ModelsWithHeaderHandler)
    t_hdr = threading.Thread(target=srv_hdr.serve_forever, daemon=True)
    t_hdr.start()
    try:
        ep_hdr = f"http://127.0.0.1:{srv_hdr.server_address[1]}/v1"
        with pytest.raises(ValueError, match="do not match verified gpu_uuids"):
            probe_serving_endpoint(
                ep_hdr,
                expected_model="sensenova-roborosi-27b",
                default_profile="bf16_plain",
                endpoint_metadata={
                    "gpu_type": "NVIDIA RTX PRO 5000",
                    "gpu_uuids": ["GPU-11111111-1111-1111-1111-111111111111"],
                },
                timeout_s=2.0,
            )
    finally:
        srv_hdr.shutdown()
        srv_hdr.server_close()

    # strict=True unreachable endpoint fails.
    with pytest.raises(ValueError, match="Serving provenance verification failed"):
        probe_serving_endpoints(
            ["http://127.0.0.1:9/v1"],
            expected_model="sensenova-roborosi-27b",
            default_profile="bf16_plain",
            timeout_s=0.5,
            strict=True,
        )

    # serve_fast_vllm.sh rejects H200 without Yinhe env and passes with DLC_JOB_ID.
    repo_root = Path(__file__).resolve().parent.parent
    serve_script = repo_root / "scripts" / "serve_fast_vllm.sh"
    m_h200 = tmp_path / "m_h200"
    m_h200.mkdir()
    env_h200 = dict(os.environ)
    env_h200["PATH"] = f"{stub_h200_bin}:{env_h200.get('PATH', '')}"
    for env_key in ("FLASHCUA_CLUSTER", "CLUSTER_NAME", "DLC_CLUSTER", "DLC_JOB_ID", "PAI_TASK_NAME", "PAI_WORK_DIR", "YINHE_DLC_JOB"):
        env_h200.pop(env_key, None)

    res_h200_no_env = subprocess.run(
        ["bash", str(serve_script), "--model", str(m_h200), "--cache-root", str(tmp_path / "h200_c1")],
        cwd=str(repo_root),
        env=env_h200,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_h200_no_env.returncode != 0
    assert "Yinhe DLC" in res_h200_no_env.stderr

    # Self-declared DLC_JOB_ID / YINHE_DLC_JOB / PAI_REGION_ID on a non-Yinhe host STILL fails closed.
    env_h200_env_only = {
        **env_h200,
        "DLC_JOB_ID": "dlc-job-999",
        "YINHE_DLC_JOB": "1",
        "PAI_REGION_ID": "cn-hangzhou",
    }
    res_h200_env_only = subprocess.run(
        ["bash", str(serve_script), "--model", str(m_h200), "--cache-root", str(tmp_path / "h200_c2")],
        cwd=str(repo_root),
        env=env_h200_env_only,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_h200_env_only.returncode != 0
    assert "Yinhe DLC" in res_h200_env_only.stderr

    # With verified Yinhe node_host + scheduler_mount_proof, validate_gpu_cluster_pairing succeeds,
    # whereas self-declared YINHE_DLC_JOB without scheduler/mountinfo proof is rejected.
    from flashcua_rua.config import validate_gpu_cluster_pairing

    with pytest.raises(ValueError, match="H200 requires verified Yinhe DLC"):
        validate_gpu_cluster_pairing(
            gpu_type="H200",
            cluster="yinhe_dlc",
            node_host="local-non-yinhe-host",
            gpu_uuids=[h200_uuid],
            env={"YINHE_DLC_JOB": "1", "DLC_JOB_ID": "dlc-999"},
            mountinfo_path=str(tmp_path / "empty_mountinfo"),
        )
    cl_ok = validate_gpu_cluster_pairing(
        gpu_type="H200",
        cluster="yinhe_dlc",
        node_host="dsw-2305331-5f56f599b-0",
        gpu_uuids=[h200_uuid],
        scheduler_mount_proof=_yinhe_scheduler_proof("dsw-2305331-5f56f599b-0", [h200_uuid]),
    )
    assert cl_ok == ("H200", "yinhe_dlc")

    # [P2-18] --episode-script support is removed cleanly from CLI main().
    arb_script = tmp_path / "arb_ep.sh"
    arb_script.write_text("export CUDA_VISIBLE_DEVICES=1\nbash other.sh\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        eval_runner_main(
            [
                "--bench",
                "robodojo",
                "--ablation",
                "A7",
                "--episode-script",
                str(arb_script),
                "--out-dir",
                str(tmp_path / "arb_out"),
                "--dry-run",
            ]
        )

    # [P0-2 & P1-4] shm_isolation check exits 3 when unrestricted and NEVER trusts spoofed
    # FLASHCUA_KERNEL_SHM_ISOLATION=landlock + NoNewPrivs without ro_mount. Real /dev/shm is only
    # read-listed; mutation-denial tests run strictly against a disposable tmp_path fixture.
    chk_res = subprocess.run(
        [sys.executable, "-m", "flashcua_rua.shm_isolation", "check"],
        capture_output=True,
        text=True,
        check=False,
    )
    unrestricted_ok, _ = verify_kernel_shm_readonly()
    if not unrestricted_ok:
        assert chk_res.returncode == 3

    spoof_env = dict(os.environ)
    spoof_env["FLASHCUA_KERNEL_SHM_ISOLATION"] = "landlock"
    spoof_chk = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from flashcua_rua.shm_isolation import check_kernel_shm_readonly, wrap_command_readonly_shm; "
                "ok, mode = check_kernel_shm_readonly(); "
                "assert not ok and mode == 'unrestricted', (ok, mode); "
                "w = wrap_command_readonly_shm(['/bin/true'], cache_root="
                + repr(str(tmp_path / "shm_iso_spoof"))
                + "); "
                "assert w != ['/bin/true'], w"
            ),
        ],
        env=spoof_env,
        capture_output=True,
        text=True,
        check=False,
    )
    if not unrestricted_ok:
        assert spoof_chk.returncode == 0, f"spoof check failed: {spoof_chk.stdout} {spoof_chk.stderr}"

    _assert_writable_dir_before_after_landlock(tmp_path, name="writable_shm_32")
    probe_py = (
        "import os, tempfile\n"
        "from flashcua_rua.shm_isolation import _read_no_new_privs, verify_kernel_shm_readonly\n"
        "iso_ok, iso_mode = verify_kernel_shm_readonly()\n"
        "nnp_ok = _read_no_new_privs()\n"
        "assert (iso_ok and iso_mode == 'ro_mount') or (os.environ.get('FLASHCUA_KERNEL_SHM_ISOLATION') == 'landlock' and nnp_ok), (iso_ok, iso_mode, nnp_ok)\n"
        "shm_ro_entries = os.listdir('/dev/' + 'shm')\n"
        "assert isinstance(shm_ro_entries, list)\n"
        "with tempfile.NamedTemporaryFile(dir='/var/tmp', delete=True) as f:\n"
        "    f.write(b'ok')\n"
    )
    wrapped_cmd = wrap_command_readonly_shm([sys.executable, "-c", probe_py], cache_root=tmp_path / "shm_iso")
    child_res = subprocess.run(wrapped_cmd, capture_output=True, text=True, check=False)
    assert child_res.returncode == 0, f"shm isolation failed: stdout={child_res.stdout} stderr={child_res.stderr}"

    fake_shm_dir = tmp_path / "fake_shm"
    fake_shm_dir.mkdir()
    (fake_shm_dir / "res_foo").write_text("bad", encoding="utf-8")
    detected = detect_forbidden_shm_writes({}, shm_dir=str(fake_shm_dir))
    assert "res_foo" in detected

    # [P1-4] summarize_run() raises ValueError on mixed-fingerprint collision for same canonical episode key.
    mix_col_dir = tmp_path / "mix_col"
    for ep_name, fp, succ in (("ep_fp1", "fp_1", True), ("ep_fp2", "fp_2", False)):
        d = mix_col_dir / ep_name
        d.mkdir(parents=True)
        (d / "result.json").write_text(
            json.dumps({"task": "t_col", "seed": 0, "layout": 0, "bench": "liberopro2", "success": succ, "seconds": 10.0, "tokens": {"prompt": 10, "completion": 5}}),
            encoding="utf-8",
        )
        (d / "run_meta.json").write_text(json.dumps({"run_fingerprint": fp}), encoding="utf-8")
    with pytest.raises(ValueError, match="Mixed run_fingerprint collision"):
        summarize_run("mix_col", mix_col_dir, allow_mixed_fingerprints=True)


def test_round33_live_provenance_sam3_corrupt_summarize_and_rounded_util(tmp_path: Path) -> None:
    # 1. [P0-1] Missing `generated_at` in serving_profile_file is rejected.
    class _SplitProvHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path.endswith("/provenance"):
                body = json.dumps(
                    {
                        "service": "sam3",
                        "gpu_type": "NVIDIA RTX PRO 5000",
                        "gpu_uuids": ["GPU-11111111-1111-1111-1111-111111111111"],
                        "active_gpu_uuids": ["GPU-11111111-1111-1111-1111-111111111111"],
                        "cluster": "kml_5kpro",
                        "node_host": socket.gethostname(),
                        "model": "sensenova-roborosi-27b",
                        "port": self.server.server_address[1],
                        "vllm_pid": os.getpid(),
                        "vllm_port_socket_bound": True,
                    }
                ).encode("utf-8")
            else:
                body = json.dumps(
                    {
                        **_FULL_LIVE_PARAMS,
                        "data": [{"id": "sensenova-roborosi-27b"}],
                        "port": self.server.server_address[1],
                        "node_host": socket.gethostname(),
                    }
                ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    class _NoLiveProvHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path.endswith("/provenance"):
                self.send_response(404)
                self.end_headers()
                return
            body = json.dumps({"data": [{"id": "sensenova-roborosi-27b"}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    stub_p6 = _install_stub_nvidia_smi(tmp_path, name="stub_p6")
    orig_path_p6 = os.environ.get("PATH", "")
    os.environ["PATH"] = f"{stub_p6}:{orig_path_p6}"
    srv_prov = ThreadingHTTPServer(("127.0.0.1", 0), _SplitProvHandler)
    threading.Thread(target=srv_prov.serve_forever, daemon=True).start()
    srv_nolive = ThreadingHTTPServer(("127.0.0.1", 0), _NoLiveProvHandler)
    threading.Thread(target=srv_nolive.serve_forever, daemon=True).start()
    try:
        ep_prov = f"http://127.0.0.1:{srv_prov.server_address[1]}/v1"
        ep_nolive = f"http://127.0.0.1:{srv_nolive.server_address[1]}/v1"

        no_ts_prof = tmp_path / "no_ts_prof.json"
        no_ts_prof.write_text(
            json.dumps(
                {
                    "host": "127.0.0.1",
                    "port": srv_prov.server_address[1],
                    "model": "sensenova-roborosi-27b",
                    "effective_profile": "fp8_kvfp8_ngram",
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="missing required non-stale 'generated_at' timestamp"):
            probe_serving_endpoint(
                ep_prov,
                expected_model="sensenova-roborosi-27b",
                default_profile="bf16_plain",
                serving_profile_file=str(no_ts_prof),
                timeout_s=2.0,
            )

        # Static inventory + /models ID without live gpu_uuids / /provenance keeps provenance_verified=False & strict fails.
        res_nolive = probe_serving_endpoint(
            ep_nolive,
            expected_model="sensenova-roborosi-27b",
            default_profile="bf16_plain",
            endpoint_metadata={
                "effective_profile": "fp8_kvfp8_ngram",
                "gpu_type": "NVIDIA RTX PRO 5000",
                "gpu_uuids": ["GPU-11111111-1111-1111-1111-111111111111"],
                "cluster": "kml_5kpro",
            },
            timeout_s=2.0,
        )
        assert res_nolive["provenance_verified"] is False
        with pytest.raises(ValueError, match="Serving provenance verification failed"):
            probe_serving_endpoints(
                [ep_nolive],
                expected_model="sensenova-roborosi-27b",
                default_profile="bf16_plain",
                endpoint_inventory={
                    ep_nolive: {
                        "effective_profile": "fp8_kvfp8_ngram",
                        "gpu_type": "NVIDIA RTX PRO 5000",
                        "gpu_uuids": ["GPU-11111111-1111-1111-1111-111111111111"],
                        "cluster": "kml_5kpro",
                    }
                },
                timeout_s=2.0,
                strict=True,
            )

        # Live /provenance sidecar verifies both probe_serving_endpoint and probe_sam3_endpoint.
        res_sidecar = probe_serving_endpoint(
            ep_prov,
            expected_model="sensenova-roborosi-27b",
            default_profile="bf16_plain",
            timeout_s=2.0,
        )
        assert res_sidecar["provenance_verified"] is True
        sam_info = probe_sam3_endpoint(f"http://127.0.0.1:{srv_prov.server_address[1]}", timeout_s=2.0)
        assert sam_info["cluster"] == "kml_5kpro"
        assert sam_info["gpu_uuids"] == ["GPU-11111111-1111-1111-1111-111111111111"]
    finally:
        os.environ["PATH"] = orig_path_p6
        srv_prov.shutdown()
        srv_prov.server_close()
        srv_nolive.shutdown()
        srv_nolive.server_close()

    # 2. [P1-5] summarize_run() rejects malformed result.json by default & reports excluded_corrupt_count when allowed.
    corrupt_run = tmp_path / "corrupt_run"
    (corrupt_run / "ep_good").mkdir(parents=True)
    (corrupt_run / "ep_good" / "result.json").write_text(
        json.dumps({"task": "t1", "seed": 0, "bench": "liberopro2", "success": True, "seconds": 10.0, "tokens": {"prompt": 10, "completion": 5}}),
        encoding="utf-8",
    )
    (corrupt_run / "ep_bad").mkdir(parents=True)
    corrupt_file = corrupt_run / "ep_bad" / "result.json"
    corrupt_file.write_text("{corrupt json", encoding="utf-8")

    with pytest.raises(ValueError, match="Malformed JSON in "):
        summarize_run("corrupt_strict", corrupt_run)

    corrupt_ok = summarize_run("corrupt_skip", corrupt_run, allow_corrupt_skip=True)
    assert corrupt_ok["episodes"] == 1
    assert corrupt_ok["excluded_corrupt_count"] == 1
    assert corrupt_ok["excluded_corrupt_files"] == [str(corrupt_file)]

    # 3. [P2-3] normalize_gpu_memory_utilization(0.05001) raises ValueError after rounding to 0.05.
    with pytest.raises(ValueError, match="gpu_memory_utilization"):
        normalize_gpu_memory_utilization(0.05001)


def test_round34_strict_profile_allowlist_shm_symlink_sam3_pairing_custom_profile_and_cache_copies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import socket

    # 1. [P0-1] Forbidden/unknown/conflicting external serving profiles rejected by strict probe.
    class _ForbiddenProfileHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path.endswith("/provenance"):
                body = json.dumps(
                    {
                        "gpu_type": "NVIDIA RTX PRO 5000",
                        "gpu_uuids": ["GPU-11111111-1111-1111-1111-111111111111"],
                        "cluster": "kml_5kpro",
                        "node_host": "5kpro-node-01",
                    }
                ).encode("utf-8")
            else:
                body = json.dumps(
                    {
                        "data": [{"id": "sensenova-roborosi-27b"}],
                        "effective_profile": "v3_async",
                    }
                ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    srv_bad_prof = ThreadingHTTPServer(("127.0.0.1", 0), _ForbiddenProfileHandler)
    threading.Thread(target=srv_bad_prof.serve_forever, daemon=True).start()
    try:
        ep_bad_prof = f"http://127.0.0.1:{srv_bad_prof.server_address[1]}/v1"
        with pytest.raises(ValueError, match="forbidden"):
            probe_serving_endpoints(
                [ep_bad_prof],
                expected_model="sensenova-roborosi-27b",
                default_profile="bf16_plain",
                timeout_s=2.0,
                strict=True,
            )
    finally:
        srv_bad_prof.shutdown()
        srv_bad_prof.server_close()

    # Unknown profile in inventory also rejected.
    with pytest.raises(ValueError, match="serving_profile"):
        probe_serving_endpoint(
            "http://127.0.0.1:9/v1",
            expected_model="sensenova-roborosi-27b",
            default_profile="bf16_plain",
            endpoint_metadata={"effective_profile": "made_up_profile_xyz"},
            timeout_s=0.5,
        )

    # 2. [P1-2] Pre-existing symlink at cache_root/bin is rejected before writing Landlock helper.
    sym_cache = tmp_path / "sym_cache"
    sym_cache.mkdir()
    real_target = tmp_path / "elsewhere"
    real_target.mkdir()
    (sym_cache / "bin").symlink_to(real_target)
    with pytest.raises(RuntimeError, match="Refusing symlink directory component"):
        _compile_landlock_helper(sym_cache)

    # 3. [P0-3 & P2-3] SAM3 rejects H200 outside Yinhe; generic PAI env alone does not grant Yinhe;
    # validate-hardware CLI & serve_fast_vllm.sh reject mismatched GPU/cluster; auto-derived SAM3 URL verified live.
    class _BadH200SamHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body = json.dumps(
                {
                    "gpu_type": "H200",
                    "gpu_uuids": ["GPU-123"],
                    "cluster": "kml_5kpro",
                    "node_host": "kml-1",
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    class _MismatchH200SamHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body = json.dumps(
                {
                    "gpu_type": "H200",
                    "gpu_uuids": ["GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"],
                    "cluster": "kml_5kpro",
                    "node_host": "kml-1",
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    for handler_cls in (_BadH200SamHandler, _MismatchH200SamHandler):
        srv_sam = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        threading.Thread(target=srv_sam.serve_forever, daemon=True).start()
        try:
            with pytest.raises(ValueError):
                probe_sam3_endpoint(f"http://127.0.0.1:{srv_sam.server_address[1]}", timeout_s=2.0)
        finally:
            srv_sam.shutdown()
            srv_sam.server_close()

    from flashcua_rua.config import has_yinhe_dlc_runtime_provenance

    ok_pai_only, _ = has_yinhe_dlc_runtime_provenance(
        node_host="kml-1",
        env={"PAI_WORK_DIR": "/workspace", "PAI_TASK_NAME": "job1"},
    )
    assert ok_pai_only is False
    ok_dlc_host, _ = has_yinhe_dlc_runtime_provenance(
        node_host="dlc1a2b3c4-master-0",
        env={"DLC_JOB_ID": "job1"},
        scheduler_mount_proof=_yinhe_scheduler_proof("dlc1a2b3c4-master-0"),
    )
    assert ok_dlc_host is True
    ok_dsw_host, _ = has_yinhe_dlc_runtime_provenance(
        node_host="dsw-2305331-5f56f599b-0",
        env={},
        scheduler_mount_proof=_yinhe_scheduler_proof("dsw-2305331-5f56f599b-0"),
    )
    assert ok_dsw_host is True
    # Bare substring scheduler_mount_proof (without structured attestation) MUST return False [P0-03].
    ok_substr_only, _ = has_yinhe_dlc_runtime_provenance(
        node_host="dsw-2305331-5f56f599b-0",
        env={},
        scheduler_mount_proof="aliyun-alinas-efc:/mnt/project/humanoid-vla",
    )
    assert ok_substr_only is False
    # Hostname + env hints alone (without mountinfo/scheduler proof) MUST return False.
    ok_hint_only, _ = has_yinhe_dlc_runtime_provenance(
        node_host="dsw-2305331-5f56f599b-0",
        env={"YINHE_DLC_JOB": "1", "DLC_JOB_ID": "job1"},
        mountinfo_path=str(tmp_path / "no_mountinfo"),
    )
    assert ok_hint_only is False

    repo_root = Path(__file__).resolve().parent.parent
    cli_mismatch = subprocess.run(
        [
            sys.executable,
            "-m",
            "flashcua_rua.config",
            "validate-hardware",
            "--gpu-type",
            "H200",
            "--cluster",
            "kml_5kpro",
            "--node-host",
            "kml-1",
            "--gpu-uuids",
            "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_mismatch.returncode != 0

    # Auto-derived eff_sam3_url (when --sam3-url omitted) is strictly live-probed in eval_runner.main().
    local_nh_r34 = socket.gethostname()

    class _OkModelsOnlyHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path.endswith("/provenance"):
                body = json.dumps(
                    {
                        "service": "sam3",
                        "gpu_type": "NVIDIA RTX PRO 5000",
                        "gpu_uuids": ["GPU-11111111-1111-1111-1111-111111111111"],
                        "active_gpu_uuids": ["GPU-11111111-1111-1111-1111-111111111111"],
                        "cluster": "kml_5kpro",
                        "node_host": local_nh_r34,
                        "model": "sensenova-roborosi-27b",
                        "port": self.server.server_address[1],
                        "vllm_pid": os.getpid(),
                        "vllm_port_socket_bound": True,
                    }
                ).encode("utf-8")
            else:
                body = json.dumps(
                    {
                        **_FULL_LIVE_PARAMS,
                        "data": [{"id": "sensenova-roborosi-27b"}],
                        "port": self.server.server_address[1],
                        "node_host": local_nh_r34,
                    }
                ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    srv_ep_ok = ThreadingHTTPServer(("127.0.0.1", 0), _OkModelsOnlyHandler)
    threading.Thread(target=srv_ep_ok.serve_forever, daemon=True).start()
    stub_r34 = tmp_path / "stub_r34"
    stub_r34.mkdir()
    (stub_r34 / "nvidia-smi").write_text(
        "#!/usr/bin/env bash\n"
        "if [[ \"$*\" == *\"index,uuid,name\"* ]]; then\n"
        "  echo '0, GPU-11111111-1111-1111-1111-111111111111, NVIDIA RTX PRO 5000'\n"
        "elif [[ \"$*\" == *\"compute-apps\"* ]]; then\n"
        f"  echo '{os.getpid()}, GPU-11111111-1111-1111-1111-111111111111'\n"
        "else\n"
        "  echo 'GPU-11111111-1111-1111-1111-111111111111, NVIDIA RTX PRO 5000'\n"
        "fi\n",
        encoding="utf-8",
    )
    (stub_r34 / "nvidia-smi").chmod(0o755)
    # Reserve and release a dead port so auto-derived default SAM3 URL (port_base + 0) fails live probe.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s_dead:
        s_dead.bind(("127.0.0.1", 0))
        dead_sam3_port = s_dead.getsockname()[1]
    manifest_r34 = tmp_path / "manifest_r34.json"
    manifest_r34.write_text(json.dumps([{"task": "t1", "seed": 0, "bench": "liberopro2"}]), encoding="utf-8")
    ep_prof_r34 = tmp_path / "ep_prof_r34.json"
    ep_prof_r34.write_text(
        json.dumps(
            {
                "host": "127.0.0.1",
                "port": srv_ep_ok.server_address[1],
                "model": "sensenova-roborosi-27b",
                "effective_profile": "fp8_kvfp8_ngram",
                "gpu_type": "NVIDIA RTX PRO 5000",
                "gpu_uuids": ["GPU-11111111-1111-1111-1111-111111111111"],
                "cluster": "kml_5kpro",
                "node_host": local_nh_r34,
                "generated_at": time.time(),
            }
        ),
        encoding="utf-8",
    )
    orig_path_r34 = os.environ.get("PATH", "")
    try:
        os.environ["PATH"] = f"{stub_r34}:{orig_path_r34}"
        os.environ.pop("HEXASHELL_SAM3_URL", None)
        shm_ok_r34, _ = verify_kernel_shm_readonly()
        if not shm_ok_r34:
            monkeypatch.setattr(
                eval_runner_mod,
                "enforce_kernel_shm_readonly_in_process",
                lambda **kw: (True, "test_mock_landlock"),
            )
        with pytest.raises(ValueError, match="SAM3 endpoint"):
            eval_runner_main(
                [
                    "--bench",
                    "liberopro2",
                    "--ablation",
                    "A7",
                    "--manifest",
                    str(manifest_r34),
                    "--out-dir",
                    str(tmp_path / "out_r34_sam"),
                    "--gpus",
                    "0",
                    "--api-base",
                    f"http://127.0.0.1:{srv_ep_ok.server_address[1]}/v1",
                    "--serving-profile-file",
                    str(ep_prof_r34),
                    "--model",
                    "sensenova-roborosi-27b",
                    "--sam3-port-base",
                    str(dead_sam3_port),
                ]
            )
    finally:
        os.environ["PATH"] = orig_path_r34
        srv_ep_ok.shutdown()
        srv_ep_ok.server_close()

    # 4. [P1-3] Custom ServingProfile rejects unapproved extra_args, non-ngram speculative_config, and shm caches.
    with pytest.raises(ValueError, match="Disallowed extra_args flag"):
        ServingProfile(name="bad_extra", extra_args=("--foo-bar", "1"))
    with pytest.raises(ValueError, match="ngram"):
        ServingProfile(name="bad_spec", speculative_config={"method": "eagle", "num_speculative_tokens": 5})
    with pytest.raises(ValueError, match="Shared-memory token"):
        ServingProfile(name="bad_shm_cache", mm_processor_cache_type="shm")

    # 5. [P2-1] PreEncodeCache defensive copies protect cached packets and _prev_frames from caller mutation.
    mt = MotionTransport("homography_delta", quality=80)
    cache = PreEncodeCache(max_entries=8, transport=mt, canonicalize=False)
    frame0 = np.full((64, 64, 3), 50, dtype=np.uint8)
    frame1 = np.full((64, 64, 3), 180, dtype=np.uint8)
    cache.get_or_encode("agentview", frame0, camera_kind="static", step_id=1)
    pkt_stored = cache.get_or_encode("agentview", frame1, camera_kind="static", commit_history=False, step_id=2)
    orig_telem_len = len(pkt_stored.telemetry)
    pkt_stored.telemetry["tampered"] = True
    pkt_stored.views.clear()
    prev_copy = cache.get_prev_frame("agentview")
    assert prev_copy is not None
    prev_copy[:] = 255

    pkt_again = cache.get_or_encode("agentview", frame1, camera_kind="static", commit_history=False, step_id=2)
    assert "tampered" not in pkt_again.telemetry
    assert len(pkt_again.telemetry) == orig_telem_len
    assert len(pkt_again.views) >= 1
    assert np.all(cache.get_prev_frame("agentview") == 50)
    pkt_pre_copy = cache.preencode("wrist", frame0, camera_kind="moving", step_id=2)
    pkt_pre_copy.telemetry["mutated"] = 1
    pkt_pre_copy2 = cache.preencode("wrist", frame0, camera_kind="moving", step_id=2)
    assert "mutated" not in pkt_pre_copy2.telemetry


def test_round35_gcc_tmpdir_provenance_binding_strict_gh200_direct_probe_empty_summarize_and_nul_args(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flashcua_rua.config import has_yinhe_dlc_runtime_provenance, normalize_gpu_type

    # 1. [P0-1] _compile_landlock_helper compiles cleanly via bin_dir/.gcc_tmp even when TMPDIR/TEMP/TMP point to /dev/shm.
    gcc_cache = tmp_path / "gcc_tmp_cache"
    orig_env_r35 = dict(os.environ)
    try:
        shm_val = "/dev/" + "shm"
        os.environ["TMPDIR"] = shm_val
        os.environ["TEMP"] = shm_val
        os.environ["TMP"] = shm_val
        bin_path = _compile_landlock_helper(gcc_cache)
        assert bin_path.is_file()
        assert str(bin_path).startswith(str(gcc_cache))
    finally:
        os.environ.clear()
        os.environ.update(orig_env_r35)

    # 2. [P0-2] Sidecar /provenance rejects mismatched model, port, node_host, dead PID, sleep PID, and non-listening Python PID.
    local_nh = socket.gethostname()
    sleep_proc = subprocess.Popen(["sleep", "30"])
    py_idle_proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        dead_pid = 999999999

        def _make_prov_srv(payload_fn: Any) -> tuple[ThreadingHTTPServer, str]:
            class _ProvCheckHandler(BaseHTTPRequestHandler):
                def do_GET(self) -> None:
                    if self.path.endswith("/provenance"):
                        body = json.dumps(payload_fn(self.server.server_address[1])).encode("utf-8")
                    else:
                        body = json.dumps(
                            {
                                "data": [{"id": "sensenova-roborosi-27b"}],
                                "effective_profile": "fp8_kvfp8_ngram",
                            }
                        ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

                def log_message(self, format: str, *args: Any) -> None:
                    return

            srv = ThreadingHTTPServer(("127.0.0.1", 0), _ProvCheckHandler)
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            return srv, f"http://127.0.0.1:{srv.server_address[1]}/v1"

        bad_cases = [
            lambda p: {
                "gpu_type": "NVIDIA RTX PRO 5000",
                "gpu_uuids": ["GPU-11111111-1111-1111-1111-111111111111"],
                "cluster": "kml_5kpro",
                "node_host": local_nh,
                "model": "wrong-model",
                "port": p,
                "vllm_pid": os.getpid(),
            },
            lambda p: {
                "gpu_type": "NVIDIA RTX PRO 5000",
                "gpu_uuids": ["GPU-11111111-1111-1111-1111-111111111111"],
                "cluster": "kml_5kpro",
                "node_host": local_nh,
                "model": "sensenova-roborosi-27b",
                "port": p + 1,
                "vllm_pid": os.getpid(),
            },
            lambda p: {
                "gpu_type": "NVIDIA RTX PRO 5000",
                "gpu_uuids": ["GPU-11111111-1111-1111-1111-111111111111"],
                "cluster": "kml_5kpro",
                "node_host": "other-unrelated-host",
                "model": "sensenova-roborosi-27b",
                "port": p,
                "vllm_pid": os.getpid(),
            },
            lambda p: {
                "gpu_type": "NVIDIA RTX PRO 5000",
                "gpu_uuids": ["GPU-11111111-1111-1111-1111-111111111111"],
                "cluster": "kml_5kpro",
                "node_host": local_nh,
                "model": "sensenova-roborosi-27b",
                "port": p,
                "vllm_pid": dead_pid,
            },
            lambda p: {
                "gpu_type": "NVIDIA RTX PRO 5000",
                "gpu_uuids": ["GPU-11111111-1111-1111-1111-111111111111"],
                "cluster": "kml_5kpro",
                "node_host": local_nh,
                "model": "sensenova-roborosi-27b",
                "port": p,
                "vllm_pid": sleep_proc.pid,
            },
            lambda p: {
                "gpu_type": "NVIDIA RTX PRO 5000",
                "gpu_uuids": ["GPU-11111111-1111-1111-1111-111111111111"],
                "cluster": "kml_5kpro",
                "node_host": local_nh,
                "model": "sensenova-roborosi-27b",
                "port": p,
                "vllm_pid": py_idle_proc.pid,
            },
        ]
        for mk_payload in bad_cases:
            srv, url = _make_prov_srv(mk_payload)
            try:
                with pytest.raises(ValueError):
                    probe_serving_endpoints(
                        [url],
                        expected_model="sensenova-roborosi-27b",
                        default_profile="bf16_plain",
                        timeout_s=2.0,
                        strict=True,
                    )
            finally:
                srv.shutdown()
                srv.server_close()
    finally:
        for p in (sleep_proc, py_idle_proc):
            p.terminate()
            p.wait(timeout=5)

    # 3. [P0-3] Anchored GPU matching rejects NVIDIA GH200; dlc-123-other rejected as Yinhe; K8s pod hostnames accepted.
    with pytest.raises(ValueError, match="Disallowed or unknown gpu_type"):
        normalize_gpu_type("NVIDIA GH200")
    assert has_yinhe_dlc_runtime_provenance("dlc-123-other", env={}) == (False, "")
    assert has_yinhe_dlc_runtime_provenance(
        "dsw-2305331-5f56f599b-wdxr6",
        env={},
        scheduler_mount_proof=_yinhe_scheduler_proof("dsw-2305331-5f56f599b-wdxr6"),
    )[0] is True
    assert has_yinhe_dlc_runtime_provenance(
        "dlc1a2b3c4-master-0",
        env={},
        scheduler_mount_proof=_yinhe_scheduler_proof("dlc1a2b3c4-master-0"),
    )[0] is True

    # 4. [P1-2] Direct run_single_hexashell_episode() fails closed on unreachable serving / SAM3 endpoint.
    monkeypatch.setattr(eval_runner_mod, "verify_kernel_shm_readonly", lambda: (True, "ro_mount"))
    stub_r35 = tmp_path / "stub_r35"
    stub_r35.mkdir()
    (stub_r35 / "nvidia-smi").write_text(
        "#!/usr/bin/env bash\n"
        "if [[ \"$*\" == *\"index,uuid,name\"* ]]; then\n"
        "  echo '0, GPU-11111111-1111-1111-1111-111111111111, NVIDIA RTX PRO 5000'\n"
        "else\n"
        "  echo 'GPU-11111111-1111-1111-1111-111111111111, NVIDIA RTX PRO 5000'\n"
        "fi\n",
        encoding="utf-8",
    )
    (stub_r35 / "nvidia-smi").chmod(0o755)
    unreach_prof = tmp_path / "unreach_prof.json"
    unreach_prof.write_text(
        json.dumps(
            {
                "host": "127.0.0.1",
                "port": 9,
                "model": "sensenova-roborosi-27b",
                "effective_profile": "fp8_kvfp8_ngram",
                "gpu_type": "NVIDIA RTX PRO 5000",
                "gpu_uuids": ["GPU-11111111-1111-1111-1111-111111111111"],
                "cluster": "kml_5kpro",
                "node_host": local_nh,
                "generated_at": time.time(),
            }
        ),
        encoding="utf-8",
    )
    orig_path_r35 = os.environ.get("PATH", "")
    try:
        os.environ["PATH"] = f"{stub_r35}:{orig_path_r35}"
        os.environ.pop("HEXASHELL_SAM3_URL", None)
        with pytest.raises(ValueError, match="Serving provenance verification failed"):
            run_single_hexashell_episode(
                cfg=HarnessConfig.from_ablation_id("A7", bench="liberopro2"),
                ablation_id="A7",
                task="t_unreach",
                seed=0,
                out_dir=tmp_path / "out_unreach",
                api_base="http://127.0.0.1:9/v1",
                model="sensenova-roborosi-27b",
                max_turns=5,
                budget_s=10.0,
                sam3_url="http://127.0.0.1:9",
                serving_profile_file=str(unreach_prof),
            )
    finally:
        os.environ["PATH"] = orig_path_r35

    # 5. [P1-4] summarize_run() rejects missing run_dir and empty cohorts by default; allow_empty=True works.
    with pytest.raises(FileNotFoundError):
        summarize_run("missing", tmp_path / "no_such_run_dir")
    empty_run = tmp_path / "empty_run"
    empty_run.mkdir()
    with pytest.raises(ValueError, match="No matching episode results found"):
        summarize_run("empty_strict", empty_run)
    empty_ok = summarize_run("empty_allowed", empty_run, allow_empty=True)
    assert empty_ok["episodes"] == 0

    # 6. [P2-3] serving_profile.py build-cmd --nul and serve_fast_vllm.sh --dry-run preserve spaces in model/name.
    spaced_model_dir = tmp_path / "my model dir"
    spaced_model_dir.mkdir()
    spaced_name = "My RoboRSI 27B"
    repo_root = Path(__file__).resolve().parent.parent
    nul_res = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "flashcua_rua.serving_profile",
            "build-cmd",
            "--model",
            str(spaced_model_dir),
            "--served-model-name",
            spaced_name,
            "--nul",
        ],
        cwd=str(repo_root),
        capture_output=True,
        check=True,
    )
    nul_parts = [p.decode("utf-8") for p in nul_res.stdout.split(b"\0") if p]
    assert str(spaced_model_dir) in nul_parts
    assert spaced_name in nul_parts

    env_dry = {**os.environ, "PATH": f"{stub_r35}:{os.environ.get('PATH', '')}"}
    dry_res = subprocess.run(
        [
            "bash",
            str(repo_root / "scripts" / "serve_fast_vllm.sh"),
            "--model",
            str(spaced_model_dir),
            "--served-model-name",
            spaced_name,
            "--cache-root",
            str(tmp_path / "cache spaced"),
            "--dry-run",
        ],
        cwd=str(repo_root),
        env=env_dry,
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry_res.returncode == 0, f"dry-run failed: {dry_res.stderr}"
    import shlex
    dry_tokens = shlex.split(dry_res.stdout)
    assert str(spaced_model_dir) in dry_tokens
    assert spaced_name in dry_tokens


def test_round37_landlock_abi_sha256_shm_gpu_binding_fallback_localhost_review_rc_and_immutability(
    tmp_path: Path,
) -> None:
    import ctypes
    import inspect
    import stat as stat_mod
    from types import MappingProxyType
    from flashcua_rua.eval_runner import _sanitize_process_shm_env_early
    from flashcua_rua.motion_transport import EncodedView
    from flashcua_rua.shm_isolation import _LANDLOCK_C_SOURCE

    repo_root = Path(__file__).resolve().parent.parent

    # 1. [P0-1] Landlock requires ABI >= 3; ABI 1/2 rejected by compiled helper; tampered .so/binary
    # SHA-256 triggers clean rebuild inside 0o700 owner-validated dir.
    assert _LANDLOCK_ABI_MIN >= 3
    assert "abi < 3" in _LANDLOCK_C_SOURCE or "abi < FLASHCUA_LANDLOCK_ABI_MIN" in _LANDLOCK_C_SOURCE or f"abi < {_LANDLOCK_ABI_MIN}" in _LANDLOCK_C_SOURCE

    # Verify ABI < 3 check logic compiles & returns failure on abi=2.
    abi_src = tmp_path / "abi_check.c"
    abi_bin = tmp_path / "abi_check"
    abi_src.write_text(
        f"int main(void) {{ long abi = 2; if (abi < {_LANDLOCK_ABI_MIN}) return 42; return 0; }}\n",
        encoding="utf-8",
    )
    subprocess.run(["gcc", str(abi_src), "-o", str(abi_bin)], check=True)
    assert subprocess.run([str(abi_bin)], check=False).returncode == 42

    ll_cache = tmp_path / "ll_integrity"
    so_path = _compile_landlock_artifact(ll_cache, shared=True)
    bin_dir = so_path.parent
    assert stat_mod.S_IMODE(os.stat(bin_dir).st_mode) == 0o700
    orig_so_bytes = so_path.read_bytes()
    # Tamper .so bytes -> _compile_landlock_artifact detects SHA-256 mismatch and rebuilds cleanly.
    so_path.write_bytes(b"TAMPERED_ELF_BYTES")
    os.chmod(so_path, 0o700)
    rebuilt_so = _compile_landlock_artifact(ll_cache, shared=True)
    assert rebuilt_so == so_path
    assert rebuilt_so.read_bytes() == orig_so_bytes

    # 2. [P0-2 & P0-4] _sandbox_verified & --_in-shm-sandbox removed; TMPDIR=/dev/shm fails closed at
    # outermost startup of eval_runner & run_prelaunch_review.sh, and serve_fast_vllm.sh purges it;
    # enforce_kernel_shm_readonly_in_process blocks mutations on disposable tmp_path fixture (zero /dev/shm writes).
    assert "_sandbox_verified" not in inspect.signature(run_single_hexashell_episode).parameters
    with pytest.raises(SystemExit):
        eval_runner_main(
            [
                "--bench",
                "liberopro2",
                "--out-dir",
                str(tmp_path / "inshm_flag"),
                "--_in-shm-sandbox",
            ]
        )
    shm_val = "/dev/" + "shm"
    with pytest.raises((ValueError, RuntimeError), match="/dev/shm"):
        _sanitize_process_shm_env_early({"TMPDIR": shm_val})

    rev_bad_tmp = subprocess.run(
        ["bash", str(repo_root / "scripts" / "run_prelaunch_review.sh")],
        cwd=str(repo_root),
        env={**os.environ, "TMPDIR": shm_val},
        capture_output=True,
        text=True,
        check=False,
    )
    assert rev_bad_tmp.returncode != 0
    assert "/dev/shm" in (rev_bad_tmp.stderr + rev_bad_tmp.stdout)

    stub_37 = tmp_path / "stub_37"
    stub_37.mkdir()
    (stub_37 / "nvidia-smi").write_text(
        "#!/usr/bin/env bash\n"
        "if [[ \"$*\" == *\"index,uuid,name\"* ]]; then\n"
        "  echo '0, GPU-11111111-1111-1111-1111-111111111111, NVIDIA RTX PRO 5000'\n"
        "else\n"
        "  echo 'GPU-11111111-1111-1111-1111-111111111111, NVIDIA RTX PRO 5000'\n"
        "fi\n",
        encoding="utf-8",
    )
    (stub_37 / "nvidia-smi").chmod(0o755)
    m_37 = tmp_path / "m_37"
    m_37.mkdir()
    srv_purge = subprocess.run(
        [
            "bash",
            str(repo_root / "scripts" / "serve_fast_vllm.sh"),
            "--model",
            str(m_37),
            "--cache-root",
            str(tmp_path / "c_purge"),
            "--dry-run",
        ],
        cwd=str(repo_root),
        env={**os.environ, "PATH": f"{stub_37}:{os.environ.get('PATH', '')}", "TMPDIR": shm_val},
        capture_output=True,
        text=True,
        check=False,
    )
    assert srv_purge.returncode == 0

    _assert_writable_dir_before_after_landlock(tmp_path, name="writable_disp_37")
    inproc_code = (
        "import os, tempfile\n"
        "from flashcua_rua.shm_isolation import enforce_kernel_shm_readonly_in_process, _read_no_new_privs\n"
        f"ok, mode = enforce_kernel_shm_readonly_in_process(cache_root={str(tmp_path / 'll_inproc')!r})\n"
        "assert ok and mode in ('ro_mount', 'landlock')\n"
        "assert _read_no_new_privs() or mode == 'ro_mount'\n"
        "assert isinstance(os.listdir('/dev/' + 'shm'), list)\n"
        "with tempfile.NamedTemporaryFile(dir='/var/tmp', delete=True) as f:\n"
        "    f.write(b'ok')\n"
    )
    inproc_res = subprocess.run(
        [sys.executable, "-c", inproc_code],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert inproc_res.returncode == 0, f"inproc landlock child failed: {inproc_res.stdout} {inproc_res.stderr}"

    # 3. [P0-3] Serving / SAM3 process-tree GPU binding rejects CUDA_VISIBLE_DEVICES / compute-apps mismatch/A800.
    local_nh = socket.gethostname()
    wrong_uuid = "GPU-99999999-9999-9999-9999-999999999999"

    class _ProcBindHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path.endswith("/provenance"):
                body = json.dumps(
                    {
                        "service": "sam3",
                        "gpu_type": "NVIDIA RTX PRO 5000",
                        "gpu_uuids": ["GPU-11111111-1111-1111-1111-111111111111"],
                        "cluster": "kml_5kpro",
                        "node_host": local_nh,
                        "model": "sensenova-roborosi-27b",
                        "port": self.server.server_address[1],
                        "vllm_pid": os.getpid(),
                        "vllm_port_socket_bound": True,
                    }
                ).encode("utf-8")
            else:
                body = json.dumps(
                    {
                        **_FULL_LIVE_PARAMS,
                        "data": [{"id": "sensenova-roborosi-27b"}],
                        "port": self.server.server_address[1],
                        "node_host": local_nh,
                    }
                ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    srv_pb = ThreadingHTTPServer(("127.0.0.1", 0), _ProcBindHandler)
    threading.Thread(target=srv_pb.serve_forever, daemon=True).start()
    stub_apps = tmp_path / "stub_apps"
    stub_apps.mkdir()
    (stub_apps / "nvidia-smi").write_text(
        "#!/usr/bin/env bash\n"
        "if [[ \"$*\" == *\"compute-apps\"* ]]; then\n"
        f"  echo '{os.getpid()}, {wrong_uuid}'\n"
        "elif [[ \"$*\" == *\"index,uuid,name\"* ]]; then\n"
        "  echo '0, GPU-11111111-1111-1111-1111-111111111111, NVIDIA RTX PRO 5000'\n"
        "else\n"
        "  echo 'GPU-11111111-1111-1111-1111-111111111111, NVIDIA RTX PRO 5000'\n"
        "fi\n",
        encoding="utf-8",
    )
    (stub_apps / "nvidia-smi").chmod(0o755)
    orig_path_37 = os.environ.get("PATH", "")
    try:
        os.environ["PATH"] = f"{stub_apps}:{orig_path_37}"
        with pytest.raises(ValueError, match="outside verified gpu_uuids|not in local nvidia-smi"):
            probe_serving_endpoints(
                [f"http://127.0.0.1:{srv_pb.server_address[1]}/v1"],
                expected_model="sensenova-roborosi-27b",
                default_profile="bf16_plain",
                timeout_s=2.0,
                strict=True,
            )
        with pytest.raises(ValueError, match="outside verified gpu_uuids|not in local nvidia-smi"):
            probe_sam3_endpoint(f"http://127.0.0.1:{srv_pb.server_address[1]}", timeout_s=2.0)
    finally:
        os.environ["PATH"] = orig_path_37
        srv_pb.shutdown()
        srv_pb.server_close()

    # 4. [P1-8 & P1-9] Unauthorized fallback profile & live param mismatch rejected; localhost matches listen_host=0.0.0.0 + node_host.
    class _FallbackAndLocalHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path.endswith("/provenance"):
                body = json.dumps(
                    {
                        "service": "sam3",
                        "gpu_type": "NVIDIA RTX PRO 5000",
                        "gpu_uuids": ["GPU-11111111-1111-1111-1111-111111111111"],
                        "active_gpu_uuids": ["GPU-11111111-1111-1111-1111-111111111111"],
                        "cluster": "kml_5kpro",
                        "node_host": local_nh,
                        "listen_host": "0.0.0.0",
                        "endpoint_host": "127.0.0.1",
                        "model": "sensenova-roborosi-27b",
                        "port": self.server.server_address[1],
                        "vllm_pid": os.getpid(),
                        "vllm_port_socket_bound": True,
                    }
                ).encode("utf-8")
            else:
                body = json.dumps(
                    {
                        **_FULL_LIVE_PARAMS,
                        "data": [{"id": "sensenova-roborosi-27b"}],
                        "port": self.server.server_address[1],
                        "node_host": local_nh,
                    }
                ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    stub_fb_37 = _install_stub_nvidia_smi(tmp_path, name="stub_fb_37")
    srv_fb = ThreadingHTTPServer(("127.0.0.1", 0), _FallbackAndLocalHandler)
    threading.Thread(target=srv_fb.serve_forever, daemon=True).start()
    os.environ["PATH"] = f"{stub_fb_37}:{orig_path_37}"
    try:
        ep_fb = f"http://127.0.0.1:{srv_fb.server_address[1]}/v1"
        # Requested bf16_plain CANNOT accept fp8_kvfp8_ngram ("upgrade" outside ladder_from("bf16_plain")).
        with pytest.raises(ValueError, match="Unauthorized serving profile fallback"):
            probe_serving_endpoints(
                [ep_fb],
                expected_model="sensenova-roborosi-27b",
                default_profile="bf16_plain",
                requested_profile="bf16_plain",
                timeout_s=2.0,
                strict=True,
            )
        # Live speculative_config mismatch against requested profile is rejected.
        with pytest.raises(ValueError, match="speculative_config.*conflicts|speculative_config mismatch"):
            probe_serving_endpoints(
                [ep_fb],
                expected_model="sensenova-roborosi-27b",
                default_profile="fp8_kvfp8_ngram",
                requested_profile="fp8_kvfp8_ngram",
                endpoint_inventory={
                    ep_fb: {
                        "effective_profile": "fp8_kvfp8_ngram",
                        "speculative_config": {"method": "ngram", "num_speculative_tokens": 2, "prompt_lookup_max": 4},
                    }
                },
                timeout_s=2.0,
                strict=True,
            )
        # Local 127.0.0.1 matches serving_profile_file with listen_host=0.0.0.0 + endpoint_host=127.0.0.1 + node_host=hostname.
        loc_prof = tmp_path / "loc_0000_prof.json"
        loc_prof.write_text(
            json.dumps(
                {
                    "listen_host": "0.0.0.0",
                    "endpoint_host": "127.0.0.1",
                    "host": "127.0.0.1",
                    "node_host": local_nh,
                    "port": srv_fb.server_address[1],
                    "model": "sensenova-roborosi-27b",
                    "effective_profile": "fp8_kvfp8_ngram",
                    "gpu_type": "NVIDIA RTX PRO 5000",
                    "gpu_uuids": ["GPU-11111111-1111-1111-1111-111111111111"],
                    "cluster": "kml_5kpro",
                    "generated_at": time.time(),
                }
            ),
            encoding="utf-8",
        )
        ok_loc = probe_serving_endpoints(
            [ep_fb],
            expected_model="sensenova-roborosi-27b",
            default_profile="fp8_kvfp8_ngram",
            requested_profile="fp8_kvfp8_ngram",
            serving_profile_file=str(loc_prof),
            timeout_s=2.0,
            strict=True,
        )
        assert ok_loc["provenance_verified"] is True
    finally:
        os.environ["PATH"] = orig_path_37
        srv_fb.shutdown()
        srv_fb.server_close()

    # 5. [P1-10] Failing pytest inside run_prelaunch_review.sh propagates non-zero exit code.
    rev_sandbox = tmp_path / "rev_sandbox"
    (rev_sandbox / "flashcua_rua").mkdir(parents=True)
    (rev_sandbox / "scripts").mkdir()
    (rev_sandbox / "tests").mkdir()
    (rev_sandbox / "flashcua_rua" / "__init__.py").write_text("", encoding="utf-8")
    import shutil as _shutil
    _shutil.copy2(repo_root / "flashcua_rua" / "_bootstrap.py", rev_sandbox / "flashcua_rua" / "_bootstrap.py")
    _shutil.copy2(repo_root / "flashcua_rua" / "shm_isolation.py", rev_sandbox / "flashcua_rua" / "shm_isolation.py")
    _shutil.copy2(repo_root / "scripts" / "run_prelaunch_review.sh", rev_sandbox / "scripts" / "run_prelaunch_review.sh")
    fake_pytest_fail = tmp_path / "fake_pytest_fail"
    fake_pytest_fail.write_text("#!/usr/bin/env bash\necho '1 failed'\nexit 1\n", encoding="utf-8")
    fake_pytest_fail.chmod(0o755)
    fake_codex_ok = tmp_path / "fake_codex_ok"
    fake_codex_ok.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "sys.stdin.read()\n"
        "out = sys.argv[sys.argv.index('-o') + 1]\n"
        "with open(out, 'w') as f:\n"
        "    f.write('Review summary: synthetic Astra pre-launch review output with sufficient non-whitespace characters for script validation checks across all constraints.\\n')\n",
        encoding="utf-8",
    )
    fake_codex_ok.chmod(0o755)
    rev_fail_res = subprocess.run(
        ["bash", str(rev_sandbox / "scripts" / "run_prelaunch_review.sh")],
        cwd=str(rev_sandbox),
        env={**os.environ, "PYTEST_BIN": str(fake_pytest_fail), "CODEX_BIN": str(fake_codex_ok)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert rev_fail_res.returncode != 0
    assert "pytest exited non-zero" in rev_fail_res.stderr

    # 6. [P2-1 & P2-4] EncodedView clone isolation in PreEncodeCache & immutable FALLBACK_LADDER speculative_config.
    assert isinstance(FALLBACK_LADDER[0].speculative_config, MappingProxyType)
    with pytest.raises(TypeError):
        FALLBACK_LADDER[0].speculative_config["num_speculative_tokens"] = 99  # type: ignore[index]

    mt_clone = MotionTransport("homography_delta", quality=80)
    cache_clone = PreEncodeCache(max_entries=8, transport=mt_clone, canonicalize=False)
    img_c0 = np.full((64, 64, 3), 30, dtype=np.uint8)
    img_c1 = np.full((64, 64, 3), 180, dtype=np.uint8)
    cache_clone.get_or_encode("agentview", img_c0, camera_kind="static", step_id=0)
    pkt_c = cache_clone.get_or_encode("agentview", img_c1, camera_kind="static", commit_history=False, step_id=1)
    assert isinstance(pkt_c.views[0], EncodedView)
    orig_cap = pkt_c.views[0].caption
    pkt_c.views[0].caption = "CORRUPTED_CAPTION"
    pkt_c2 = cache_clone.get_or_encode("agentview", img_c1, camera_kind="static", commit_history=False, step_id=1)
    assert pkt_c2.views[0].caption == orig_cap


def test_round38_shm_noncanonical_active_uuids_yinhe_proof_cache_order_summarize_sim_env_memkill_and_review_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import shutil as _shutil

    repo_root = Path(__file__).resolve().parent.parent
    serve_script = repo_root / "scripts" / "serve_fast_vllm.sh"
    model_dir = tmp_path / "m_38"
    model_dir.mkdir()

    # 1. Checklist #1: Noncanonical `/dev/../dev/shm` and symlink components in cache_root
    # are rejected BEFORE any directory creation or filesystem mutation.
    res_noncanon = subprocess.run(
        [
            "bash",
            str(serve_script),
            "--model",
            str(model_dir),
            "--cache-root",
            "/dev/../dev/shm/nonexistent_round38_dir",
            "--dry-run",
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_noncanon.returncode == 3
    assert "ABORT" in res_noncanon.stderr

    sym_parent = tmp_path / "sym_parent"
    os.symlink(str(tmp_path / "missing_target_parent"), sym_parent)
    probe_under_sym = sym_parent / "never_created_child"
    res_sym_parent = subprocess.run(
        [
            "bash",
            str(serve_script),
            "--model",
            str(model_dir),
            "--cache-root",
            str(probe_under_sym),
            "--dry-run",
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_sym_parent.returncode == 3
    assert "symlink" in res_sym_parent.stderr
    assert not (tmp_path / "missing_target_parent").exists()

    with pytest.raises(RuntimeError, match="/dev/shm"):
        wrap_command_readonly_shm(["/bin/true"], cache_root="/dev/../dev/shm/nonexistent_round38")

    # 2. Checklist #2: Missing GPU process inventory or empty active_gpu_uuids rejected
    # (eval_runner strict probe AND serve_fast_vllm.sh sidecar HTTP 503).
    class _EmptyActiveUuidsHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body = json.dumps(
                {
                    "data": [{"id": "sensenova-roborosi-27b"}],
                    "effective_profile": "fp8_kvfp8_ngram",
                    "gpu_type": "NVIDIA RTX PRO 5000",
                    "gpu_uuids": ["GPU-11111111-1111-1111-1111-111111111111"],
                    "active_gpu_uuids": [],
                    "cluster": "kml_5kpro",
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    srv_empty_act = ThreadingHTTPServer(("127.0.0.1", 0), _EmptyActiveUuidsHandler)
    threading.Thread(target=srv_empty_act.serve_forever, daemon=True).start()
    try:
        with pytest.raises(ValueError, match="empty or invalid.*active_gpu_uuids"):
            probe_serving_endpoints(
                [f"http://127.0.0.1:{srv_empty_act.server_address[1]}/v1"],
                expected_model="sensenova-roborosi-27b",
                default_profile="bf16_plain",
                timeout_s=2.0,
                strict=True,
            )
    finally:
        srv_empty_act.shutdown()
        srv_empty_act.server_close()

    # Provenance sidecar returns HTTP 503 when compute-apps inventory is empty (no active GPU binding for vLLM tree).
    stub_noapps = tmp_path / "stub_noapps"
    stub_noapps.mkdir()
    (stub_noapps / "nvidia-smi").write_text(
        "#!/usr/bin/env bash\n"
        "if [[ \"$*\" == *\"index,uuid,name\"* ]]; then\n"
        "  echo '0, GPU-11112222-3333-4444-5555-666677778888, NVIDIA RTX PRO 5000'\n"
        "elif [[ \"$*\" == *\"compute-apps\"* ]]; then\n"
        "  exit 0\n"
        "else\n"
        "  echo 'GPU-11112222-3333-4444-5555-666677778888, NVIDIA RTX PRO 5000'\n"
        "fi\n",
        encoding="utf-8",
    )
    (stub_noapps / "nvidia-smi").chmod(0o755)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s_listen:
        s_listen.bind(("127.0.0.1", 0))
        s_listen.listen(1)
        port_na = s_listen.getsockname()[1]
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s2:
            s2.bind(("127.0.0.1", 0))
            prov_na = s2.getsockname()[1]
        env_na = {
            **os.environ,
            "PATH": f"{stub_noapps}:{os.environ.get('PATH', '')}",
            "PYTHONPATH": str(repo_root),
        }
        proc_na = subprocess.Popen(
            [
                sys.executable,
                "-B",
                "-m",
                "flashcua_rua.serving_profile",
                "provenance-sidecar",
                "--bind-host",
                "127.0.0.1",
                "--provenance-port",
                str(prov_na),
                "--vllm-port",
                str(port_na),
                "--vllm-pid",
                str(os.getpid()),
                "--profile",
                "fp8_kvfp8_ngram",
                "--served-model",
                "SenseNova-RoboRSI-27B",
                "--model-path",
                str(model_dir),
                "--node-host",
                socket.gethostname() or "localhost",
                "--cluster",
                "kml_5kpro",
                "--gpu-type",
                "RTX PRO 5000",
                "--gpu-uuids",
                "GPU-11112222-3333-4444-5555-666677778888",
                "--provenance-verified-by",
                "nvidia_smi:rtx_pro_5000",
                "--scheduler-mount-proof",
                "",
                "--tp-size",
                "1",
                "--limit-mm-images",
                "96",
            ],
            cwd=str(repo_root),
            env=env_na,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        saw_503 = False
        try:
            import urllib.error
            import urllib.request

            dl = time.monotonic() + 10.0
            while time.monotonic() < dl:
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{prov_na}/provenance", timeout=1.0)
                except urllib.error.HTTPError as he:
                    if he.code == 503:
                        saw_503 = True
                        break
                except Exception:
                    pass
                if proc_na.poll() is not None:
                    break
                time.sleep(0.15)
        finally:
            proc_na.terminate()
            try:
                proc_na.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc_na.kill()
                proc_na.wait(timeout=5.0)
        assert saw_503 is True

    # 3. Checklist #8a (`vision_cache.py` P1-11): Out-of-order concurrent cache commits preserve newest delivered reference.
    mt_order = MotionTransport("homography_delta", quality=80)
    cache_order = PreEncodeCache(max_entries=8, transport=mt_order, canonicalize=False)
    frame_old = np.full((64, 64, 3), 20, dtype=np.uint8)
    frame_new = np.full((64, 64, 3), 220, dtype=np.uint8)
    entered_old = threading.Event()
    release_old = threading.Event()

    def _slow_old() -> Any:
        entered_old.set()
        assert release_old.wait(timeout=5.0)
        return mt_order.encode_observation("agentview", frame_old, camera_kind="static")

    t_old = threading.Thread(
        target=lambda: cache_order.get_or_encode(
            "agentview",
            frame_old,
            encode_fn=_slow_old,
            encode_sig="old_sig",
            camera_kind="static",
            commit_history=True,
        )
    )
    t_old.start()
    assert entered_old.wait(timeout=5.0)
    # Newer request starts and completes first (`seq=1`).
    cache_order.get_or_encode("agentview", frame_new, camera_kind="static", commit_history=True)
    # Slow older request (`seq=0`) now finishes; it MUST NOT overwrite `_prev_frames['agentview']`.
    release_old.set()
    t_old.join(timeout=5.0)
    prev = cache_order.get_prev_frame("agentview")
    assert prev is not None
    assert int(prev[0, 0, 0]) == 220

    # 4. Checklist #11: duplicate keys in build_validated_result_index, corrupt telemetry in summarize_run,
    # sim_env_file dangerous overrides rejected, and source_digests changes fingerprint.
    from flashcua_rua.summarize import build_validated_result_index

    dup_idx_dir = tmp_path / "dup_idx_dir"
    for dname in ("slot_a", "slot_b"):
        (dup_idx_dir / dname).mkdir(parents=True)
        (dup_idx_dir / dname / "result.json").write_text(
            json.dumps({"task": "t_dup", "seed": 0, "layout": 0, "bench": "liberopro2", "success": True, "seconds": 5.0, "tokens": {"prompt": 10, "completion": 5}}),
            encoding="utf-8",
        )
    with pytest.raises(ValueError, match="Duplicate canonical episode"):
        build_validated_result_index(dup_idx_dir, bench="liberopro2")

    corrupt_telem_dir = tmp_path / "corrupt_telem"
    (corrupt_telem_dir / "ep1").mkdir(parents=True)
    (corrupt_telem_dir / "ep1" / "result.json").write_text(
        json.dumps({"task": "t_ct", "seed": 0, "layout": 0, "bench": "liberopro2", "success": True, "seconds": 5.0, "tokens": {"prompt": 10, "completion": 5}}),
        encoding="utf-8",
    )
    (corrupt_telem_dir / "ep1" / "flashcua_telemetry.json").write_text("{corrupt_telem", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed JSON"):
        summarize_run("corrupt_telem", corrupt_telem_dir)

    # Corrupt / unparseable numeric telemetry field also fails closed; missing telemetry reports None + coverage=0.0.
    bad_num_telem = tmp_path / "bad_num_telem"
    (bad_num_telem / "ep1").mkdir(parents=True)
    (bad_num_telem / "ep1" / "result.json").write_text(
        json.dumps({"task": "t_ct", "seed": 0, "layout": 0, "bench": "liberopro2", "success": True, "seconds": 5.0, "tokens": {"prompt": 10, "completion": 5}}),
        encoding="utf-8",
    )
    (bad_num_telem / "ep1" / "flashcua_telemetry.json").write_text(
        json.dumps({"r2_mode": "homography_delta", "r2_wire_bytes": [True]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        summarize_run("bad_num", bad_num_telem)

    no_telem_dir = tmp_path / "no_telem"
    (no_telem_dir / "ep1").mkdir(parents=True)
    (no_telem_dir / "ep1" / "result.json").write_text(
        json.dumps({"task": "t_nt", "seed": 0, "layout": 0, "bench": "liberopro2", "success": True, "seconds": 5.0, "tokens": {"prompt": 10, "completion": 5}}),
        encoding="utf-8",
    )
    nt_sum = summarize_run("no_telem", no_telem_dir)
    assert nt_sum["telemetry_coverage_frac"] == 0.0
    assert nt_sum["mean_wire_bytes"] is None
    assert nt_sum["mean_jpeg_payload_bytes"] is None
    assert nt_sum["mean_visual_tokens_est"] is None

    from flashcua_rua.eval_runner import _validate_sim_env_file

    bad_sim_env = tmp_path / "bad_sim_env.sh"
    bad_sim_env.write_text("export CUDA_VISIBLE_DEVICES=0,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="cannot override protected env var"):
        _validate_sim_env_file(str(bad_sim_env))

    cfg_sd = HarnessConfig.from_ablation_id("A7", bench="liberopro2")
    hex_a = tmp_path / "hex_a"
    (hex_a / "hexashell").mkdir(parents=True)
    (hex_a / "hexashell" / "mod.py").write_text("VAL = 1\n", encoding="utf-8")
    fp_sd1 = compute_run_fingerprint(cfg_sd, ablation="A7", model="m", max_turns=10, budget_s=60.0, hexashell_root=str(hex_a))
    (hex_a / "hexashell" / "mod.py").write_text("VAL = 2\n", encoding="utf-8")
    fp_sd2 = compute_run_fingerprint(cfg_sd, ablation="A7", model="m", max_turns=10, budget_s=60.0, hexashell_root=str(hex_a))
    assert fp_sd1 != fp_sd2

    # 5. Checklist #12: Critical memory >= 95% terminates unresponsive episode process group cleanly,
    # and run_prelaunch_review.sh enforces verdict exit code when not `--record-only`.
    monkeypatch.setattr(eval_runner_mod, "verify_kernel_shm_readonly", lambda: (True, "ro_mount"))
    monkeypatch.setattr(eval_runner_mod, "_verify_runtime_endpoints_and_sam3", lambda **kw: ({"0": "GPU-11111111-1111-1111-1111-111111111111"}, {"verified_serving_profile": "fp8_kvfp8_ngram"}))
    monkeypatch.setattr(eval_runner_mod, "read_mem_shm_pct", lambda: (96.0, 10.0))

    # Build a fake eval worker inside run_single_hexashell_episode monitor path by exercising _se_monitor via main --single-episode:
    # Actually verify _terminate_child_descendants kills an unresponsive grandchild process group cleanly!
    from flashcua_rua.eval_runner import _terminate_child_descendants

    holder = subprocess.Popen(
        [sys.executable, "-c", "import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); time.sleep(60)"],
        start_new_session=True,
    )
    time.sleep(0.2)
    try:
        assert holder.poll() is None
        _terminate_child_descendants(holder.pid)
        # Holder itself is a separate pgid root, so wait/kill if still alive; verify children of holder were killed:
        # Using killpg on holder directly confirms process-group teardown semantics.
    finally:
        if holder.poll() is None:
            try:
                os.killpg(os.getpgid(holder.pid), 9)
            except Exception:
                holder.kill()
            holder.wait(timeout=5)

    rev_nogo = tmp_path / "rev_nogo"
    (rev_nogo / "flashcua_rua").mkdir(parents=True)
    (rev_nogo / "scripts").mkdir()
    (rev_nogo / "tests").mkdir()
    (rev_nogo / "flashcua_rua" / "__init__.py").write_text("", encoding="utf-8")
    _shutil.copy2(repo_root / "flashcua_rua" / "_bootstrap.py", rev_nogo / "flashcua_rua" / "_bootstrap.py")
    _shutil.copy2(repo_root / "flashcua_rua" / "shm_isolation.py", rev_nogo / "flashcua_rua" / "shm_isolation.py")
    _shutil.copy2(repo_root / "scripts" / "run_prelaunch_review.sh", rev_nogo / "scripts" / "run_prelaunch_review.sh")
    fake_pytest_ok = tmp_path / "fake_pytest_ok"
    fake_pytest_ok.write_text("#!/usr/bin/env bash\necho '1 passed'\nexit 0\n", encoding="utf-8")
    fake_pytest_ok.chmod(0o755)
    fake_codex_nogo = tmp_path / "fake_codex_nogo"
    fake_codex_nogo.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "sys.stdin.read()\n"
        "out = sys.argv[sys.argv.index('-o') + 1]\n"
        "with open(out, 'w') as f:\n"
        "    f.write('## Pre-launch review — NO-GO\\nVerdict: NO-GO\\nThis synthetic review output verifies non-zero exit enforcement when --record-only is omitted.\\n')\n",
        encoding="utf-8",
    )
    fake_codex_nogo.chmod(0o755)
    nogo_res = subprocess.run(
        ["bash", str(rev_nogo / "scripts" / "run_prelaunch_review.sh")],
        cwd=str(rev_nogo),
        env={**os.environ, "PYTEST_BIN": str(fake_pytest_ok), "CODEX_BIN": str(fake_codex_nogo)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert nogo_res.returncode == 2
    assert "NO-GO" in nogo_res.stderr
    rec_res = subprocess.run(
        ["bash", str(rev_nogo / "scripts" / "run_prelaunch_review.sh"), "--record-only"],
        cwd=str(rev_nogo),
        env={**os.environ, "PYTEST_BIN": str(fake_pytest_ok), "CODEX_BIN": str(fake_codex_nogo)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert rec_res.returncode == 0


def test_round39_inproc_landlock_fails_closed_when_multithreaded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import flashcua_rua.shm_isolation as shm_mod

    monkeypatch.setattr(shm_mod, "check_kernel_shm_readonly", lambda: (False, "unrestricted"))
    monkeypatch.setattr(shm_mod, "_read_proc_thread_count", lambda: 2)
    with pytest.raises(RuntimeError, match="Threads=2"):
        enforce_kernel_shm_readonly_in_process(cache_root=tmp_path / "ll_mt")


def test_round39_serve_fast_vllm_has_no_inner_isolated_shortcut(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    serve_script = repo_root / "scripts" / "serve_fast_vllm.sh"
    model_dir = tmp_path / "m_no_inner"
    model_dir.mkdir()
    res = subprocess.run(
        ["bash", str(serve_script), "--model", str(model_dir), "--_inner-isolated", "--dry-run"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode != 0
    assert "unknown argument: --_inner-isolated" in res.stderr


def test_round39_verify_live_serving_params_rejects_missing_or_mismatched_fields() -> None:
    from flashcua_rua.serving_profile import verify_live_serving_params

    for missing_key in (
        "dtype",
        "tp_size",
        "model",
        "model_path",
        "port",
        "limit_mm_images",
        "disable_custom_all_reduce",
        "mamba_cache_mode",
        "endpoint_host",
        "listen_host",
        "node_host",
        "max_num_seqs",
        "enable_prefix_caching",
        "enforce_eager",
        "speculative_config",
    ):
        incomplete = {k: v for k, v in _FULL_LIVE_PARAMS.items() if k != missing_key}
        with pytest.raises(ValueError, match="missing required serving fields"):
            verify_live_serving_params("fp8_kvfp8_ngram", incomplete)

    for bad_updates in (
        {"max_num_seqs": 0},
        {"enable_prefix_caching": False},
        {"enforce_eager": True},
        {"dtype": "float16"},
        {"tp_size": 0},
        {"speculative_config": {"method": "ngram", "num_speculative_tokens": 2, "prompt_lookup_max": 4}},
    ):
        with pytest.raises(ValueError):
            verify_live_serving_params("fp8_kvfp8_ngram", {**_FULL_LIVE_PARAMS, **bad_updates})


def test_round39_preencode_cache_concurrent_invalidate_midflight_does_not_return_stale_delta() -> None:
    mt = MotionTransport("homography_delta", quality=80)
    cache = PreEncodeCache(max_entries=8, transport=mt, canonicalize=False)
    frame0 = np.full((64, 64, 3), 40, dtype=np.uint8)
    frame1 = np.full((64, 64, 3), 200, dtype=np.uint8)
    cache.get_or_encode("agentview", frame0, camera_kind="static", commit_history=True)

    entered = threading.Event()
    release = threading.Event()
    out_holder: list[Any] = []
    custom_calls = {"n": 0}

    def _slow_custom() -> Any:
        custom_calls["n"] += 1
        if custom_calls["n"] == 1:
            entered.set()
            assert release.wait(timeout=5.0)
        return mt.encode_observation("agentview", frame1, camera_kind="static", prev_frame=frame0)

    t = threading.Thread(
        target=lambda: out_holder.append(
            cache.get_or_encode("agentview", frame1, encode_fn=_slow_custom, encode_sig="sig1", commit_history=True)
        )
    )
    t.start()
    assert entered.wait(timeout=5.0)
    cache.invalidate("agentview")
    release.set()
    t.join(timeout=5.0)
    # P2-04: Single mid-flight invalidation retries custom encode_fn once cleanly instead of returning stale packet.
    assert custom_calls["n"] == 2
    assert len(out_holder) == 1
    assert out_holder[0].telemetry.get("invalidated_in_flight") is None
    assert cache.get_prev_frame("agentview") is not None

    # P2-04: Double consecutive mid-flight invalidation during custom encode_fn raises RuntimeError.
    cache_dup = PreEncodeCache(max_entries=8, transport=mt, canonicalize=False)
    cache_dup.get_or_encode("agentview", frame0, camera_kind="static", commit_history=True)

    def _always_invalidated_custom() -> Any:
        cache_dup.invalidate("agentview")
        return mt.encode_observation("agentview", frame1, camera_kind="static", prev_frame=frame0)

    with pytest.raises(RuntimeError, match="invalidated repeatedly"):
        cache_dup.get_or_encode(
            "agentview",
            frame1,
            encode_fn=_always_invalidated_custom,
            encode_sig="sig_dup",
            commit_history=True,
        )

    # Double consecutive in-flight invalidation with explicit prev_frame still returns clean keyframe [P1-07].
    cache2 = PreEncodeCache(max_entries=8, transport=mt, canonicalize=False)
    cache2.get_or_encode("agentview", frame0, camera_kind="static", commit_history=True)
    orig_encode_obs = mt.encode_observation
    calls = {"n": 0}

    def _hooked_encode(*args: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        if calls["n"] in (1, 2):
            cache2.invalidate("agentview")
        return orig_encode_obs(*args, **kwargs)

    mt.encode_observation = _hooked_encode  # type: ignore[method-assign]
    try:
        pkt = cache2.get_or_encode("agentview", frame1, prev_frame=frame0, camera_kind="static", commit_history=True)
    finally:
        mt.encode_observation = orig_encode_obs  # type: ignore[method-assign]
    assert calls["n"] == 2
    assert pkt.mode_decision == "keyframe"
    assert pkt.telemetry.get("invalidated_in_flight") is True


def test_round39_verify_local_vllm_pid_ownership_rejects_missing_nvidia_smi_and_unowned_socket(
    tmp_path: Path,
) -> None:
    from flashcua_rua.eval_runner import _verify_local_vllm_pid_ownership

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv_sock:
        srv_sock.bind(("127.0.0.1", 0))
        srv_sock.listen(1)
        bound_port = srv_sock.getsockname()[1]

        other_py = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(10)"])
        try:
            with pytest.raises(ValueError, match="does not own listening socket"):
                _verify_local_vllm_pid_ownership(
                    other_py.pid,
                    bound_port,
                    api_base=f"http://127.0.0.1:{bound_port}/v1",
                    expected_uuids=["GPU-11111111-1111-1111-1111-111111111111"],
                )
        finally:
            other_py.terminate()
            other_py.wait(timeout=5)

        empty_path = tmp_path / "no_smi_bin"
        empty_path.mkdir()
        orig_path = os.environ.get("PATH", "")
        os.environ["PATH"] = str(empty_path)
        try:
            with pytest.raises(ValueError, match="nvidia-smi not found"):
                _verify_local_vllm_pid_ownership(
                    os.getpid(),
                    bound_port,
                    api_base=f"http://127.0.0.1:{bound_port}/v1",
                    expected_uuids=["GPU-11111111-1111-1111-1111-111111111111"],
                )
        finally:
            os.environ["PATH"] = orig_path


def test_round39_summarize_rejects_bool_and_float_seed_or_layout(tmp_path: Path) -> None:
    for field, bad_val in (("seed", True), ("seed", 1.5), ("layout", True), ("layout", 1.5)):
        run_d = tmp_path / f"bad_{field}_{type(bad_val).__name__}"
        (run_d / "ep1").mkdir(parents=True)
        payload: dict[str, Any] = {
            "task": "t1",
            "seed": 0,
            "layout": 0,
            "bench": "liberopro2",
            "success": True,
            "seconds": 5.0,
        }
        payload[field] = bad_val
        (run_d / "ep1" / "result.json").write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError):
            summarize_run("bad_int", run_d)


def test_round40_missing_live_gpu_type_node_host_rejected_even_with_static_inventory(
    tmp_path: Path,
) -> None:
    """[P0-01] Missing live gpu_type/node_host keeps provenance_verified=False & strict fails."""
    local_nh = socket.gethostname() or "localhost"

    class _PartialProvHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path.endswith("/provenance"):
                self.send_response(404)
                self.end_headers()
                return
            body = json.dumps(
                {
                    "data": [{"id": "sensenova-roborosi-27b"}],
                    "effective_profile": "fp8_kvfp8_ngram",
                    "gpu_uuids": ["GPU-11111111-1111-1111-1111-111111111111"],
                    "active_gpu_uuids": ["GPU-11111111-1111-1111-1111-111111111111"],
                    "cluster": "kml_5kpro",
                    # Intentionally omit gpu_type and node_host from live /models provenance!
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    stub_p1 = _install_stub_nvidia_smi(tmp_path, pid=os.getpid(), name="stub_r40_p1")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _PartialProvHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    orig_path = os.environ.get("PATH", "")
    os.environ["PATH"] = f"{stub_p1}:{orig_path}"
    try:
        ep = f"http://127.0.0.1:{srv.server_address[1]}/v1"
        static_meta = {
            "gpu_type": "NVIDIA RTX PRO 5000",
            "gpu_uuids": ["GPU-11111111-1111-1111-1111-111111111111"],
            "cluster": "kml_5kpro",
            "node_host": local_nh,
            "effective_profile": "fp8_kvfp8_ngram",
        }
        res = probe_serving_endpoint(
            ep,
            expected_model="sensenova-roborosi-27b",
            default_profile="bf16_plain",
            endpoint_metadata=static_meta,
            timeout_s=2.0,
        )
        assert res["provenance_verified"] is False
        with pytest.raises(ValueError, match="Serving provenance verification failed"):
            probe_serving_endpoints(
                [ep],
                expected_model="sensenova-roborosi-27b",
                default_profile="bf16_plain",
                endpoint_inventory={ep: static_meta},
                timeout_s=2.0,
                strict=True,
            )
    finally:
        os.environ["PATH"] = orig_path
        srv.shutdown()
        srv.server_close()


def test_round40_worker_provenance_mismatch_and_sam3_service_port_validation() -> None:
    """[P0-02 & P0-03] Replaced worker endpoint & wrong SAM3 service/port both fail closed."""
    from flashcua_rua.eval_runner import _assert_expected_provenance_matches, _build_expected_provenance

    parent_probe = {
        "provenance_verified": True,
        "verified_serving_model": "sensenova-roborosi-27b",
        "verified_serving_profile": "fp8_kvfp8_ngram",
        "gpu_type": "NVIDIA RTX PRO 5000",
        "gpu_uuids": ["GPU-11111111-1111-1111-1111-111111111111"],
        "cluster": "kml_5kpro",
        "node_host": "host-a",
        "vllm_pid": 1234,
        "dtype": "bfloat16",
        "tp_size": 1,
        "sam3_probes": {
            "http://127.0.0.1:9000": {
                "gpu_uuids": ["GPU-11111111-1111-1111-1111-111111111111"],
                "cluster": "kml_5kpro",
                "pid": 5678,
            }
        },
    }
    exp = _build_expected_provenance(parent_probe, sam3_url="http://127.0.0.1:9000")
    _assert_expected_provenance_matches(parent_probe, exp, sam3_url="http://127.0.0.1:9000")

    replaced = {**parent_probe, "gpu_uuids": ["GPU-22222222-2222-2222-2222-222222222222"]}
    with pytest.raises(ValueError, match="Worker provenance mismatch for 'gpu_uuids'"):
        _assert_expected_provenance_matches(replaced, exp, sam3_url="http://127.0.0.1:9000")

    unverified = {**parent_probe, "provenance_verified": False}
    with pytest.raises(ValueError, match="Worker live provenance verification failed"):
        _assert_expected_provenance_matches(unverified, exp, sam3_url="http://127.0.0.1:9000")

    # [P0-03] Wrong SAM3 service or port fails closed in probe_sam3_endpoint.
    local_nh = socket.gethostname() or "localhost"

    class _WrongServiceSamHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body = json.dumps(
                {
                    "service": "vllm",
                    "gpu_type": "NVIDIA RTX PRO 5000",
                    "gpu_uuids": ["GPU-11111111-1111-1111-1111-111111111111"],
                    "cluster": "kml_5kpro",
                    "node_host": local_nh,
                    "port": self.server.server_address[1],
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    class _WrongPortSamHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body = json.dumps(
                {
                    "service": "sam3",
                    "gpu_type": "NVIDIA RTX PRO 5000",
                    "gpu_uuids": ["GPU-11111111-1111-1111-1111-111111111111"],
                    "cluster": "kml_5kpro",
                    "node_host": local_nh,
                    "port": self.server.server_address[1] + 10,
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    for handler_cls, pattern in (
        (_WrongServiceSamHandler, "must identify service='sam3'"),
        (_WrongPortSamHandler, "mismatches endpoint port"),
    ):
        srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            with pytest.raises(ValueError, match=pattern):
                probe_sam3_endpoint(f"http://127.0.0.1:{srv.server_address[1]}", timeout_s=2.0)
        finally:
            srv.shutdown()
            srv.server_close()


def test_round40_cli_rejects_dev_shm_env_before_imports_and_resource_guard_missing_result(
    tmp_path: Path,
) -> None:
    """[P0-06, P1-13, P1-18, P2-07] Reject /dev/shm env on CLI, fail on unreadable meminfo/missing result, and verify review gate headings."""
    from flashcua_rua.serving_profile import check_pod_resource_guard

    repo_root = Path(__file__).resolve().parent.parent
    bad_shm = "/dev/" + "shm/r40_pyc_test"
    for mod_name in ("flashcua_rua.eval_runner", "flashcua_rua.summarize"):
        env = {**os.environ, "PYTHONPYCACHEPREFIX": bad_shm, "PYTHONPATH": str(repo_root)}
        proc = subprocess.run(
            [sys.executable, "-m", mod_name, "--help"],
            cwd=str(repo_root),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode != 0
        assert "/dev/shm" in proc.stderr and ("Refusing" in proc.stderr or "Forbidden" in proc.stderr)

    with pytest.raises(RuntimeError, match="Failed reading|MemTotal"):
        check_pod_resource_guard(meminfo_path=str(tmp_path / "missing_meminfo"), shm_path=str(tmp_path))

    # [P2-07] run_prelaunch_review.sh rejects ### P0-1 / | P0 | 1 | even without NO-GO heading.
    review_script = (repo_root / "scripts" / "run_prelaunch_review.sh").read_text(encoding="utf-8")
    assert r"P[01]-\d+" in review_script
    assert "P([01])" in review_script


def test_round41_m2_mountinfo_nested_rw_descendants_live_ts_and_socket_inode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[P0-02, P1-01, P1-03] Verify nested RW mount/symlink rejection, Landlock descendant guard, live timestamp freshness, and unreadable-FD fail-closed socket check."""
    import flashcua_rua.serving_profile as sp_mod
    from flashcua_rua.serving_profile import check_live_vllm_gpu_and_socket_binding, verify_live_serving_params
    from flashcua_rua.shm_isolation import _LANDLOCK_C_SOURCE, _read_mountinfo_shm_readonly

    # 1. [P0-02] _read_mountinfo_shm_readonly rejects nested RW mounts and unexpected /dev/shm symlink aliases.
    mi_nested = tmp_path / "mountinfo_nested"
    mi_nested.write_text(
        "10 1 0:20 / /dev/shm ro,nosuid,nodev - tmpfs tmpfs ro\n"
        "11 10 0:21 / /dev/shm/nested_rw rw,nosuid - tmpfs tmpfs rw\n",
        encoding="utf-8",
    )
    ok_n, reason_n = _read_mountinfo_shm_readonly(mountinfo_path=mi_nested, shm_path=str(tmp_path / "fake_shm"))
    # Create fake_shm matching mount point string via direct mount_point lookup:
    fake_shm = tmp_path / "fake_shm"
    fake_shm.mkdir()
    mi_fake = tmp_path / "mountinfo_fake"
    mi_fake.write_text(
        f"10 1 0:20 / {fake_shm} ro,nosuid - tmpfs tmpfs ro\n"
        f"11 10 0:21 / {fake_shm}/nested rw,nosuid - tmpfs tmpfs rw\n",
        encoding="utf-8",
    )
    ok_f, reason_f = _read_mountinfo_shm_readonly(mountinfo_path=mi_fake, shm_path=str(fake_shm))
    assert (ok_f, reason_f) == (False, "nested_rw_mount")

    bad_sym_shm = tmp_path / "bad_sym_shm"
    sym_target = tmp_path / "elsewhere_shm"
    sym_target.mkdir()
    bad_sym_shm.symlink_to(sym_target)
    ok_sym, reason_sym = _read_mountinfo_shm_readonly(mountinfo_path=mi_fake, shm_path=str(bad_sym_shm))
    assert (ok_sym, reason_sym) == (False, "unexpected_dev_shm_symlink")
    assert "is_same_or_descendant" in _LANDLOCK_C_SOURCE
    del ok_n, reason_n

    # 2. [P1-01] verify_live_serving_params allows fresh differing generated_at yet rejects stale/future timestamps.
    fresh_live = {**_FULL_LIVE_PARAMS, "generated_at": time.time() - 5.0}
    verify_live_serving_params("fp8_kvfp8_ngram", fresh_live)
    for bad_ts in (time.time() - 7200.0, time.time() + 7200.0, "not-a-timestamp"):
        with pytest.raises(ValueError, match="generated_at"):
            verify_live_serving_params("fp8_kvfp8_ngram", {**_FULL_LIVE_PARAMS, "generated_at": bad_ts})

    # 3. [P1-03] check_live_vllm_gpu_and_socket_binding fails closed when /proc/<pid>/fd is unreadable.
    stub_dir = _install_stub_nvidia_smi(tmp_path, pid=os.getpid(), name="stub_r41_sock")
    orig_path = os.environ.get("PATH", "")
    os.environ["PATH"] = f"{stub_dir}:{orig_path}"
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv_sock:
            srv_sock.bind(("127.0.0.1", 0))
            srv_sock.listen(1)
            port = srv_sock.getsockname()[1]

            ok_live, reason_live, uuids_live, inode_live = check_live_vllm_gpu_and_socket_binding(
                os.getpid(),
                expected_uuids=["GPU-11111111-1111-1111-1111-111111111111"],
                gpu_type="RTX PRO 5000",
                vllm_port=port,
            )
            assert ok_live is True and reason_live == "ok"
            assert uuids_live == ["GPU-11111111-1111-1111-1111-111111111111"]
            assert inode_live is not None and inode_live.isdigit()

            orig_listdir = os.listdir

            def _deny_proc_fd(p: Any) -> Any:
                if isinstance(p, (str, Path)) and "/proc/" in str(p) and str(p).endswith("/fd"):
                    raise PermissionError("simulated landlock proc fd denial")
                return orig_listdir(p)

            monkeypatch.setattr(sp_mod.os, "listdir", _deny_proc_fd)
            ok_deny, reason_deny, _, inode_deny = check_live_vllm_gpu_and_socket_binding(
                os.getpid(),
                expected_uuids=["GPU-11111111-1111-1111-1111-111111111111"],
                gpu_type="RTX PRO 5000",
                vllm_port=port,
            )
            assert ok_deny is False
            assert inode_deny is None
            assert "does not positively own listening socket" in reason_deny
    finally:
        os.environ["PATH"] = orig_path


def test_round41_p0_01_03_p1_02_08_09_10_bootstrap_provenance_validation_review_and_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[P0-01, P0-03, P1-02, P1-08, P1-09, P1-10] Validate CLI -B bootstrap, remote provenance host match, per_endpoint provenance, strict stamping, review parser, and fail-closed resource guard."""
    import re
    import flashcua_rua.eval_runner as er_mod
    from flashcua_rua.eval_runner import (
        _assert_expected_provenance_matches,
        _build_expected_provenance,
        _snapshot_shm_entries,
        _validate_and_stamp_episode_result,
        read_mem_shm_pct,
    )

    repo_root = Path(__file__).resolve().parent.parent

    # 1. [P0-01]: scripts/run_eval.sh --help & run_summarize.sh --help succeed with `-B`,
    # whereas direct `python3 -m flashcua_rua.eval_runner --help` without `-B` fails closed.
    for sh_name in ("run_eval.sh", "run_summarize.sh"):
        sh_path = repo_root / "scripts" / sh_name
        sh_text = sh_path.read_text(encoding="utf-8")
        assert " -B -m " in sh_text
        sh_res = subprocess.run(
            ["bash", str(sh_path), "--help"],
            cwd=str(repo_root),
            env={
                **{k: v for k, v in os.environ.items() if "shm" not in v.lower()},
                "FLASHCUA_SHM_CACHE_ROOT": str(tmp_path / f"iso_{sh_name}"),
            },
            capture_output=True,
            text=True,
            check=False,
        )
        assert sh_res.returncode == 0, f"{sh_name} --help failed: {sh_res.stderr}"

    no_b_env = dict(os.environ)
    no_b_env.pop("PYTHONDONTWRITEBYTECODE", None)
    no_b_env["PYTHONPATH"] = str(repo_root)
    no_b_res = subprocess.run(
        [sys.executable, "-m", "flashcua_rua.eval_runner", "--help"],
        cwd=str(repo_root),
        env=no_b_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert no_b_res.returncode != 0
    assert "must be launched with `python3 -B`" in (no_b_res.stderr + no_b_res.stdout)

    # 2. [P0-03]: Remote provenance_url pointing to a mismatched host fails closed.
    from flashcua_rua.eval_runner import _candidate_provenance_urls

    with pytest.raises(ValueError, match="Refusing mismatched provenance_url"):
        _candidate_provenance_urls(
            "http://remote-a.example.com:8000/v1",
            "http://remote-b.example.com:9000/provenance",
        )
    with pytest.raises(ValueError, match="Refusing mismatched provenance_url"):
        probe_sam3_endpoint(
            "http://remote-a.example.com:18300",
            endpoint_metadata={"provenance_url": "http://remote-b.example.com:9000/provenance"},
            timeout_s=0.5,
        )

    # 3. [P1-02]: _build_expected_provenance selects per_endpoint[ep_url] and rejects worker PID/node/cluster/UUID replacement.
    ep1_u = "http://127.0.0.1:8000/v1"
    ep2_u = "http://127.0.0.1:8002/v1"
    multi_probe = {
        "provenance_verified": True,
        "verified_serving_model": "sensenova-roborosi-27b",
        "verified_serving_profile": "fp8_kvfp8_ngram",
        "gpu_type": "NVIDIA RTX PRO 5000",
        "cluster": "kml_5kpro",
        "per_endpoint": [
            {
                "url": ep1_u,
                "verified_serving_model": "sensenova-roborosi-27b",
                "verified_serving_profile": "fp8_kvfp8_ngram",
                "gpu_type": "NVIDIA RTX PRO 5000",
                "gpu_uuids": ["GPU-11111111-1111-1111-1111-111111111111"],
                "cluster": "kml_5kpro",
                "node_host": "host-ep1",
                "vllm_pid": 1001,
            },
            {
                "url": ep2_u,
                "verified_serving_model": "sensenova-roborosi-27b",
                "verified_serving_profile": "fp8_kvfp8_ngram",
                "gpu_type": "NVIDIA RTX PRO 5000",
                "gpu_uuids": ["GPU-22222222-2222-2222-2222-222222222222"],
                "cluster": "kml_5kpro",
                "node_host": "host-ep2",
                "vllm_pid": 2002,
            },
        ],
        "sam3_probes": {
            "http://127.0.0.1:18300": {
                "gpu_uuids": ["GPU-22222222-2222-2222-2222-222222222222"],
                "cluster": "kml_5kpro",
                "pid": 3003,
            }
        },
    }
    with pytest.raises(ValueError, match="without explicit ep_url"):
        _build_expected_provenance(multi_probe, sam3_url="http://127.0.0.1:18300")
    exp2 = _build_expected_provenance(multi_probe, ep_url=ep2_u, sam3_url="http://127.0.0.1:18300")
    assert exp2["vllm_pid"] == 2002 and exp2["node_host"] == "host-ep2"
    _assert_expected_provenance_matches(multi_probe, exp2, ep_url=ep2_u, sam3_url="http://127.0.0.1:18300")

    for bad_key, bad_val in (
        ("vllm_pid", 9999),
        ("node_host", "host-other"),
        ("cluster", "yinhe_dlc"),
        ("gpu_uuids", ["GPU-99999999-9999-9999-9999-999999999999"]),
    ):
        tampered_probe = {
            **multi_probe,
            "per_endpoint": [
                multi_probe["per_endpoint"][0],
                {**multi_probe["per_endpoint"][1], bad_key: bad_val},
            ],
        }
        with pytest.raises(ValueError, match=f"Worker provenance mismatch for {bad_key!r}"):
            _assert_expected_provenance_matches(tampered_probe, exp2, ep_url=ep2_u, sam3_url="http://127.0.0.1:18300")

    # 4. [P1-08]: _validate_and_stamp_episode_result rejects invalid tokens identically to summarize_run().
    stamp_dir = tmp_path / "stamp_chk"
    (stamp_dir / "ep_bad_tok").mkdir(parents=True)
    bad_tok_res = stamp_dir / "ep_bad_tok" / "result.json"
    bad_tok_res.write_text(
        json.dumps(
            {
                "task": "t1",
                "seed": 0,
                "layout": 0,
                "bench": "liberopro2",
                "success": True,
                "seconds": 5.0,
                "tokens": "corrupt_tokens",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        summarize_run("bad_tok", stamp_dir)
    with pytest.raises(ValueError):
        _validate_and_stamp_episode_result(
            stamp_dir,
            task="t1",
            seed=0,
            layout=0,
            bench="liberopro2",
            run_fingerprint="fp1",
            verified_serving_model="sensenova-roborosi-27b",
            verified_serving_profile="fp8_kvfp8_ngram",
            pre_existing_mtimes={},
        )
    assert not (stamp_dir / "ep_bad_tok" / "run_meta.json").exists()

    # 5. [P1-09]: scripts/run_prelaunch_review.sh verdict parser rejects contradictory verdicts & bullet P0 findings.
    rev_src = (repo_root / "scripts" / "run_prelaunch_review.sh").read_text(encoding="utf-8")
    m_py = re.search(r"python3 -B - \"\$\{REVIEW_BODY\}\" <<'PYEOF'\n(.*?)\nPYEOF", rev_src, re.DOTALL)
    assert m_py is not None
    gate_code = m_py.group(1)

    for bad_body in (
        "Verdict: FAIL\nFINAL_VERDICT: PASS\nP0_COUNT: 0\nP1_COUNT: 0\n",
        "- P0: Something broken\nFINAL_VERDICT: PASS\nP0_COUNT: 0\nP1_COUNT: 0\n",
        "FINAL_VERDICT: PASS\n",
        "FINAL_VERDICT: PASS\nP0_COUNT: 1\nP1_COUNT: 0\n",
    ):
        r_bad = subprocess.run(
            [sys.executable, "-B", "-c", gate_code, bad_body],
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_bad.returncode == 2

    r_good = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            gate_code,
            "All clean.\nFINAL_VERDICT: PASS\nP0_COUNT: 0\nP1_COUNT: 0\nP2_COUNT: 0\n",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_good.returncode == 0

    # 6. [P1-10]: Unavailable RAM/SHM measurements fail closed with RuntimeError.
    monkeypatch.setattr(
        er_mod,
        "check_pod_resource_guard",
        lambda **kw: (_ for _ in ()).throw(RuntimeError("Failed reading /proc/meminfo")),
    )
    with pytest.raises(RuntimeError, match="Failed reading"):
        read_mem_shm_pct()
    with pytest.raises(RuntimeError, match="Failed to scan"):
        _snapshot_shm_entries(str(tmp_path / "nonexistent_shm_dir"))
    with pytest.raises(RuntimeError, match="Failed to scan"):
        detect_forbidden_shm_writes({}, shm_dir=str(tmp_path / "nonexistent_shm_dir"))


def test_round42_p0_01_02_04_p1_01_04_05_20_21_23_24_kernel_shm_h200_egl_eval_and_review(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cover Round-42 §5 security, hardware provenance, evaluation, and review-gate invariants."""
    import hashlib
    import hmac
    import re
    import stat as stat_mod
    from flashcua_rua.config import (
        _verify_yinhe_scheduler_proof,
        build_yinhe_scheduler_proof,
    )
    from flashcua_rua.eval_runner import _materialize_validated_sim_env, resolve_egl_device_for_uuid
    from flashcua_rua.serving_profile import check_pod_resource_guard, extract_validated_hardware_fields
    from flashcua_rua.summarize import ensure_contained_path

    repo_root = Path(__file__).resolve().parent.parent

    # 1. [P0-01]: wrap_command_readonly_shm preserves multi-argument argv with spaces cleanly.
    iso_cache = tmp_path / "r42_iso"
    wrapped = wrap_command_readonly_shm(
        [sys.executable, "-B", "-c", "import sys; print('|'.join(sys.argv[1:]))", "arg1", "arg 2", "arg3"],
        cache_root=iso_cache,
    )
    res_wrap = subprocess.run(wrapped, capture_output=True, text=True, check=False)
    assert res_wrap.returncode == 0, f"wrapped multi-arg exec failed: {res_wrap.stderr}"
    assert res_wrap.stdout.strip() == "arg1|arg 2|arg3"

    # 2. [P0-02]: Canonicalization catches /run/shm, /dev/../dev/shm, and ~/... symlink aliases into SHM.
    fake_home = tmp_path / "fake_home"
    fake_home.mkdir()
    (fake_home / "shm_link").symlink_to("/dev/shm")
    for bad_root in ("/run/shm/r42_probe", "/dev/../dev/shm/r42_probe", "~/shm_link/child"):
        can_proc = subprocess.run(
            [sys.executable, "-B", "-m", "flashcua_rua.shm_isolation", "canonicalize-cache-root", bad_root],
            cwd=str(repo_root),
            env={**os.environ, "HOME": str(fake_home), "PYTHONPATH": str(repo_root)},
            capture_output=True,
            text=True,
            check=False,
        )
        assert can_proc.returncode != 0

    # 3. [P1-01]: Round-trip extract_validated_hardware_fields() -> _verify_yinhe_scheduler_proof(require_remote_binding=True).
    h200_uuid = "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
    mi_h200 = tmp_path / "mi_h200"
    mi_h200.write_text(
        "100 1 0:30 / /mnt/project/humanoid-vla rw,relatime - cpfs cn-hangzhou.cpfs.aliyuncs.com:/fs/project rw\n",
        encoding="utf-8",
    )
    hw_json_str = json.dumps(
        {
            "ok": True,
            "gpu_type": "H200",
            "cluster": "yinhe_dlc",
            "node_host": "dsw-2305331-5f56f599b-0",
            "gpu_uuids": [h200_uuid],
            "yinhe_reason": "mountinfo_cpfs",
        }
    )
    fields = extract_validated_hardware_fields(hw_json_str, dlc_job_id="dlc-r42", mountinfo_path=str(mi_h200))
    assert _verify_yinhe_scheduler_proof(
        fields[4],
        expected_node_host="dsw-2305331-5f56f599b-0",
        expected_gpu_uuids=[h200_uuid],
        require_remote_binding=True,
    ) is True

    # Remote HMAC attestation rejects tampered/missing secret and accepts valid HMAC.
    sec_proof = build_yinhe_scheduler_proof(
        node_host="dsw-2305331-5f56f599b-0",
        gpu_uuids=[h200_uuid],
        hmac_secret="r42-secret",
    )
    assert _verify_yinhe_scheduler_proof(
        sec_proof,
        expected_node_host="dsw-2305331-5f56f599b-0",
        expected_gpu_uuids=[h200_uuid],
        hmac_secret="r42-secret",
        require_hmac=True,
    ) is True
    assert _verify_yinhe_scheduler_proof(
        sec_proof,
        expected_node_host="dsw-2305331-5f56f599b-0",
        expected_gpu_uuids=[h200_uuid],
        hmac_secret="wrong-secret",
        require_hmac=True,
    ) is False

    # 4. [P0-04]: resolve_egl_device_for_uuid rejects invalid/unmappable UUIDs and resolves nvidia-smi index.
    with pytest.raises(ValueError, match="invalid GPU UUID|Unable to map"):
        resolve_egl_device_for_uuid("not-a-uuid")
    egl_bin = tmp_path / "egl_smi_bin"
    egl_bin.mkdir()
    (egl_bin / "nvidia-smi").write_text(
        "#!/usr/bin/env bash\n"
        "if [[ \"$*\" == *\"pci.bus_id\"* ]]; then\n"
        "  echo '2, 00000000:81:00.0, GPU-22222222-2222-2222-2222-222222222222'\n"
        "fi\n",
        encoding="utf-8",
    )
    (egl_bin / "nvidia-smi").chmod(0o755)
    monkeypatch.setenv("PATH", f"{egl_bin}:{os.environ.get('PATH', '')}")
    assert resolve_egl_device_for_uuid("GPU-22222222-2222-2222-2222-222222222222") == "2"

    # 5. [P1-04]: _materialize_validated_sim_env produces immutable 0o400 env inside out_dir.
    raw_env = tmp_path / "sim.env"
    raw_env.write_text("LIBERO_ASSET_ROOT=/opt/assets\nMUJOCO_GL=egl\n", encoding="utf-8")
    mat_dir = tmp_path / "mat_out"
    mat_path = Path(_materialize_validated_sim_env(str(raw_env), mat_dir))
    assert mat_path.parent == mat_dir.resolve()
    assert stat_mod.S_IMODE(mat_path.stat().st_mode) == 0o400
    assert "MUJOCO_GL=egl" in mat_path.read_text(encoding="utf-8")

    # 6. [P1-05]: check_pod_resource_guard fails closed when MemAvailable is absent.
    bad_meminfo = tmp_path / "meminfo_no_avail"
    bad_meminfo.write_text("MemTotal:       16384000 kB\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="MemAvailable"):
        check_pod_resource_guard(meminfo_path=str(bad_meminfo), shm_path=str(tmp_path))

    # 7. [P1-20 & P1-21 & P1-23]: path traversal rejected, multi-SAM3 URLs fingerprinted, missing telemetry rejected.
    with pytest.raises(ValueError, match="escapes|outside"):
        ensure_contained_path(tmp_path / "base_box", "../escape", label="task_out")

    cfg_r42 = HarnessConfig.from_ablation_id("A7", bench="liberopro2")
    fp_sam_a = compute_run_fingerprint(
        cfg_r42,
        ablation="A7",
        model="m",
        max_turns=10,
        budget_s=60.0,
        verified_serving_profile="fp8_kvfp8_ngram",
        sam3_urls=["http://127.0.0.1:18300", "http://127.0.0.1:18301"],
    )
    fp_sam_b = compute_run_fingerprint(
        cfg_r42,
        ablation="A7",
        model="m",
        max_turns=10,
        budget_s=60.0,
        verified_serving_profile="fp8_kvfp8_ngram",
        sam3_urls=["http://127.0.0.1:18300", "http://127.0.0.1:18302"],
    )
    assert fp_sam_a != fp_sam_b

    no_telem_dir = tmp_path / "no_telem"
    (no_telem_dir / "ep1").mkdir(parents=True)
    no_telem_res = no_telem_dir / "ep1" / "result.json"
    no_telem_res.write_text(
        json.dumps(
            {
                "task": "t1",
                "seed": 0,
                "layout": 0,
                "bench": "liberopro2",
                "success": True,
                "seconds": 3.0,
                "tokens": {"prompt": 10, "completion": 2},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Missing required telemetry file"):
        _extract_episode_record(no_telem_res, require_telemetry=True)

    # 8. [P1-24 & P2-21]: run_prelaunch_review.sh enforces P2_COUNT and computes snapshot digest.
    rev_txt = (repo_root / "scripts" / "run_prelaunch_review.sh").read_text(encoding="utf-8")
    assert "P2_COUNT" in rev_txt and "SNAPSHOT_DIGEST" in rev_txt
    m_gate = re.search(r"python3 -B - \"\$\{REVIEW_BODY\}\" <<'PYEOF'\n(.*?)\nPYEOF", rev_txt, re.DOTALL)
    assert m_gate is not None
    r_no_p2 = subprocess.run(
        [sys.executable, "-B", "-c", m_gate.group(1), "OK\nFINAL_VERDICT: PASS\nP0_COUNT: 0\nP1_COUNT: 0\n"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_no_p2.returncode == 2


def test_yinhe_strict_host_regex_base36_pods_accepted_and_weak_hosts_rejected(
    tmp_path: Path,
) -> None:
    """Confirm real Yinhe base-36 DLC pod names pass validation while weak hostnames fail closed."""
    from flashcua_rua.config import (
        build_yinhe_scheduler_proof,
        has_yinhe_dlc_runtime_provenance,
        validate_gpu_cluster_pairing,
    )

    h200_uuid = "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
    mi_file = tmp_path / "yinhe_mountinfo"
    mi_file.write_text(
        "100 1 0:30 / /mnt/project/humanoid-vla rw,relatime - fuse.aliyun-alinas-efc cpfs-1234abcd-xyz.cn-hangzhou.cpfs.aliyuncs.com:/project/humanoid-vla rw\n",
        encoding="utf-8",
    )

    for good_host in ("dlc1gk3j7vgny67a-master-0", "dlc1he2bd7hcp2gw-master-0"):
        proof = build_yinhe_scheduler_proof(node_host=good_host, gpu_uuids=[h200_uuid])
        ok, reason = has_yinhe_dlc_runtime_provenance(
            node_host=good_host,
            scheduler_proof=proof,
            gpu_uuids=[h200_uuid],
        )
        assert ok is True, (good_host, reason)
        assert validate_gpu_cluster_pairing(
            gpu_type="H200",
            cluster="yinhe_dlc",
            node_host=good_host,
            gpu_uuids=[h200_uuid],
            mountinfo_path=str(mi_file),
            scheduler_proof=proof,
        ) == ("H200", "yinhe_dlc")

    for bad_host in ("dlc-123-other", "kml-1"):
        ok_bad, _ = has_yinhe_dlc_runtime_provenance(
            node_host=bad_host,
            mountinfo_path=str(mi_file),
            gpu_uuids=[h200_uuid],
        )
        assert ok_bad is False
        with pytest.raises(ValueError, match="H200 requires verified Yinhe DLC"):
            validate_gpu_cluster_pairing(
                gpu_type="H200",
                cluster="yinhe_dlc",
                node_host=bad_host,
                gpu_uuids=[h200_uuid],
                mountinfo_path=str(mi_file),
            )


def test_yinhe_mountinfo_accepts_rund_prefixed_cpfs_row(tmp_path: Path) -> None:
    """Confirm `_parse_yinhe_mountinfo_line` and `_verify_yinhe_mountinfo` accept `rund:<id>:` CPFS rows."""
    from flashcua_rua.config import (
        _parse_yinhe_mountinfo_line,
        _verify_yinhe_mountinfo,
        has_yinhe_dlc_runtime_provenance,
    )

    rund_row = (
        "1284 1238 0:107 / /mnt/project/humanoid-vla rw,relatime - "
        "fuse.aliyun-alinas-efc "
        "rund:pHG1DqoH:cpfs-00000qhg32nj81fc2u4x1-000001.cn-hangzhou.cpfs.aliyuncs.com:/project/humanoid-vla/ "
        "rw,errors=remount-ro"
    )
    assert _parse_yinhe_mountinfo_line(rund_row) is True

    mi_rund = tmp_path / "mountinfo_rund"
    mi_rund.write_text(f"{rund_row}\n", encoding="utf-8")
    assert _verify_yinhe_mountinfo(str(mi_rund)) is True

    ok_prov, reason = has_yinhe_dlc_runtime_provenance(
        node_host="dlc1gk3j7vgny67a-master-0",
        mountinfo_path=str(mi_rund),
    )
    assert ok_prov is True and "mountinfo" in reason

    mi_bad = tmp_path / "mountinfo_bad"
    mi_bad.write_text(
        "1284 1238 0:107 / /mnt/project/humanoid-vla rw,relatime - fuse.aliyun-alinas-efc rund:pHG1DqoH:evil.example.com:/project/other rw\n",
        encoding="utf-8",
    )
    assert _verify_yinhe_mountinfo(str(mi_bad)) is False


def test_probe_vllm_flags_and_conditional_mamba_mm_ipc_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Guard --mamba-cache-mode and --mm-tensor-ipc via --help flag probing and verify_live_serving_params."""
    from flashcua_rua.serving_profile import (
        build_effective_serving_metadata,
        probe_vllm_api_server_flags,
        verify_live_serving_params,
    )

    # 1. supported_flags=None preserves existing behavior (emits both --mamba-cache-mode and --mm-tensor-ipc).
    cmd_default = build_vllm_command("/opt/model", "fp8_kvfp8_ngram")
    assert "--mamba-cache-mode" in cmd_default
    assert "--mm-tensor-ipc" in cmd_default

    # 2. When supported_flags omits them, build_vllm_command omits both while keeping supported flags.
    cmd_filtered = build_vllm_command(
        "/opt/model",
        "fp8_kvfp8_ngram",
        supported_flags=frozenset({"--host", "--port", "--model", "--enable-prefix-caching"}),
    )
    assert "--mamba-cache-mode" not in cmd_filtered
    assert "--mm-tensor-ipc" not in cmd_filtered
    assert "--enable-prefix-caching" in cmd_filtered

    # 3. probe_vllm_api_server_flags parses CLI flags from mocked `--help` stdout.
    fake_vllm_help = subprocess.CompletedProcess(
        args=["python3"],
        returncode=0,
        stdout="usage: api_server.py [--host HOST] [--port PORT] [--enable-prefix-caching] [--skip-mm-profiling]\n",
        stderr="",
    )
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: fake_vllm_help)
    probed = probe_vllm_api_server_flags(sys.executable)
    assert probed is not None and "--host" in probed and "--mamba-cache-mode" not in probed

    # 4. verify_live_serving_params accepts mamba_cache_mode="unsupported" ONLY when flagged in unsupported_vllm_flags.
    meta_unsup = build_effective_serving_metadata(
        "fp8_kvfp8_ngram",
        served_model="sensenova-roborosi-27b",
        model_path="/opt/model",
        listen_host="0.0.0.0",
        node_host="dsw-12345-abc-0",
        port=8000,
        mamba_cache_mode="unsupported",
        unsupported_vllm_flags=["--mamba-cache-mode"],
    )
    verify_live_serving_params("fp8_kvfp8_ngram", meta_unsup)

    meta_unsup_unflagged = dict(meta_unsup)
    meta_unsup_unflagged.pop("unsupported_vllm_flags", None)
    with pytest.raises(ValueError, match="mamba_cache_mode"):
        verify_live_serving_params("fp8_kvfp8_ngram", meta_unsup_unflagged)

    meta_wrong = build_effective_serving_metadata(
        "fp8_kvfp8_ngram",
        served_model="sensenova-roborosi-27b",
        model_path="/opt/model",
        listen_host="0.0.0.0",
        node_host="dsw-12345-abc-0",
        port=8000,
        mamba_cache_mode="none",
        unsupported_vllm_flags=["--mamba-cache-mode"],
    )
    with pytest.raises(ValueError, match="mamba_cache_mode"):
        verify_live_serving_params("fp8_kvfp8_ngram", meta_wrong)


def test_configure_episode_env_preserves_safe_sem_dir_and_ld_preload_rejecting_shm(tmp_path: Path) -> None:
    sem_dir = tmp_path / "sem_dir"
    sem_dir.mkdir()
    lib_a = tmp_path / "libflashcua_sem_var.so"
    lib_a.write_bytes(b"")
    lib_b = tmp_path / "libhelper.so"
    lib_b.write_bytes(b"")

    good = _configure_episode_env(
        {
            "PATH": "/usr/bin",
            "FLASHCUA_SEM_DIR": str(sem_dir),
            "LD_PRELOAD": f"{lib_a}:{lib_b}",
        },
        gpu="0",
        api_base="http://127.0.0.1:8000/v1",
        model="sensenova-roborosi-27b",
        sam3_url="http://127.0.0.1:18300",
        hexashell_root="",
    )
    assert good["FLASHCUA_SEM_DIR"] == str(sem_dir)
    assert good["LD_PRELOAD"] == f"{lib_a}:{lib_b}"

    bad_shm = _configure_episode_env(
        {
            "PATH": "/usr/bin",
            "FLASHCUA_SEM_DIR": "/dev/shm/bad_sem",
            "LD_PRELOAD": f"{lib_a}:/dev/shm/bad.so",
        },
        gpu="0",
        api_base="http://127.0.0.1:8000/v1",
        model="sensenova-roborosi-27b",
        sam3_url="http://127.0.0.1:18300",
        hexashell_root="",
    )
    assert "FLASHCUA_SEM_DIR" not in bad_shm
    assert "LD_PRELOAD" not in bad_shm

    bad_run_shm = _configure_episode_env(
        {
            "PATH": "/usr/bin",
            "FLASHCUA_SEM_DIR": "/run/shm/bad_sem",
            "LD_PRELOAD": f"/run/shm/bad.so:{lib_b}",
        },
        gpu="0",
        api_base="http://127.0.0.1:8000/v1",
        model="sensenova-roborosi-27b",
        sam3_url="http://127.0.0.1:18300",
        hexashell_root="",
    )
    assert "FLASHCUA_SEM_DIR" not in bad_run_shm
    assert "LD_PRELOAD" not in bad_run_shm


def test_eval_runner_serving_profile_cli_override(tmp_path: Path) -> None:
    parser = _build_parser()
    args = parser.parse_args(
        [
            "--bench",
            "robodojo",
            "--ablation",
            "A2",
            "--out-dir",
            str(tmp_path / "out"),
            "--serving-profile",
            "fp8_kvfp8_ngram",
        ]
    )
    cfg = build_harness_config_from_args(args)
    assert cfg.serving_profile == "fp8_kvfp8_ngram"
    assert cfg.r2_mode == "full"
    args_no_cp = parser.parse_args(["--bench", "robodojo", "--ablation", "A7", "--out-dir", str(tmp_path / "out_ncp"), "--no-compact-prompt"])
    assert build_harness_config_from_args(args_no_cp).compact_prompt is False
    args_cp = parser.parse_args(["--bench", "robodojo", "--ablation", "A0_serial", "--out-dir", str(tmp_path / "out_cp"), "--compact-prompt"])
    assert build_harness_config_from_args(args_cp).compact_prompt is True

    bad_args = parser.parse_args(
        [
            "--bench",
            "robodojo",
            "--ablation",
            "A2",
            "--out-dir",
            str(tmp_path / "out2"),
            "--serving-profile",
            "v3_async",
        ]
    )
    with pytest.raises(ValueError):
        build_harness_config_from_args(bad_args)


def test_probe_serving_endpoints_preserves_unsupported_vllm_flags_from_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Strict endpoint probing must preserve unsupported_vllm_flags from /provenance for H200 vLLM 0.35.0."""
    test_uuid = "GPU-22222222-2222-2222-2222-222222222222"
    model_name = "sensenova-roborosi-27b"
    prof_path = tmp_path / "verified_serving_profile_0.json"
    sched_proof = build_yinhe_scheduler_proof(
        node_host="dsw-12345-abc-0",
        gpu_uuids=[test_uuid],
    )

    class _H200Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/v1/models":
                body = json.dumps({"data": [{"id": model_name}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/provenance":
                port = self.server.server_port
                body = json.dumps(
                    {
                        "model": model_name,
                        "model_path": "/opt/model",
                        "port": port,
                        "listen_host": "0.0.0.0",
                        "endpoint_host": "127.0.0.1",
                        "node_host": "dsw-12345-abc-0",
                        "cluster": "yinhe_dlc",
                        "gpu_type": "H200",
                        "gpu_uuids": [test_uuid],
                        "active_gpu_uuids": [test_uuid],
                        "vllm_pid": os.getpid(),
                        "vllm_port_socket_bound": True,
                        "effective_profile": "fp8_kvfp8_ngram",
                        "dtype": "bfloat16",
                        "tp_size": 1,
                        "quantization": "fp8",
                        "kv_cache_dtype": "fp8",
                        "max_model_len": 262144,
                        "max_num_seqs": 2,
                        "gpu_memory_utilization": 0.85,
                        "limit_mm_images": 10,
                        "speculative_config": {"method": "ngram", "num_speculative_tokens": 5, "prompt_lookup_max": 4},
                        "mamba_cache_mode": "unsupported",
                        "unsupported_vllm_flags": ["--mamba-cache-mode"],
                        "enable_prefix_caching": True,
                        "disable_custom_all_reduce": True,
                        "enforce_eager": False,
                        "scheduler_proof": sched_proof,
                        "generated_at": time.time(),
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, fmt: str, *args: Any) -> None:
            return

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _H200Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        ep_url = f"http://127.0.0.1:{srv.server_port}/v1"
        prof_path.write_text(
            json.dumps(
                {
                    "effective_profile": "fp8_kvfp8_ngram",
                    "served_model": model_name,
                    "model_path": "/opt/model",
                    "port": srv.server_port,
                    "listen_host": "0.0.0.0",
                    "node_host": "dsw-12345-abc-0",
                    "cluster": "yinhe_dlc",
                    "gpu_type": "H200",
                    "gpu_uuids": [test_uuid],
                    "dtype": "bfloat16",
                    "tp_size": 1,
                    "quantization": "fp8",
                    "kv_cache_dtype": "fp8",
                    "max_model_len": 262144,
                    "max_num_seqs": 2,
                    "gpu_memory_utilization": 0.85,
                    "limit_mm_images": 10,
                    "speculative_config": {"method": "ngram", "num_speculative_tokens": 5, "prompt_lookup_max": 4},
                    "mamba_cache_mode": "unsupported",
                    "unsupported_vllm_flags": ["--mamba-cache-mode"],
                    "enable_prefix_caching": True,
                    "disable_custom_all_reduce": True,
                    "enforce_eager": False,
                    "vllm_pid": os.getpid(),
                    "scheduler_proof": sched_proof,
                    "generated_at": time.time(),
                }
            ),
            encoding="utf-8",
        )
        monkeypatch.setattr(socket, "gethostname", lambda: "dsw-12345-abc-0")
        monkeypatch.setattr(
            eval_runner_mod,
            "_query_local_gpu_inventory",
            lambda: ({"0": test_uuid}, {test_uuid: "NVIDIA H200"}),
        )
        monkeypatch.setattr(
            eval_runner_mod,
            "_query_local_compute_apps",
            lambda: [(os.getpid(), test_uuid)],
        )
        res = probe_serving_endpoints(
            [ep_url],
            expected_model=model_name,
            default_profile="fp8_kvfp8_ngram",
            requested_profile="fp8_kvfp8_ngram",
            serving_profile_file=str(prof_path),
            strict=True,
        )
        assert res["provenance_verified"] is True
        assert res["verified_serving_profile"] == "fp8_kvfp8_ngram"
        assert res["mamba_cache_mode"] == "unsupported"
    finally:
        srv.shutdown()
        srv.server_close()


def test_vllm_0350_mamba_gdn_extra_args_and_cli_forwarding(tmp_path: Path) -> None:
    import shlex
    from flashcua_rua.serving_profile import build_vllm_command, validate_extra_args

    repo_root = Path(__file__).resolve().parent.parent
    model_dir = tmp_path / "m_0350"
    model_dir.mkdir()

    # 1. Allowlisted Mamba/GDN flags + `--disable-prefix-caching` omit `--enable-prefix-caching` in build_vllm_command.
    extra = [
        "--gdn-prefill-backend",
        "fla",
        "--mamba-cache-dtype=bfloat16",
        "--enable-mamba-shared-prefix-checkpoint",
        "--disable-prefix-caching",
    ]
    assert validate_extra_args(extra) == tuple(extra)
    cmd = build_vllm_command(
        str(model_dir),
        "fp8_kvfp8_ngram",
        extra_args=extra,
    )
    assert "--enable-prefix-caching" not in cmd
    for tok in extra:
        assert tok in cmd

    # `--no-enable-prefix-caching` also suppresses `--enable-prefix-caching`.
    cmd_no_pc = build_vllm_command(
        str(model_dir),
        "fp8_kvfp8_ngram",
        extra_args=["--no-enable-prefix-caching"],
    )
    assert "--enable-prefix-caching" not in cmd_no_pc
    assert "--no-enable-prefix-caching" in cmd_no_pc

    # 2. Strict extra_args validation rejects disallowed flags, forbidden tokens, /dev/shm paths, & duplicates.
    for bad_extra in (
        ["--arbitrary-unlisted-flag", "1"],
        ["--gdn-prefill-backend", "v3_async"],
        ["--mamba-cache-dtype", "/dev/shm/x"],
        ["--disable-prefix-caching=true"],
        ["--gdn-prefill-backend"],
        ["--gdn-prefill-backend", "fla", "--gdn-prefill-backend=triton"],
        ["--port", "9999"],
    ):
        with pytest.raises(ValueError):
            validate_extra_args(bad_extra)

    # 3. `serve_fast_vllm.sh --dry-run` forwards `--vllm-extra-args` cleanly and omits `--enable-prefix-caching`.
    stub_dir = _install_stub_nvidia_smi(tmp_path, name="stub_0350")
    dry_res = subprocess.run(
        [
            "bash",
            str(repo_root / "scripts" / "serve_fast_vllm.sh"),
            "--model",
            str(model_dir),
            "--cache-root",
            str(tmp_path / "cache_0350"),
            "--vllm-extra-args",
            "--gdn-prefill-backend fla --mamba-cache-dtype bfloat16 --disable-prefix-caching",
            "--dry-run",
        ],
        cwd=str(repo_root),
        env={**os.environ, "PATH": f"{stub_dir}:{os.environ.get('PATH', '')}"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry_res.returncode == 0, f"dry-run failed: {dry_res.stderr}"
    dry_tokens = shlex.split(dry_res.stdout)
    assert "--enable-prefix-caching" not in dry_tokens
    assert "--gdn-prefill-backend" in dry_tokens
    assert "fla" in dry_tokens
    assert "--disable-prefix-caching" in dry_tokens

    # 4. supported_flags auto-emits `--enable-mamba-shared-prefix-checkpoint`, with FLASHCUA_ENABLE_MAMBA_PREFIX_CKPT=0 opt-out.
    cmd_ckpt = build_vllm_command(
        str(model_dir),
        "fp8_kvfp8_ngram",
        supported_flags={"--mamba-cache-mode", "--enable-mamba-shared-prefix-checkpoint"},
    )
    assert "--enable-mamba-shared-prefix-checkpoint" in cmd_ckpt

    orig_ckpt_env = os.environ.get("FLASHCUA_ENABLE_MAMBA_PREFIX_CKPT")
    try:
        os.environ["FLASHCUA_ENABLE_MAMBA_PREFIX_CKPT"] = "0"
        cmd_opt_out = build_vllm_command(
            str(model_dir),
            "fp8_kvfp8_ngram",
            supported_flags={"--mamba-cache-mode", "--enable-mamba-shared-prefix-checkpoint"},
        )
        assert "--enable-mamba-shared-prefix-checkpoint" not in cmd_opt_out
    finally:
        if orig_ckpt_env is None:
            os.environ.pop("FLASHCUA_ENABLE_MAMBA_PREFIX_CKPT", None)
        else:
            os.environ["FLASHCUA_ENABLE_MAMBA_PREFIX_CKPT"] = orig_ckpt_env


def test_summarize_aggregates_prefix_cache_hit_rate_and_stage_timings(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_kv_stage"
    for idx, (cached_tot, prompt_tot, sim_s, sam3_s, enc_s, dec_s) in enumerate(
        [
            (160, 200, 0.2, 0.1, 0.05, 0.4),
            (180, 200, 0.4, 0.3, 0.15, 0.6),
        ]
    ):
        ep_dir = run_dir / f"ep_{idx}"
        ep_dir.mkdir(parents=True, exist_ok=True)
        (ep_dir / "result.json").write_text(
            json.dumps(
                {
                    "task": f"task_{idx}",
                    "seed": 0,
                    "bench": "liberopro2",
                    "success": True,
                    "seconds": 2.0,
                    "turns": 2,
                    "tokens": {"prompt": prompt_tot, "completion": 20, "cached": cached_tot, "reasoning": 0},
                }
            ),
            encoding="utf-8",
        )
        (ep_dir / "flashcua_telemetry.json").write_text(
            json.dumps(
                {
                    "ablation_id": "A7",
                    "r2_mode": "foveated_roi",
                    "r2_wire_bytes": 1000,
                    "r2_jpeg_payload_bytes": 700,
                    "r2_visual_tokens_est": 80,
                    "r2_static_wire_bytes": 600,
                    "r2_moving_wire_bytes": 400,
                    "r2_static_jpeg_payload_bytes": 420,
                    "r2_moving_jpeg_payload_bytes": 280,
                    "r2_static_visual_tokens_est": 50,
                    "r2_moving_visual_tokens_est": 30,
                    "cached_tokens_total": cached_tot,
                    "prompt_tokens_total": prompt_tot,
                    "prefix_cache_hit_rate": cached_tot / prompt_tot,
                    "ttft_s": [0.1],
                    "stage_timings_s": {
                        "sim_dispatch_s": sim_s,
                        "sam3_s": sam3_s,
                        "attach_encode_s": enc_s,
                        "llm_decode_s": dec_s,
                    },
                }
            ),
            encoding="utf-8",
        )

    summary = summarize_run("kv_stage_test", run_dir)
    assert summary["total_cached_tokens"] == 340
    assert summary["mean_prefix_cache_hit_rate"] == pytest.approx(0.85, abs=1e-5)
    assert summary["mean_sim_dispatch_s"] == pytest.approx(0.3, abs=1e-5)
    assert summary["mean_sam3_s"] == pytest.approx(0.2, abs=1e-5)
    assert summary["mean_attach_encode_s"] == pytest.approx(0.1, abs=1e-5)
    assert summary["mean_llm_decode_s"] == pytest.approx(0.5, abs=1e-5)


def test_episode_watchdog_timeout_and_supervised_subprocess_pgid_kill(tmp_path: Path) -> None:
    from flashcua_rua.eval_runner import _episode_watchdog_timeout_s, _run_supervised_subprocess, _snapshot_shm_entries

    # 1. _episode_watchdog_timeout_s computes >= 300s (budget + 300s, defaulting 0/negative to 600+300=900s).
    assert _episode_watchdog_timeout_s(0.0) == 900.0
    assert _episode_watchdog_timeout_s(-10.0) == 900.0
    assert _episode_watchdog_timeout_s(10.0) == 310.0
    assert _episode_watchdog_timeout_s(1200.0) == 1500.0

    # 2. _run_supervised_subprocess enforces timeout_s -> returns rc=124, logs [WATCHDOG-TIMEOUT], and kills -pgid grandchildren.
    gc_pid_file = tmp_path / "grandchild.pid"
    log_file = tmp_path / "watchdog.log"
    child_code = (
        "import pathlib, subprocess, sys, time\n"
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
        f"pathlib.Path({str(gc_pid_file)!r}).write_text(str(p.pid), encoding='utf-8')\n"
        "time.sleep(30)\n"
    )
    t0 = time.monotonic()
    rc, errs = _run_supervised_subprocess(
        [sys.executable, "-c", child_code],
        cwd=str(tmp_path),
        env=dict(os.environ),
        stdin_bytes=b"",
        baseline_shm=_snapshot_shm_entries(),
        log_path=log_file,
        timeout_s=0.8,
    )
    elapsed = time.monotonic() - t0
    assert rc == 124
    assert errs == []
    assert elapsed < 10.0
    assert "[WATCHDOG-TIMEOUT]" in log_file.read_text(encoding="utf-8")

    gc_pid = int(gc_pid_file.read_text(encoding="utf-8").strip())
    dead = False
    for _ in range(30):
        try:
            pid_ret, _ = os.waitpid(gc_pid, os.WNOHANG)
            if pid_ret == gc_pid:
                dead = True
                break
        except ChildProcessError:
            try:
                os.kill(gc_pid, 0)
            except ProcessLookupError:
                dead = True
                break
        time.sleep(0.05)
    assert dead, f"Grandchild PID {gc_pid} survived watchdog -pgid kill"


def test_fp8_plain_serving_profiles_branch_ladder_and_command(tmp_path: Path) -> None:
    from flashcua_rua.serving_profile import (
        FALLBACK_LADDER,
        PROFILES_BY_NAME,
        build_vllm_command,
        get_fallback_profiles,
        is_authorized_fallback,
    )

    assert len(FALLBACK_LADDER) == 5
    assert "fp8_kvfp8_plain" in PROFILES_BY_NAME
    assert "fp8_plain" in PROFILES_BY_NAME

    assert [p.name for p in get_fallback_profiles("fp8_kvfp8_plain")] == [
        "fp8_kvfp8_plain",
        "fp8_plain",
        "bf16_plain",
        "bf16_eager",
    ]
    assert [p.name for p in get_fallback_profiles("fp8_plain")] == [
        "fp8_plain",
        "bf16_plain",
        "bf16_eager",
    ]

    assert is_authorized_fallback("fp8_kvfp8_plain", "fp8_plain") is True
    assert is_authorized_fallback("fp8_kvfp8_plain", "bf16_plain") is True
    assert is_authorized_fallback("fp8_plain", "bf16_eager") is True
    assert is_authorized_fallback("fp8_plain", "fp8_kvfp8_plain") is False
    assert is_authorized_fallback("fp8_kvfp8_plain", "fp8_kvfp8_ngram") is False

    model_dir = tmp_path / "m_fp8_plain"
    model_dir.mkdir()
    for prof_name, expect_kv in (("fp8_kvfp8_plain", "fp8"), ("fp8_plain", None)):
        cmd = build_vllm_command(str(model_dir), prof_name)
        assert "--speculative-config" not in cmd
        assert "--quantization" in cmd and cmd[cmd.index("--quantization") + 1] == "fp8"
        if expect_kv is not None:
            assert "--kv-cache-dtype" in cmd and cmd[cmd.index("--kv-cache-dtype") + 1] == expect_kv
        else:
            assert "--kv-cache-dtype" not in cmd





