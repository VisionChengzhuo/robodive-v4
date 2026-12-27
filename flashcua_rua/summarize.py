"""Run summarizer for flashcua_rua & canonical HexaShell evaluation directories."""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
from typing import Any, Mapping, Sequence

from . import require_bytecode_disabled_for_cli
from ._bootstrap import reject_dev_shm_path as _bootstrap_reject_dev_shm_path, sanitize_shm_env_vars

sanitize_shm_env_vars()

_SAFE_TASK_CHAR_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def _mean(values: Sequence[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def _median(values: Sequence[float]) -> float:
    return float(statistics.median(values)) if values else 0.0


def reject_dev_shm_path(path: Path | str, *, label: str = "path") -> Path:
    raw = os.fspath(path)
    if not str(raw).strip():
        raise ValueError(f"{label} must be a non-empty path")
    try:
        checked = _bootstrap_reject_dev_shm_path(raw, label=label)
    except RuntimeError as exc:
        raise ValueError(str(exc)) from exc
    return Path(os.path.realpath(checked))


_reject_dev_shm_path = reject_dev_shm_path


def ensure_contained_path(
    base_dir: Path | str,
    child_path: Path | str,
    *,
    label: str = "path",
) -> Path:
    """Resolve ``child_path`` and verify it stays strictly within resolved ``base_dir`` (and outside SHM)."""
    real_base = reject_dev_shm_path(base_dir, label=f"{label}_base")
    raw_child = os.path.expanduser(os.fspath(child_path))
    cand = raw_child if os.path.isabs(raw_child) else os.path.join(os.fspath(real_base), raw_child)
    real_child = reject_dev_shm_path(cand, label=label)
    if real_child != real_base and not real_child.is_relative_to(real_base):
        raise ValueError(
            f"Path traversal refused for {label}: {real_child} escapes base {real_base}"
        )
    return real_child


def safe_task_slug(task: str) -> str:
    """Encode ``task`` into a deterministic filesystem-safe filename component (zero path traversal)."""
    if not isinstance(task, str) or not task.strip() or "\x00" in task:
        raise ValueError(f"Invalid episode task identifier: {task!r}")
    stripped = task.strip()
    digest = hashlib.sha256(stripped.encode("utf-8")).hexdigest()[:8]
    cleaned = _SAFE_TASK_CHAR_RE.sub("_", stripped).lstrip("._-")
    if ".." in cleaned or not cleaned:
        cleaned = "task"
    if len(cleaned) > 64:
        cleaned = cleaned[:64]
    if cleaned != stripped or "/" in stripped or "\\" in stripped or ".." in stripped:
        return f"{cleaned}_{digest}"
    return cleaned


def _coerce_int_strict(val: Any, *, field: str) -> int:
    """Strictly coerce int or integer string; reject bool and fractional/float values."""
    if isinstance(val, bool) or isinstance(val, float):
        raise ValueError(f"Invalid non-integer {field!r} value: {val!r}")
    if isinstance(val, int):
        return int(val)
    if isinstance(val, str):
        s = val.strip()
        if not s:
            raise ValueError(f"Empty {field!r} string")
        try:
            return int(s, 10)
        except ValueError as exc:
            raise ValueError(f"Invalid integer {field!r} string: {val!r}") from exc
    raise ValueError(f"Invalid {field!r} type {type(val).__name__}: {val!r}")


def normalize_layout(
    layout: Any,
    *,
    bench: str | None = None,
    default_layout: int | None = None,
) -> int | None:
    """Normalize episode/manifest layout, collapsing RoboDojo None -> 0 canonically."""
    if layout is not None:
        return _coerce_int_strict(layout, field="layout")
    if (bench or "").strip().lower() == "robodojo" or default_layout == 0:
        return 0
    return default_layout


def canonical_episode_key(
    task: str,
    seed: int | None,
    layout: Any,
    *,
    bench: str | None = None,
    default_layout: int | None = None,
) -> tuple[str, int | None, int | None]:
    """Return canonical `(task, seed, layout)` identity tuple."""
    norm_seed = _coerce_int_strict(seed, field="seed") if seed is not None else None
    norm_layout = normalize_layout(layout, bench=bench, default_layout=default_layout)
    return (str(task), norm_seed, norm_layout)


def load_manifest_entries(
    manifest_path: Path | str,
    *,
    episodes_limit: int = 0,
    bench: str | None = None,
    default_layout: int | None = None,
) -> list[dict[str, Any]]:
    """Load validated, non-duplicate episode dicts from a manifest JSON file (outside /dev/shm)."""
    p = reject_dev_shm_path(manifest_path, label="manifest")
    raw = json.loads(p.read_text(encoding="utf-8"))
    top_bench = raw.get("bench") if isinstance(raw, Mapping) else None
    expected_bench = (bench or "").strip().lower() or None
    if top_bench is not None and str(top_bench).strip():
        top_b_norm = str(top_bench).strip().lower()
        if expected_bench and top_b_norm != expected_bench:
            raise ValueError(
                f"Manifest {p} top-level bench={top_bench!r} conflicts with requested bench={bench!r}"
            )
    raw_items = raw.get("episodes", raw) if isinstance(raw, Mapping) else raw
    if not isinstance(raw_items, list):
        raise ValueError(f"Manifest {p} must contain a JSON list or {{\"episodes\": [...]}}")
    items = list(raw_items)
    if episodes_limit > 0:
        items = items[:episodes_limit]
    out: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, int | None, int | None]] = set()
    for idx, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise ValueError(
                f"Manifest entry {idx} in {p} must be a JSON object, got {type(item).__name__}: {item!r}"
            )
        entry = dict(item)
        raw_entry_bench = str(entry.get("bench") or "").strip().lower() or None
        if expected_bench and raw_entry_bench and raw_entry_bench != expected_bench:
            raise ValueError(
                f"Manifest entry {idx} in {p} has bench={entry['bench']!r}, conflicting with requested bench={bench!r}"
            )
        if top_bench and not entry.get("bench"):
            entry["bench"] = top_bench
        raw_task = entry.get("task")
        if not isinstance(raw_task, str) or not raw_task.strip() or "\x00" in raw_task:
            raise ValueError(f"Manifest entry {idx} in {p} must have a non-empty string 'task', got {raw_task!r}")
        norm_task = raw_task.strip()
        ep_bench = str(entry.get("bench") or bench or "").strip() or None
        raw_seed = entry.get("seed", 0)
        norm_ep_seed = _coerce_int_strict(0 if raw_seed is None else raw_seed, field="seed")
        canon_key = canonical_episode_key(
            norm_task,
            norm_ep_seed,
            entry.get("layout"),
            bench=ep_bench,
            default_layout=default_layout,
        )
        if canon_key in seen_keys:
            raise ValueError(f"Duplicate canonical episode {canon_key} in manifest {p}")
        seen_keys.add(canon_key)
        entry["task"] = canon_key[0]
        entry["seed"] = norm_ep_seed
        entry["layout"] = canon_key[2]
        out.append(entry)
    return out


def _load_json_strict(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Malformed JSON in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(data).__name__}")
    return data


def _load_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _parse_strict_bool(val: Any, *, path: Path) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, int) and val in (0, 1):
        return bool(val)
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("true", "1"):
            return True
        if low in ("false", "0"):
            return False
    raise ValueError(f"Invalid boolean 'success' value {val!r} in {path}")


def _parse_strict_seconds(val: Any, *, path: Path) -> float:
    if val is None or isinstance(val, bool):
        raise ValueError(f"Missing or invalid 'seconds' in {path}: {val!r}")
    try:
        sec = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Non-numeric 'seconds' in {path}: {val!r}") from exc
    if not math.isfinite(sec) or sec < 0.0:
        raise ValueError(f"Invalid 'seconds' in {path}: {sec!r}")
    return sec


def _parse_strict_int(
    val: Any,
    *,
    field: str,
    path: Path,
    default: int | None = None,
    nonneg: bool = True,
) -> int | None:
    if val is None:
        return default
    if isinstance(val, bool) or isinstance(val, float):
        raise ValueError(f"Invalid {field!r} in {path}: {val!r}")
    if isinstance(val, str):
        s = val.strip()
        if not s:
            raise ValueError(f"Empty {field!r} in {path}")
        try:
            iv = int(s, 10)
        except ValueError as exc:
            raise ValueError(f"Invalid {field!r} in {path}: {val!r}") from exc
    elif isinstance(val, int):
        iv = int(val)
    else:
        raise ValueError(f"Invalid {field!r} in {path}: {val!r}")
    if nonneg and iv < 0:
        raise ValueError(f"Negative {field!r} in {path}: {iv!r}")
    return iv


def _parse_strict_float(val: Any, *, field: str, path: Path, nonneg: bool = True) -> float:
    if val is None or isinstance(val, bool):
        raise ValueError(f"Invalid {field!r} in {path}: {val!r}")
    try:
        fv = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {field!r} in {path}: {val!r}") from exc
    if not math.isfinite(fv) or (nonneg and fv < 0.0):
        raise ValueError(f"Invalid {field!r} in {path}: {fv!r}")
    return fv


def validate_result_payload(res: Mapping[str, Any], *, path: Path) -> tuple[bool, float]:
    """Validate strict `success` bool and finite non-negative `seconds` on a result payload."""
    if "success" not in res:
        raise ValueError(f"Missing 'success' field in {path}")
    success_val = _parse_strict_bool(res.get("success"), path=path)
    wall_s = _parse_strict_seconds(res.get("seconds"), path=path)
    return success_val, wall_s


def _extract_episode_record(
    result_path: Path,
    *,
    default_bench: str | None = None,
    require_telemetry: bool = False,
) -> dict[str, Any]:
    res = _load_json_strict(result_path)
    raw_task = res.get("task")
    if not isinstance(raw_task, str) or not raw_task.strip() or "\x00" in raw_task:
        raise ValueError(f"Missing or invalid non-empty string 'task' in {result_path}: {raw_task!r}")
    task_str = raw_task.strip()

    telem_path = result_path.parent / "flashcua_telemetry.json"
    if require_telemetry and not telem_path.is_file():
        raise ValueError(f"Missing required telemetry file {telem_path} alongside {result_path}")
    telem = _load_json_strict(telem_path) if telem_path.exists() else {}
    if require_telemetry and not telem:
        raise ValueError(f"Empty or invalid telemetry file {telem_path}")
    if telem:
        if not str(telem.get("r2_mode") or "").strip():
            raise ValueError(f"Telemetry file {telem_path} missing required 'r2_mode'")

    if "tokens" not in res or res.get("tokens") is None:
        raise ValueError(f"Missing required 'tokens' counter in {result_path}")
    raw_tokens = res.get("tokens")
    if isinstance(raw_tokens, Mapping):
        if "prompt" not in raw_tokens or raw_tokens.get("prompt") is None:
            raise ValueError(f"Missing required 'tokens.prompt' in {result_path}")
        if "completion" not in raw_tokens or raw_tokens.get("completion") is None:
            raise ValueError(f"Missing required 'tokens.completion' in {result_path}")
        prompt_tok = int(_parse_strict_int(raw_tokens.get("prompt"), field="tokens.prompt", path=result_path) or 0)
        compl_tok = int(_parse_strict_int(raw_tokens.get("completion"), field="tokens.completion", path=result_path) or 0)
        cached_tok = int(_parse_strict_int(raw_tokens.get("cached"), field="tokens.cached", path=result_path, default=0) or 0)
        reason_tok = int(_parse_strict_int(raw_tokens.get("reasoning"), field="tokens.reasoning", path=result_path, default=0) or 0)
    else:
        prompt_tok = int(_parse_strict_int(raw_tokens, field="tokens", path=result_path) or 0)
        compl_tok = cached_tok = reason_tok = 0

    ttft_list = telem.get("ttft_s")
    mean_ep_ttft: float | None = None
    if ttft_list is not None:
        if not isinstance(ttft_list, list):
            raise ValueError(f"Invalid 'ttft_s' in {telem_path}: expected list, got {type(ttft_list).__name__}")
        valid_ttfts: list[float] = []
        for idx_t, x in enumerate(ttft_list):
            if x is None:
                continue
            fx = _parse_strict_float(x, field=f"ttft_s[{idx_t}]", path=telem_path)
            if fx > 0.0:
                valid_ttfts.append(fx)
        if valid_ttfts:
            mean_ep_ttft = _mean(valid_ttfts)
    elif telem.get("mean_ttft_s") is not None:
        ft = _parse_strict_float(telem["mean_ttft_s"], field="mean_ttft_s", path=telem_path)
        if ft > 0.0:
            mean_ep_ttft = ft

    run_meta = _load_json(result_path.parent / "run_meta.json")
    run_top_meta = _load_json(result_path.parent.parent / "run_meta.json")
    meta_cfg = run_meta.get("config") if (run_meta and isinstance(run_meta.get("config"), Mapping)) else {}
    top_cfg = run_top_meta.get("config") if (run_top_meta and isinstance(run_top_meta.get("config"), Mapping)) else {}
    telem_cfg = telem.get("config") if isinstance(telem.get("config"), Mapping) else {}
    res_bench = str(res.get("bench") or "").strip()
    telem_bench = str(telem_cfg.get("bench") or "").strip()
    meta_bench = str((run_meta.get("bench") if run_meta else None) or (meta_cfg.get("bench") if meta_cfg else None) or "").strip()
    top_bench = str((run_top_meta.get("bench") if run_top_meta else None) or (top_cfg.get("bench") if top_cfg else None) or "").strip()
    explicit_benches = {b.lower() for b in (res_bench, telem_bench, meta_bench, top_bench) if b}
    if len(explicit_benches) > 1:
        raise ValueError(
            f"Conflicting benchmark identities for {result_path}: {sorted(explicit_benches)}"
        )
    bench_val = str(
        res_bench
        or telem_bench
        or meta_bench
        or top_bench
        or (str(default_bench).strip() if default_bench else "")
    )
    if not bench_val:
        raise ValueError(f"Missing required benchmark identity in {result_path} and metadata")

    layout_val = res.get("layout")
    if isinstance(layout_val, bool):
        raise ValueError(f"Invalid boolean 'layout' in {result_path}: {layout_val!r}")
    try:
        layout_int = normalize_layout(layout_val, bench=bench_val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid 'layout' in {result_path}: {layout_val!r}") from exc
    if "seed" not in res or res.get("seed") is None:
        raise ValueError(f"Missing required 'seed' in {result_path}")
    seed_int = _parse_strict_int(res.get("seed"), field="seed", path=result_path, default=None, nonneg=False)
    turns_int = int(_parse_strict_int(res.get("turns"), field="turns", path=result_path, default=0) or 0)

    success_val, wall_s = validate_result_payload(res, path=result_path)

    wire_bytes = int(_parse_strict_int(telem.get("r2_wire_bytes"), field="r2_wire_bytes", path=telem_path, default=0) or 0) if telem else None
    raw_jpeg = telem.get("r2_jpeg_payload_bytes") if telem else None
    jpeg_payload_bytes = (
        int(_parse_strict_int(raw_jpeg, field="r2_jpeg_payload_bytes", path=telem_path) or 0)
        if (telem and raw_jpeg is not None)
        else None
    )
    vis_tok = int(_parse_strict_int(telem.get("r2_visual_tokens_est"), field="r2_visual_tokens_est", path=telem_path, default=0) or 0) if telem else None
    static_wire = int(_parse_strict_int(telem.get("r2_static_wire_bytes"), field="r2_static_wire_bytes", path=telem_path, default=0) or 0) if telem else None
    moving_wire = int(_parse_strict_int(telem.get("r2_moving_wire_bytes"), field="r2_moving_wire_bytes", path=telem_path, default=0) or 0) if telem else None
    raw_sjpeg = telem.get("r2_static_jpeg_payload_bytes") if telem else None
    raw_mjpeg = telem.get("r2_moving_jpeg_payload_bytes") if telem else None
    static_jpeg = (
        int(_parse_strict_int(raw_sjpeg, field="r2_static_jpeg_payload_bytes", path=telem_path) or 0)
        if (telem and raw_sjpeg is not None)
        else None
    )
    moving_jpeg = (
        int(_parse_strict_int(raw_mjpeg, field="r2_moving_jpeg_payload_bytes", path=telem_path) or 0)
        if (telem and raw_mjpeg is not None)
        else None
    )
    static_vis = int(_parse_strict_int(telem.get("r2_static_visual_tokens_est"), field="r2_static_visual_tokens_est", path=telem_path, default=0) or 0) if telem else None
    moving_vis = int(_parse_strict_int(telem.get("r2_moving_visual_tokens_est"), field="r2_moving_visual_tokens_est", path=telem_path, default=0) or 0) if telem else None
    early_aborts = int(_parse_strict_int(telem.get("stream_aborted_early"), field="stream_aborted_early", path=telem_path, default=0) or 0) if telem else 0
    dsl_exp = int(_parse_strict_int(telem.get("dsl_expanded"), field="dsl_expanded", path=telem_path, default=0) or 0) if telem else 0
    adapt_esc = int(_parse_strict_int(telem.get("adaptive_escalations"), field="adaptive_escalations", path=telem_path, default=0) or 0) if telem else 0
    if telem and cached_tok == 0 and telem.get("cached_tokens_total") is not None:
        cached_tok = int(_parse_strict_int(telem.get("cached_tokens_total"), field="cached_tokens_total", path=telem_path, default=0) or 0)
    if telem and telem.get("prefix_cache_hit_rate") is not None:
        prefix_hit = _parse_strict_float(telem.get("prefix_cache_hit_rate"), field="prefix_cache_hit_rate", path=telem_path)
    else:
        prefix_hit = (float(cached_tok) / float(prompt_tok)) if prompt_tok > 0 else 0.0
    stage_timings = telem.get("stage_timings_s") if isinstance(telem.get("stage_timings_s"), Mapping) else {}
    sim_disp_s = _parse_strict_float(stage_timings.get("sim_dispatch_s"), field="stage_timings_s.sim_dispatch_s", path=telem_path) if stage_timings.get("sim_dispatch_s") is not None else None
    sam3_s = _parse_strict_float(stage_timings.get("sam3_s"), field="stage_timings_s.sam3_s", path=telem_path) if stage_timings.get("sam3_s") is not None else None
    attach_enc_s = _parse_strict_float(stage_timings.get("attach_encode_s"), field="stage_timings_s.attach_encode_s", path=telem_path) if stage_timings.get("attach_encode_s") is not None else None
    llm_dec_s = _parse_strict_float(stage_timings.get("llm_decode_s"), field="stage_timings_s.llm_decode_s", path=telem_path) if stage_timings.get("llm_decode_s") is not None else None

    return {
        "task": task_str,
        "seed": seed_int,
        "layout": layout_int,
        "bench": bench_val,
        "success": success_val,
        "wall_s": wall_s,
        "turns": turns_int,
        "prompt_tokens": prompt_tok,
        "completion_tokens": compl_tok,
        "cached_tokens": cached_tok,
        "prefix_cache_hit_rate": prefix_hit,
        "reasoning_tokens": reason_tok,
        "total_tokens": prompt_tok + compl_tok,
        "mean_ttft_s": mean_ep_ttft,
        "sim_dispatch_s": sim_disp_s,
        "sam3_s": sam3_s,
        "attach_encode_s": attach_enc_s,
        "llm_decode_s": llm_dec_s,
        "r2_mode": str(telem.get("r2_mode") or "full") if telem else None,
        "wire_bytes": wire_bytes,
        "jpeg_payload_bytes": jpeg_payload_bytes,
        "visual_tokens_est": vis_tok,
        "static_wire_bytes": static_wire,
        "moving_wire_bytes": moving_wire,
        "static_jpeg_payload_bytes": static_jpeg,
        "moving_jpeg_payload_bytes": moving_jpeg,
        "static_visual_tokens_est": static_vis,
        "moving_visual_tokens_est": moving_vis,
        "stream_aborted_early": early_aborts,
        "dsl_expanded": dsl_exp,
        "adaptive_escalations": adapt_esc,
        "has_telemetry": bool(telem),
    }


def discover_result_files(root_dir: Path | str) -> list[Path]:
    """Discover all `result.json` files recursively under `root_dir` cleanly (shared by resume & summarize)."""
    root = Path(root_dir)
    if not root.exists() or not root.is_dir():
        return []
    return sorted(root.rglob("result.json"))


def build_validated_result_index(
    out_dir: Path,
    *,
    run_fingerprint: str = "",
    bench: str | None = None,
    quarantine_corrupt: bool = False,
    allow_corrupt_skip: bool = False,
    require_telemetry: bool = False,
) -> dict[tuple[str, int | None, int | None], Path]:
    """Scan ``out_dir`` once with unified strict validation, rejecting duplicate canonical keys."""
    out_dir = reject_dev_shm_path(out_dir, label="out_dir")
    index: dict[tuple[str, int | None, int | None], Path] = {}
    for p in discover_result_files(out_dir):
        real_p = reject_dev_shm_path(p, label="result.json")
        if run_fingerprint:
            meta_p = real_p.parent / "run_meta.json"
            if not meta_p.exists():
                continue
            try:
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
                if meta.get("run_fingerprint") != run_fingerprint:
                    continue
            except Exception:
                continue
        try:
            rec = _extract_episode_record(
                real_p,
                default_bench=bench,
                require_telemetry=require_telemetry,
            )
        except ValueError:
            if quarantine_corrupt:
                try:
                    real_p.rename(real_p.with_name("result.json.corrupt"))
                except Exception:
                    pass
                continue
            if allow_corrupt_skip:
                continue
            raise
        if bench and rec["bench"].strip().lower() != bench.strip().lower():
            continue
        key = canonical_episode_key(
            rec["task"],
            rec["seed"],
            rec["layout"],
            bench=rec["bench"],
        )
        if key in index:
            raise ValueError(
                f"Duplicate canonical episode {key} in {out_dir}: {index[key]} and {real_p}"
            )
        index[key] = real_p
    return index


def summarize_run(
    label: str,
    run_dir: Path,
    *,
    manifest: Path | None = None,
    episodes_limit: int = 0,
    run_fingerprint: str = "",
    default_layout: int | None = None,
    bench: str | None = None,
    allow_mixed_fingerprints: bool = False,
    allow_mixed_benches: bool = False,
    allow_corrupt_skip: bool = False,
    allow_empty: bool = False,
    require_telemetry: bool = False,
) -> dict[str, Any]:
    """Summarize episode records (`result.json` + `flashcua_telemetry.json`) under ``run_dir``."""
    run_dir = reject_dev_shm_path(run_dir, label="run_dir")
    if not run_dir.exists():
        raise FileNotFoundError(f"Run directory does not exist: {run_dir}")
    if not run_dir.is_dir():
        raise ValueError(f"Run path is not a directory: {run_dir}")
    result_files = discover_result_files(run_dir)

    if not run_fingerprint and not allow_mixed_fingerprints:
        found_fps: set[str] = set()
        for rf in result_files:
            meta = _load_json(rf.parent / "run_meta.json")
            fp = meta.get("run_fingerprint") if meta else None
            found_fps.add(fp if isinstance(fp, str) and fp else "<missing_run_meta>")
        if len(found_fps) > 1:
            raise ValueError(
                f"Mixed run_fingerprint values found in {run_dir}: {sorted(found_fps)}; "
                "pass run_fingerprint or allow_mixed_fingerprints=True."
            )

    run_top_meta = _load_json(run_dir / "run_meta.json")
    top_cfg = run_top_meta.get("config") if (run_top_meta and isinstance(run_top_meta.get("config"), Mapping)) else {}
    caller_bench = (
        str(bench).strip()
        if bench
        else (
            str(run_top_meta.get("bench") or top_cfg.get("bench") or "").strip() or None
            if run_top_meta
            else None
        )
    )

    raw_records: list[tuple[Path, str, dict[str, Any]]] = []
    excluded_corrupt_files: list[str] = []
    for rf in result_files:
        meta = _load_json(rf.parent / "run_meta.json")
        ep_fp = (
            meta.get("run_fingerprint")
            if (meta and isinstance(meta.get("run_fingerprint"), str) and meta.get("run_fingerprint"))
            else "<missing_run_meta>"
        )
        if run_fingerprint and ep_fp != run_fingerprint:
            continue
        try:
            rec = _extract_episode_record(
                rf,
                default_bench=caller_bench,
                require_telemetry=require_telemetry,
            )
        except ValueError:
            if not allow_corrupt_skip:
                raise
            excluded_corrupt_files.append(str(rf))
            continue
        if caller_bench and rec["bench"].strip().lower() != caller_bench.strip().lower():
            raise ValueError(
                f"Episode {rf} has bench={rec['bench']!r}, conflicting with expected bench={caller_bench!r}"
            )
        raw_records.append((rf, ep_fp, rec))

    rec_benches = {rec["bench"] for _, _, rec in raw_records}
    if not caller_bench and len(rec_benches) > 1 and not allow_mixed_benches:
        raise ValueError(
            f"Mixed benchmarks found in {run_dir}: {sorted(rec_benches)}; "
            "pass bench=... or allow_mixed_benches=True."
        )
    inferred_bench: str | None = (
        caller_bench
        or (next(iter(rec_benches)) if len(rec_benches) == 1 else None)
    )
    allowed_entries = (
        load_manifest_entries(
            manifest,
            episodes_limit=episodes_limit,
            bench=inferred_bench,
            default_layout=default_layout,
        )
        if manifest is not None
        else None
    )
    allowed_keys: set[tuple[str, int | None, int | None]] | None = None
    allowed_benches: dict[tuple[str, int | None, int | None], str | None] = {}
    if allowed_entries is not None:
        allowed_keys = set()
        for ep in allowed_entries:
            ep_bench = str(ep.get("bench") or inferred_bench or "").strip() or None
            ck = canonical_episode_key(
                str(ep["task"]),
                int(ep.get("seed", 0)),
                ep.get("layout"),
                bench=ep_bench,
                default_layout=default_layout,
            )
            allowed_keys.add(ck)
            allowed_benches[ck] = str(ep.get("bench") or "").strip().lower() or None

    dedup: dict[tuple[str, int | None, int | None, str], dict[str, Any]] = {}
    seen_paths: dict[tuple[str, int | None, int | None, str], tuple[str, Path]] = {}
    seen_in_fp: dict[tuple[str, int | None, int | None, str], Path] = {}
    matched_manifest_keys: set[tuple[str, int | None, int | None]] = set()
    for rf, ep_fp, rec in raw_records:
        canon_key = canonical_episode_key(
            rec["task"],
            rec["seed"],
            rec["layout"],
            bench=rec["bench"],
        )
        if allowed_keys is not None:
            if canon_key in allowed_keys:
                expected_ep_bench = allowed_benches.get(canon_key)
                if expected_ep_bench and rec["bench"].strip().lower() != expected_ep_bench:
                    raise ValueError(
                        f"Episode {rf} has bench={rec['bench']!r}, conflicting with manifest bench={expected_ep_bench!r}"
                    )
                matched_manifest_keys.add(canon_key)
            else:
                continue
        fp_key = (canon_key[0], canon_key[1], canon_key[2], ep_fp)
        if fp_key in seen_in_fp:
            raise ValueError(
                f"Duplicate episode {canon_key} in run_fingerprint={ep_fp!r}: "
                f"{seen_in_fp[fp_key]} and {rf}"
            )
        seen_in_fp[fp_key] = rf
        dedup_key = (canon_key[0], canon_key[1], canon_key[2], rec["bench"])
        if dedup_key in dedup:
            prev_fp, prev_rf = seen_paths[dedup_key]
            raise ValueError(
                f"Mixed run_fingerprint collision for episode {canon_key} ({rec['bench']}): "
                f"{prev_rf} ({prev_fp!r}) vs {rf} ({ep_fp!r}); filter with run_fingerprint="
            )
        seen_paths[dedup_key] = (ep_fp, rf)
        dedup[dedup_key] = rec

    episodes = list(dedup.values())
    n = len(episodes)
    if n == 0 and not allow_empty:
        raise ValueError(f"No matching episode results found in {run_dir}")
    manifest_total = len(allowed_keys) if allowed_keys is not None else None
    if allowed_keys is not None:
        missing_keys = sorted(
            allowed_keys - matched_manifest_keys,
            key=lambda k: (
                k[0],
                (0, -1) if k[1] is None else (1, int(k[1])),
                (0, -1) if k[2] is None else (1, int(k[2])),
            ),
        )
        missing_episodes = [{"task": t, "seed": s, "layout": l} for (t, s, l) in missing_keys]
        coverage = (len(matched_manifest_keys) / float(manifest_total)) if manifest_total else 1.0
    else:
        missing_episodes = []
        coverage = 1.0 if n > 0 else 0.0
    episode_keys = sorted(
        ([e["task"], e["seed"], e["layout"], e["bench"]] for e in episodes),
        key=lambda k: (
            str(k[0]),
            (0, -1) if k[1] is None else (1, int(k[1])),
            (0, -1) if k[2] is None else (1, int(k[2])),
            str(k[3]),
        ),
    )
    succ = [e for e in episodes if e["success"]]
    walls = [e["wall_s"] for e in episodes]
    succ_walls = [e["wall_s"] for e in succ]
    telem_eps = [e for e in episodes if e["has_telemetry"]]
    ttft_measured_vals = [float(e["mean_ttft_s"]) for e in telem_eps if e["mean_ttft_s"] is not None]
    ttft_measured_episodes = len(ttft_measured_vals)
    jpeg_vals = [float(e["jpeg_payload_bytes"]) for e in telem_eps if e["jpeg_payload_bytes"] is not None]
    sjpeg_vals = [float(e["static_jpeg_payload_bytes"]) for e in telem_eps if e["static_jpeg_payload_bytes"] is not None]
    mjpeg_vals = [float(e["moving_jpeg_payload_bytes"]) for e in telem_eps if e["moving_jpeg_payload_bytes"] is not None]

    r2_modes = sorted({str(e["r2_mode"]) for e in telem_eps if e.get("r2_mode")}) if telem_eps else []
    r2_mode = (r2_modes[0] if len(r2_modes) == 1 else ",".join(r2_modes)) if r2_modes else None
    telemetry_coverage_frac = (len(telem_eps) / float(n)) if n else 0.0
    jpeg_payload_coverage_frac = (len(jpeg_vals) / float(n)) if n else 0.0
    total_cached_tokens = sum(int(e.get("cached_tokens", 0) or 0) for e in episodes)
    total_prompt_tokens = sum(int(e.get("prompt_tokens", 0) or 0) for e in episodes)
    mean_prefix_hit_rate = (
        round(float(total_cached_tokens) / float(total_prompt_tokens), 6)
        if total_prompt_tokens > 0
        else 0.0
    )
    sim_disp_vals = [float(e["sim_dispatch_s"]) for e in telem_eps if e.get("sim_dispatch_s") is not None]
    sam3_vals = [float(e["sam3_s"]) for e in telem_eps if e.get("sam3_s") is not None]
    attach_enc_vals = [float(e["attach_encode_s"]) for e in telem_eps if e.get("attach_encode_s") is not None]
    llm_dec_vals = [float(e["llm_decode_s"]) for e in telem_eps if e.get("llm_decode_s") is not None]

    return {
        "label": label,
        "run_dir": str(run_dir),
        "episodes": n,
        "manifest_total": manifest_total,
        "coverage": coverage,
        "missing_episodes": missing_episodes,
        "episode_keys": episode_keys,
        "success_count": len(succ),
        "success_rate": (len(succ) / float(n)) if n else 0.0,
        "mean_wall_s": _mean(walls),
        "median_wall_s": _median(walls),
        "succ_wall_s": _mean(succ_walls) if succ_walls else 0.0,
        "mean_turns": _mean([float(e["turns"]) for e in episodes]),
        "total_turns": sum(e["turns"] for e in episodes),
        "mean_prompt_tokens": _mean([float(e["prompt_tokens"]) for e in episodes]),
        "mean_completion_tokens": _mean([float(e["completion_tokens"]) for e in episodes]),
        "total_tokens": sum(e["total_tokens"] for e in episodes),
        "total_cached_tokens": total_cached_tokens,
        "mean_prefix_cache_hit_rate": mean_prefix_hit_rate,
        "mean_ttft_s": _mean(ttft_measured_vals) if ttft_measured_episodes else None,
        "ttft_measured_episodes": ttft_measured_episodes,
        "mean_sim_dispatch_s": _mean(sim_disp_vals) if sim_disp_vals else None,
        "mean_sam3_s": _mean(sam3_vals) if sam3_vals else None,
        "mean_attach_encode_s": _mean(attach_enc_vals) if attach_enc_vals else None,
        "mean_llm_decode_s": _mean(llm_dec_vals) if llm_dec_vals else None,
        "telemetry_episodes": len(telem_eps),
        "telemetry_coverage_frac": telemetry_coverage_frac,
        "jpeg_payload_episodes": len(jpeg_vals),
        "jpeg_payload_coverage_frac": jpeg_payload_coverage_frac,
        "mean_wire_bytes": _mean([float(e["wire_bytes"]) for e in telem_eps]) if telem_eps else None,
        "mean_jpeg_payload_bytes": _mean(jpeg_vals) if jpeg_vals else None,
        "mean_visual_tokens_est": _mean([float(e["visual_tokens_est"]) for e in telem_eps]) if telem_eps else None,
        "r2_mode": r2_mode,
        "mean_static_wire_bytes": _mean([float(e["static_wire_bytes"]) for e in telem_eps]) if telem_eps else None,
        "mean_moving_wire_bytes": _mean([float(e["moving_wire_bytes"]) for e in telem_eps]) if telem_eps else None,
        "mean_static_jpeg_payload_bytes": _mean(sjpeg_vals) if sjpeg_vals else None,
        "mean_moving_jpeg_payload_bytes": _mean(mjpeg_vals) if mjpeg_vals else None,
        "mean_static_visual_tokens_est": _mean([float(e["static_visual_tokens_est"]) for e in telem_eps]) if telem_eps else None,
        "mean_moving_visual_tokens_est": _mean([float(e["moving_visual_tokens_est"]) for e in telem_eps]) if telem_eps else None,
        "stream_aborted_early_count": sum(e["stream_aborted_early"] for e in telem_eps),
        "dsl_expanded_count": sum(e["dsl_expanded"] for e in telem_eps),
        "adaptive_escalations_count": sum(e["adaptive_escalations"] for e in telem_eps),
        "excluded_corrupt_count": len(excluded_corrupt_files),
        "excluded_corrupt_files": excluded_corrupt_files,
        "speedup_vs_baseline": None,
        "sr_delta_pp": None,
    }


def compare_runs(
    rows: Sequence[Mapping[str, Any]],
    *,
    baseline_label: str | None = None,
    allow_incomplete: bool = False,
) -> list[dict[str, Any]]:
    """Attach ``speedup_vs_baseline`` and ``sr_delta_pp`` to summarized run rows."""
    out = [dict(r) for r in rows]
    if not out:
        return out

    base = None
    if baseline_label:
        for r in out:
            if r.get("label") == baseline_label:
                base = r
                break
        if base is None:
            available = [str(r.get("label")) for r in out]
            raise ValueError(
                f"Unknown baseline label {baseline_label!r}; available runs: {available}"
            )
    else:
        base = out[0]

    if not allow_incomplete:
        for r in out:
            mt = r.get("manifest_total")
            if mt is not None:
                mt_int = int(mt)
                eps_int = int(r.get("episodes") or 0)
                missing = r.get("missing_episodes") or []
                cov = float(r.get("coverage") if r.get("coverage") is not None else (eps_int / float(mt_int) if mt_int else 1.0))
                if mt_int > 0 and (eps_int < mt_int or cov < 1.0 or len(missing) > 0):
                    raise ValueError(
                        f"Incomplete manifest coverage for run {r.get('label')!r}: "
                        f"{eps_int}/{mt_int} episodes (coverage={cov:.3f}, missing={len(missing)}); "
                        "pass allow_incomplete=True to override."
                    )
        def _norm_cohort_key(entry: Sequence[Any]) -> tuple[Any, ...]:
            items = list(entry)
            task_k = str(items[0]) if len(items) > 0 else ""
            seed_k = _coerce_int_strict(items[1], field="seed") if len(items) > 1 and items[1] is not None else None
            bench_k = str(items[3]) if len(items) > 3 and items[3] is not None else None
            layout_k = normalize_layout(items[2] if len(items) > 2 else None, bench=bench_k)
            return (task_k, seed_k, layout_k, bench_k)

        base_keys = base.get("episode_keys")
        norm_base_keys = [_norm_cohort_key(k) for k in base_keys] if base_keys is not None else None
        base_eps = int(base.get("episodes") or 0)
        for r in out:
            r_keys = r.get("episode_keys")
            r_eps = int(r.get("episodes") or 0)
            if norm_base_keys is not None and r_keys is not None:
                norm_r_keys = [_norm_cohort_key(k) for k in r_keys]
                if norm_r_keys != norm_base_keys:
                    raise ValueError(
                        f"Mismatched episode cohort between baseline {base.get('label')!r} "
                        f"({base_eps} eps) and {r.get('label')!r} ({r_eps} eps); "
                        "pass allow_incomplete=True to override."
                    )
            elif r_eps != base_eps:
                raise ValueError(
                    f"Mismatched episode count between baseline {base.get('label')!r} ({base_eps}) "
                    f"and {r.get('label')!r} ({r_eps}); pass allow_incomplete=True to override."
                )

    base_wall = float(base.get("mean_wall_s") or 0.0)
    base_sr = float(base.get("success_rate") or 0.0)

    for r in out:
        wall = float(r.get("mean_wall_s") or 0.0)
        sr = float(r.get("success_rate") or 0.0)
        r["speedup_vs_baseline"] = (
            (base_wall / wall) if base_wall > 0.0 and wall > 0.0 else None
        )
        r["sr_delta_pp"] = (sr - base_sr) * 100.0
    return out


def format_markdown(rows: Sequence[Mapping[str, Any]]) -> str:
    """Format canonical metrics table + static vs moving-wrist R2 breakdown."""
    hdr = (
        "| Run | Eps | SR (Delta pp) | Mean/Med/Succ Wall (s) | Speedup | "
        "Mean Turns | Prompt / Compl Tok | Mean TTFT (s) | Mean Wire (KB) | Mean Vis Tok |"
    )
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines = [hdr, sep]
    for r in rows:
        sr_pct = float(r.get("success_rate") or 0.0) * 100.0
        delta_pp = r.get("sr_delta_pp")
        delta_str = f" ({delta_pp:+.1f}pp)" if delta_pp is not None else ""
        sp = r.get("speedup_vs_baseline")
        sp_str = f"{sp:.2f}x" if sp is not None else "-"
        ttft_val = r.get("mean_ttft_s")
        ttft_str = f"{float(ttft_val):.3f}" if ttft_val is not None else "n/a"
        wire_val = r.get("mean_wire_bytes")
        wire_str = f"{float(wire_val) / 1024.0:.1f}" if wire_val is not None else "n/a"
        vis_val = r.get("mean_visual_tokens_est")
        vis_str = f"{float(vis_val):,.0f}" if vis_val is not None else "n/a"
        lines.append(
            f"| {r['label']} | {r['episodes']} | {sr_pct:.1f}% ({r['success_count']}/{r['episodes']}){delta_str} "
            f"| {r['mean_wall_s']:.1f} / {r['median_wall_s']:.1f} / {r['succ_wall_s']:.1f} "
            f"| {sp_str} | {r['mean_turns']:.1f} "
            f"| {r['mean_prompt_tokens']:,.0f} / {r['mean_completion_tokens']:,.0f} "
            f"| {ttft_str} | {wire_str} "
            f"| {vis_str} |"
        )

    lines.extend([
        "",
        "### R2 Camera Breakdown (Static vs Moving-Wrist)",
        "",
        "| Run | R2 Mode | Static Wire (KB) | Moving Wire (KB) | Static Vis Tok | Moving Vis Tok | Early Aborts | DSL | Escalations |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in rows:
        sw = r.get("mean_static_wire_bytes")
        mw = r.get("mean_moving_wire_bytes")
        sv = r.get("mean_static_visual_tokens_est")
        mv = r.get("mean_moving_visual_tokens_est")
        lines.append(
            f"| {r['label']} | {r.get('r2_mode') or 'n/a'} "
            f"| {f'{float(sw) / 1024.0:.1f}' if sw is not None else 'n/a'} "
            f"| {f'{float(mw) / 1024.0:.1f}' if mw is not None else 'n/a'} "
            f"| {f'{float(sv):,.0f}' if sv is not None else 'n/a'} "
            f"| {f'{float(mv):,.0f}' if mv is not None else 'n/a'} "
            f"| {int(r.get('stream_aborted_early_count', 0))} "
            f"| {int(r.get('dsl_expanded_count', 0))} "
            f"| {int(r.get('adaptive_escalations_count', 0))} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    sys.dont_write_bytecode = True
    from .shm_isolation import enforce_kernel_shm_readonly_in_process, verify_kernel_shm_readonly

    shm_ro_ok, _ = verify_kernel_shm_readonly()
    if not shm_ro_ok:
        enforce_kernel_shm_readonly_in_process(cache_root="/var/tmp/flashcua_shm_iso")
    ap = argparse.ArgumentParser(description="Summarize flashcua_rua / HexaShell evaluation runs")
    ap.add_argument("--run", action="append", required=True, help="LABEL=/path/to/run_dir")
    ap.add_argument("--baseline", default="", help="Label to compare against (defaults to first --run)")
    ap.add_argument("--manifest", default="", help="Optional manifest JSON to scope summarized episodes")
    ap.add_argument("--run-fingerprint", default="", help="Filter episodes to exact run_fingerprint")
    ap.add_argument(
        "--allow-mixed-fingerprints",
        action="store_true",
        help="Allow summarizing directories containing multiple distinct run_fingerprints",
    )
    ap.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="Allow comparing runs with incomplete manifest coverage or mismatched episode cohorts",
    )
    ap.add_argument(
        "--allow-corrupt-skip",
        action="store_true",
        help="Exclude malformed/corrupt result.json files and report them explicitly instead of raising",
    )
    ap.add_argument(
        "--allow-empty",
        action="store_true",
        help="Allow summarizing an existing directory with zero matching episode results",
    )
    ap.add_argument("--out-json", default="", help="Optional path to write JSON summary")
    ap.add_argument("--out-md", default="", help="Optional path to write Markdown summary")
    args = ap.parse_args(list(argv) if argv is not None else None)

    manifest_p = Path(args.manifest).expanduser().resolve() if args.manifest else None
    rows = []
    for item in args.run:
        if "=" not in item:
            raise SystemExit(f"Expected LABEL=PATH for --run, got {item!r}")
        label, path = item.split("=", 1)
        rows.append(
            summarize_run(
                label.strip(),
                Path(path.strip()),
                manifest=manifest_p,
                run_fingerprint=args.run_fingerprint.strip(),
                allow_mixed_fingerprints=bool(args.allow_mixed_fingerprints),
                allow_corrupt_skip=bool(args.allow_corrupt_skip),
                allow_empty=bool(args.allow_empty),
            )
        )

    compared = compare_runs(
        rows,
        baseline_label=args.baseline.strip() or None,
        allow_incomplete=bool(args.allow_incomplete),
    )
    md = format_markdown(compared)
    print(md, end="")

    if args.out_json:
        out_p = _reject_dev_shm_path(Path(args.out_json))
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps({"runs": compared}, indent=2) + "\n", encoding="utf-8")
    if args.out_md:
        out_p = _reject_dev_shm_path(Path(args.out_md))
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(md, encoding="utf-8")
    return 0


if __name__ == "__main__":
    from .shm_isolation import _read_no_new_privs, verify_kernel_shm_readonly, wrap_command_readonly_shm

    require_bytecode_disabled_for_cli()
    _ro_ok, _ = verify_kernel_shm_readonly()
    if not _ro_ok and not _read_no_new_privs():
        import subprocess

        _cmd = wrap_command_readonly_shm(
            [sys.executable, "-B", "-m", "flashcua_rua.summarize", *sys.argv[1:]],
            cache_root="/var/tmp/flashcua_shm_iso",
        )
        raise SystemExit(subprocess.call(_cmd))
    sys.exit(main())
