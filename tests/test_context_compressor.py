"""Black-box behavioral tests for ContextCompressor."""

from __future__ import annotations

import base64
import io
import re
from typing import Any

import numpy as np
from PIL import Image
import pytest

from flashcua_rua.config import HarnessConfig
from flashcua_rua.context_compressor import ContextCompressor


def _make_data_uri(width: int = 128, height: int = 128, seed: int = 0) -> str:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, size=(height, width, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=90)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _decode_uri_size(uri: str) -> tuple[int, int]:
    b64 = uri.split(",", 1)[1]
    raw = base64.b64decode(b64)
    with Image.open(io.BytesIO(raw)) as im:
        return im.size


def _count_images(messages: list[dict[str, Any]]) -> int:
    total = 0
    for msg in messages:
        if msg.get("role") == "system":
            continue
        content = msg.get("content")
        if isinstance(content, list):
            total += sum(1 for p in content if isinstance(p, dict) and p.get("type") == "image_url")
    return total


def _build_history(num_turns: int, *, width: int = 128, height: int = 128) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "System instructions."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Task card start_agentview"},
                {"type": "image_url", "image_url": {"url": _make_data_uri(width, height, seed=1)}, "label": "start_agentview"},
                {"type": "image_url", "image_url": {"url": _make_data_uri(width, height, seed=2)}, "pinned": True},
            ],
        },
    ]
    for turn in range(1, num_turns + 1):
        messages.append(
            {
                "role": "assistant",
                "turn": turn,
                "reasoning_content": f"internal reasoning for turn {turn}",
                "content": f"<think>step {turn} thought</think>\nCalling python tool.",
            }
        )
        messages.append(
            {
                "role": "tool",
                "turn": turn,
                "content": (
                    "Traceback (most recent call last):\n"
                    '  File "cell.py", line 1, in <module>\n'
                    f"RuntimeError: stale error at turn {turn}"
                ),
            }
        )
        messages.append(
            {
                "role": "user",
                "turn": turn,
                "content": [
                    {"type": "text", "text": f"Observation turn {turn}"},
                    {"type": "image_url", "image_url": {"url": _make_data_uri(width, height, seed=10 + turn)}},
                ],
            }
        )
    return messages


def test_batched_prefix_eviction_only_triggers_above_images_max() -> None:
    cfg = HarnessConfig.from_ablation_id(
        "A6", bench="liberopro2", images_max=10, images_low=6
    )
    comp = ContextCompressor(cfg, keep_tool_turns=3, keep_latest_images=3)

    # 8 non-system images (2 pinned + 6 turn frames) <= images_max=10: zero eviction.
    msgs_under = _build_history(num_turns=6)
    stats_under = comp.compact_idle(msgs_under, current_turn=6)
    assert stats_under.images_before == 8
    assert stats_under.images_evicted == 0
    assert stats_under.images_after == 8

    # 12 non-system images (2 pinned + 10 turn frames) > images_max=10: evicts down to images_low=6.
    msgs_over = _build_history(num_turns=10)
    stats_over = comp.compact_idle(msgs_over, current_turn=10)
    assert stats_over.images_before == 12
    assert stats_over.images_evicted == 6
    assert stats_over.images_after == 6
    assert _count_images(msgs_over) == 6

    # Pinned start_agentview + task card frames must still be intact.
    card_content = msgs_over[1]["content"]
    pinned_urls = [p["image_url"]["url"] for p in card_content if p.get("type") == "image_url"]
    assert len(pinned_urls) == 2
    assert _decode_uri_size(pinned_urls[0]) == (128, 128)
    assert _decode_uri_size(pinned_urls[1]) == (128, 128)


def test_downscales_intermediate_frames_while_preserving_pinned_and_latest() -> None:
    cfg = HarnessConfig.from_ablation_id(
        "A6", bench="liberopro2", images_max=20, images_low=12, jpeg_quality=80
    )
    comp = ContextCompressor(cfg, keep_tool_turns=3, keep_latest_images=2)

    # 2 pinned + 5 turn frames = 7 images (no eviction, 3 intermediate frames get 0.5x downscaled).
    msgs = _build_history(num_turns=5, width=160, height=120)
    stats = comp.compact_idle(msgs, current_turn=5)

    assert stats.images_evicted == 0
    assert stats.images_downscaled == 3

    # Pinned frames remain 160x120.
    for part in msgs[1]["content"]:
        if part.get("type") == "image_url":
            assert _decode_uri_size(part["image_url"]["url"]) == (160, 120)

    # Turns 1..3 are intermediate -> 80x60.
    user_img_msgs = [m for m in msgs[2:] if m.get("role") == "user"]
    for m in user_img_msgs[:3]:
        url = m["content"][1]["image_url"]["url"]
        assert _decode_uri_size(url) == (80, 60)

    # Turns 4..5 are latest 2 -> remain 160x120.
    for m in user_img_msgs[3:]:
        url = m["content"][1]["image_url"]["url"]
        assert _decode_uri_size(url) == (160, 120)

    # Re-running compact_idle must be idempotent (no further downscaling).
    stats2 = comp.compact_idle(msgs, current_turn=5)
    assert stats2.images_downscaled == 0


def test_stale_tool_output_pruning_respects_keep_tool_turns() -> None:
    cfg = HarnessConfig.from_ablation_id("A6", bench="liberopro2")
    comp = ContextCompressor(cfg, keep_tool_turns=3, keep_latest_images=2)
    msgs = _build_history(num_turns=6)

    stats = comp.compact_idle(msgs, current_turn=6)
    # cutoff_turn = 6 - 3 = 3 -> turns 1, 2, 3 pruned; turns 4, 5, 6 preserved.
    assert stats.tool_outputs_pruned == 3

    tool_msgs = [m for m in msgs if m.get("role") == "tool"]
    for tm in tool_msgs[:3]:
        assert tm["content"].startswith("[pruned tool output")
        assert "Traceback" not in tm["content"]
    for tm in tool_msgs[3:]:
        assert tm["content"].startswith("Traceback (most recent call last):")


def test_history_reasoning_false_strips_prior_thoughts_keeping_think_shells() -> None:
    cfg = HarnessConfig.from_ablation_id("A6", bench="liberopro2", history_reasoning=False)
    comp = ContextCompressor(cfg)
    msgs = _build_history(num_turns=3)
    # Add a trailing assistant turn at the very end (active tail should remain untouched).
    msgs.append(
        {
            "role": "assistant",
            "turn": 4,
            "reasoning_content": "active tail reasoning",
            "content": "<think>active tail</think>\nNext call.",
        }
    )

    stats = comp.compact_idle(msgs, current_turn=4)
    assert stats.reasoning_stripped >= 3

    prior_assistants = [m for m in msgs[:-1] if m.get("role") == "assistant"]
    for am in prior_assistants:
        assert am["reasoning_content"] == ""
        assert re.search(r"<think>\s*</think>", am["content"])
        assert "thought" not in am["content"]

    # Trailing active assistant message is preserved.
    assert msgs[-1]["reasoning_content"] == "active tail reasoning"
    assert "<think>active tail</think>" in msgs[-1]["content"]

    # When history_reasoning=True, nothing is stripped.
    cfg_keep = HarnessConfig.from_ablation_id("A1", bench="liberopro2", history_reasoning=True)
    comp_keep = ContextCompressor(cfg_keep)
    msgs_keep = _build_history(num_turns=3)
    stats_keep = comp_keep.compact_idle(msgs_keep, current_turn=3)
    assert stats_keep.reasoning_stripped == 0
    assert msgs_keep[2]["reasoning_content"] == "internal reasoning for turn 1"


def test_async_schedule_idle_compact_and_await_if_running() -> None:
    cfg = HarnessConfig.from_ablation_id("A6", bench="liberopro2", images_max=10, images_low=6)
    comp = ContextCompressor(cfg, keep_tool_turns=3, keep_latest_images=2)
    try:
        msgs = _build_history(num_turns=9)
        fut = comp.schedule_idle_compact(msgs, current_turn=9, r2_mode="homography_delta")
        assert fut is not None

        stats = comp.await_if_running(timeout=5.0)
        assert stats is not None
        assert stats.images_after == 6
        assert stats.r2_mode == "homography_delta"
        assert comp.await_if_running(timeout=1.0) is None
    finally:
        comp.close()


def test_r2_protects_newest_camera_keyframe_and_records_evicted_cams() -> None:
    cfg = HarnessConfig.from_ablation_id(
        "A7", bench="liberopro2", images_max=4, images_low=3, r2_mode="homography_delta"
    )
    comp = ContextCompressor(cfg, keep_tool_turns=3, keep_latest_images=1)

    # 3 agentview keyframes + 1 old wrist keyframe + 1 newer wrist delta_roi = 5 images (> images_max=4).
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": "System"},
        {
            "role": "user",
            "turn": 1,
            "content": [
                {"type": "text", "text": "wrist [keyframe]"},
                {"type": "image_url", "image_url": {"url": _make_data_uri(128, 128, seed=1)}, "cam": "wrist"},
                {"type": "text", "text": "agentview [keyframe]"},
                {"type": "image_url", "image_url": {"url": _make_data_uri(128, 128, seed=2)}, "cam": "agentview"},
            ],
        },
        {
            "role": "user",
            "turn": 2,
            "content": [
                {"type": "text", "text": "agentview [keyframe]"},
                {"type": "image_url", "image_url": {"url": _make_data_uri(128, 128, seed=3)}, "cam": "agentview"},
                {"type": "text", "text": "wrist delta_roi [10..50]x[10..50]"},
                {"type": "image_url", "image_url": {"url": _make_data_uri(96, 96, seed=4)}, "cam": "wrist"},
            ],
        },
        {
            "role": "user",
            "turn": 3,
            "content": [
                {"type": "text", "text": "agentview [keyframe]"},
                {"type": "image_url", "image_url": {"url": _make_data_uri(128, 128, seed=5)}, "cam": "agentview"},
            ],
        },
    ]

    stats = comp.compact_idle(msgs, current_turn=3, r2_mode="homography_delta")
    assert stats.images_evicted == 2
    # Pass 1 protects each camera's newest keyframe (`wrist` turn 1 & `agentview` turn 3),
    # evicting turn 1 `agentview` and turn 2 `wrist` delta_roi first -> `wrist` keyframe survives!
    remaining_texts = [
        p.get("text", "")
        for m in msgs
        if isinstance(m.get("content"), list)
        for p in m["content"]
        if p.get("type") == "text"
    ]
    assert "wrist [keyframe]" in remaining_texts

    # When budget forces eviction of a camera's reference keyframe (images_low=1), evicted_cams records it.
    cfg_tight = HarnessConfig.from_ablation_id(
        "A7", bench="liberopro2", images_max=2, images_low=1, r2_mode="homography_delta"
    )
    comp_tight = ContextCompressor(cfg_tight, keep_tool_turns=3, keep_latest_images=1)
    stats_tight = comp_tight.compact_idle(msgs, current_turn=3, r2_mode="homography_delta")
    assert "wrist" in stats_tight.evicted_cams


def test_r2_caption_classification_and_per_image_isolation_in_multicam_msg() -> None:
    # MotionTransport emits `wrist delta_roi [10..50]x[20..60]` and `wrist global context x0.50`
    # without brackets; neither should be treated as a full keyframe, and `start_*` / `[keyframe: ...]`
    # on one image must not leak onto sibling images in the same multi-camera message!
    cfg = HarnessConfig.from_ablation_id(
        "A7", bench="liberopro2", images_max=4, images_low=3, r2_mode="foveated_roi"
    )
    comp = ContextCompressor(cfg, keep_tool_turns=3, keep_latest_images=1)

    url1 = _make_data_uri(128, 128, seed=1)
    url2 = _make_data_uri(128, 128, seed=2)
    url3 = _make_data_uri(64, 64, seed=3)
    url4 = _make_data_uri(64, 64, seed=4)
    url5 = _make_data_uri(64, 64, seed=5)

    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": "System"},
        {
            "role": "user",
            "turn": 1,
            "content": [
                {"type": "text", "text": "start_agentview"},
                {"type": "image_url", "image_url": {"url": url1}},
                {"type": "text", "text": "wrist [keyframe: mode_full]"},
                {"type": "image_url", "image_url": {"url": url2}},
                {"type": "text", "text": "wrist global context x0.50 (1:1 full-image pixel coords 128x128)"},
                {"type": "image_url", "image_url": {"url": url3}},
                {"type": "text", "text": "wrist delta_roi [10..50]x[20..60] (1:1 full-image pixel coords)"},
                {"type": "image_url", "image_url": {"url": url4}},
            ],
        },
        {
            "role": "user",
            "turn": 2,
            "content": [
                {"type": "text", "text": "agentview delta_roi [10..50]x[20..60]"},
                {"type": "image_url", "image_url": {"url": url5}},
            ],
        },
    ]

    stats = comp.compact_idle(msgs, current_turn=2, r2_mode="foveated_roi")
    assert stats.images_evicted == 2
    remaining_urls = [
        p["image_url"]["url"]
        for m in msgs
        if isinstance(m.get("content"), list)
        for p in m["content"]
        if p.get("type") == "image_url"
    ]
    # Pinned `start_agentview` (url1), newest `wrist [keyframe: mode_full]` (url2), and latest turn-2 (url5)
    # survive, while `wrist global context x0.50` (url3) and `wrist delta_roi` (url4) images are evicted!
    assert len(remaining_urls) == 3
    assert url1 in remaining_urls
    assert url2 in remaining_urls
    assert url5 in remaining_urls
    assert url3 not in remaining_urls
    assert url4 not in remaining_urls


def test_r2_evicting_intermediate_delta_records_cam_in_evicted_cams() -> None:
    cfg = HarnessConfig.from_ablation_id(
        "A7", bench="liberopro2", images_max=3, images_low=2, r2_mode="homography_delta"
    )
    comp = ContextCompressor(cfg, keep_tool_turns=3, keep_latest_images=1)

    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": "System"},
        {
            "role": "user",
            "turn": 1,
            "content": [
                {"type": "text", "text": "wrist [keyframe: initial_frame]"},
                {"type": "image_url", "image_url": {"url": _make_data_uri(128, 128, seed=1)}},
            ],
        },
        {
            "role": "user",
            "turn": 2,
            "content": [
                {"type": "text", "text": "wrist delta_roi [10..50]x[10..50]"},
                {"type": "image_url", "image_url": {"url": _make_data_uri(64, 64, seed=2)}},
            ],
        },
        {
            "role": "user",
            "turn": 3,
            "content": [
                {"type": "text", "text": "wrist delta_roi [60..100]x[60..100]"},
                {"type": "image_url", "image_url": {"url": _make_data_uri(64, 64, seed=3)}},
            ],
        },
        {
            "role": "user",
            "turn": 4,
            "content": [
                {"type": "text", "text": "agentview [keyframe: mode_full]"},
                {"type": "image_url", "image_url": {"url": _make_data_uri(128, 128, seed=4)}},
            ],
        },
    ]

    stats = comp.compact_idle(msgs, current_turn=4, r2_mode="homography_delta")
    assert stats.images_evicted == 2
    assert "wrist" in stats.evicted_cams


def test_rapid_sequential_schedule_idle_compact_never_drops_queued_request() -> None:
    cfg = HarnessConfig.from_ablation_id("A6", bench="liberopro2", images_max=4, images_low=2)
    comp = ContextCompressor(cfg, keep_tool_turns=3, keep_latest_images=1)
    try:
        latest_msgs: list[dict[str, Any]] = []
        for turn in range(1, 10):
            msgs = _build_history(num_turns=turn)
            latest_msgs = msgs
            comp.schedule_idle_compact(msgs, current_turn=turn, r2_mode="full")

        comp.await_if_running(timeout=10.0)
        # Final scheduled `latest_msgs` (9 turns -> 11 images: 2 pinned + 9 turn images)
        # must evict all 8 intermediate frames down to the 3 protected frames (2 pinned + 1 latest)!
        assert _count_images(latest_msgs) == 3
        assert comp.cumulative_stats is not None
        assert comp.cumulative_stats.images_evicted > 0
    finally:
        comp.close()


def test_background_compaction_exception_propagates_on_await_if_running(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = HarnessConfig.from_ablation_id("A6", bench="liberopro2", images_max=4, images_low=2)
    comp = ContextCompressor(cfg, keep_tool_turns=3, keep_latest_images=1)

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("compaction worker boom")

    monkeypatch.setattr(comp, "compact_idle", _boom)
    try:
        comp.schedule_idle_compact(_build_history(num_turns=2), current_turn=2, r2_mode="full")
        with pytest.raises(RuntimeError, match="compaction worker boom"):
            comp.await_if_running(timeout=5.0)
    finally:
        comp.close()


@pytest.mark.parametrize(
    "field_name",
    ["images_low", "images_max", "jpeg_quality", "max_tokens"],
)
@pytest.mark.parametrize("bad_val", [8.5, True, False])
def test_harness_config_rejects_float_and_bool_on_integer_fields(
    field_name: str,
    bad_val: Any,
) -> None:
    with pytest.raises(TypeError, match="must be int"):
        HarnessConfig.from_dict({field_name: bad_val})


def test_tool_output_pruning_measures_utf8_bytes_not_char_count() -> None:
    comp = ContextCompressor(HarnessConfig(images_low=6, images_max=10), keep_tool_turns=1)
    # 500 CJK characters = 500 Python chars, 1500 UTF-8 bytes.
    multi_byte_line = ("中文状态检查_" * 80) + "\n" + ("日志数据_" * 80)
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": [{"type": "text", "text": "t1"}]},
        {"role": "assistant", "content": "a1"},
        {"role": "tool", "tool_call_id": "c1", "content": multi_byte_line},
        {"role": "user", "content": [{"type": "text", "text": "t2"}]},
        {"role": "assistant", "content": "a2"},
        {"role": "tool", "tool_call_id": "c2", "content": "recent"},
        {"role": "user", "content": [{"type": "text", "text": "t3"}]},
    ]
    orig_bytes = len(multi_byte_line.encode("utf-8"))
    orig_chars = len(multi_byte_line)
    assert orig_bytes > orig_chars

    res = comp.compact_idle(msgs, current_turn=3, r2_mode="full")
    pruned_summary = msgs[3]["content"]
    expected_saved = orig_bytes - len(pruned_summary.encode("utf-8"))
    assert res.tool_outputs_pruned == 1
    assert res.bytes_saved_est == expected_saved
    assert res.bytes_saved_est > orig_chars - len(pruned_summary)


def test_round38_pinned_picture_ids_and_negative_hash_cache_rejected() -> None:
    import types

    with pytest.raises(ValueError, match="max_hash_cache"):
        ContextCompressor(HarnessConfig(images_low=4, images_max=6), max_hash_cache=-1)

    comp = ContextCompressor(HarnessConfig(images_low=2, images_max=3))
    pin_uri = _make_data_uri(128, 128, seed=1)
    pic_pinned = types.SimpleNamespace(number=101, pinned=True, kind="agentview")
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": "sys"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "obs 0"},
                {"type": "image_url", "image_url": {"url": pin_uri}, "_picture": pic_pinned},
            ],
        },
    ]
    for i in range(1, 5):
        msgs.append({"role": "assistant", "content": f"a{i}"})
        msgs.append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"obs {i}"},
                    {"type": "image_url", "image_url": {"url": _make_data_uri(128, 128, seed=i + 10)}},
                ],
            }
        )

    res = comp.compact_idle(msgs, current_turn=5, r2_mode="full", pinned_picture_ids=[101])
    assert res.images_evicted >= 1
    # Pinned picture 101 must survive eviction at its original full-resolution data URI!
    surviving_urls = [
        p["image_url"]["url"]
        for m in msgs
        if isinstance(m.get("content"), list)
        for p in m["content"]
        if isinstance(p, dict) and p.get("type") == "image_url"
    ]
    assert pin_uri in surviving_urls


def test_round39_scalar_picture_ref_resolved_against_picture_metadata_stays_pinned() -> None:
    comp = ContextCompressor(HarnessConfig(images_low=2, images_max=4))
    scalar_pin_uri = _make_data_uri(128, 128, seed=9)
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": "sys"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "obs"},
                {"type": "image_url", "image_url": {"url": scalar_pin_uri}, "_picture": 101},
            ],
        },
    ]
    for turn in range(1, 6):
        msgs.append({"role": "assistant", "content": f"step {turn}"})
        msgs.append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"turn {turn}"},
                    {"type": "image_url", "image_url": {"url": _make_data_uri(128, 128, seed=10 + turn)}},
                ],
            }
        )

    res = comp.compact_idle(
        msgs,
        current_turn=5,
        r2_mode="full",
        picture_metadata={101: {"pinned": True, "kind": "start_agentview"}},
    )
    assert res.images_evicted >= 1
    surviving_urls = [
        p["image_url"]["url"]
        for m in msgs
        if isinstance(m.get("content"), list)
        for p in m["content"]
        if isinstance(p, dict) and p.get("type") == "image_url"
    ]
    assert scalar_pin_uri in surviving_urls


def test_round40_superseded_schedule_future_and_close_cleanly_resolve() -> None:
    import threading
    import time

    comp = ContextCompressor(HarnessConfig(images_low=2, images_max=4))
    entered = threading.Event()
    release = threading.Event()
    orig_compact = comp.compact_idle

    def _slow_compact(*args: Any, **kwargs: Any) -> Any:
        entered.set()
        assert release.wait(timeout=5.0)
        return orig_compact(*args, **kwargs)

    comp.compact_idle = _slow_compact  # type: ignore[method-assign]
    msgs0: list[dict[str, Any]] = [{"role": "system", "content": "sys"}]
    msgs1: list[dict[str, Any]] = [{"role": "system", "content": "sys1"}]
    msgs2: list[dict[str, Any]] = [{"role": "system", "content": "sys2"}]

    f0 = comp.schedule_idle_compact(msgs0, current_turn=1, r2_mode="full")
    assert entered.wait(timeout=5.0)
    f1 = comp.schedule_idle_compact(msgs1, current_turn=2, r2_mode="full")
    f2 = comp.schedule_idle_compact(msgs2, current_turn=3, r2_mode="full")
    # f1 was superseded while queued -> immediately resolved with None.
    assert f1.done()
    assert f1.result(timeout=1.0) is None
    release.set()
    assert f0.result(timeout=5.0) is not None
    assert f2.result(timeout=5.0) is not None
    comp.close()


def test_round41_p2_02_superseded_future_callback_reentry_does_not_deadlock() -> None:
    import threading

    comp = ContextCompressor(HarnessConfig(images_low=2, images_max=4))
    entered = threading.Event()
    release = threading.Event()
    cb_ran = threading.Event()
    reentered_futures: list[Any] = []
    orig_compact = comp.compact_idle

    def _blocking_compact(*args: Any, **kwargs: Any) -> Any:
        if not entered.is_set():
            entered.set()
            assert release.wait(timeout=5.0)
        return orig_compact(*args, **kwargs)

    comp.compact_idle = _blocking_compact  # type: ignore[method-assign]
    msgs0: list[dict[str, Any]] = [{"role": "system", "content": "s0"}]
    msgs1: list[dict[str, Any]] = [{"role": "system", "content": "s1"}]
    msgs2: list[dict[str, Any]] = [{"role": "system", "content": "s2"}]
    msgs3: list[dict[str, Any]] = [{"role": "system", "content": "s3"}]

    f0 = comp.schedule_idle_compact(msgs0, current_turn=1, r2_mode="full")
    assert entered.wait(timeout=5.0)
    f1 = comp.schedule_idle_compact(msgs1, current_turn=2, r2_mode="full")

    def _reenter_cb(_fut: Any) -> None:
        reentered_futures.append(comp.schedule_idle_compact(msgs3, current_turn=4, r2_mode="full"))
        cb_ran.set()

    f1.add_done_callback(_reenter_cb)
    f2 = comp.schedule_idle_compact(msgs2, current_turn=3, r2_mode="full")
    assert cb_ran.wait(timeout=2.0)
    assert f1.done() and f1.result(timeout=1.0) is None
    assert len(reentered_futures) == 1
    release.set()
    assert f0.result(timeout=5.0) is not None
    assert reentered_futures[0].result(timeout=5.0) is not None
    assert f2.done()
    comp.close()


def test_batched_only_zero_mutation_below_cap_and_triggers_above_cap() -> None:
    import copy

    cfg = HarnessConfig(images_low=2, images_max=4)
    comp = ContextCompressor(cfg, keep_tool_turns=1, keep_latest_images=1, batched_only=True)

    # 1. Below/at images_max (3 <= 4): batched_only=True must keep prefix byte-identical (no reasoning/tool/image mutation).
    msgs_under: list[dict[str, Any]] = [
        {"role": "system", "content": "sys"},
        {"role": "assistant", "content": "<think>long reasoning</think>ok", "reasoning_content": "thought 1"},
        {"role": "tool", "content": "X" * 2000},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "obs 1"},
                {"type": "image_url", "image_url": {"url": _make_data_uri(seed=1)}},
                {"type": "image_url", "image_url": {"url": _make_data_uri(seed=2)}},
                {"type": "image_url", "image_url": {"url": _make_data_uri(seed=3)}},
            ],
        },
        {"role": "assistant", "content": "turn 5"},
    ]
    snap_under = copy.deepcopy(msgs_under)
    stats_under = comp.compact_idle(msgs_under, current_turn=6, r2_mode="full")
    assert stats_under.batch_triggered is False
    assert stats_under.images_before == 3
    assert stats_under.images_after == 3
    assert stats_under.images_evicted == 0
    assert stats_under.tool_outputs_pruned == 0
    assert stats_under.reasoning_stripped == 0
    assert stats_under.bytes_saved_est == 0
    assert msgs_under == snap_under

    # Same via schedule_idle_compact override:
    comp_default = ContextCompressor(cfg, keep_tool_turns=1, keep_latest_images=1, batched_only=False)
    fut = comp_default.schedule_idle_compact(
        copy.deepcopy(msgs_under),
        current_turn=6,
        r2_mode="full",
        batched_only=True,
    )
    sched_stats = fut.result(timeout=5.0)
    assert sched_stats is not None and sched_stats.batch_triggered is False
    comp_default.close()

    # 2. Above images_max (5 > 4): batch_triggered=True and compaction runs normally.
    msgs_over = copy.deepcopy(msgs_under)
    msgs_over[3]["content"].extend(
        [
            {"type": "image_url", "image_url": {"url": _make_data_uri(seed=4)}},
            {"type": "image_url", "image_url": {"url": _make_data_uri(seed=5)}},
        ]
    )
    stats_over = comp.compact_idle(msgs_over, current_turn=6, r2_mode="full")
    assert stats_over.batch_triggered is True
    assert stats_over.images_before == 5
    assert stats_over.images_after <= cfg.images_low
    assert stats_over.images_evicted >= 1
    comp.close()
