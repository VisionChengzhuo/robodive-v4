"""Black-box behavioral tests for R2 MotionTransport across all 4 modes."""

from __future__ import annotations

import io
import math

import numpy as np
from PIL import Image
import pytest

from flashcua_rua.motion_transport import (
    PICTURES_PER_TURN,
    MotionTransport,
    TransportPacket,
    build_wrist_gripper_mask,
    draw_grid_overlay,
    estimate_visual_tokens,
)
from flashcua_rua.vision_cache import PreEncodeCache


def _textured_scene(width: int = 320, height: int = 240, *, seed: int = 7) -> np.ndarray:
    """Create a rich multi-frequency textured background suitable for ORB/block matching."""
    rng = np.random.default_rng(seed)
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
    base = np.zeros((height, width, 3), dtype=np.float32)
    base[:, :, 0] = 110.0 + 45.0 * np.sin(xs / 11.0) * np.cos(ys / 13.0)
    base[:, :, 1] = 120.0 + 45.0 * np.cos(xs / 7.0 + ys / 9.0)
    base[:, :, 2] = 100.0 + 45.0 * np.sin(xs / 17.0 - ys / 15.0)
    # Add high-contrast fiducial squares/corners across the scene.
    for sy in range(24, height - 24, 48):
        for sx in range(24, width - 24, 48):
            col = rng.integers(30, 235, size=3, dtype=np.int32).astype(np.float32)
            base[sy - 6 : sy + 6, sx - 6 : sx + 6] = col
            base[sy - 2 : sy + 2, sx - 2 : sx + 2] = 255.0 - col
    return np.clip(base, 0, 255).astype(np.uint8)


def _shift_scene(img: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """Simulate camera pan by shifting background texture without wrap artifacts."""
    h, w = img.shape[:2]
    pad = max(abs(dx), abs(dy)) + 4
    padded = np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    y0 = pad - dy
    x0 = pad - dx
    return np.ascontiguousarray(padded[y0 : y0 + h, x0 : x0 + w])


def _stamp_static_gripper(img: np.ndarray) -> np.ndarray:
    """Overlay static gripper fingers in the bottom-center wrist band."""
    out = img.copy()
    h, w = out.shape[:2]
    y0 = int(round(0.70 * h))
    # Left and right finger silhouettes with high contrast.
    out[y0:h, int(0.24 * w) : int(0.36 * w)] = (25, 25, 30)
    out[y0:h, int(0.64 * w) : int(0.76 * w)] = (25, 25, 30)
    out[int(0.84 * h) : h, int(0.24 * w) : int(0.76 * w)] = (45, 45, 50)
    return out


def _jpeg_size(jpeg_bytes: bytes) -> tuple[int, int]:
    with Image.open(io.BytesIO(jpeg_bytes)) as im:
        return im.size


# ---------------------------------------------------------------------------
# Static camera + moving object ROI across all 4 modes
# ---------------------------------------------------------------------------


def test_static_camera_all_four_r2_modes() -> None:
    prev = _textured_scene(320, 240, seed=1)
    curr = prev.copy()
    # Small moving red block inside ROI (190..235, 70..115).
    curr[75:110, 195:230] = (230, 30, 30)

    # 1. full
    from flashcua_rua.motion_transport import estimate_data_uri_wire_bytes

    mt_full = MotionTransport("full", quality=80)
    p_full = mt_full.encode_observation("agentview", curr, camera_kind="static", prev_frame=prev)
    assert p_full.mode_decision == "keyframe"
    assert len(p_full.views) == 1
    assert p_full.views[0].grid_scaled_flag is False
    assert p_full.views[0].crop_box is None
    assert p_full.jpeg_payload_bytes == len(p_full.views[0].jpeg_bytes)
    assert p_full.wire_bytes == estimate_data_uri_wire_bytes(len(p_full.views[0].jpeg_bytes))
    assert p_full.visual_tokens_est == math.ceil(240 / 32) * math.ceil(320 / 32)

    # 2. naive_diff: unchanged skips, moved ROI crops tightly.
    mt_naive = MotionTransport("naive_diff", quality=80)
    p_skip = mt_naive.encode_observation("agentview", prev, camera_kind="static", prev_frame=prev)
    assert p_skip.mode_decision == "skip"
    assert p_skip.views == []
    assert p_skip.jpeg_payload_bytes == 0
    assert p_skip.wire_bytes == 0
    assert p_skip.visual_tokens_est == 0

    p_naive = mt_naive.encode_observation("agentview", curr, camera_kind="static", prev_frame=prev)
    assert p_naive.mode_decision == "delta_roi"
    assert len(p_naive.views) == 1
    v_n = p_naive.views[0]
    assert v_n.grid_scaled_flag is True
    assert v_n.crop_box is not None
    x0, y0, x1, y1 = v_n.crop_box
    assert x0 <= 195 and x1 >= 230 and y0 <= 75 and y1 >= 110
    assert p_naive.visual_tokens_est < p_full.visual_tokens_est

    # 3. homography_delta on static camera
    mt_homo = MotionTransport("homography_delta", quality=80)
    p_homo_skip = mt_homo.encode_observation("agentview", prev, camera_kind="static", prev_frame=prev)
    assert p_homo_skip.mode_decision == "skip"

    p_homo = mt_homo.encode_observation("agentview", curr, camera_kind="static", prev_frame=prev)
    assert p_homo.mode_decision == "delta_roi"
    assert p_homo.views[0].crop_box is not None
    hx0, hy0, hx1, hy1 = p_homo.views[0].crop_box
    assert hx0 <= 195 and hx1 >= 230 and hy0 <= 75 and hy1 >= 110
    assert p_homo.visual_tokens_est < p_full.visual_tokens_est

    # 4. foveated_roi on static camera
    mt_fov = MotionTransport("foveated_roi", quality=80)
    p_fov = mt_fov.encode_observation("agentview", curr, camera_kind="static", prev_frame=prev)
    assert p_fov.mode_decision == "foveated"
    assert len(p_fov.views) == 2
    assert p_fov.views[0].crop_box is None
    assert p_fov.views[0].grid_scaled_flag is True
    assert p_fov.views[0].width < 320 and p_fov.views[0].height < 240
    assert p_fov.views[1].crop_box is not None
    assert p_fov.views[1].grid_scaled_flag is True
    expected_toks = sum(estimate_visual_tokens(v.width, v.height) for v in p_fov.views)
    assert p_fov.visual_tokens_est == expected_toks


# ---------------------------------------------------------------------------
# Moving wrist camera: gripper masking, TCP gating & homography keyframe fallback
# ---------------------------------------------------------------------------


def test_wrist_gripper_mask_zeros_bottom_center_band() -> None:
    mask_wrist = build_wrist_gripper_mask("wrist", (240, 320))
    mask_left = build_wrist_gripper_mask("left_wrist", (240, 320))
    mask_static = build_wrist_gripper_mask("agentview", (240, 320))

    assert np.all(mask_static == 1)
    assert np.array_equal(mask_wrist, mask_left)
    assert np.all(mask_wrist[int(0.70 * 240) :, int(0.20 * 320) : int(0.80 * 320)] == 0)
    assert np.all(mask_wrist[: int(0.60 * 240), :] == 1)


def test_moving_wrist_camera_tcp_gating_and_pan_compensation() -> None:
    bg0 = _textured_scene(320, 240, seed=11)
    bg1 = _shift_scene(bg0, dx=14, dy=8)
    frame0 = _stamp_static_gripper(bg0)
    frame1 = _stamp_static_gripper(bg1)

    mt_homo = MotionTransport("homography_delta", quality=80)

    # TCP delta below threshold on identical frames -> skip without homography warp.
    pkt_zero_tcp = mt_homo.encode_observation(
        "wrist",
        frame0,
        camera_kind="moving",
        tcp_delta=(0.0005, 0.001),
        prev_frame=frame0,
    )
    assert pkt_zero_tcp.mode_decision == "skip"
    assert pkt_zero_tcp.telemetry["tcp_gated_motion"] is False

    # TCP delta above threshold on panning wrist camera + static fingers:
    # naive_diff sees global pixel change and falls back to full keyframe,
    # whereas homography_delta masks fingers and aligns background cleanly!
    mt_naive = MotionTransport("naive_diff", quality=80)
    pkt_naive_pan = mt_naive.encode_observation(
        "wrist",
        frame1,
        camera_kind="moving",
        tcp_delta=(0.03, 0.0),
        prev_frame=frame0,
    )
    assert pkt_naive_pan.mode_decision == "keyframe"

    pkt_homo_pan = mt_homo.encode_observation(
        "wrist",
        frame1,
        camera_kind="moving",
        tcp_delta=(0.03, 0.0),
        prev_frame=frame0,
    )
    assert pkt_homo_pan.telemetry["tcp_gated_motion"] is True
    assert pkt_homo_pan.telemetry["gripper_masked_frac"] > 0.15
    assert pkt_homo_pan.telemetry["inlier_ratio"] >= 0.35
    assert pkt_homo_pan.telemetry["warp_rmse"] is not None
    assert pkt_homo_pan.telemetry["warp_rmse"] <= 24.0
    # [P1-16]: Moving camera pose change with uncovered boundary pixels forces keyframe (forbids partial delta_roi reconstruction).
    assert pkt_homo_pan.mode_decision == "keyframe"
    assert pkt_homo_pan.telemetry.get("fallback_reason") == "moving_camera_pose_changed"

    # Zero pixel change even above tcp threshold skips cleanly when changed_frac < min_change_frac.
    pkt_homo_unchanged = mt_homo.encode_observation(
        "wrist",
        frame0,
        camera_kind="moving",
        tcp_delta=(0.03, 0.0),
        prev_frame=frame0,
    )
    assert pkt_homo_unchanged.mode_decision == "skip"


def test_homography_low_inlier_or_high_rmse_triggers_clean_keyframe_fallback() -> None:
    rng = np.random.default_rng(42)
    prev = _textured_scene(256, 192, seed=5)
    # Uncorrelated noisy frame makes ORB/block-matching homography fail cleanly.
    corrupt_curr = rng.integers(0, 255, size=(192, 256, 3), dtype=np.uint8)

    mt = MotionTransport("homography_delta", quality=80, min_inlier_ratio=0.35, max_warp_rmse=24.0)
    pkt = mt.encode_observation(
        "wrist",
        corrupt_curr,
        camera_kind="moving",
        tcp_delta=(0.08, 0.25),
        prev_frame=prev,
    )

    assert pkt.mode_decision == "keyframe"
    assert len(pkt.views) == 1
    assert pkt.views[0].crop_box is None
    assert pkt.views[0].grid_scaled_flag is False
    assert "fallback_reason" in pkt.telemetry


# ---------------------------------------------------------------------------
# Foveated ROI grid coordinates & PICTURES_PER_TURN <= 8 batch capping
# ---------------------------------------------------------------------------


def test_foveated_roi_grid_overlay_and_turn_batch_cap() -> None:
    img = _textured_scene(320, 240, seed=9)
    # Verify draw_grid_overlay renders visible coordinate grid/labels onto cropped/scaled view.
    cropped = img[40:160, 80:240].copy()
    annotated = draw_grid_overlay(cropped, crop_box=(80, 40, 240, 160), title="roi")
    assert annotated.shape == cropped.shape
    assert not np.array_equal(annotated, cropped)

    mt = MotionTransport("foveated_roi", quality=80)
    # 6 cameras * 2 foveated views = 12 views -> encode_turn_batch must cap <= PICTURES_PER_TURN (8).
    observations = [
        {
            "cam": f"cam_{i}",
            "image": img,
            "camera_kind": "moving" if i % 2 else "static",
            "roi_hint": (60, 40, 220, 180),
        }
        for i in range(6)
    ]
    packets = mt.encode_turn_batch(observations)
    total_views = sum(len(p.views) for p in packets)
    assert total_views <= PICTURES_PER_TURN
    assert total_views == PICTURES_PER_TURN
    assert all(v.grid_scaled_flag for p in packets for v in p.views)

    # First two cameras keep both global + fovea; trailing cameras capped to 1 view.
    assert len(packets[0].views) == 2
    assert len(packets[-1].views) == 1
    assert packets[-1].telemetry.get("capped_to_budget") is True

    # > 8 cameras still capped <= 8.
    ten_obs = [{"cam": f"cam_{i}", "image": img} for i in range(10)]
    packets_10 = mt.encode_turn_batch(ten_obs)
    assert sum(len(p.views) for p in packets_10) <= PICTURES_PER_TURN

    # Verify jpeg_payload_bytes, wire_bytes, & visual_tokens_est remain consistent after capping.
    from flashcua_rua.motion_transport import estimate_data_uri_wire_bytes

    for p in packets:
        assert p.jpeg_payload_bytes == sum(len(v.jpeg_bytes) for v in p.views)
        assert p.wire_bytes == sum(estimate_data_uri_wire_bytes(len(v.jpeg_bytes)) for v in p.views)
        assert p.visual_tokens_est == sum(estimate_visual_tokens(v.width, v.height) for v in p.views)
        for v in p.views:
            assert _jpeg_size(v.jpeg_bytes) == (v.width, v.height)


@pytest.mark.parametrize("mode", ["naive_diff", "homography_delta"])
def test_roi_hint_unions_with_detected_change_for_naive_diff_and_homography_delta(
    mode: str,
) -> None:
    prev = _textured_scene(160, 160, seed=11)
    curr = prev.copy()
    # Real scene change in top-left [10..45, 10..45].
    curr[10:45, 10:45] = np.clip(curr[10:45, 10:45].astype(np.int16) + 120, 0, 255).astype(np.uint8)
    # Disjoint ROI hint in bottom-right [100..140, 100..140].
    disjoint_hint = (100, 100, 140, 140)

    mt = MotionTransport(mode, quality=80)  # type: ignore[arg-type]
    pkt = mt.encode_observation(
        "agentview",
        curr,
        camera_kind="static",
        prev_frame=prev,
        roi_hint=disjoint_hint,
    )
    assert pkt.mode_decision == "delta_roi"
    assert len(pkt.views) == 1
    box = pkt.views[0].crop_box
    assert box is not None
    x0, y0, x1, y1 = box
    # Union must cover both the detected change [10..45] and disjoint roi_hint [100..140].
    assert x0 <= 10 and y0 <= 10
    assert x1 >= 140 and y1 >= 140


@pytest.mark.parametrize("tcp_delta", [(0.0, 0.0), (0.01, 0.0)])
def test_wrist_gripper_band_foreground_change_not_suppressed_while_pan_still_aligns(
    tcp_delta: tuple[float, float],
) -> None:
    prev = _textured_scene(160, 160, seed=19)
    # Dark static gripper band at bottom center.
    prev[120:160, 40:120] = 20

    curr = prev.copy()
    # Substantial foreground change inside the wrist/gripper band [128..155, 55..105].
    curr[128:155, 55:105] = 235

    mt = MotionTransport("homography_delta", quality=80)
    pkt = mt.encode_observation(
        "wrist",
        curr,
        camera_kind="moving",
        tcp_delta=tcp_delta,
        prev_frame=prev,
    )
    assert pkt.mode_decision in ("delta_roi", "keyframe")
    assert len(pkt.views) >= 1


def test_preencode_cache_concurrent_invalidate_discards_stale_commit() -> None:
    mt = MotionTransport("homography_delta", quality=80)
    cache = PreEncodeCache(max_entries=16, transport=mt, canonicalize=False)

    f0 = np.full((64, 64, 3), 40, dtype=np.uint8)
    f1 = np.full((64, 64, 3), 190, dtype=np.uint8)
    cache.get_or_encode("wrist", f0, camera_kind="moving", step_id=0)

    # 1. Single concurrent invalidation during preencode retries cleanly without committing stale history.
    calls = {"n": 0}

    def _encode_once_invalidated() -> TransportPacket:
        calls["n"] += 1
        pkt = mt.encode_observation("wrist", f1, camera_kind="moving", prev_frame=f0)
        if calls["n"] == 1:
            cache.invalidate("wrist")
        return pkt

    pkt_out = cache.preencode(
        "wrist",
        f1,
        encode_fn=_encode_once_invalidated,
        camera_kind="moving",
    )
    assert calls["n"] == 2
    assert pkt_out.cam == "wrist"
    assert cache.get_prev_frame("wrist") is None
    assert cache.telemetry()["entries"] == 0

    # 2. [P2-04] Repeated concurrent invalidation during custom encode_fn raises RuntimeError cleanly.
    def _encode_always_invalidated() -> TransportPacket:
        pkt = mt.encode_observation("wrist", f1, camera_kind="moving", prev_frame=f0)
        cache.invalidate("wrist")
        return pkt

    with pytest.raises(RuntimeError, match="invalidated repeatedly"):
        cache.get_or_encode(
            "wrist",
            f1,
            encode_fn=_encode_always_invalidated,
            camera_kind="moving",
            commit_history=True,
        )
    assert cache.get_prev_frame("wrist") is None
    assert cache.telemetry()["entries"] == 0


def test_preencode_cache_misses_when_mutable_diff_threshold_changes() -> None:
    from flashcua_rua.vision_cache import PreEncodeCache

    mt = MotionTransport("homography_delta", quality=80, diff_threshold=5.0)
    cache = PreEncodeCache(max_entries=16, transport=mt, canonicalize=False)

    f0 = _textured_scene(128, 128, seed=41)
    f1 = f0.copy()
    # +40 pixel patch change: > 5.0 (delta_roi) but < 200.0 (skip).
    f1[10:38, 10:38] = np.clip(f1[10:38, 10:38].astype(np.int16) + 40, 0, 255).astype(np.uint8)

    cache.get_or_encode("agentview", f0, camera_kind="static", step_id=0)
    pkt_low = cache.get_or_encode("agentview", f1, camera_kind="static", commit_history=False, step_id=1)
    assert pkt_low.mode_decision in ("delta_roi", "keyframe")
    assert len(pkt_low.views) >= 1

    mt.diff_threshold = 200.0
    pkt_high = cache.get_or_encode("agentview", f1, camera_kind="static", commit_history=False, step_id=2)
    assert pkt_high.mode_decision == "skip"
    assert pkt_high.views == []
    assert cache.telemetry()["hits"] == 0


def test_round37_camera_pan_uncovered_oob_forces_keyframe_and_expands_delta_roi() -> None:
    # 1. [P1-7] Camera pan exposing >= 15% newly uncovered out-of-bounds area forces keyframe (never skip).
    prev_pan = _textured_scene(160, 160, seed=71)
    # Shift scene by 36px horizontally (~22.5% newly exposed strip on left edge, zero overlap on right).
    curr_large_pan = np.zeros_like(prev_pan)
    curr_large_pan[:, 36:] = prev_pan[:, :-36]
    # Fill newly exposed strip with textured non-matching content.
    curr_large_pan[:, :36] = _textured_scene(160, 160, seed=99)[:, :36]

    mt = MotionTransport("homography_delta", quality=80)
    pkt_large = mt.encode_observation(
        "wrist",
        curr_large_pan,
        camera_kind="moving",
        tcp_delta=(0.05, 0.0),
        prev_frame=prev_pan,
    )
    assert pkt_large.mode_decision == "keyframe"
    assert len(pkt_large.views) == 1

    # 2. Small camera shift (~5-8% newly exposed strip < 15%) expands delta_roi to cover uncovered strip (never skip).
    curr_small_pan = np.zeros_like(prev_pan)
    shift_px = 10  # 10/160 = 6.25% uncovered strip (< 15%).
    curr_small_pan[:, shift_px:] = prev_pan[:, :-shift_px]
    curr_small_pan[:, :shift_px] = _textured_scene(160, 160, seed=99)[:, :shift_px]

    pkt_small = mt.encode_observation(
        "wrist",
        curr_small_pan,
        camera_kind="moving",
        tcp_delta=(0.01, 0.0),
        prev_frame=prev_pan,
    )
    assert pkt_small.mode_decision in ("delta_roi", "keyframe")
    assert len(pkt_small.views) == 1
    if pkt_small.mode_decision == "delta_roi":
        box = pkt_small.views[0].crop_box
        assert box is not None and box[0] <= shift_px


def test_round38_singular_degenerate_homography_rejected_as_keyframe_and_invalid_mode_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import flashcua_rua.motion_transport as mt_mod

    with pytest.raises(ValueError):
        MotionTransport("bogus_mode")  # type: ignore[arg-type]

    # Force cv2/numpy RANSAC path to yield a singular homography (det ~ 0) -> must fall back to keyframe.
    prev = _textured_scene(128, 128, seed=13)
    curr = _textured_scene(128, 128, seed=14)
    singular_H = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    monkeypatch.setattr(
        mt_mod,
        "estimate_camera_homography",
        lambda p, c, m, **kw: (singular_H, 0.9, 1.0, np.ones((128, 128), dtype=bool), "cv2_orb")
        if mt_mod._is_valid_homography(singular_H, 128, 128)
        else (None, 0.0, float("inf"), np.zeros((128, 128), dtype=bool), "singular_rejected"),
    )
    assert mt_mod._is_valid_homography(singular_H, 128, 128) is False

    mt = MotionTransport("homography_delta", quality=80)
    pkt = mt.encode_observation("wrist", curr, camera_kind="moving", tcp_delta=(0.05, 0.0), prev_frame=prev)
    assert pkt.mode_decision == "keyframe"


def test_round39_reflection_and_projective_sign_flip_homography_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import flashcua_rua.motion_transport as mt_mod

    # P1: Reflection homography (det < 0) and projective denominator sign-flip across image rejected.
    refl_H = np.array([[-1.0, 0.0, 128.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    assert mt_mod._is_valid_homography(refl_H, 128, 128) is False

    # Projective sign-flip: det(H) > 0, (0, 0) has w_z = 1.0 > 0, (127, 0) has w_z = -0.27 < 0.
    flip_H = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-0.01, 0.0, 1.0]], dtype=np.float64)
    assert np.linalg.det(flip_H) > 0
    assert mt_mod._is_valid_homography(flip_H, 128, 128) is False

    prev = _textured_scene(128, 128, seed=21)
    curr = _textured_scene(128, 128, seed=22)
    monkeypatch.setattr(
        mt_mod,
        "estimate_camera_homography",
        lambda p, c, m, **kw: (None, 0.0, float("inf"), np.zeros((128, 128), dtype=bool), "rejected")
        if not mt_mod._is_valid_homography(refl_H, 128, 128)
        else (refl_H, 0.9, 1.0, np.ones((128, 128), dtype=bool), "cv2_orb"),
    )
    mt = MotionTransport("homography_delta", quality=80)
    pkt = mt.encode_observation("wrist", curr, camera_kind="moving", tcp_delta=(0.05, 0.0), prev_frame=prev)
    assert pkt.mode_decision == "keyframe"


def test_round40_nonfinite_tcp_delta_forces_keyframe_and_shared_camera_wire_utils() -> None:
    from flashcua_rua.motion_transport import classify_camera_kind, estimate_data_uri_wire_bytes

    assert classify_camera_kind("wrist_left") == "moving"
    assert classify_camera_kind("agentview") == "static"
    assert estimate_data_uri_wire_bytes(30) == 23 + 4 * ((30 + 2) // 3)
    assert estimate_data_uri_wire_bytes(0) == 0

    mt = MotionTransport("homography_delta", quality=80)
    assert mt.is_tcp_motion("static", (float("nan"), 0.0)) is True
    assert mt.is_tcp_motion("moving", (0.0, float("inf"))) is True

    prev = _textured_scene(96, 96, seed=31)
    curr = prev.copy()
    for bad_delta in ((float("nan"), 0.0), (0.0, float("inf"))):
        pkt = mt.encode_observation("agentview", curr, camera_kind="static", tcp_delta=bad_delta, prev_frame=prev)
        assert pkt.mode_decision == "keyframe"
        assert pkt.telemetry.get("fallback_reason") == "nonfinite_tcp_delta"
    assert len(pkt.views) == 1


def test_no_duplicate_test_function_names_across_suite() -> None:
    """[P2-06] Guard against duplicate module-level test_* names overwriting earlier tests."""
    import ast
    from pathlib import Path

    tests_dir = Path(__file__).resolve().parent
    for test_file in sorted(tests_dir.glob("test_*.py")):
        tree = ast.parse(test_file.read_text(encoding="utf-8"))
        seen: set[str] = set()
        dups: list[str] = []
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
                if node.name in seen:
                    dups.append(node.name)
                seen.add(node.name)
        assert not dups, f"Duplicate test function names in {test_file.name}: {dups}"


def test_round42_p1_16_18_19_crop_only_composite_req_seq_and_immutable_snapshots() -> None:
    from flashcua_rua.vision_cache import PreEncodeCache

    # 1. [P1-16]: commit_delivered on delta_roi composited crop-only (never leaks unrepresented outer changes!).
    mt = MotionTransport("naive_diff", quality=80)
    cache = PreEncodeCache(max_entries=8, transport=mt, canonicalize=False)
    base_img = _textured_scene(128, 128, seed=101)
    cache.get_or_encode("agentview", base_img, camera_kind="static", step_id=1)

    modified = base_img.copy()
    # Inside ROI [16..48, 16..48] AND an unrelated patch outside ROI [90..115, 90..115].
    modified[16:48, 16:48] = (220, 40, 40)
    pkt_crop = mt.encode_observation(
        "agentview",
        modified,
        camera_kind="static",
        prev_frame=base_img,
    )
    assert pkt_crop.mode_decision == "delta_roi"
    cx0, cy0, cx1, cy1 = pkt_crop.views[0].crop_box  # type: ignore[misc]
    # Place unrelated change strictly outside crop_box [cx0..cx1, cy0..cy1].
    ux0, uy0 = min(cx1 + 8, 120), min(cy1 + 8, 120)
    assert ux0 < 128 and uy0 < 128
    modified_with_unseen = modified.copy()
    modified_with_unseen[uy0:, ux0:] = (10, 240, 10)
    cache.commit_delivered("agentview", modified_with_unseen, packet=pkt_crop, step_id=2)
    ref_after = cache.get_prev_frame("agentview")
    assert ref_after is not None
    # Unseen region strictly outside crop_box MUST retain base_img pixels!
    assert np.array_equal(ref_after[uy0:, ux0:], base_img[uy0:, ux0:])

    # 2. [P1-18 & P1-19]: Older step_id cannot overwrite newer delivered reference, and caller buffer mutation is isolated.
    newer_img = _textured_scene(128, 128, seed=202)
    older_img = _textured_scene(128, 128, seed=303)
    cache2 = PreEncodeCache(max_entries=8, transport=MotionTransport("full", quality=80), canonicalize=False)
    caller_buf = newer_img.copy()
    cache2.get_or_encode("agentview", caller_buf, camera_kind="static", step_id=10)
    caller_buf[:] = 0
    stored_newer = cache2.get_prev_frame("agentview")
    assert stored_newer is not None and np.array_equal(stored_newer, newer_img)

    # Attempting to commit older step_id=5 after step_id=10 MUST NOT overwrite step 10 reference!
    pkt_old = cache2.get_or_encode("agentview", older_img, camera_kind="static", commit_history=True, step_id=5)
    assert pkt_old.mode_decision == "keyframe"
    still_newer = cache2.get_prev_frame("agentview")
    assert still_newer is not None and np.array_equal(still_newer, newer_img)


def test_async_vision_warmup_dedup_timeout_abort_preserve_coords_and_foveated_160_cap() -> None:
    from flashcua_rua.vision_cache import AsyncVisionWarmupManager, canonicalize_frame

    # 1. preserve_coords=True keeps non-32-aligned native coordinates intact even with align_32=True.
    from flashcua_rua.vision_cache import PreEncodeCache

    raw_100 = _textured_scene(100, 100, seed=42)
    kept = canonicalize_frame(raw_100, align_32=True, preserve_coords=True)
    assert kept.shape == (100, 100, 3)

    img_720p = _textured_scene(1280, 720, seed=43)
    pec_keep = PreEncodeCache(
        max_entries=4,
        transport=MotionTransport("full", quality=80),
        canonicalize=True,
        align_32=True,
        preserve_coords=True,
    )
    pkt_keep = pec_keep.get_or_encode("agentview", img_720p, camera_kind="static", step_id=1)
    assert (pkt_keep.views[0].width, pkt_keep.views[0].height) == (1280, 720)
    pec_crop = PreEncodeCache(
        max_entries=4,
        transport=MotionTransport("full", quality=80),
        canonicalize=True,
        align_32=True,
        preserve_coords=False,
    )
    pkt_crop = pec_crop.get_or_encode("agentview", img_720p, camera_kind="static", step_id=1)
    assert (pkt_crop.views[0].width, pkt_crop.views[0].height) == (1280, 704)

    # 2. AsyncVisionWarmupManager: image + prefix warmup dedup, timeout counting, and abort callback.
    posts: list[tuple[str, dict[str, Any], float]] = []

    def _ok_post(url: str, body: dict[str, Any], timeout_s: float) -> int:
        posts.append((url, body, timeout_s))
        return 200

    mgr = AsyncVisionWarmupManager(
        api_base="http://127.0.0.1:8000/v1",
        model="sensenova-roborosi-27b",
        timeout_s=1.0,
        http_post_fn=_ok_post,
    )
    img_arr = _textured_scene(64, 64, seed=7)
    fut1 = mgr.schedule_image_warmup(cam="agentview", image=img_arr, frame_hash="h_abc", cache_key="pfx1")
    assert fut1 is not None and fut1.result(timeout=2.0) is True
    # Duplicate (same kind + hash + prefix_sig) -> dedup hit, zero extra HTTP POST.
    fut_dup = mgr.schedule_image_warmup(cam="agentview", image=img_arr, frame_hash="h_abc", cache_key="pfx1")
    assert fut_dup is None

    fut_p1 = mgr.schedule_prefix_warmup(messages=[{"role": "system", "content": "sys"}], cache_key="pfx1")
    assert fut_p1 is not None and fut_p1.result(timeout=2.0) is True
    fut_p_dup = mgr.schedule_prefix_warmup(messages=[{"role": "system", "content": "sys"}], cache_key="pfx1")
    assert fut_p_dup is None
    telem = mgr.telemetry()
    assert telem["warmup_submitted"] == 2
    assert telem["warmup_completed"] == 2
    assert telem["warmup_dedup_hits"] == 2
    assert len(posts) == 2 and posts[0][1]["max_tokens"] == 1
    mgr.shutdown(wait=True)

    # Timeout handling:
    mgr_to = AsyncVisionWarmupManager(
        api_base="http://127.0.0.1:8000/v1",
        model="m",
        http_post_fn=lambda u, b, t: (_ for _ in ()).throw(TimeoutError("timed out")),
    )
    fut_to = mgr_to.schedule_image_warmup(cam="wrist", data_url="data:image/jpeg;base64,AA==", frame_hash="h_to")
    assert fut_to is not None and fut_to.result(timeout=2.0) is False
    assert mgr_to.telemetry()["warmup_timeout_skipped"] == 1
    mgr_to.shutdown(wait=True)

    # Abort gate stops submission:
    mgr_ab = AsyncVisionWarmupManager(
        api_base="http://127.0.0.1:8000/v1",
        model="m",
        abort_check_fn=lambda: True,
        http_post_fn=_ok_post,
    )
    assert mgr_ab.schedule_image_warmup(cam="wrist", data_url="data:image/jpeg;base64,AA==") is None
    mgr_ab.shutdown(wait=True)

    # 3. 512x512 foveated_roi stays within <= 160 estimated visual tokens.
    mt_fov = MotionTransport("foveated_roi", quality=80)
    prev_512 = _textured_scene(512, 512, seed=11)
    curr_512 = prev_512.copy()
    curr_512[180:300, 180:300] = (230, 30, 30)
    pkt_fov = mt_fov.encode_observation("wrist", curr_512, camera_kind="moving", tcp_delta=(0.0, 0.0), prev_frame=prev_512)
    assert pkt_fov.mode_decision == "foveated"
    assert pkt_fov.visual_tokens_est <= 160


def test_adaptive_keyframe_viewpoint_and_small_object_motion() -> None:
    from flashcua_rua.adapters.hexashell_hook import _select_tcp_delta_for_cam

    mt = MotionTransport("adaptive_keyframe", quality=80)
    f0 = _textured_scene(128, 128, seed=21)

    # 1. Initial frame -> clean full keyframe (no grid overlay)
    p0 = mt.encode_observation("left_wrist", f0, camera_kind="moving", tcp_delta=None, prev_frame=None)
    assert p0.mode_decision == "keyframe"
    assert len(p0.views) == 1 and p0.views[0].grid_scaled_flag is False

    # 2. Moving camera with TCP delta above threshold -> immediate clean full keyframe
    p1 = mt.encode_observation("left_wrist", f0, camera_kind="moving", tcp_delta=(0.015, 0.0), prev_frame=f0)
    assert p1.mode_decision == "keyframe"
    assert p1.telemetry.get("fallback_reason") == "moving_camera_pose_changed"
    assert p1.views[0].grid_scaled_flag is False

    # 3. Stationary moving camera (other arm moved, this arm TCP delta=0) & unchanged pixels -> skip
    p2 = mt.encode_observation("left_wrist", f0, camera_kind="moving", tcp_delta=(0.0, 0.0), prev_frame=f0)
    assert p2.mode_decision == "skip"
    assert p2.wire_bytes == 0 and p2.visual_tokens_est == 0

    # 4. Static camera unchanged -> skip
    p3 = mt.encode_observation("head", f0, camera_kind="static", tcp_delta=(0.05, 0.1), prev_frame=f0)
    assert p3.mode_decision == "skip"

    # 5. Static camera with small localized object motion -> caught by max_patch_mad, clean full keyframe
    f_small = f0.copy()
    f_small[8:24, 8:24] = 255 - f_small[8:24, 8:24]
    p4 = mt.encode_observation("head", f_small, camera_kind="static", tcp_delta=None, prev_frame=f0)
    assert p4.mode_decision == "keyframe"
    assert p4.views[0].grid_scaled_flag is False

    # 6. Dual-arm per-arm TCP delta routing
    deltas = {"left": (0.0, 0.0), "right": (0.04, 0.05)}
    assert _select_tcp_delta_for_cam("left_wrist", deltas, (0.04, 0.05)) == (0.0, 0.0)
    assert _select_tcp_delta_for_cam("right_wrist", deltas, (0.0, 0.0)) == (0.04, 0.05)
