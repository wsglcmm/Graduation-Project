"""無效座標過濾（STP v1.0 TC-C12、SRS v2.0 FR-022）：不合理的輸入或結果，一律不輸出座標。

用專案實際的 config/camera.yaml，所以設定檔被改掉（例如拿掉範圍上限）時這裡也會失敗。
"""
import dataclasses
import math
from pathlib import Path

import pytest
from pydantic import ValidationError

from coord_transform import PoseBuffer, frame_to_target_world, ned_to_pixel
from coord_transform.config import load_camera_config
from coord_transform.pixel_to_ned import Pose
from coord_transform.reference_point import CLASS_HEIGHT_M
from coord_transform.target_world import is_plausible_position

CFG = load_camera_config(Path(__file__).resolve().parents[1] / "config" / "camera.yaml")
MS = 1_000_000
H = 30.0
LENS_H = H + 0.10  # 鏡頭在模型原點上方 0.10 m


def pose_msg(t_ns, n=0.0, e=0.0, d=-H, roll=0.0, pitch=0.0):
    return {"timestamp_ns": t_ns, "position_ned_m": {"n": n, "e": e, "d": d},
            "attitude_rad": {"roll": roll, "pitch": pitch, "yaw": 0.0}, "altitude_agl_m": max(-d, 0.0)}


def convert(u=640.0, v=480.0, cfg=CFG, **pose):
    buf = PoseBuffer()
    buf.add(pose_msg(0, **pose))
    buf.add(pose_msg(10 * MS, **pose))
    det = {"track_id": 7, "class": "car", "confidence": 0.9, "bbox": {"x1": u - 20, "y1": v - 10, "x2": u + 20, "y2": v + 10}}
    frame = {"schema_version": "0.1.0", "frame_id": 1, "timestamp_ns": 5 * MS, "image_width": 1280, "image_height": 960,
             "detections": [det]}
    return frame_to_target_world(frame, buf, cfg)["targets"][0]


def convert_point(tn, te, **pose):
    """目標的真實接地點 (tn, te) 投影成 bbox 中心，再走完整轉換流程。"""
    p = Pose(n=pose.get("n", 0.0), e=pose.get("e", 0.0), d=-H, roll=0.0, pitch=pose.get("pitch", 0.0), yaw=0.0)
    u, v = ned_to_pixel((tn, te, -CLASS_HEIGHT_M["car"] / 2), CFG.intrinsics, CFG.mount, p)
    return convert(u, v, **pose)


def assert_no_position(target, status):
    assert target["status"] == status
    assert target["position_ned_m"] is None and target["uncertainty_m"] is None


def test_project_config_has_srs_limits():
    assert (CFG.arena_half_extent_m, CFG.max_horizontal_range_factor) == (80.0, 2.0)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_non_finite_altitude_rejected(bad):
    with pytest.raises((ValidationError, ValueError)):
        PoseBuffer().add(pose_msg(0, d=bad))


@pytest.mark.parametrize("attitude", [{"pitch": math.radians(90)}, {"roll": math.radians(180)}])
def test_ray_not_hitting_ground(attitude):
    assert_no_position(convert(v=470.0, **attitude), "above_horizon")


@pytest.mark.parametrize("n, e, ok", [(79.9, 0, True), (80.1, 0, False), (-80.1, 0, False), (0, 79.9, True), (0, 80.1, False), (0, -80.1, False)])
def test_arena_boundary(n, e, ok):
    """無人機停在 75% 處往外看，只有飛行範圍 ±80 m 這個條件會起作用。"""
    t = convert_point(n, e, n=0.75 * n, e=0.75 * e)
    if ok:
        assert t["status"] == "ok" and t["position_ned_m"]["n"] == pytest.approx(n, abs=1e-6)
    else:
        assert_no_position(t, "out_of_range")


@pytest.mark.parametrize("factor, ok", [(1.48, True), (1.99, True), (2.01, False), (2.5, False)])
def test_horizontal_range_vs_lens_height(factor, ok):
    """相機前傾時才看得到遠處：水平距離超過 2 × 鏡頭離地高度就不可信。"""
    pitch = 0.6
    lens_n = -0.10 * math.sin(pitch)  # 機體前傾時鏡頭的水平位移
    lens_h = H + 0.10 * math.cos(pitch)
    t = convert_point(lens_n + factor * lens_h, 0.0, pitch=pitch)
    if ok:
        assert t["status"] == "ok"
    else:
        assert_no_position(t, "out_of_range")


def test_exact_limits_are_accepted_and_non_finite_rejected():
    pose = Pose(n=60.0, e=0.0, d=-H, roll=0.0, pitch=0.0, yaw=0.0)
    assert is_plausible_position((80.0, 0.0), pose, CFG.mount, CFG)
    origin = Pose(n=0.0, e=0.0, d=-H, roll=0.0, pitch=0.0, yaw=0.0)
    assert is_plausible_position((2.0 * LENS_H, 0.0), origin, CFG.mount, CFG)
    for bad in (math.nan, math.inf):
        assert not is_plausible_position((bad, 0.0), origin, CFG.mount, CFG)


def test_limits_are_optional():
    free = dataclasses.replace(CFG, arena_half_extent_m=None, max_horizontal_range_factor=None)
    assert convert(cfg=free, n=200.0)["status"] == "ok"


@pytest.mark.parametrize("value", ["0", "-1", ".nan", ".inf"])
def test_bad_limit_in_config_rejected(tmp_path, value):
    f = tmp_path / "c.yaml"
    f.write_text("image: {width: 640, height: 480}\nintrinsics: {source: hfov, hfov_deg: 90}\nmount: {pitch_deg: -90}\n"
                 f"ground: {{arena_half_extent_m: {value}}}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="arena_half_extent_m"):
        load_camera_config(f)
