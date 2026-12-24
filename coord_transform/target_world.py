"""Detection（B，規格 §3）+ Pose 緩衝（A，§4）→ TargetWorld（C 的輸出，§5）。

這是 C 對外的主要入口：B 每送來一幀偵測，就呼叫一次 frame_to_target_world()。
"""
import math
from typing import Optional, Tuple

import numpy as np

from .config import CameraConfig
from .messages import SCHEMA_VERSION, DetectionFrame
from .pixel_to_ned import CameraMount, Pose, Status, body_to_ned, pixel_to_ned
from .pose_buffer import PoseBuffer
from .reference_point import DEFAULT_REFERENCE, reference_point
from .uncertainty import ErrorModel, horizontal_sigma_m


def is_plausible_position(ne_m: Tuple[float, float], pose: Pose, mount: CameraMount, cfg: CameraConfig) -> bool:
    """轉換結果是否為有限數值且落在合理範圍（SRS v2.0 FR-022、STP v1.0 TC-C12）。

    輸入：ne_m 目標的 NED 水平座標 (n, e)，單位 m；pose 為同一座標系的無人機位姿（NED m、rad）。
    兩個條件都要成立（邊界值算合理，沒設定的條件不檢查）：
        1. |n|、|e| ≤ arena_half_extent_m（飛行範圍，和 A 的安全層相同）
        2. 與鏡頭的水平距離 ≤ max_horizontal_range_factor × 鏡頭離地高度
    """
    n, e = ne_m
    if not (math.isfinite(n) and math.isfinite(e)):
        return False
    if cfg.arena_half_extent_m is not None and max(abs(n), abs(e)) > cfg.arena_half_extent_m:
        return False
    if cfg.max_horizontal_range_factor is not None:
        r_nb = body_to_ned(pose.roll, pose.pitch, pose.yaw)
        cam = np.array(pose.position_ned_m) + r_nb @ np.array(mount.offset_body_m)
        height = cfg.ground_d_m - float(cam[2])
        if math.hypot(n - cam[0], e - cam[1]) > cfg.max_horizontal_range_factor * height:
            return False
    return True


def frame_to_target_world(
    frame,
    poses: PoseBuffer,
    cfg: CameraConfig,
    err: Optional[ErrorModel] = None,
    *,
    reference: str = DEFAULT_REFERENCE,
    pose_time_ns: Optional[int] = None,
) -> dict:
    """把一幀偵測轉成規格 §5 的 TargetWorld dict（可直接 json.dumps）。

    frame：DetectionFrame 或規格 §3 的 dict。
    err：誤差模型；None 時 uncertainty_m 一律為 null。
    reference：bbox 參考點方法，見 reference_point.py。預設照規格 §2.4（v0.2.2）用中心 + 半高平面。
    pose_time_ns：查姿態用的時間；None = 影像時間戳。影像與姿態時鐘有固定偏移時由 pipeline 傳入校正後的時間，
        輸出的 timestamp_ns 仍是原本的影像時間戳（規格 §5）。
    影像解析度與 camera.yaml 不符時直接報錯：內參是依解析度算的，對不上代表設定錯了，硬算只會得到錯的座標。
    """
    f = frame if isinstance(frame, DetectionFrame) else DetectionFrame.model_validate(frame)
    intr = cfg.intrinsics
    if (f.image_width, f.image_height) != (intr.width, intr.height):
        raise ValueError(
            f"影像解析度 {f.image_width}x{f.image_height} 與 camera.yaml 的 {intr.width}x{intr.height} 不符"
            "（確認 B 的 bbox 是原始影像座標、未縮放；或更新 camera.yaml）"
        )

    ip = poses.at(f.timestamp_ns if pose_time_ns is None else pose_time_ns)
    mount = cfg.mount
    if ip is not None and ip.gimbal_rad is not None:
        mount = CameraMount(pitch_rad=ip.gimbal_rad[0], yaw_rad=ip.gimbal_rad[1], offset_body_m=cfg.mount.offset_body_m)

    targets = []
    for det in f.detections:
        b = det.bbox
        u, v, plane = reference_point((b.x1, b.y1, b.x2, b.y2), det.cls, reference, ground_d_m=cfg.ground_d_m)
        hit = pixel_to_ned(u, v, intr, mount, ip.pose if ip else None, ground_d_m=plane, max_range_m=cfg.max_range_m)
        status = hit.status
        if status == Status.OK and not is_plausible_position(hit.position_ned_m[:2], ip.pose, mount, cfg):
            status = Status.OUT_OF_RANGE  # 算得出來但不合理：照規格 §5 不輸出座標
        ok = status == Status.OK
        sigma = None
        if ok and err is not None:
            sigma = horizontal_sigma_m(u, v, intr, mount, ip.pose, err, ground_d_m=plane)
        position = None
        if ok:  # 半高平面求交後，垂直投影回地面：輸出的 d 永遠是接地平面
            position = {"n": hit.position_ned_m[0], "e": hit.position_ned_m[1], "d": cfg.ground_d_m}
        targets.append(
            {
                "track_id": det.track_id,
                "class": det.cls,
                "status": status.value,
                "position_ned_m": position,
                "uncertainty_m": None if sigma is None else round(sigma, 3),
            }
        )

    return {"schema_version": SCHEMA_VERSION, "frame_id": f.frame_id, "timestamp_ns": f.timestamp_ns, "targets": targets}
