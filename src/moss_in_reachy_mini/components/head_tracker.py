import asyncio
import logging
import time

import numpy as np
from ghoshell_common.contracts import LoggerItf
from reachy_mini import ReachyMini
from reachy_mini.utils import create_head_pose
from reachy_mini.utils.interpolation import linear_pose_interpolation
from scipy.spatial.transform import Rotation as R

from framework.vision.models import Perception, get_position_by_track_name
from framework.vision.perceiver import FacePerceiver


class HeadTracker:
    """视觉伺服。从 FacePerceiver 读取感知结果，驱动电机追踪人脸。"""

    def __init__(self, mini: ReachyMini, perceiver: FacePerceiver, logger: LoggerItf = None):
        self._mini = mini
        self._perceiver = perceiver
        self.logger = logger or logging.getLogger("HeadTracker")

        self._track_name = ""
        self._last_face_seen_at: float = 0.0
        self._interpolation_start_pose: np.ndarray | None = None
        self._face_lost_delay = 2.0        # 人脸丢失等待时间
        self._interpolation_duration = 1.0  # 插值回 neutral 的时长
        self._clear_target_threshold = 10.0 # 总丢失时长后清 target

        self._track_lost_suppressed = asyncio.Event()

        self.loop_interval = 0.02  # 50fps
        self.min_movement_threshold = 0.05
        self._smooth_filter = SmoothFilter(alpha_pos=0.2, alpha_rot=0.25, dt=self.loop_interval)

    def suppress_track_lost(self):
        """Suppress track_lost alerts (e.g. during agent responding)."""
        self._track_lost_suppressed.set()

    def resume_track_lost(self):
        """Resume track_lost alerts and reset timer."""
        self._track_lost_suppressed.clear()

    def set_target_track_name(self, track_name: str):
        if track_name and (not track_name.isalpha() or track_name == "unknown"):
            return
        self._track_name = track_name
        if track_name:
            self._last_face_seen_at = time.monotonic()

    @property
    def track_name(self) -> str:
        return self._track_name

    async def start(self):
        self._perceiver.start()

    async def run(self):
        while True:
            await asyncio.sleep(self.loop_interval)

            perception = self._perceiver.get_latest()
            if perception is None or perception.image is None:
                continue

            if not self._track_name:
                continue

            # 查找目标人脸
            position = get_position_by_track_name(perception.positions, self._track_name)

            if position:
                # ---- 追踪中：人脸在画面中 ----
                self._last_face_seen_at = time.monotonic()
                was_interpolating = self._interpolation_start_pose is not None
                self._interpolation_start_pose = None

                if was_interpolating or self._smooth_filter.pos is None:
                    self._seed_smooth_filter()

                offsets = self._compute_look_at_offsets(position, perception.image.shape)
                self._apply_offsets(offsets)
            else:
                # ---- 人脸丢失 ----
                time_since_seen = time.monotonic() - self._last_face_seen_at

                # 10s 总丢失 → 清 target → 停止追踪
                if time_since_seen >= self._clear_target_threshold:
                    if self._track_lost_suppressed.is_set():
                        continue
                    self.logger.info("Track lost for > %ds, clearing target", self._clear_target_threshold)
                    self._track_name = ""
                    self._interpolation_start_pose = None
                    return

                # 2s 内保持当前偏移（不做动作）
                if time_since_seen < self._face_lost_delay:
                    continue

                # 2s-3s: 插值回 neutral
                if not self._interpolation_start_pose:
                    current_head_pose = self._mini.get_current_head_pose()
                    self._interpolation_start_pose = current_head_pose.copy()

                t = min(1.0, (time_since_seen - self._face_lost_delay) / self._interpolation_duration)
                neutral_pose = np.eye(4, dtype=np.float32)
                interpolated = linear_pose_interpolation(self._interpolation_start_pose, neutral_pose, t)

                translation = interpolated[:3, 3]
                rotation_euler = R.from_matrix(interpolated[:3, :3]).as_euler("xyz", degrees=False)

                offsets = [
                    translation[0], translation[1], translation[2],
                    rotation_euler[0], rotation_euler[1], rotation_euler[2],
                ]
                self._apply_offsets(offsets)

    def _compute_look_at_offsets(self, position, frame_shape) -> list[float]:
        """计算 look_at 偏移量（*0.6 缩放）。"""
        h, w = frame_shape[:2]
        eye_center_norm = (position.center + 1) / 2
        eye_center_pixels = [eye_center_norm[0] * w, eye_center_norm[1] * h]

        target_pose = self._mini.look_at_image(
            eye_center_pixels[0],
            eye_center_pixels[1],
            duration=0.0,
            perform_movement=False,
        )

        translation = target_pose[:3, 3] * 0.6
        rotation = R.from_matrix(target_pose[:3, :3]).as_euler("xyz", degrees=False) * 0.6

        return [
            translation[0], translation[1], translation[2],
            rotation[0], rotation[1], rotation[2],
        ]

    def _seed_smooth_filter(self):
        current_pose = self._mini.get_current_head_pose()
        current_pos = current_pose[:3, 3]
        current_rot = R.from_matrix(current_pose[:3, :3]).as_euler("xyz", degrees=False)
        self._smooth_filter.reset(current_pos, current_rot)

    def _apply_offsets(self, offsets: list[float]):
        """应用偏移量到电机控制。"""
        target_pos = np.array(offsets[:3], dtype=float)
        target_rot = np.array(offsets[3:], dtype=float)

        target_pose = create_head_pose(
            x=target_pos[0], y=target_pos[1], z=target_pos[2],
            roll=target_rot[0], pitch=target_rot[1], yaw=target_rot[2],
            degrees=False, mm=False,
        )

        current_head_pose = self._mini.get_current_head_pose()
        movement_magnitude = np.linalg.norm(current_head_pose - target_pose)
        if movement_magnitude < self.min_movement_threshold:
            return

        smoothed_pos, smoothed_rot = self._smooth_filter.update(target_pos, target_rot)

        smoothed_pose = create_head_pose(
            x=smoothed_pos[0], y=smoothed_pos[1], z=smoothed_pos[2],
            roll=smoothed_rot[0], pitch=smoothed_rot[1], yaw=smoothed_rot[2],
            degrees=False, mm=False,
        )

        self._mini.set_target(head=smoothed_pose)


class SmoothFilter:
    def __init__(self, alpha_pos, alpha_rot, dt):
        self.alpha_pos = alpha_pos
        self.alpha_rot = alpha_rot
        self.dt = dt
        self.pos = None
        self.rot = None
        self.pos_vel = np.zeros(3)
        self.rot_vel = np.zeros(3)

    def reset(self, pos, rot):
        self.pos = np.array(pos, dtype=float).copy()
        self.rot = np.array(rot, dtype=float).copy()
        self.pos_vel = np.zeros(3)
        self.rot_vel = np.zeros(3)

    def update(self, target_pos, target_rot):
        if self.pos is None:
            self.pos = target_pos.copy()
            self.rot = target_rot.copy()
            return self.pos, self.rot

        pos_error = target_pos - self.pos
        rot_error = self._angle_diff(target_rot, self.rot)

        self.pos_vel = (1 - self.alpha_pos) * self.pos_vel + self.alpha_pos * (pos_error / self.dt)
        self.rot_vel = (1 - self.alpha_rot) * self.rot_vel + self.alpha_rot * (rot_error / self.dt)

        pred_pos = self.pos + self.pos_vel * self.dt
        pred_rot = self.rot + self.rot_vel * self.dt

        self.pos = (1 - self.alpha_pos) * pred_pos + self.alpha_pos * target_pos
        self.rot = (1 - self.alpha_rot) * pred_rot + self.alpha_rot * target_rot
        self.rot = self._normalize_angles(self.rot)

        return self.pos, self.rot

    def _angle_diff(self, target, current):
        diff = target - current
        diff = (diff + np.pi) % (2 * np.pi) - np.pi
        return diff

    def _normalize_angles(self, angles):
        return (angles + np.pi) % (2 * np.pi) - np.pi
