import asyncio
import logging
import time

import numpy as np
from ghoshell_common.contracts import LoggerItf
from reachy_mini import ReachyMini
from reachy_mini.utils import create_head_pose
from reachy_mini.utils.interpolation import linear_pose_interpolation
from scipy.spatial.transform import Rotation as R

from framework.vision.models import (
    Perception,
    get_position_by_person_id,
    get_position_by_track_id,
)
from framework.vision.perceiver import Perceiver


class HeadTracker:
    """视觉伺服。从 Perceiver 读取感知结果，驱动电机追踪人脸。"""

    def __init__(self, mini: ReachyMini, perceiver: Perceiver, logger: LoggerItf = None):
        self._mini = mini
        self._perceiver = perceiver
        self.logger = logger or logging.getLogger("HeadTracker")

        self._track_id = ""  # 稳定视觉 track_id（visual-track-foundation）
        self._target_person_id: str | None = None  # 目标身份键：track_id 失配时据此重锁
        self._last_face_seen_at: float = 0.0
        self._interpolation_start_pose: np.ndarray | None = None
        self._face_lost_delay = 2.0        # 人脸丢失等待时间
        self._interpolation_duration = 1.0  # 插值回 neutral 的时长
        self._clear_target_threshold = 10.0 # 总丢失时长后清 target

        self._track_lost_suppressed = asyncio.Event()

        self.loop_interval = 0.02  # 50fps
        self.min_movement_threshold = 0.08  # ~4.6°，低于此不发送电机指令
        self._target_deadband = 0.015       # ~0.86°，target 变化死区，抑制检测抖动
        self._smooth_filter = SmoothFilter(alpha_pos=0.5, alpha_rot=0.3)
        self._look_at_scale = 0.6  # look_at 旋转缩放因子

        self._last_perception_version = -1
        self._tracking_lost = True  # 初始状态视为未找到人脸
        self._reference_pos: np.ndarray | None = None  # 追踪启动时锁定的颈部参考位置
        self._active_target_rot: np.ndarray | None = None  # 当前追踪的旋转目标（版本门控更新，50fps 消费）

    def suppress_track_lost(self):
        """Suppress track_lost alerts (e.g. during agent responding)."""
        self._track_lost_suppressed.set()

    def resume_track_lost(self):
        """Resume track_lost alerts and reset timer."""
        self._track_lost_suppressed.clear()

    def set_target_track_id(self, track_id: str, person_id: str | None = None):
        """按稳定 track_id 设置追踪目标。track_id 可为陌生 track。空串清除目标。

        person_id 为已知人的身份键（陌生人传 None）：多人交叉/遮挡/打断重入会让
        FaceTracker 重建 track_id 导致旧 track_id 失配，此时据 person_id 在当前帧
        重新解析 live track_id 自动重锁，避免误判为丢失。"""
        if not track_id:
            self._track_id = ""
            self._target_person_id = None
            return
        self._track_id = track_id
        self._target_person_id = person_id
        self._last_face_seen_at = time.monotonic()

    @property
    def track_id(self) -> str:
        return self._track_id

    async def start(self):
        self._perceiver.start()

    async def run(self):
        loop_count = 0
        while True:
            await asyncio.sleep(self.loop_interval)
            loop_count += 1

            perception = self._perceiver.get_latest()
            if perception is None or perception.image is None:
                if loop_count % 50 == 0:
                    self.logger.info("loop #%d: perception is None or no image", loop_count)
                continue

            if not self._track_id:
                if loop_count % 50 == 0:
                    self.logger.info("loop #%d: no track_id", loop_count)
                continue

            # 版本门控：只在感知帧变化时更新目标（~8fps），避免重复计算
            new_perception = perception.version != self._last_perception_version
            if new_perception:
                self._last_perception_version = perception.version

                position = get_position_by_track_id(perception.positions, self._track_id)

                # track_id 失配（多人交叉/遮挡/打断重入致 FaceTracker 重建了 track）→
                # 用身份键在当前帧重新解析 live track_id，命中即重锁，避免误判丢失。
                if position is None and self._target_person_id:
                    position = get_position_by_person_id(
                        perception.positions, self._target_person_id)
                    if position is not None and position.track_id:
                        self.logger.info(
                            "loop #%d: track_id %s lost, reacquired by person_id=%s → %s",
                            loop_count, self._track_id, self._target_person_id,
                            position.track_id)
                        self._track_id = position.track_id

                if loop_count == 1 or loop_count % 25 == 0:
                    self.logger.info(
                        "loop #%d: track_id=%s, perception_version=%d, "
                        "n_positions=%d, position_found=%s, recognized=%s",
                        loop_count, self._track_id, perception.version,
                        len(perception.positions), position is not None,
                        [p.display_label for p in perception.positions if p.is_strong_identity])

                if position:
                    # ---- 人脸在画面中：更新追踪目标 ----
                    self._tracking_lost = False
                    self._last_face_seen_at = time.monotonic()
                    was_interpolating = self._interpolation_start_pose is not None
                    self._interpolation_start_pose = None

                    if was_interpolating or self._smooth_filter.rot is None:
                        self._seed_smooth_filter()

                    offsets = self._compute_look_at_offsets(position, perception.image.shape)
                    new_target_rot = np.array(offsets[3:], dtype=float)

                    # Target 死区：新目标与当前活跃目标差距小于阈值则忽略（抑制检测抖动）
                    if self._active_target_rot is None:
                        self._active_target_rot = new_target_rot
                    else:
                        diff = np.linalg.norm(
                            SmoothFilter._angle_diff(new_target_rot, self._active_target_rot))
                        if diff >= self._target_deadband:
                            self._active_target_rot = new_target_rot

                    if loop_count <= 3:
                        self.logger.info("loop #%d: offsets=%s, center=%s",
                                         loop_count, [round(o, 4) for o in offsets],
                                         [round(c, 4) for c in position.center.tolist()])
                else:
                    self._tracking_lost = True
                    self._active_target_rot = None

            # ---- 追踪中：每轮迭代应用滤波器（50fps 平滑收敛） ----
            if not self._tracking_lost and self._active_target_rot is not None:
                self._apply_offsets_from_target()
                continue

            # ---- 人脸丢失时插值回 neutral（每轮都执行以保证动画平滑） ----
            if not self._tracking_lost:
                continue

            if self._last_face_seen_at == 0.0:
                continue  # 尚未首次看到人脸，不启动丢失逻辑

            time_since_seen = time.monotonic() - self._last_face_seen_at

            if loop_count % 25 == 0:
                self.logger.info("loop #%d: face LOST, time_since_seen=%.1fs",
                                 loop_count, time_since_seen)

            # 10s 总丢失 → 清 target → 停止追踪
            if time_since_seen >= self._clear_target_threshold:
                if self._track_lost_suppressed.is_set():
                    continue
                self.logger.info("Track lost for > %ds, clearing target", self._clear_target_threshold)
                self._track_id = ""
                self._interpolation_start_pose = None
                self._tracking_lost = True
                self._active_target_rot = None
                return

            # 2s 内保持当前偏移（不做动作）
            if time_since_seen < self._face_lost_delay:
                continue

            # 2s-3s: 插值回 neutral
            if self._interpolation_start_pose is None:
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
            self._apply_offsets_interpolated(offsets)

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

        translation = target_pose[:3, 3] * self._look_at_scale
        rotation = R.from_matrix(target_pose[:3, :3]).as_euler("xyz", degrees=False) * self._look_at_scale

        return [
            translation[0], translation[1], translation[2],
            rotation[0], rotation[1], rotation[2],
        ]

    def _seed_smooth_filter(self):
        """用当前头部姿态初始化滤波器，同时锁定颈部参考位置。"""
        current_pose = self._mini.get_current_head_pose()
        current_pos = current_pose[:3, 3]
        current_rot = R.from_matrix(current_pose[:3, :3]).as_euler("xyz", degrees=False)
        self._smooth_filter.reset(current_pos, current_rot)
        self._reference_pos = current_pos.copy()  # 锁定参考位置，防止颈部漂移

    def _apply_offsets_from_target(self):
        """每轮迭代调用（50fps）。用缓存的 _active_target_rot 驱动滤波器平滑收敛。"""
        target_rot = self._active_target_rot

        # 确保参考位置已锁定（首次调用时）
        if self._reference_pos is None:
            self._reference_pos = self._mini.get_current_head_pose()[:3, 3].copy()

        current_head_pose = self._mini.get_current_head_pose()

        target_pose = create_head_pose(
            x=self._reference_pos[0], y=self._reference_pos[1], z=self._reference_pos[2],
            roll=target_rot[0], pitch=target_rot[1], yaw=target_rot[2],
            degrees=False, mm=False,
        )

        movement_magnitude = np.linalg.norm(current_head_pose - target_pose)
        if movement_magnitude < self.min_movement_threshold:
            return

        smoothed_pos, smoothed_rot = self._smooth_filter.update(self._reference_pos, target_rot)

        smoothed_pose = create_head_pose(
            x=smoothed_pos[0], y=smoothed_pos[1], z=smoothed_pos[2],
            roll=smoothed_rot[0], pitch=smoothed_rot[1], yaw=smoothed_rot[2],
            degrees=False, mm=False,
        )

        self._mini.set_target(head=smoothed_pose)

    def _apply_offsets_interpolated(self, offsets: list[float]):
        """插值回 neutral 时直接应用偏移量，不经 SmoothFilter，保证动画精确。"""
        target_rot = np.array(offsets[3:], dtype=float)

        current_head_pose = self._mini.get_current_head_pose()
        ref_pos = self._reference_pos if self._reference_pos is not None else current_head_pose[:3, 3]

        target_pose = create_head_pose(
            x=ref_pos[0], y=ref_pos[1], z=ref_pos[2],
            roll=target_rot[0], pitch=target_rot[1], yaw=target_rot[2],
            degrees=False, mm=False,
        )

        movement_magnitude = np.linalg.norm(current_head_pose - target_pose)
        if movement_magnitude < self.min_movement_threshold:
            return

        self._mini.set_target(head=target_pose)


class NullHeadTracker:
    """视觉关闭时的空头部追踪器:不读感知、不驱动电机,所有控制接口 no-op。

    duck-types ``HeadTracker`` 中被 state/component 调用的接口。"""

    def suppress_track_lost(self) -> None:
        return None

    def resume_track_lost(self) -> None:
        return None

    def set_target_track_id(self, track_id: str, person_id: str | None = None) -> None:
        return None

    @property
    def track_id(self) -> str:
        return ""

    async def start(self) -> None:
        return None

    async def run(self) -> None:
        # head_tracking 模式在无视觉时不会被进入;万一进入则永久挂起,避免空转。
        await asyncio.Future()


class SmoothFilter:
    """一阶指数移动平均滤波器。无速度预测，不 overshoot，适合抑制检测抖动。"""

    def __init__(self, alpha_pos: float, alpha_rot: float):
        self.alpha_pos = alpha_pos
        self.alpha_rot = alpha_rot
        self.pos = None
        self.rot = None

    def reset(self, pos, rot):
        self.pos = np.array(pos, dtype=float).copy()
        self.rot = np.array(rot, dtype=float).copy()

    def update(self, target_pos, target_rot):
        if self.pos is None:
            self.pos = target_pos.copy()
            self.rot = target_rot.copy()
            return self.pos, self.rot

        self.pos = (1 - self.alpha_pos) * self.pos + self.alpha_pos * target_pos
        rot_error = self._angle_diff(target_rot, self.rot)
        self.rot = self.rot + self.alpha_rot * rot_error
        self.rot = self._normalize_angles(self.rot)
        return self.pos, self.rot

    @staticmethod
    def _angle_diff(target, current):
        diff = target - current
        return (diff + np.pi) % (2 * np.pi) - np.pi

    @staticmethod
    def _normalize_angles(angles):
        return (angles + np.pi) % (2 * np.pi) - np.pi
