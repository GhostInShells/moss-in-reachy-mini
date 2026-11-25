import asyncio
import logging
import time

import numpy as np
from ghoshell_common.contracts import LoggerItf
from reachy_mini import ReachyMini
from reachy_mini.utils import create_head_pose
from reachy_mini.utils.interpolation import linear_pose_interpolation
from scipy.spatial.transform import Rotation as R

from reachy_node.vision.models import (
    Perception,
    get_position_by_person_id,
    get_position_by_face_id,
)
from reachy_node.vision.perceiver import Perceiver


class HeadTracker:
    """Visual servoing. Reads perception results from Perceiver and drives the motors to track faces."""

    #: Supports locking onto a target by name/face_id; the command layer uses this to
    #: decide whether to register tracking commands.
    supports_named_tracking = True

    def __init__(self, mini: ReachyMini, perceiver: Perceiver, logger: LoggerItf = None):
        self._mini = mini
        self._perceiver = perceiver
        self.logger = logger or logging.getLogger("HeadTracker")

        self._auto_select = False
        self._face_id = ""  # stable visual face_id (visual-track-foundation)
        self._target_person_id: str | None = None  # identity key: re-lock by it when face_id mismatches
        self._last_face_seen_at: float = 0.0
        self._interpolation_start_pose: np.ndarray | None = None
        self._face_lost_delay = 2.0        # wait time after the face is lost
        self._interpolation_duration = 1.0  # duration to interpolate back to neutral
        self._clear_target_threshold = 10.0 # clear the target after this total loss duration

        self._track_lost_suppressed = asyncio.Event()

        self.loop_interval = 0.02  # 50fps
        self.min_movement_threshold = 0.08  # ~4.6°, below this no motor command is sent
        self._target_deadband = 0.015       # ~0.86°, target-change deadband to suppress detection jitter
        self._smooth_filter = SmoothFilter(alpha_pos=0.5, alpha_rot=0.3)
        self._look_at_scale = 0.6  # look_at rotation scale factor

        self._last_perception_version = -1
        self._tracking_lost = True  # initial state counts as no face found
        self._reference_pos: np.ndarray | None = None  # neck reference position locked when tracking starts
        self._active_target_rot: np.ndarray | None = None  # rotation target currently tracked (version-gated update, consumed at 50fps)

    def suppress_track_lost(self):
        """Suppress track_lost alerts (e.g. during a MOSS Ghost response)."""
        self._track_lost_suppressed.set()

    def resume_track_lost(self):
        """Resume track_lost alerts and reset timer."""
        self._track_lost_suppressed.clear()

    def set_target_face_id(self, face_id: str, person_id: str | None = None):
        """Set the tracking target by face_id. An empty string clears the target.

        person_id is the identity key of a known person (None for strangers): crossing,
        occlusion, or interruption/re-entry with multiple people can make FaceTracker
        rebuild face_id and leave the old one stale. In that case the live face_id is
        re-resolved from person_id in the current frame and the lock is re-acquired
        automatically, avoiding a false "lost" verdict."""
        self._auto_select = False
        self._reset_motion_filter()
        if not face_id:
            self._face_id = ""
            self._target_person_id = None
            return
        self._face_id = face_id
        self._target_person_id = person_id
        self._last_face_seen_at = time.monotonic()

    def enable_auto_tracking(self) -> None:
        """Select a visible face while idle without requiring a recognized identity."""
        self.set_target_face_id("")
        self._auto_select = True

    def _reset_motion_filter(self) -> None:
        self._last_perception_version = -1
        self._tracking_lost = True
        self._active_target_rot = None
        self._reference_pos = None
        self._interpolation_start_pose = None
        self._smooth_filter = SmoothFilter(alpha_pos=0.5, alpha_rot=0.3)

    def _select_auto_target(self, perception) -> None:
        if not self._auto_select:
            return
        current = get_position_by_face_id(perception.positions, self._face_id)
        if current is not None:
            return
        # Keep a brief occlusion sticky, then select a visible face. Prefer the
        # largest image box and break ties by face_id to avoid target churn.
        if self._face_id and time.monotonic() - self._last_face_seen_at < self._face_lost_delay:
            return
        candidates = [position for position in perception.positions if position.face_id]
        if not candidates:
            return
        target = max(candidates, key=lambda position: (
            float(max(0, position.bbox[2] - position.bbox[0])
                  * max(0, position.bbox[3] - position.bbox[1])),
            position.face_id,
        ))
        self._face_id = target.face_id
        self._target_person_id = target.person_id
        self._last_face_seen_at = time.monotonic()
        self._reset_motion_filter()
        self.logger.info("Idle tracking selected a visible face")

    @property
    def face_id(self) -> str:
        return self._face_id

    async def start(self):
        self._perceiver.start()

    async def run(self):
        # Each resume seeds from the actual post-action pose, never a pre-action
        # filter/reference cached before tracking was interrupted.
        self._reset_motion_filter()
        loop_count = 0
        while True:
            await asyncio.sleep(self.loop_interval)
            loop_count += 1

            perception = self._perceiver.get_latest()
            if (perception is None or perception.image is None
                    or time.monotonic() - perception.timestamp > 1.0):
                if loop_count % 50 == 0:
                    self.logger.info("loop #%d: perception is None or no image", loop_count)
                # A stalled camera is target loss too. Never steer toward a stale
                # face, but still allow the loss timeout to return us to neutral.
                perception = None
                self._tracking_lost = True
                self._active_target_rot = None

            if perception is not None:
                self._select_auto_target(perception)
            if not self._face_id:
                if loop_count % 50 == 0:
                    self.logger.info("loop #%d: no face_id", loop_count)
                continue

            # Version gating: update the target only when the perception frame changes
            # (~8fps) to avoid redundant computation.
            new_perception = perception is not None and perception.version != self._last_perception_version
            if new_perception:
                self._last_perception_version = perception.version

                position = get_position_by_face_id(perception.positions, self._face_id)

                # face_id mismatch (multi-person crossing/occlusion/interruption re-entry
                # made FaceTracker rebuild the track) → re-resolve the live face_id from
                # the identity key in the current frame; a hit re-locks and avoids a false "lost".
                if position is None and self._target_person_id:
                    position = get_position_by_person_id(
                        perception.positions, self._target_person_id)
                    if position is not None and position.face_id:
                        self.logger.info(
                            "loop #%d: face_id %s lost, reacquired by person_id=%s → %s",
                            loop_count, self._face_id, self._target_person_id,
                            position.face_id)
                        self._face_id = position.face_id

                if loop_count == 1 or loop_count % 25 == 0:
                    self.logger.info(
                        "loop #%d: face_id=%s, perception_version=%d, "
                        "n_positions=%d, position_found=%s, recognized=%s",
                        loop_count, self._face_id, perception.version,
                        len(perception.positions), position is not None,
                        [p.display_label for p in perception.positions if p.is_strong_identity])

                if position:
                    # ---- Face present in the frame: update the tracking target ----
                    self._tracking_lost = False
                    self._last_face_seen_at = time.monotonic()
                    was_interpolating = self._interpolation_start_pose is not None
                    self._interpolation_start_pose = None

                    if was_interpolating or self._smooth_filter.rot is None:
                        self._seed_smooth_filter()

                    offsets = self._compute_look_at_offsets(position, perception.image.shape)
                    new_target_rot = np.array(offsets[3:], dtype=float)

                    # Target deadband: ignore a new target whose distance from the active
                    # target is below the threshold (suppresses detection jitter)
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

            # ---- Tracking: apply the filter on every iteration (50fps smooth convergence) ----
            if not self._tracking_lost and self._active_target_rot is not None:
                self._apply_offsets_from_target()
                continue

            # ---- Face lost: interpolate back to neutral (every iteration, to keep the animation smooth) ----
            if not self._tracking_lost:
                continue

            if self._last_face_seen_at == 0.0:
                continue  # face not seen for the first time yet; don't start loss handling

            time_since_seen = time.monotonic() - self._last_face_seen_at

            if loop_count % 25 == 0:
                self.logger.info("loop #%d: face LOST, time_since_seen=%.1fs",
                                 loop_count, time_since_seen)

            # 10s total loss → clear target → stop tracking
            if time_since_seen >= self._clear_target_threshold:
                if self._track_lost_suppressed.is_set():
                    continue
                self.logger.info("Track lost for > %ds, clearing target", self._clear_target_threshold)
                self._face_id = ""
                self._interpolation_start_pose = None
                self._tracking_lost = True
                self._active_target_rot = None
                if self._auto_select:
                    continue
                return

            # Keep the current offset for 2s (take no action)
            if time_since_seen < self._face_lost_delay:
                continue

            # 2s-3s: interpolate back to neutral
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
        """Compute the look_at offsets (*0.6 scaling)."""
        h, w = frame_shape[:2]
        eye_center_pixels = [position.center[0] * w, position.center[1] * h]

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
        """Initialize the filter with the current head pose and lock the neck reference position."""
        current_pose = self._mini.get_current_head_pose()
        current_pos = current_pose[:3, 3]
        current_rot = R.from_matrix(current_pose[:3, :3]).as_euler("xyz", degrees=False)
        self._smooth_filter.reset(current_pos, current_rot)
        self._reference_pos = current_pos.copy()  # lock the reference position to prevent neck drift

    def _apply_offsets_from_target(self):
        """Called on every iteration (50fps). Drives the filter to converge smoothly using the cached _active_target_rot."""
        target_rot = self._active_target_rot

        # Make sure the reference position is locked (on the first call)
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
        """When interpolating back to neutral, apply the offsets directly without SmoothFilter to keep the animation accurate."""
        target_rot = np.array(offsets[3:], dtype=float)

        current_head_pose = self._mini.get_current_head_pose()
        target_pose = create_head_pose(
            x=offsets[0], y=offsets[1], z=offsets[2],
            roll=target_rot[0], pitch=target_rot[1], yaw=target_rot[2],
            degrees=False, mm=False,
        )

        if np.allclose(current_head_pose, target_pose, atol=1e-4):
            return

        self._mini.set_target(head=target_pose)


class NullHeadTracker:
    """Null head tracker used when vision is off: reads no perception, drives no motors,
    and all control interfaces are no-ops.

    Duck-types the interfaces of ``HeadTracker`` used by state/components."""

    #: No visual servoing; cannot lock onto a target by name/face_id.
    supports_named_tracking = False

    def enable_auto_tracking(self) -> None:
        return None

    def suppress_track_lost(self) -> None:
        return None

    def resume_track_lost(self) -> None:
        return None

    def set_target_face_id(self, face_id: str, person_id: str | None = None) -> None:
        return None

    @property
    def face_id(self) -> str:
        return ""

    async def start(self) -> None:
        return None

    async def run(self) -> None:
        # head_tracking mode is not entered without vision; if it is entered anyway,
        # suspend forever to avoid spinning.
        await asyncio.Future()


class SmoothFilter:
    """First-order exponential moving average filter. No velocity prediction, no overshoot; good for suppressing detection jitter."""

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
