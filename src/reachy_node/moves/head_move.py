from typing import Tuple

import numpy as np
from numpy import typing as npt
from reachy_mini.motion.move import Move
from reachy_mini.utils import create_head_pose
from reachy_mini.utils.interpolation import time_trajectory, linear_pose_interpolation


class HeadMove(Move):
    def __init__(
            self,
            start_pose: npt.NDArray[np.float64],
            target_pose: npt.NDArray[np.float64],
            start_body_yaw: float=None,
            target_body_yaw: float=None,
            duration: float = 0.5,
    ):
        self.start_pose = start_pose
        self.target_pose = target_pose
        self._duration = duration

        self.start_body_yaw = start_body_yaw
        self.target_body_yaw = (
            target_body_yaw if target_body_yaw is not None else start_body_yaw
        )

    @property
    def duration(self) -> float:
        return self._duration

    def evaluate(self, t: float) -> tuple[
        npt.NDArray[np.float64] | None, npt.NDArray[np.float64] | None, float | None
    ]:
        interp_time = time_trajectory(t / self.duration)
        interp_head_pose = linear_pose_interpolation(
            self.start_pose, self.target_pose, interp_time
        )
        interp_body_yaw_joint = None
        if self.start_body_yaw is not None:
            interp_body_yaw_joint = (
                self.start_body_yaw
                + (self.target_body_yaw - self.start_body_yaw) * interp_time
            )
        return interp_head_pose, None, interp_body_yaw_joint


class BreathingMove(Move):  # type: ignore
    """Breathing move with interpolation to neutral and then continuous breathing patterns."""

    def __init__(
        self,
        interpolation_start_pose: npt.NDArray[np.float64],
        interpolation_start_antennas: Tuple[float, float],
        interpolation_duration: float = 1.0,
    ):
        """Initialize breathing move.

        Args:
            interpolation_start_pose: 4x4 matrix of current head pose to interpolate from
            interpolation_start_antennas: Current antenna positions to interpolate from
            interpolation_duration: Duration of interpolation to neutral (seconds)

        """
        self.interpolation_start_pose = interpolation_start_pose
        self.interpolation_start_antennas = np.array(interpolation_start_antennas)
        self.interpolation_duration = interpolation_duration

        # Neutral positions for breathing base
        self.neutral_head_pose = create_head_pose(0, 0, 0, 0, 0, 0, degrees=True)
        self.neutral_antennas = np.array([0.0, 0.0])

        # Breathing parameters
        self.breathing_z_amplitude = 0.005  # 5mm gentle breathing
        self.breathing_frequency = 0.1  # Hz (6 breaths per minute)
        self.antenna_sway_amplitude = np.deg2rad(15)  # 15 degrees
        self.antenna_frequency = 0.5  # Hz (faster antenna sway)

    @property
    def duration(self) -> float:
        """Duration property required by official Move interface."""
        return float("inf")  # Continuous breathing (never ends naturally)

    def evaluate(self, t: float) -> tuple[npt.NDArray[np.float64] | None, npt.NDArray[np.float64] | None, float | None]:
        """Evaluate breathing move at time t."""
        if t < self.interpolation_duration:
            # Phase 1: Interpolate to neutral base position
            interpolation_t = t / self.interpolation_duration

            # Interpolate head pose
            head_pose = linear_pose_interpolation(
                self.interpolation_start_pose, self.neutral_head_pose, interpolation_t,
            )

            # Interpolate antennas
            antennas_interp = (
                1 - interpolation_t
            ) * self.interpolation_start_antennas + interpolation_t * self.neutral_antennas
            antennas = antennas_interp.astype(np.float64)

        else:
            # Phase 2: Breathing patterns from neutral base
            breathing_time = t - self.interpolation_duration

            # Gentle z-axis breathing
            z_offset = self.breathing_z_amplitude * np.sin(2 * np.pi * self.breathing_frequency * breathing_time)
            head_pose = create_head_pose(x=0, y=0, z=z_offset, roll=0, pitch=0, yaw=0, degrees=True, mm=False)

            # Antenna sway (opposite directions)
            antenna_sway = self.antenna_sway_amplitude * np.sin(2 * np.pi * self.antenna_frequency * breathing_time)
            antennas = np.array([antenna_sway, -antenna_sway], dtype=np.float64)

        # Return in official Move interface format: (head_pose, antennas_array, body_yaw)
        return head_pose, antennas, 0.0


class ThinkingMove(Move):  # type: ignore
    """Thinking posture: head tilted to one side, neck slightly inclined — the body
    signals a mode switch into complex information processing.

    Contrast with ListeningMove: listening lifts the head slightly + perked antennas with
    high-frequency tremble (outward focus); thinking tilts the head + medium-angle slow
    antenna waves (inward contemplation). No z-axis sinusoidal bob, clearly distinct from breathing.
    """

    def __init__(
        self,
        interpolation_start_pose: npt.NDArray[np.float64],
        interpolation_start_antennas: Tuple[float, float],
        interpolation_duration: float = 0.8,
    ):
        self.interpolation_start_pose = interpolation_start_pose
        self.interpolation_start_antennas = np.array(interpolation_start_antennas)
        self.interpolation_duration = interpolation_duration

        # Tilt head to the right, slight bow — a contemplative feel
        self.thinking_head_pose = create_head_pose(
            x=0, y=0, z=0, roll=-16, pitch=6, yaw=0, degrees=True, mm=False,
        )
        self.thinking_antennas = np.array([np.deg2rad(25.0), -np.deg2rad(25.0)])

        self.wave_amplitude = np.deg2rad(5.0)
        self.wave_frequency = 0.4  # Hz — slow, contemplative

    @property
    def duration(self) -> float:
        return float("inf")

    def evaluate(self, t: float) -> tuple[
        npt.NDArray[np.float64] | None, npt.NDArray[np.float64] | None, float | None
    ]:
        if t < self.interpolation_duration:
            interpolation_t = t / self.interpolation_duration
            head_pose = linear_pose_interpolation(
                self.interpolation_start_pose, self.thinking_head_pose, interpolation_t,
            )
            antennas = (
                (1 - interpolation_t) * self.interpolation_start_antennas
                + interpolation_t * self.thinking_antennas
            ).astype(np.float64)
        else:
            hold_time = t - self.interpolation_duration
            head_pose = self.thinking_head_pose
            wave = self.wave_amplitude * np.sin(2 * np.pi * self.wave_frequency * hold_time)
            antennas = (self.thinking_antennas + np.array([wave, -wave])).astype(np.float64)

        return head_pose, antennas, 0.0


class ListeningMove(Move):  # type: ignore
    """Listening posture: quick interpolation to an attentive pose, then hold with antenna tremble.

    Contrast with BreathingMove: no z-axis sinusoidal bob (holding still signals focus), after the
    antennas perk up they only make small high-frequency trembles (the feel of auditory focus), and
    the head lifts slightly.
    """

    def __init__(
        self,
        interpolation_start_pose: npt.NDArray[np.float64],
        interpolation_start_antennas: Tuple[float, float],
        interpolation_duration: float = 0.6,
    ):
        self.interpolation_start_pose = interpolation_start_pose
        self.interpolation_start_antennas = np.array(interpolation_start_antennas)
        self.interpolation_duration = interpolation_duration

        # Attentive pose: slight lift + pitch up, antennas perked
        self.attentive_head_pose = create_head_pose(
            x=0, y=0, z=0.005, roll=0, pitch=-8, yaw=0, degrees=True, mm=False,
        )
        self.attentive_antennas = np.array([np.deg2rad(40.0), -np.deg2rad(40.0)])

        self.tremble_amplitude = np.deg2rad(2.0)
        self.tremble_frequency = 1.2  # Hz

    @property
    def duration(self) -> float:
        return float("inf")  # Holds until cancelled (mode switch)

    def evaluate(self, t: float) -> tuple[
        npt.NDArray[np.float64] | None, npt.NDArray[np.float64] | None, float | None
    ]:
        if t < self.interpolation_duration:
            interpolation_t = t / self.interpolation_duration
            head_pose = linear_pose_interpolation(
                self.interpolation_start_pose, self.attentive_head_pose, interpolation_t,
            )
            antennas = (
                (1 - interpolation_t) * self.interpolation_start_antennas
                + interpolation_t * self.attentive_antennas
            ).astype(np.float64)
        else:
            hold_time = t - self.interpolation_duration
            head_pose = self.attentive_head_pose
            tremble = self.tremble_amplitude * np.sin(2 * np.pi * self.tremble_frequency * hold_time)
            antennas = (self.attentive_antennas + np.array([tremble, -tremble])).astype(np.float64)

        return head_pose, antennas, 0.0