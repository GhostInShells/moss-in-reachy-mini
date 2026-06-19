"""Audio capture app — auto-selects miniaudio or Reachy Mini WebRTC source.

- WiFi Reachy Mini: captures from robot's onboard mic via WebRTC.
- USB/Lite Reachy Mini (or no robot): captures from local mic via miniaudio.
"""
import asyncio
import logging
import os

from dotenv import load_dotenv
from ghoshell_moss.contracts.audio import AudioCaptureConfig
from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.host.speech.capture.miniaudio_capture import MiniAudioCaptureSource
from ghoshell_moss.host.speech.capture.matrix_audio_transport import MatrixAudioTransport

load_dotenv()

async def main(matrix: Matrix) -> None:
    logger = matrix.logger or logging.getLogger("moss.audio_capture")
    logger.info("Audio capture app starting")

    transport = MatrixAudioTransport(matrix=matrix)
    config = AudioCaptureConfig()

    # -- select capture source --------------------------------------------------
    capture = await _create_capture_source(matrix, transport, config, logger)

    await capture.start()
    logger.info("Audio capture app started (device: %s)", capture.device_explain())

    stop_event = asyncio.Event()

    try:
        await stop_event.wait()
    except asyncio.CancelledError:
        logger.info("Audio capture app cancelled, shutting down")
    except KeyboardInterrupt:
        pass
    finally:
        await capture.close()
        logger.info("Audio capture app stopped")


async def _create_capture_source(
    matrix: Matrix,
    transport: "MatrixAudioTransport",
    config: AudioCaptureConfig,
    logger: logging.Logger,
):
    """Try Reachy Mini WebRTC first; fall back to miniaudio (local mic)."""

    # Allow explicit override via env var (for Lite/USB users).
    force_local = os.environ.get("REACHY_AUDIO_FORCE_LOCAL", "").strip().lower() in ("1", "true", "yes")

    if force_local:
        logger.info("Audio capture: REACHY_AUDIO_FORCE_LOCAL set → using miniaudio (local mic)")
        return MiniAudioCaptureSource(transport=transport, config=config)

    try:
        from reachy_mini import ReachyMini

        # Use explicit network mode — auto mode may be fooled by a daemon on
        # localhost and never try the WiFi robot.
        host = os.environ.get("REACHY_MINI_HOST", "reachy-mini.local")
        port = int(os.environ.get("REACHY_MINI_PORT", "8000"))

        logger.info(
            "Audio capture: trying network connection to %s:%s...",
            host, port,
        )
        mini = await asyncio.to_thread(
            lambda: ReachyMini(
                host=host,
                port=port,
                connection_mode="network",
                log_level="WARNING",
            )
        )
        logger.info(
            "Audio capture: Reachy Mini connected via %s (host=%s)",
            mini.connection_mode, mini.host,
        )

        from moss_in_reachy_mini.audio.robot_audio_capture import (
            ReachyMiniAudioCaptureSource,
        )
        # Robot WebRTC audio is ~16 kHz, but the listener hardcodes 44100.
        # The capture loop upsamples 16k→44.1k so the listener's resampler
        # (44.1k→16k) produces the correct result.  See robot_audio_capture.py.
        logger.info("Audio capture: WiFi robot → using WebRTC onboard mic")
        return ReachyMiniAudioCaptureSource(
            mini=mini, transport=transport, config=config,
        )

    except Exception as e:
        logger.warning("Audio capture: WiFi robot probe failed (%s) → miniaudio fallback", e)

    return MiniAudioCaptureSource(transport=transport, config=config)


if __name__ == "__main__":
    Matrix.discover().run(main)