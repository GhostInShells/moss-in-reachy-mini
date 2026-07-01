"""Minimal CLI to test MediaPipe gesture recognition on the Reachy Mini camera.

Bypasses the MOSS/agent stack — just camera frames → MediaPipeGestureBackend.
Show ✋👍✌️☝️✊👎🤟 to the lens and watch the detected gesture print.

Example:
    python -m moss_in_reachy_mini.scripts.gesture_cli
    python -m moss_in_reachy_mini.scripts.gesture_cli --seconds 30
"""

import argparse
import logging
import time

from reachy_mini import ReachyMini

from framework.vision.backends import MediaPipeGestureBackend


def main() -> int:
    parser = argparse.ArgumentParser(description="Test MediaPipe gesture recognition")
    parser.add_argument("--backend", default="default", help="ReachyMini media backend")
    parser.add_argument("--fps", type=float, default=15.0, help="Polling frames per second")
    parser.add_argument("--seconds", type=float, default=0.0, help="If >0, stop after N seconds")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    log = logging.getLogger("gesture_cli")

    backend = MediaPipeGestureBackend(logger=log)
    backend.prepare_async()

    mini = ReachyMini(media_backend=args.backend)
    mini.__enter__()
    interval = 1.0 / max(1.0, args.fps)
    start = time.monotonic()
    try:
        if not backend.is_ready:
            log.info("Waiting for gesture model to load...")
        while True:
            t0 = time.monotonic()
            frame = mini.media.get_frame()
            if frame is not None:
                for hand in backend.detect(frame):
                    x1, y1, x2, y2 = (float(v) for v in hand.bbox)
                    print(
                        f"[{time.monotonic() - start:6.1f}s] gesture: {hand.name} "
                        f"score={hand.score:.2f} bbox=[{x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f}]"
                    )
            if args.seconds and (time.monotonic() - start) > args.seconds:
                break
            elapsed = time.monotonic() - t0
            if elapsed < interval:
                time.sleep(interval - elapsed)
    except KeyboardInterrupt:
        pass
    finally:
        backend.close()
        mini.__exit__(None, None, None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
