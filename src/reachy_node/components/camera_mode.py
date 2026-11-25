"""Align the client camera's default resolution with the daemon's real capture mode.

## Why this step is needed

Measured on 2026-11-21 on real hardware (Reachy Mini Lite, tapping frames through
AVFoundation at the same instant):

| Mode | Mean brightness | Max | Framing |
| --- | ---: | ---: | --- |
| 1920x1080@60 | 46 / 255 | 110 | baseline |
| 3840x2160@30 | 114 / 255 | 250 | identical to 1080p |

In other words, the 1080p mode of this camera has broken exposure (lights-off vs.
lights-on: 17 → 49, showing that auto-exposure does not compensate at all), and the
daemon's default mode happens to be exactly that one.

After switching the daemon's default mode to 4K30, **the client must follow**:
the client IPC pipeline is `unixfdsrc ! queue ! videoconvert ! appsink(caps=...)`
with no videoscale, so a caps mismatch makes negotiation fail outright — the image
is completely blank and stderr shows `Internal data stream error`. If the two
`reachy_mini` packages drift out of sync on either side (version or config), it
falls back to this state.

Therefore the node's startup step does not hard-code a resolution; instead:
**whatever the daemon reports is what the client receives**. When the daemon report
is unavailable, keep things as-is (the SDK's built-in default remains the only
usable guess).
"""

from __future__ import annotations

import logging

from ghoshell_common.contracts import LoggerItf

#: Modes known to have broken exposure on this camera family. When one appears,
#: emit a warning the user can act on directly: the node cannot change the capture
#: mode on the daemon side (that is a daemon process argument), but it should at
#: least not leave the operator guessing.
DARK_CAMERA_MODES = frozenset({"R1920x1080at60fps"})

DARK_MODE_HINT = (
    "Camera mode {name} showed poor exposure on the tested Reachy Mini Lite. "
    "If the image is too dark, see the device-specific 4K30 workaround in "
    "INSTALL.md (Camera mode). The node does not change daemon capture settings."
)


def _resolution_member(name: str):
    """Map a mode name reported by the daemon to a local SDK CameraResolution member."""
    try:
        from reachy_mini.media.camera_constants import CameraResolution
    except Exception:  # pragma: no cover - a missing SDK must not block startup
        return None
    member = getattr(CameraResolution, name, None)
    return member if isinstance(member, CameraResolution) else None


def _spec_classes():
    """All camera spec classes declared in the local SDK (Lite / Wireless / Arducam…)."""
    try:
        from reachy_mini.media import camera_constants as cc
    except Exception:  # pragma: no cover
        return []
    classes = []
    for attr in dir(cc):
        obj = getattr(cc, attr)
        if (
            isinstance(obj, type)
            and issubclass(obj, cc.CameraSpecs)
            and obj is not cc.CameraSpecs
        ):
            classes.append(obj)
    return classes


def daemon_default_resolution(camera_specs: dict | None) -> str | None:
    """Extract the default mode name from the ``GET /api/camera/specs`` response."""
    if not isinstance(camera_specs, dict):
        return None
    default = camera_specs.get("default_resolution")
    if isinstance(default, dict):
        name = default.get("name")
        return name if isinstance(name, str) and name else None
    return None


def align_client_camera(
    camera_specs: dict | None,
    logger: LoggerItf | None = None,
) -> str | None:
    """Make the local SDK's camera spec table follow the daemon.

    Only the "default resolution" class attribute is touched: the SDK uses it to pin
    the appsink caps when constructing the camera client, so changing it changes the
    mode the client requests. Returns a loggable message, or None when there is
    nothing to do.
    """
    log = logger or logging.getLogger("ReachyCameraMode")
    name = daemon_default_resolution(camera_specs)
    if not name:
        log.debug("Camera mode: daemon camera_specs unavailable; keeping SDK defaults")
        return None

    resolution = _resolution_member(name)
    if resolution is None:
        log.warning(
            "Camera mode: daemon mode %s is unknown to the local SDK; keeping defaults (check version alignment)",
            name,
        )
        return None

    changed: list[str] = []
    for cls in _spec_classes():
        current = getattr(cls, "default_resolution", None)
        if current is None or getattr(current, "name", None) == name:
            continue
        cls.default_resolution = resolution
        changed.append(f"{getattr(cls, 'name', cls.__name__)}: {current.name} -> {name}")

    if not changed:
        return f"Camera mode: client already matches daemon ({name})"
    return f"Camera mode: aligned client to daemon ({name}): " + "; ".join(changed)


def dark_mode_warning(
    camera_specs: dict | None,
    logger: LoggerItf | None = None,
) -> str | None:
    """Return an actionable warning when the daemon is using a mode known to break exposure."""
    log = logger or logging.getLogger("ReachyCameraMode")
    name = daemon_default_resolution(camera_specs)
    if name is None or name not in DARK_CAMERA_MODES:
        return None
    # The specs' name field is the human-readable camera model (lite / wireless / arducam).
    camera_name = camera_specs.get("name") if isinstance(camera_specs, dict) else None
    if camera_name and camera_name != "lite":
        # The measurement was only done on lite; do not apply it to other models.
        return None
    message = DARK_MODE_HINT.format(name=name)
    log.warning(message)
    return message
