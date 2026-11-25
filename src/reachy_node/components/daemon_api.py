"""A thin client over the Reachy daemon's HTTP API.

Normally the node only talks to the daemon through the SDK, but two things have no
SDK interface:

- which capture mode the camera **actually** uses (the SDK only requests based on the
  local package's camera_specs table; when the two packages are out of sync, the
  client streams the wrong mode);
- the daemon's built-in YuNet face tracking switch (the tracking path that does not
  depend on an external vision_infer service).

Both live on the daemon's HTTP API. This module only wraps them, with a default
policy of "diagnostic degradation": any failure returns None / False and never
raises or blocks node startup — whether the daemon is down, the port changed, or a
proxy intercepts the request, only the related capability degrades; the body must
still come up.
"""

from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.request

from ghoshell_common.contracts import LoggerItf

#: Default HTTP port of the daemon (same for the desktop and wireless daemons).
DEFAULT_DAEMON_PORT = 8000

#: Default address for a direct local connection. The desktop daemon listens on 127.0.0.1.
LOCAL_DAEMON_URL = f"http://127.0.0.1:{DEFAULT_DAEMON_PORT}"


def daemon_base_url(host: str | None = None) -> str:
    """Root URL of the daemon HTTP API.

    Priority: explicit ``REACHY_DAEMON_URL`` override > derived from
    ``REACHY_NODE_HOST`` > localhost. The explicit override is an escape hatch for
    custom ports or access through a reverse proxy.
    """
    explicit = (os.getenv("REACHY_DAEMON_URL") or "").strip()
    if explicit:
        return explicit.rstrip("/")
    if host:
        return f"http://{host}:{DEFAULT_DAEMON_PORT}"
    return LOCAL_DAEMON_URL


class DaemonApi:
    """Read-mostly daemon HTTP client with a few switches (no third-party dependencies)."""

    def __init__(
        self,
        host: str | None = None,
        logger: LoggerItf | None = None,
        timeout: float = 2.0,
        base_url: str | None = None,
    ):
        self._base_url = (base_url or daemon_base_url(host)).rstrip("/")
        self._logger = logger or logging.getLogger("DaemonApi")
        self._timeout = timeout
        # Requests to localhost/LAN must bypass system proxies, otherwise they get
        # intercepted by http(s)_proxy.
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    @property
    def base_url(self) -> str:
        return self._base_url

    # -- Basic requests ---------------------------------------------------------

    def _request(
        self,
        method: str,
        path: str,
        payload: dict | None = None,
        timeout: float | None = None,
    ) -> dict | None:
        url = f"{self._base_url}{path}"
        data = None
        headers = {"Accept": "application/json"}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with self._opener.open(request, timeout=timeout or self._timeout) as resp:
                body = resp.read()
        except urllib.error.HTTPError as e:
            # 4xx/5xx still means "the daemon is there", but return None here: the caller
            # treats it as "unavailable".
            self._logger.debug("daemon %s %s -> HTTP %s", method, path, e.code)
            return None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            self._logger.debug("daemon %s %s unreachable: %s", method, path, e)
            return None
        if not body:
            return {}
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError:
            self._logger.debug("daemon %s %s -> non-JSON body", method, path)
            return None
        return parsed if isinstance(parsed, dict) else None

    def status(self, timeout: float | None = None) -> dict | None:
        """Return daemon health; HTTP reachability alone does not imply motor readiness."""
        return self._request("GET", "/api/daemon/status", timeout=timeout)

    def is_alive(self, timeout: float | None = None) -> bool:
        """Whether the daemon is reachable. False only means unavailable, not broken hardware."""
        return self._request("GET", "/api/daemon/status", timeout=timeout) is not None

    # -- Camera -----------------------------------------------------------------

    def camera_specs(self, timeout: float | None = None) -> dict | None:
        """Camera specs on the daemon side, including the default_resolution it **actually** uses."""
        return self._request("GET", "/api/camera/specs", timeout=timeout)

    def media_status(self, timeout: float | None = None) -> dict | None:
        return self._request("GET", "/api/media/status", timeout=timeout)

    # -- Face tracking (the daemon's built-in YuNet tracking) --------------------

    def enable_face_tracking(self) -> bool:
        """Enable the daemon's built-in tracking: it reads the camera, computes faces and drives the motors itself.

        This path does not depend on an external vision_infer; the model (YuNet, a few
        MB) is pulled from HuggingFace into the local cache by the SDK on first use.

        Returning True only means the daemon confirmed `enabled=True`; HTTP 200 with
        `enabled=False` means the backend is unavailable (e.g. model loading failed)
        and must not be recorded as enabled.
        """
        payload = self._request("POST", "/api/media/tracking/enable", payload={})
        return isinstance(payload, dict) and payload.get("enabled") is True

    def disable_face_tracking(self) -> bool:
        return self._request("POST", "/api/media/tracking/disable", payload={}) is not None

    def face_target(self) -> dict | None:
        """The currently tracked face (x/y/roll/ts); detected=False when none is detected."""
        payload = self._request("GET", "/api/media/tracking/face")
        if payload is None:
            return None
        target = payload.get("face_target")
        return target if isinstance(target, dict) else payload
