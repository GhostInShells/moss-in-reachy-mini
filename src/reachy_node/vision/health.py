"""Connectivity probes for external dependencies.

The node has two kinds of "optional external services": vision detection (vision_infer)
and voice (provided by the host). When they are absent the node must degrade the
corresponding capability rather than fail to start or hang ambiguously. This module
only answers "is it reachable right now" and does no retry strategy—retries belong to
the consumer's cadence.
"""

from __future__ import annotations

import urllib.error
import urllib.request


def _probe_opener():
    # Localhost/LAN requests must bypass system proxies, otherwise they get captured by http(s)_proxy.
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def vision_infer_reachable(endpoint: str, timeout: float = 0.6) -> bool:
    """Check whether the vision_infer detection service is reachable.

    The criterion is simply "does anything answer at this address": any HTTP status
    code (including 404/405) counts as reachable, because different implementations
    expose different paths. Only connection refused, timeout, or DNS failure count as
    unreachable.

    A return value of False only means **detection** is unavailable: frame capture,
    MJPEG, recording, and look image output are all unaffected. What is affected is
    "is anyone in the frame and who" plus detection-based face tracking.
    """
    if not endpoint:
        return False
    url = endpoint if "://" in endpoint else f"http://{endpoint}"
    request = urllib.request.Request(url, method="GET")
    try:
        with _probe_opener().open(request, timeout=timeout):
            return True
    except urllib.error.HTTPError:
        return True
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return False
