"""Theme snapshot for the groove page — literal values resolved by ui_theme, sending only
the few tokens the page uses.

Same rule as the webview window snapshot: **send resolved literal values, not axes names**—
so radius_steps / type_steps never appear on the page side (HTML/CSS/JS), and the audited
forbidden forms appear on neither side.

Only send what the page needs: three text levels + accent + hairline + **surface_panel**
(the page now paints its own background, which is the content background of this window,
so it consumes the raw value of `$color_points.surface_panel` per contract), plus the
four text tokens headline (large track title) / caption / number / **data** (monospaced
digits for time readouts). When the page cannot reach /theme it uses its own fallback
values and does not error.
"""

from __future__ import annotations

from typing import Any

_COLOR_KEYS = (
    "text_primary", "text_secondary", "text_tertiary",
    "accent", "hairline", "surface_panel",
)
_TEXT_KEYS = ("headline", "caption", "number", "data")


def _text_point(tokens, name: str) -> dict | None:
    """Read a text token; returns None when the token is missing/renamed (page falls back) and never raises."""
    try:
        point = tokens.text(name)
    except Exception:
        return None
    return {
        "family": point.family,
        "size": point.size,
        "weight": point.weight,
        "color": point.color,
        "tracking": point.tracking,
    }


def theme_snapshot(applier) -> dict[str, Any]:
    """ThemeApplier → literal-value snapshot needed by the groove page."""
    tokens = applier.tokens_of()
    snapshot: dict[str, Any] = {
        "theme": tokens.theme,
        "version": tokens.version,
        "colors": {key: tokens.colors.get(key, "") for key in _COLOR_KEYS},
    }
    for name in _TEXT_KEYS:
        point = _text_point(tokens, name)
        if point is not None:
            snapshot[name] = point
    return snapshot
