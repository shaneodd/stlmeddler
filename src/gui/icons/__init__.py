"""Bundled toolbar icons (Lucide, ISC-licensed - see LICENSE.md here).

``icon(name)`` renders a bundled SVG from this directory at 2x device pixel
ratio, stroked in the theme's ``TEXT`` color (Lucide SVGs ship a
``currentColor`` stroke placeholder we substitute). Falls back to a null
``QIcon`` when the SVG engine or file is unavailable, so the app degrades to
text-only chrome instead of crashing; :func:`icons_available` lets callers
switch toolbars to text mode.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path
from typing import Any

ICON_DIR = Path(__file__).resolve().parent
_RENDER_PX = 64  # generous supersample; QIcon scales down cleanly


def _qt() -> dict[str, Any]:
    from PyQt5.QtCore import QByteArray, QRectF, Qt
    from PyQt5.QtGui import QIcon, QPainter, QPixmap
    from PyQt5.QtSvg import QSvgRenderer

    return {
        "QByteArray": QByteArray,
        "QRectF": QRectF,
        "Qt": Qt,
        "QIcon": QIcon,
        "QPainter": QPainter,
        "QPixmap": QPixmap,
        "QSvgRenderer": QSvgRenderer,
    }


def icons_available() -> bool:
    """True when QtSvg is importable (PyQt5 wheels normally ship it)."""
    try:
        import PyQt5.QtSvg  # noqa: F401
    except ImportError:
        return False
    return True


@cache
def icon(name: str) -> Any:
    """Load ``<name>.svg`` from this package tinted with the theme text color."""
    q = _qt()
    path = ICON_DIR / f"{name}.svg"
    if not path.is_file():
        return q["QIcon"]()
    from .. import theme

    svg = path.read_text(encoding="utf-8").replace("currentColor", theme.TEXT)
    renderer = q["QSvgRenderer"](q["QByteArray"](svg.encode("utf-8")))
    if not renderer.isValid():
        return q["QIcon"]()
    pixmap = q["QPixmap"](_RENDER_PX, _RENDER_PX)
    pixmap.fill(q["Qt"].transparent)
    painter = q["QPainter"](pixmap)
    painter.setRenderHint(q["QPainter"].Antialiasing)
    renderer.render(painter, q["QRectF"](0, 0, _RENDER_PX, _RENDER_PX))
    painter.end()
    pixmap.setDevicePixelRatio(2.0)
    return q["QIcon"](pixmap)
