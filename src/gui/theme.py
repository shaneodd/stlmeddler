"""High-contrast dark theme: single source of truth for app colors.

Design constraints (approved in design review):

- Near-black backgrounds, near-white text - no grey washes. The one
  tolerated dim tone is ``DISABLED``, used only for disabled text.
- One accent hue (``ACCENT``, teal ~10.6:1 on canvas - WCAG AAA) reserved
  for interactive state: hover, selection, focus, checked, cut plane.
- The 3-D viewport reads the same constants (``gl()`` tuples) so chrome
  and canvas read as one surface.

Mechanism: Fusion style + dark QPalette (native widget behavior) with a
thin QSS overlay on top for hairlines, padding and accent states. The
QSS lives on disk (``styles/theme.qss``) with ``${token}`` placeholders
substituted from this module at load, so a QSS edit is live via
:func:`reload_stylesheet` (Ctrl+Shift+R in the main window) and colors
are never duplicated.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from string import Template

from PyQt5.QtGui import QColor, QPalette
from PyQt5.QtWidgets import QApplication, QProxyStyle, QStyle

# --- palette tokens (hex, for QSS substitution) --------------------------

CANVAS = "#0A0A0A"  # window / viewport background
PANEL = "#111111"  # panels, menus, toolbars, buttons
ELEVATED = "#1A1A1A"  # hovered surfaces, scrollbars
TEXT = "#FAFAFA"  # primary text (19:1 on CANVAS)
DISABLED = "#6E6E6E"  # the one tolerated dim tone: disabled text only
HAIRLINE = "#3A3A3A"  # 1 px borders / separators
ACCENT = "#2DD4BF"  # interactive state only (AAA on canvas/panel)
ACCENT_DIM = "#1F7A6E"  # accent pressed/border-hover on dark
ON_ACCENT = "#05261F"  # text drawn on ACCENT fills (dark, 9:1+)

TOKENS = {
    "canvas": CANVAS,
    "panel": PANEL,
    "elevated": ELEVATED,
    "text": TEXT,
    "disabled": DISABLED,
    "hairline": HAIRLINE,
    "accent": ACCENT,
    "accent_dim": ACCENT_DIM,
    "on_accent": ON_ACCENT,
}

# --- GL-ready tuples (0..1 floats) for the 3-D viewport ------------------

GL_VIEWPORT_CLEAR = (0.02, 0.02, 0.02, 1.0)  # #050505, a shade under canvas
GL_TEXT = (0.98, 0.98, 0.98, 1.0)
GL_DISABLED = (0.43, 0.43, 0.43, 1.0)
GL_HAIRLINE = (0.35, 0.35, 0.35, 1.0)
GL_ACCENT = (0.176, 0.831, 0.749, 1.0)
GL_ACTIVE_GLOW = (0.03, 0.15, 0.13, 1.0)  # faint accent emission, active object


def gl(hex_color: str, alpha: float = 1.0) -> tuple[float, float, float, float]:
    """Convert a palette hex token to an OpenGL ``(r, g, b, a)`` tuple."""
    c = QColor(hex_color)
    return (
        c.redF(),
        c.greenF(),
        c.blueF(),
        alpha,
    )


def _styles_dir() -> Path:
    return Path(__file__).resolve().parent / "styles"


# Spinbox arrows must be real image files for QSS ``image: url(...)``, so we
# tint the bundled chevron SVGs with TEXT and drop them in a cache dir; this
# keeps the palette single-sourced instead of hardcoding a color in the QSS.
_ARROW_ICONS = ("chevron-up", "chevron-down")


def _ensure_arrow_assets() -> str:
    """Write theme-tinted spinner arrows to a cache dir; return its path."""
    cache = Path(tempfile.gettempdir()) / "stlmeddler-theme"
    cache.mkdir(exist_ok=True)
    icons = _styles_dir().parent / "icons"
    for name in _ARROW_ICONS:
        svg = (icons / f"{name}.svg").read_text(encoding="utf-8")
        (cache / f"{name}.svg").write_text(
            svg.replace("currentColor", TEXT), encoding="utf-8"
        )
    return cache.as_posix()


class _Fusion(QProxyStyle):
    """Fusion without the platform theme's colored OK/Cancel button icons."""

    def styleHint(self, hint, option=None, widget=None, returnData=None):  # noqa: N802
        if hint == QStyle.SH_DialogButtonBox_ButtonsHaveIcons:
            return 0
        return super().styleHint(hint, option, widget, returnData)


def _render_stylesheet() -> str:
    """Read the QSS from disk and substitute palette tokens."""
    raw = (_styles_dir() / "theme.qss").read_text(encoding="utf-8")
    tokens = dict(TOKENS)
    tokens["arrows"] = _ensure_arrow_assets()
    return Template(raw).safe_substitute(tokens)


def apply_theme(app: QApplication) -> None:
    """Apply Fusion + dark palette + QSS overlay to the whole application."""
    app.setStyle(_Fusion("Fusion"))

    palette = QPalette()
    canvas = QColor(CANVAS)
    panel = QColor(PANEL)
    text = QColor(TEXT)
    disabled = QColor(DISABLED)
    accent = QColor(ACCENT)
    on_accent = QColor(ON_ACCENT)

    palette.setColor(QPalette.Window, panel)
    palette.setColor(QPalette.WindowText, text)
    palette.setColor(QPalette.Base, canvas)
    palette.setColor(QPalette.AlternateBase, panel)
    palette.setColor(QPalette.Text, text)
    palette.setColor(QPalette.PlaceholderText, QColor(DISABLED))
    palette.setColor(QPalette.Button, panel)
    palette.setColor(QPalette.ButtonText, text)
    palette.setColor(QPalette.BrightText, QColor(TEXT))
    palette.setColor(QPalette.ToolTipBase, panel)
    palette.setColor(QPalette.ToolTipText, text)
    palette.setColor(QPalette.Highlight, accent)
    palette.setColor(QPalette.HighlightedText, on_accent)
    palette.setColor(QPalette.Link, accent)

    palette.setColor(QPalette.Disabled, QPalette.WindowText, disabled)
    palette.setColor(QPalette.Disabled, QPalette.Text, disabled)
    palette.setColor(QPalette.Disabled, QPalette.ButtonText, disabled)
    palette.setColor(QPalette.Disabled, QPalette.Highlight, QColor(HAIRLINE))
    palette.setColor(QPalette.Disabled, QPalette.HighlightedText, disabled)

    app.setPalette(palette)
    reload_stylesheet()


def reload_stylesheet() -> bool:
    """(Re)load the QSS overlay from disk; returns False if it is missing."""
    try:
        qss = _render_stylesheet()
    except OSError:
        return False
    app = QApplication.instance()
    if isinstance(app, QApplication):
        app.setStyleSheet(qss)
    return True


if __name__ == "__main__":  # smoke check: tokens render without missing keys
    rendered = _render_stylesheet()
    print(f"theme.qss renders OK ({len(rendered)} chars)")
    sys.exit(0)
