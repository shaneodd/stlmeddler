"""Offscreen UI screenshot harness for fast theme iteration.

Renders the real MainWindow (plus key dialogs) headlessly and writes PNGs,
so a QSS tweak can be judged without opening the app::

    test_venv/bin/python scripts/ui_screenshots.py before
    # edit src/gui/styles/theme.qss ...
    test_venv/bin/python scripts/ui_screenshots.py after
    diff ui_shots/before/ui_main.png ui_shots/after/ui_main.png

If ``src.gui.theme`` exists its ``apply_theme`` is applied first, so the
shots always show what the real app would look like - before the theme
existed, and after. Shots land in ``ui_shots/<label>/`` (gitignored).

The 3-D viewport may render black under the offscreen platform when no GL
driver is available; that is fine - chrome (panels, menus, dialogs) is what
this harness iterates on, and the viewport background is theme-controlled
in code.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FIXTURE = ROOT / "tests" / "fixtures" / "washer.stl"


def main() -> int:
    label = sys.argv[1] if len(sys.argv) > 1 else "shots"
    out_dir = ROOT / "ui_shots" / label
    out_dir.mkdir(parents=True, exist_ok=True)

    from PyQt5.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])

    try:  # the theme may not exist yet (before-shots) - capture as-is then
        from src.gui.theme import apply_theme

        apply_theme(app)
    except ImportError:
        pass

    from src.gui.window import MainWindow

    window = MainWindow()
    window.resize(1400, 900)

    from src.mesh_io import load_mesh

    window.viewer.scene.add_object(load_mesh(str(FIXTURE)), name="washer")

    window.show()
    for _ in range(8):  # let layouts, style polish and first paint settle
        app.processEvents()

    main_png = out_dir / "ui_main.png"
    window.grab().save(str(main_png))

    from src.gui.primitive_dialog import PrimitiveDialog

    prim = PrimitiveDialog(window)
    prim.show()
    app.processEvents()
    prim_png = out_dir / "ui_primitive_dialog.png"
    prim.grab().save(str(prim_png))
    prim.deleteLater()

    # Menus are top-level popups; popup() + grab captures their themed rows.
    for name, menu in (("menu_file", window.menuBar().actions()[0].menu()),
                       ("menu_operations", window.menuBar().actions()[1].menu())):
        menu.popup(window.mapToGlobal(window.menuBar().geometry().bottomLeft()))
        for _ in range(3):
            app.processEvents()
        menu.grab().save(str(out_dir / f"ui_{name}.png"))
        menu.close()
        app.processEvents()

    window.close()
    print(f"wrote {main_png.parent}/")
    for png in sorted(out_dir.glob("*.png")):
        print(f"  {png.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
