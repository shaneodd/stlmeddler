"""Headless tests for the measure-mode interaction state machine.

Clicks are delivered as synthetic Qt mouse events so they cross the widget's
real press/release handlers, not private methods.
"""

import os
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PyQt5")

from PyQt5.QtCore import QPoint, Qt  # noqa: E402
from PyQt5.QtTest import QTest  # noqa: E402
from PyQt5.QtWidgets import QApplication  # noqa: E402

BOX_TRIS = np.array(
    [
        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
        [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
    ]
)
BOX_VERTS = np.array(
    [
        [0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0],
        [0, 0, 3], [2, 0, 3], [2, 2, 3], [0, 2, 3],
    ],
    dtype=float,
)


def _box():
    return SimpleNamespace(vertices=BOX_VERTS.copy(), triangles=BOX_TRIS)


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _viewer(qapp):
    from src.gui.viewer import MeshViewer

    viewer = MeshViewer()
    viewer.resize(400, 400)
    return viewer


def _click(viewer, x: int, y: int) -> None:
    QTest.mouseClick(
        viewer, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(x, y)
    )


def test_measure_state_machine(qapp):
    viewer = _viewer(qapp)
    viewer.scene.add_object(_box(), name="box", auto_align=False)

    signals = []
    viewer.measure_done.connect(lambda: signals.append(1))

    viewer.start_measure_mode()
    assert viewer.measure_mode
    assert "first point" in viewer._help_label.text()

    # First click near a top corner -> sets A (snapped to a vertex).
    _click(viewer, 200, 200)
    assert viewer._measure_a is not None
    assert viewer._measure_b is None
    assert "second point" in viewer._help_label.text()

    # Second click on a different corner -> sets B and reports a distance in mm.
    _click(viewer, 230, 200)
    assert viewer._measure_b is not None
    assert "mm" in viewer._help_label.text()

    # A third click starts a fresh measurement (B cleared back to pending).
    _click(viewer, 180, 210)
    assert viewer._measure_b is None
    assert "second point" in viewer._help_label.text()

    viewer.cancel_measure_mode()
    assert not viewer.measure_mode
    assert viewer._measure_a is None
    assert signals == [1]


def test_measure_click_ignores_empty_space(qapp):
    viewer = _viewer(qapp)
    viewer.scene.add_object(_box(), name="box", auto_align=False)
    viewer.start_measure_mode()
    _click(viewer, 3, 3)  # empty corner: no geometry
    assert viewer._measure_a is None


def test_starting_measure_cancels_face_pick(qapp):
    viewer = _viewer(qapp)
    viewer.scene.add_object(_box(), name="box", auto_align=False)
    viewer.start_face_pick_mode()
    viewer.start_measure_mode()
    assert viewer.measure_mode
    assert not viewer.face_pick_mode
