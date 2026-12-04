"""QTest-driven interaction tests for MeshViewer.

Synthetic mouse/keyboard events go through the widget's real event handlers
(no private-method calls), and assertions use public readbacks:
``viewer.scene``, ``viewer.measurement``, mode properties, signals. Works on
the offscreen platform because paintGL is a no-op without a GL context.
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


def _project(viewer, point) -> QPoint:
    """Pixel of a world point under the viewer's current camera.

    Mirrors the NDC convention of ``picking.screen_to_world_ray`` from the
    other side (forward instead of inverse), which also pins that rendering
    and picking share one camera.
    """
    from src.gui.picking import perspective_from_frustum

    w, h = viewer.width(), viewer.height()
    proj = perspective_from_frustum(*viewer.camera.frustum(w, h))
    clip = proj @ viewer.camera.modelview() @ np.array([*point, 1.0])
    ndc = clip[:3] / clip[3]
    return QPoint(int((ndc[0] + 1.0) / 2.0 * w), int((1.0 - ndc[1]) / 2.0 * h))


def _click(viewer, pos: QPoint) -> None:
    QTest.mouseClick(
        viewer, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, pos
    )


def test_click_selects_object_under_cursor(qapp):
    viewer = _viewer(qapp)
    viewer.scene.add_object(_box(), name="A", auto_align=False)
    moved = _box()
    moved.vertices[:, 0] += 20.0
    viewer.scene.add_object(moved, name="B", auto_align=False)  # B becomes active

    assert viewer.scene.active_index == viewer.scene.get_index("B")
    _click(viewer, _project(viewer, (1.0, 1.0, 3.0)))  # A's top face centre
    assert viewer.scene.active_index == viewer.scene.get_index("A")


def test_click_on_empty_space_keeps_selection(qapp):
    viewer = _viewer(qapp)
    viewer.scene.add_object(_box(), name="A", auto_align=False)
    before = viewer.scene.active_index

    # A pixel far outside the fitted scene's geometry: project a point well
    # above the box and click there.
    _click(viewer, _project(viewer, (1.0, 1.0, 60.0)))
    assert viewer.scene.active_index == before


def test_face_pick_click_lays_clicked_face_on_plate(qapp):
    viewer = _viewer(qapp)
    viewer.scene.add_object(_box(), name="A", auto_align=False)
    fired = []
    viewer.face_pick_done.connect(lambda: fired.append(1))

    viewer.start_face_pick_mode()
    _click(viewer, _project(viewer, (1.0, 1.0, 3.0)))  # top face (+Z normal)

    assert not viewer.face_pick_mode
    assert fired == [1]
    world = viewer.scene.transformed_vertices(0)
    # The original top-face corners (verts 4..7) are the plate contact face.
    assert np.allclose(world[4:8, 2], 0.0, atol=1e-9)
    assert world[:, 2].min() >= -1e-9


# Aim a little inside the corners: a ray through an exact vertex pixel is
# degenerate for the Möller–Trumbore hit test (boundary between triangles),
# and the click still snaps to the corner within the snap threshold.
CORNER_A = (0.05, 0.05, 3.0)  # snaps to (0, 0, 3)
CORNER_B = (1.95, 0.05, 3.0)  # snaps to (2, 0, 3)


def test_measure_two_clicks_read_back_distance(qapp):
    viewer = _viewer(qapp)
    viewer.scene.add_object(_box(), name="A", auto_align=False)

    viewer.start_measure_mode()
    assert viewer.measurement is None
    _click(viewer, _project(viewer, CORNER_A))  # snaps to a top corner
    assert viewer.measurement is None  # one endpoint pending
    _click(viewer, _project(viewer, CORNER_B))

    reading = viewer.measurement
    assert reading is not None
    assert reading.distance == pytest.approx(2.0, abs=1e-6)
    assert np.allclose(np.minimum(reading.a, reading.b)[2], 3.0, atol=1e-6)


def test_measure_third_click_starts_a_new_reading(qapp):
    viewer = _viewer(qapp)
    viewer.scene.add_object(_box(), name="A", auto_align=False)

    viewer.start_measure_mode()
    _click(viewer, _project(viewer, CORNER_A))
    _click(viewer, _project(viewer, CORNER_B))
    assert viewer.measurement is not None

    _click(viewer, _project(viewer, (1.95, 1.95, 3.0)))
    assert viewer.measurement is None  # fresh measurement, B pending


def test_measure_click_on_empty_space_is_ignored(qapp):
    viewer = _viewer(qapp)
    viewer.scene.add_object(_box(), name="A", auto_align=False)

    viewer.start_measure_mode()
    _click(viewer, _project(viewer, (1.0, 1.0, 60.0)))  # no geometry behind it
    assert viewer.measurement is None
    assert viewer.measure_mode  # still armed


def test_escape_cancels_measure_mode(qapp):
    viewer = _viewer(qapp)
    viewer.scene.add_object(_box(), name="A", auto_align=False)

    viewer.start_measure_mode()
    _click(viewer, _project(viewer, CORNER_A))
    assert viewer.measurement is None  # one endpoint set, reading incomplete
    QTest.keyClick(viewer, Qt.Key.Key_Escape)

    assert not viewer.measure_mode
    assert viewer.measurement is None
