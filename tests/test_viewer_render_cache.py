"""Headless tests for viewer helpers: plate metrics.

Render-array caching moved onto ``SceneObject.render_arrays()`` with the scene
object class; it is tested there (tests/test_scene_object.py).
"""

import math


def test_plate_metrics_default_when_empty():
    from src.gui.viewer import MeshViewer

    assert MeshViewer._plate_metrics(0.0) == (10.0, 1.0)
    assert MeshViewer._plate_metrics(float("nan")) == (10.0, 1.0)


def test_plate_metrics_covers_scene_with_round_steps():
    from src.gui.viewer import MeshViewer

    for extent in (0.5, 2.0, 37.0, 500.0, 12345.0):
        half, step = MeshViewer._plate_metrics(extent)
        assert half >= extent, extent  # plate must cover the scene
        assert step > 0 and half % step < 1e-9 * half  # grid lands on round steps
        lines = half / step
        assert 5 <= lines <= 14, (extent, half, step)  # neither sparse nor dense
        # step is one of 1/2/5 x 10^n
        mag = 10.0 ** math.floor(math.log10(step))
        assert round(step / mag, 6) in (1.0, 2.0, 5.0, 10.0), (extent, step)
