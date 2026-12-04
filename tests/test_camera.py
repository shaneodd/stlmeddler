"""Headless tests for the Qt-free camera state module.

The camera is the single source of truth for view maths: GL setup and picking
both derive their matrices from :class:`CameraState`, so these tests pin
worked-example values both paths must agree on (45-degree vertical fov, orbit
distance 3 * zoom). Expected numbers are hand-computed from that spec.
"""

import math

import numpy as np
import pytest

from src.gui.camera import (
    ZOOM_MAX,
    ZOOM_MIN,
    CameraState,
    clamp_zoom,
    plate_metrics,
)

# Worked example: tan(22.5 deg) for the 45-degree vertical fov.
TAN_HALF_FOV = 0.41421356237309503


def test_distance_is_three_times_zoom():
    cam = CameraState()
    assert cam.distance == pytest.approx(3.0)
    cam.zoom = 2.5
    assert cam.distance == pytest.approx(7.5)


def test_frustum_matches_worked_example():
    # zoom=1 -> distance 3, near 0.03, far 250; half-height at near = tan(22.5)*near.
    cam = CameraState()
    left, right, bottom, top, near, far = cam.frustum(400, 200)
    assert near == pytest.approx(0.03)
    assert far == pytest.approx(250.0)
    half_h = TAN_HALF_FOV * 0.03
    assert top == pytest.approx(half_h)
    assert bottom == pytest.approx(-half_h)
    assert right == pytest.approx(half_h * 2.0)  # aspect 400/200 = 2
    assert left == pytest.approx(-half_h * 2.0)


def test_modelview_maps_pivot_to_eye_space():
    cam = CameraState()
    m = cam.modelview()
    eye = m @ np.array([0.0, 0.0, 0.0, 1.0])
    assert np.allclose(eye[:3], [0.0, 0.0, -3.0])

    # The pivot (camera center) always lands at the screen centre.
    cam.center = np.array([2.0, 3.0, 4.0])
    eye = cam.modelview() @ np.array([2.0, 3.0, 4.0, 1.0])
    assert np.allclose(eye[:3], [0.0, 0.0, -3.0])


def test_modelview_rotation_is_column_vector_convention():
    # rot_z = 90 deg: a point one unit +X from the pivot appears at +Y in eye space.
    cam = CameraState(rot_z=90.0)
    m = cam.modelview()
    eye = m @ np.array([1.0, 0.0, 0.0, 1.0])
    assert np.allclose(eye[:3], [0.0, 1.0, -3.0], atol=1e-12)


def test_world_per_pixel_matches_worked_example():
    # At zoom 1 (distance 3): world height at pivot depth = 2 * tan(22.5) * 3;
    # over a 400 px viewport that is 6 * tan(22.5) / 400 mm/px.
    cam = CameraState()
    assert cam.world_per_pixel(400) == pytest.approx(6 * TAN_HALF_FOV / 400)

    # Zooming out scales the ground sample distance linearly with zoom.
    cam.zoom = 2.0
    assert cam.world_per_pixel(400) == pytest.approx(2.0 * (6 * TAN_HALF_FOV / 400))


def test_world_per_pixel_degenerate_viewport_is_zero():
    assert CameraState().world_per_pixel(0) == 0.0


# --------------------------------------------------------------------- #
# Zoom clamp policy
# --------------------------------------------------------------------- #

def test_clamp_zoom_bounds_the_range():
    assert clamp_zoom(0.0) == ZOOM_MIN
    assert clamp_zoom(1e9) == ZOOM_MAX
    assert clamp_zoom(2.5) == 2.5


# --------------------------------------------------------------------- #
# Plate metrics (grid extent/step for the build plate)
# --------------------------------------------------------------------- #

def test_plate_metrics_default_when_empty():
    assert plate_metrics(0.0) == (10.0, 1.0)
    assert plate_metrics(float("nan")) == (10.0, 1.0)


def test_plate_metrics_covers_scene_with_round_steps():
    for extent in (0.5, 2.0, 37.0, 500.0, 12345.0):
        half, step = plate_metrics(extent)
        assert half >= extent, extent  # plate must cover the scene
        assert step > 0 and half % step < 1e-9 * half  # grid lands on round steps
        lines = half / step
        assert 5 <= lines <= 14, (extent, half, step)  # neither sparse nor dense
        # step is one of 1/2/5 x 10^n
        mag = 10.0 ** math.floor(math.log10(step))
        assert round(step / mag, 6) in (1.0, 2.0, 5.0, 10.0), (extent, step)
