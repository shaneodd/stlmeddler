"""Qt-free camera state: the single source of truth for view maths.

:class:`CameraState` holds what the user controls (``zoom``, ``rot_x/y/z``,
``center``) and derives everything else from it through three views onto the
same numbers: :meth:`CameraState.frustum` (projection bounds),
:meth:`CameraState.modelview` (the one matrix GL setup and picking share),
and :meth:`CameraState.world_per_pixel` (ground sample distance).

The camera folklore lives here exactly once: the 45-degree vertical field of
view (:data:`FOV_DEG`) and the orbit distance ``3 * zoom``
(:data:`ORBIT_DISTANCE_FACTOR`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

#: Vertical field of view in degrees (the projection is symmetric about it).
FOV_DEG = 45.0

#: Orbit distance as a multiple of zoom; the pivot sits this far from the eye.
ORBIT_DISTANCE_FACTOR = 3.0

#: Zoom bounds: keeps near/far planes and pixel scale in a sane range.
ZOOM_MIN = 0.001
ZOOM_MAX = 1000.0


def clamp_zoom(zoom: float) -> float:
    """Clamp a zoom factor into the usable [:data:`ZOOM_MIN`, :data:`ZOOM_MAX`] range."""
    return max(ZOOM_MIN, min(ZOOM_MAX, zoom))


@dataclass
class CameraState:
    """User-controlled camera state with derived view maths.

    Rotations are degrees applied in X-Y-Z order about the world origin, then
    the scene is shifted so ``center`` sits at the screen centre; the eye looks
    down -Z from ``-distance`` (the same convention as the legacy fixed-function
    chain it replaces).
    """

    zoom: float = 1.0
    rot_x: float = 0.0
    rot_y: float = 0.0
    rot_z: float = 0.0
    center: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=float))

    @property
    def distance(self) -> float:
        """Distance from the eye to the orbit pivot (``3 * zoom``)."""
        return ORBIT_DISTANCE_FACTOR * self.zoom

    def frustum(self, w: int, h: int) -> tuple[float, float, float, float, float, float]:
        """Return ``(left, right, bottom, top, near, far)`` for a viewport.

        The vertical fov is fixed at :data:`FOV_DEG`; the horizontal extent
        follows the viewport aspect ratio. Near/far bracket the orbit distance
        so the scene stays well inside the depth range.
        """
        aspect = w / max(h, 1)
        dist = self.distance
        near = max(0.001, dist * 0.01)
        far = dist * 50.0 + 100.0
        fovy = math.tan(math.radians(FOV_DEG) / 2.0) * near
        return (-fovy * aspect, fovy * aspect, -fovy, fovy, near, far)

    def modelview(self) -> np.ndarray:
        """Return the 4x4 model-view matrix (column-vector convention).

        ``T(0, 0, -distance) @ Rx @ Ry @ Rz @ T(-center)`` — identical to the
        fixed-function translate/rotate chain it replaces, so GL setup and
        picking share one matrix by construction. Flatten with ``order="F"``
        for ``glMultMatrixf``.
        """
        t_eye = np.eye(4)
        t_eye[2, 3] = -self.distance

        def _rot_x(deg: float) -> np.ndarray:
            a = math.radians(deg)
            c, s = math.cos(a), math.sin(a)
            return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]], dtype=float)

        def _rot_y(deg: float) -> np.ndarray:
            a = math.radians(deg)
            c, s = math.cos(a), math.sin(a)
            return np.array([[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1]], dtype=float)

        def _rot_z(deg: float) -> np.ndarray:
            a = math.radians(deg)
            c, s = math.cos(a), math.sin(a)
            return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)

        rot = _rot_x(self.rot_x) @ _rot_y(self.rot_y) @ _rot_z(self.rot_z)

        t_center = np.eye(4)
        t_center[:3, 3] = -np.asarray(self.center, dtype=float)

        return t_eye @ rot @ t_center

    def world_per_pixel(self, viewport_height: int) -> float:
        """World units covered by one screen pixel at the pivot depth.

        Derived from :meth:`frustum` (vertical extent per unit depth, scaled
        to :attr:`distance`) rather than re-hardcoding the fov. Returns 0 for a
        degenerate viewport so callers can use it as a multiplier safely.
        """
        if viewport_height <= 0:
            return 0.0
        _, _, bottom, top, near, _ = self.frustum(viewport_height, viewport_height)
        return (top - bottom) / near * self.distance / viewport_height


def plate_metrics(world_extent: float) -> tuple[float, float]:
    """Return ``(half_size, minor_step)`` for the build-plate grid.

    Grid (half-size, step) sized to cover the scene with round units. Empty or
    invalid scenes fall back to a friendly default plate.
    """
    if world_extent <= 0.0 or not math.isfinite(world_extent):
        return 10.0, 1.0
    raw = world_extent * 1.35
    step_raw = max(raw / 10.0, 1e-9)
    mag = 10.0 ** math.floor(math.log10(step_raw))
    frac = step_raw / mag
    nice = 1.0 if frac < 1.5 else 2.0 if frac < 3.0 else 5.0 if frac < 7.0 else 10.0
    step = nice * mag
    half = math.ceil(raw / step) * step
    return half, step
