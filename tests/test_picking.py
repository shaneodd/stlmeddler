import numpy as np

from src.gui.camera import CameraState
from src.gui.picking import (
    ray_aabb,
    ray_triangles_nearest,
    screen_to_world_ray,
    snap_to_vertex,
)


def _ray(x_px: float, y_px: float, **camera_overrides):
    camera = CameraState(**camera_overrides)
    return screen_to_world_ray(camera, 400, 400, x_px, y_px)


def test_center_ray_points_down_minus_z():
    ray = _ray(200.0, 200.0)
    assert ray is not None
    origin, direction = ray
    assert direction[2] < -0.99 and abs(direction[0]) < 1e-6 and abs(direction[1]) < 1e-6
    assert origin[2] > 0


def test_offcenter_ray_tilts():
    _, d_right = _ray(380.0, 200.0)
    assert d_right[0] > 0  # right of centre -> +X (no camera rotation)
    _, d_up = _ray(200.0, 20.0)
    assert d_up[1] > 0  # near top of widget -> +Y


def test_degenerate_viewport_returns_none():
    assert screen_to_world_ray(CameraState(), 0, 400, 0.0, 0.0) is None


def test_center_ray_passes_through_pivot():
    ray = _ray(200.0, 200.0, zoom=10.0, center=np.array([2.0, 3.0, 4.0]))
    assert ray is not None
    origin, direction = ray
    t = (4.0 - origin[2]) / direction[2]  # straight ahead, no camera rotation
    hit = origin + t * direction
    assert np.allclose(hit, [2.0, 3.0, 4.0], atol=1e-6)


def test_ray_matches_rotated_camera():
    # With the camera orbited 90 deg about Z, the screen centre still looks at
    # the pivot and +X on screen is world -Y (rotated view).
    ray = _ray(380.0, 200.0, rot_z=90.0)
    assert ray is not None
    _, direction = ray
    assert direction[1] < 0 and abs(direction[0]) < 0.1


def test_ray_triangles_hit_and_miss():
    verts = np.array([[-1, -1, 0], [1, -1, 0], [0, 1, 0]], dtype=float)
    tris = np.array([[0, 1, 2]])
    hit = ray_triangles_nearest(
        np.array([0.0, 0.0, 5.0]), np.array([0.0, 0.0, -1.0]), verts, tris
    )
    assert hit is not None
    t, tri = hit
    assert abs(t - 5.0) < 1e-6 and tri == 0
    miss = ray_triangles_nearest(
        np.array([10.0, 10.0, 5.0]), np.array([0.0, 0.0, -1.0]), verts, tris
    )
    assert miss is None


def test_ray_triangles_nearest_returns_triangle_row():
    verts = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 2], [1, 0, 2], [0, 1, 2]], dtype=float
    )
    tris = np.array([[0, 1, 2], [3, 4, 5]])
    hit = ray_triangles_nearest(
        np.array([0.1, 0.1, 5.0]), np.array([0.0, 0.0, -1.0]), verts, tris
    )
    assert hit is not None
    t, tri = hit
    assert abs(t - 3.0) < 1e-6 and tri == 1  # upper triangle (z=2) is hit first
    assert ray_triangles_nearest(
        np.array([9.0, 9.0, 5.0]), np.array([0.0, 0.0, -1.0]), verts, tris
    ) is None


def test_ray_aabb_hit_and_miss():
    bmin = np.array([-1.0, -1.0, -1.0])
    bmax = np.array([1.0, 1.0, 1.0])
    assert ray_aabb(np.array([0.0, 0.0, 5.0]), np.array([0.0, 0.0, -1.0]), bmin, bmax)
    assert not ray_aabb(np.array([9.0, 9.0, 5.0]), np.array([0.0, 0.0, -1.0]), bmin, bmax)


# --------------------------------------------------------------------- #
# Vertex snapping (measure mode helper)
# --------------------------------------------------------------------- #

def test_snap_to_vertex_snaps_near_corner():
    tri = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0]], dtype=float)
    snapped = snap_to_vertex(np.array([0.05, 0.05, 0.0]), tri, threshold=0.2)
    assert np.allclose(snapped, [0, 0, 0])


def test_snap_to_vertex_keeps_raw_point_when_far():
    tri = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0]], dtype=float)
    raw = snap_to_vertex(np.array([0.7, 0.7, 0.0]), tri, threshold=0.2)
    assert np.allclose(raw, [0.7, 0.7, 0.0])


def test_snap_to_vertex_zero_threshold_keeps_point():
    tri = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0]], dtype=float)
    point = np.array([0.01, 0.01, 0.0])
    assert np.allclose(snap_to_vertex(point, tri, threshold=0.0), point)
