"""Headless tests for SceneObject behaviour.

The seams under test (Candidate 4, docs/architecture-review.md):

1. ``set_geometry()`` bumps ``geometry_version``; ``render_arrays()`` rebuilds
   on version change even when the triangle count is identical — cache
   invalidation lives behind the object, not in a length heuristic.
2. ``render_arrays()`` caches: a hit returns the same arrays unchanged.
3. ``world_verts()`` / ``model_matrix()`` resolve ``matrix_override`` vs euler
   through one path.
4. ``local_mesh()`` / ``world_mesh()`` name the world-verts-with-local-tris
   convention via the canonical MeshLike adapter.
"""

import numpy as np


def _obj():
    from src.gui.scene import SceneObject

    return SceneObject(
        verts=np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 3]], dtype=float),
        tris=np.array([[0, 2, 1], [1, 2, 3]]),
        name="tetra",
        color=(0.8, 0.8, 0.8),
    )


# --------------------------------------------------------------------- #
# Seam 1: versioned geometry behind set_geometry()
# --------------------------------------------------------------------- #
def test_set_geometry_bumps_version():
    obj = _obj()
    before = obj.geometry_version
    obj.set_geometry(np.zeros((3, 3)), np.array([[0, 1, 2]]))
    assert obj.geometry_version == before + 1
    assert np.allclose(obj.verts, np.zeros((3, 3)))
    assert np.array_equal(obj.tris, np.array([[0, 1, 2]]))


def test_render_arrays_rebuild_after_geometry_change_with_same_tri_count():
    # The old viewer cache keyed invalidation on triangle count; a repair that
    # preserves the count must still produce fresh arrays here.
    obj = _obj()
    first = obj.render_arrays()
    moved_verts = np.array([[0, 0, 5], [2, 0, 5], [0, 2, 5], [0, 0, 8]], dtype=float)
    obj.set_geometry(moved_verts, obj.tris)  # identical triangle count
    second = obj.render_arrays()
    assert second is not first
    assert np.allclose(second[0][:3], moved_verts[[0, 2, 1]], atol=1e-6)


# --------------------------------------------------------------------- #
# Seam 2: render-array cache and array properties
# (migrated from tests/test_viewer_render_cache.py — now headless)
# --------------------------------------------------------------------- #
def test_render_arrays_shapes_and_normals():
    obj = _obj()
    pos, nor = obj.render_arrays()
    assert pos.shape == (6, 3) and nor.shape == (6, 3)
    assert pos.dtype == np.float32 and nor.dtype == np.float32
    assert pos.flags["C_CONTIGUOUS"] and nor.flags["C_CONTIGUOUS"]
    # Row 0 of tris is [[0,2,1],[1,2,3]] -> first expanded triangle.
    assert np.allclose(pos[:3], obj.verts[[0, 2, 1]], atol=1e-7)
    # Flat shading: the three normals of a triangle are identical and unit length.
    assert np.allclose(nor[0], nor[1]) and np.allclose(nor[1], nor[2])
    assert abs(np.linalg.norm(nor[0]) - 1.0) < 1e-6
    # Face (0,2,1) has winding normal -Z; cached normal should match its direction.
    assert nor[0][2] < -0.99


def test_render_arrays_cache_hit_returns_same_arrays():
    obj = _obj()
    first = obj.render_arrays()
    assert obj.render_arrays() is first  # cache hit, no rebuild


# --------------------------------------------------------------------- #
# Seam 3: one pose-resolution path (euler+scale vs matrix_override)
# --------------------------------------------------------------------- #
def test_world_verts_composes_scale_rotation_translation():
    from src.gui.scene import SceneObject

    # Worked example: M = T * Rz(90deg) * S(2,1,1). Local point (1,0,0):
    # scale -> (2,0,0), yaw 90 -> (0,2,0), translate (1,2,3) -> (1,4,3).
    obj = SceneObject(
        verts=np.array([[1.0, 0.0, 0.0]]),
        tris=np.empty((0, 3), dtype=int),
        name="probe",
        color=(1.0, 1.0, 1.0),
        rot_z=90.0,
        trans_x=1.0,
        trans_y=2.0,
        trans_z=3.0,
        scale_x=2.0,
    )
    assert np.allclose(obj.world_verts(), [[1.0, 4.0, 3.0]], atol=1e-9)


def test_matrix_override_replaces_euler_pose_for_world_verts():
    obj = _obj()
    obj.trans_z = 5.0  # euler pose the override must ignore
    M = np.eye(4)
    M[0, 3] = 10.0
    obj.matrix_override = M

    assert np.allclose(obj.model_matrix(), M)
    assert np.allclose(obj.world_verts(), obj.verts + np.array([10.0, 0.0, 0.0]))


# --------------------------------------------------------------------- #
# Seam 4: MeshLike adapter naming the world-verts-with-local-tris convention
# --------------------------------------------------------------------- #
def test_mesh_like_adapter_is_frozen_pair_of_arrays():
    import dataclasses

    import pytest

    from src.mesh_like import MeshArrays

    verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    tris = np.array([[0, 1, 2]])
    mesh = MeshArrays(verts, tris)
    assert mesh.vertices is verts and mesh.triangles is tris
    with pytest.raises(dataclasses.FrozenInstanceError):
        mesh.vertices = tris


def test_local_mesh_is_untransformed_and_world_mesh_follows_pose():
    from src.mesh_like import MeshArrays

    obj = _obj()
    local = obj.local_mesh()
    assert isinstance(local, MeshArrays)
    assert np.array_equal(local.vertices, obj.verts)
    assert np.array_equal(local.triangles, obj.tris)

    obj.trans_z = 7.0
    world = obj.world_mesh()
    assert isinstance(world, MeshArrays)
    # The convention: world-space vertices paired with the *local* triangles.
    assert np.allclose(world.vertices, obj.verts + np.array([0.0, 0.0, 7.0]))
    assert world.triangles is obj.tris
