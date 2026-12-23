"""Tests for repair_mesh (hole capping, branch loops, face cleanup)."""

import numpy as np


def _cube_arrays():
    """Closed unit cube: 8 welded vertices, 12 outward-wound triangles."""
    verts = np.array(
        [
            [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],  # bottom 0-3
            [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],  # top 4-7
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 2, 1], [0, 3, 2],  # bottom (z=0)
            [4, 5, 6], [4, 6, 7],  # top (z=1)
            [0, 1, 5], [0, 5, 4],  # front (y=0)
            [1, 2, 6], [1, 6, 5],  # right (x=1)
            [3, 7, 6], [3, 6, 2],  # back (y=1)
            [0, 4, 7], [0, 7, 3],  # left (x=0)
        ],
        dtype=np.int64,
    )
    return verts, faces


def _as_o3d(verts: np.ndarray, faces: np.ndarray):
    import open3d as o3d

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(verts)
    mesh.triangles = o3d.utility.Vector3iVector(faces.astype(np.uint32))
    return mesh


def test_repair_fills_single_hole():
    """Removing one cube face leaves a triangular hole; repair must re-seal it."""
    from src.mesh_repair import mesh_health, repair_mesh

    verts, faces = _cube_arrays()
    broken = _as_o3d(verts, np.delete(faces, 2, axis=0))  # drop [4,5,6] -> top hole
    assert not mesh_health(broken).watertight

    repaired = repair_mesh(broken)
    report = mesh_health(repaired)
    assert report.ok, report.problems
    assert np.isclose(report.volume, 1.0)


def test_repair_splits_bowtie_holes_at_shared_vertex():
    """Two holes sharing exactly one corner vertex (the beanpod defect shape).

    Dropping the top triangle [4,5,6] and the front triangle [0,1,5] makes two
    triangular boundary loops that meet at vertex 5 - a degree-4 branch vertex.
    Repair must cap them as two separate holes and restore the closed cube.
    """
    from src.mesh_repair import mesh_health, repair_mesh

    verts, faces = _cube_arrays()
    dropped = ([4, 5, 6], [0, 1, 5])  # top + front triangles sharing vertex 5
    keep = [i for i, f in enumerate(faces) if not any((f == d).all() for d in dropped)]
    broken = _as_o3d(verts, faces[keep])

    from src.mesh_repair import _boundary_loops

    loops = _boundary_loops(verts, faces[keep])
    assert len(loops) == 2  # split at the shared vertex, not one tangled ring

    repaired = repair_mesh(broken)
    report = mesh_health(repaired)
    assert report.ok, report.problems
    assert np.isclose(report.volume, 1.0)
    assert len(repaired.triangles) == len(faces)  # two caps restore the 12-face cube


def test_repair_valid_mesh_is_a_no_op():
    """An already-valid mesh passes through with identical geometry."""
    from src.mesh_repair import repair_mesh
    from src.primitives import create_primitive

    cube = create_primitive("cube", size=2.0)
    repaired = repair_mesh(cube)
    assert len(repaired.triangles) == len(cube.triangles)
    assert np.allclose(np.asarray(repaired.vertices), np.asarray(cube.vertices))


def test_repair_removes_degenerate_and_duplicate_faces():
    """Zero-area and duplicated faces are dropped while the holes get capped."""
    from src.mesh_repair import mesh_health, repair_mesh

    verts, faces = _cube_arrays()
    keep = [i for i, f in enumerate(faces) if not (f == [4, 5, 6]).all()]
    dirty = np.vstack(
        [
            faces[keep],
            [[0, 1, 2]],       # duplicate of an existing face
            [[0, 0, 1]],       # degenerate: two identical vertices -> zero area
        ]
    )
    repaired = repair_mesh(_as_o3d(verts, dirty))
    report = mesh_health(repaired)
    assert report.ok, report.problems
    assert report.degenerate_faces == 0
    assert report.duplicate_faces == 0


def test_repair_empty_mesh_does_not_crash():
    from src.mesh_repair import repair_mesh

    empty = _as_o3d(np.empty((0, 3)), np.empty((0, 3), dtype=np.uint32))
    repaired = repair_mesh(empty)
    assert len(repaired.vertices) == 0
    assert len(repaired.triangles) == 0


def test_repair_flips_inverted_shell():
    """A closed but inside-out cube gets positive volume without new faces."""
    from src.mesh_repair import mesh_health, repair_mesh

    verts, faces = _cube_arrays()
    inverted = _as_o3d(verts, faces[:, ::-1])
    before = mesh_health(inverted)
    assert before.volume < 0.0  # sanity: the shell really is inside-out

    repaired = repair_mesh(inverted)
    report = mesh_health(repaired)
    assert report.ok, report.problems
    assert np.isclose(report.volume, 1.0)


# --------------------------------------------------------------------- #
# mesh_health / is_watertight (relocated from test_mesh_ops_basic.py)
# --------------------------------------------------------------------- #
def _broken_fixture():
    from pathlib import Path

    from src.mesh_io import load_mesh

    return load_mesh(str(Path(__file__).parent / "fixtures" / "test_cube_broken.stl"))


def test_health_valid_primitive_has_no_problems():
    from src.mesh_repair import mesh_health
    from src.primitives import create_primitive

    report = mesh_health(create_primitive("cube", size=1.0))
    assert report.ok
    assert report.problems == []
    assert report.volume > 0


def test_health_detects_broken_fixture():
    from src.mesh_repair import mesh_health

    report = mesh_health(_broken_fixture())
    assert not report.ok
    assert not report.watertight
    joined = " ".join(report.problems)
    assert "watertight" in joined.lower()


def test_health_counts_duplicate_and_degenerate_faces():
    from types import SimpleNamespace

    import numpy as np

    from src.mesh_repair import mesh_health

    verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    tris = np.array([[0, 1, 2], [0, 1, 2], [0, 1, 3], [0, 0, 1]])  # dup, ok, ok, degenerate
    report = mesh_health(SimpleNamespace(vertices=verts, triangles=tris))
    assert report.duplicate_faces == 1
    assert report.degenerate_faces == 1
    assert not report.ok


def test_health_empty_mesh():
    from types import SimpleNamespace

    import numpy as np

    from src.mesh_repair import mesh_health

    empty = SimpleNamespace(vertices=np.empty((0, 3)), triangles=np.empty((0, 3), dtype=int))
    report = mesh_health(empty)
    assert not report.ok
    assert report.problems


def test_health_components():
    from types import SimpleNamespace

    import numpy as np

    from src.mesh_repair import mesh_health

    verts = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1],
         [5, 0, 0], [6, 0, 0], [5, 1, 0], [5, 0, 1]], dtype=float
    )
    tris = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3],
                     [4, 5, 6], [4, 5, 7], [4, 6, 7], [5, 6, 7]])
    report = mesh_health(SimpleNamespace(vertices=verts, triangles=tris))
    assert report.components == 2


def test_health_self_intersection_skip():
    from src.mesh_repair import mesh_health
    from src.primitives import create_primitive

    cube = create_primitive("cube", size=1.0)
    skipped = mesh_health(cube, check_self_intersections=False)
    assert not skipped.self_intersection_checked
    assert not skipped.self_intersecting  # neutral, not a failure
    assert skipped.ok  # skipping must not fail an otherwise-valid mesh
    checked = mesh_health(cube, check_self_intersections=True)
    assert checked.self_intersection_checked
    assert checked.ok


def test_is_watertight_helper():
    from src.mesh_repair import is_watertight
    from src.primitives import create_primitive

    assert is_watertight(create_primitive("cube", size=1.0))
    assert not is_watertight(_broken_fixture())


# --------------------------------------------------------------------- #
# normalize_mesh (geometry-preserving half of repair)
# --------------------------------------------------------------------- #
def test_normalize_never_caps_holes():
    """Open boundaries survive normalisation - capping adds material."""
    from src.mesh_repair import mesh_health, normalize_mesh, repair_mesh

    verts, faces = _cube_arrays()
    broken = _as_o3d(verts, np.delete(faces, 2, axis=0))  # one face short

    normalised = normalize_mesh(broken)
    assert len(normalised.triangles) == 11  # nothing added...
    assert not mesh_health(normalised).watertight  # ...and the hole stays open
    # Contrast: Repair does seal it.
    assert mesh_health(repair_mesh(broken)).watertight


def test_normalize_flips_inverted_shell():
    """An inside-out closed cube comes back outward, geometry untouched."""
    from src.mesh_repair import mesh_health, normalize_mesh

    verts, faces = _cube_arrays()
    inverted = normalize_mesh(_as_o3d(verts, faces[:, ::-1]))
    report = mesh_health(inverted)
    assert report.ok, report.problems
    assert np.isclose(report.volume, 1.0)
    assert np.array_equal(np.sort(np.asarray(inverted.vertices), axis=0), np.sort(verts, axis=0))


def test_normalize_drops_degenerate_and_duplicate_faces():
    """Unusable faces are representation junk, not material: dropped silently."""
    from src.mesh_repair import mesh_health, normalize_mesh

    verts, faces = _cube_arrays()
    junk = np.vstack([faces, faces[0], [[0, 0, 0], [0, 0, 0], [1, 0, 0]]])  # dup + degenerate
    normalised = normalize_mesh(_as_o3d(verts, junk))
    assert len(normalised.triangles) == 12
    assert mesh_health(normalised).ok


def test_normalize_fixture_welds_and_unwinds_but_stays_open():
    """The broken STL fixture: winding fixed, vertices welded, holes untouched."""
    from src.mesh_repair import mesh_health, normalize_mesh

    raw = _broken_fixture()
    normalised = normalize_mesh(raw)
    report = mesh_health(normalised)
    assert report.winding_consistent
    assert len(normalised.vertices) < len(raw.vertices)  # per-face copies welded
    assert len(normalised.triangles) == len(raw.triangles)  # no caps added
    assert not report.watertight  # the open surface stays open


# --------------------------------------------------------------------- #
# Floating fragments (scan debris)
# --------------------------------------------------------------------- #
def _open_patch(scale=0.05, offset=(10.0, 0.0, 0.0)):
    """Two tiny triangles forming one small open piece, far from the body."""
    verts = np.array(
        [[0, 0, 0], [scale, 0, 0], [scale, scale, 0], [0, scale, 0]], dtype=float
    ) + np.asarray(offset, dtype=float)
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    return verts, faces


def _joined(*parts):
    """Concatenate (verts, faces) pairs with disjoint vertex numbering."""
    vs, fs, off = [], [], 0
    for v, f in parts:
        vs.append(v)
        fs.append(f + off)
        off += len(v)
    return np.vstack(vs), np.vstack(fs)


def test_health_flags_floating_fragments():
    """A small open piece next to the body is reported by mesh_health."""
    from src.mesh_repair import mesh_health

    verts, faces = _joined(_cube_arrays(), _open_patch())
    report = mesh_health(_as_o3d(verts, faces), check_self_intersections=False)
    assert report.floating_fragments == 1
    assert report.floating_faces == 2
    assert not report.ok
    joined = " ".join(report.problems)
    assert "floating fragment" in joined


def test_find_floating_fragments_is_read_only():
    """find() reports the candidate set but never mutates the mesh."""
    from src.mesh_repair import find_floating_fragments

    verts, faces = _joined(_cube_arrays(), _open_patch())
    mesh = _as_o3d(verts, faces)
    report = find_floating_fragments(mesh)
    assert (report.fragments_removed, report.faces_removed) == (1, 2)
    assert len(mesh.triangles) == 14  # nothing deleted


def test_remove_floating_fragments_prunes_debris():
    """Pruning leaves the clean body and reports what it deleted."""
    from src.mesh_repair import mesh_health, remove_floating_fragments

    verts, faces = _joined(_cube_arrays(), _open_patch())
    out, report = remove_floating_fragments(_as_o3d(verts, faces))
    assert (report.fragments_removed, report.faces_removed) == (1, 2)
    assert len(out.triangles) == 12
    report = mesh_health(out)
    assert report.ok, report.problems
    assert np.isclose(report.volume, 1.0)
    # fragment vertices must not dangle unreferenced in the pruned arrays
    assert out.triangles.ravel().max() == len(out.vertices) - 1


def test_closed_small_solid_is_not_a_fragment():
    """A closed solid is a deliberate separate part, even when tiny."""
    from src.mesh_repair import find_floating_fragments, remove_floating_fragments

    v, f = _cube_arrays()
    tiny = (v * 0.01 + np.array([10.0, 0.0, 0.0]), f)  # far under the area threshold
    verts, faces = _joined(_cube_arrays(), tiny)

    mesh = _as_o3d(verts, faces)
    assert find_floating_fragments(mesh).fragments_removed == 0
    out, report = remove_floating_fragments(mesh)
    assert report.fragments_removed == 0
    # no-op passthrough: the original arrays come back untouched
    assert np.array_equal(np.asarray(out.triangles), faces)


def test_large_open_surface_is_kept():
    """A big open piece (legitimate Cut output) is not scan debris."""
    from src.mesh_repair import find_floating_fragments

    big = _open_patch(scale=1.0)  # area rivals the cube itself
    verts, faces = _joined(_cube_arrays(), big)
    assert find_floating_fragments(_as_o3d(verts, faces)).fragments_removed == 0


def test_repair_prunes_fragments():
    """repair_mesh prunes debris first, so a dirty scan can come back ok."""
    from src.mesh_repair import find_floating_fragments, mesh_health, repair_mesh

    verts, faces = _joined(_cube_arrays(), _open_patch())
    repaired = repair_mesh(_as_o3d(verts, faces))
    assert len(repaired.triangles) == 12  # debris gone, cube intact
    report = mesh_health(repaired)
    assert report.ok, report.problems
    assert find_floating_fragments(repaired).fragments_removed == 0


def test_normalize_never_prunes_fragments():
    """Debris removal deletes geometry, so Normalization must not do it."""
    from src.mesh_repair import normalize_mesh

    verts, faces = _joined(_cube_arrays(), _open_patch())
    normalised = normalize_mesh(_as_o3d(verts, faces))
    assert len(normalised.triangles) == 14  # patch survives normalisation


# --------------------------------------------------------------------- #
# Pinch vertices (non-manifold vertex fan split)
# --------------------------------------------------------------------- #
def _pinched_spheres():
    """Two unit spheres touching at exactly one shared vertex.

    Watertight and edge-manifold, but the contact vertex is a pinch: its fan
    is two discs, not one. The spheres overlap around the contact, so the
    self-intersection check must stay off for this fixture.
    """
    import trimesh

    from src.mesh_like import MeshArrays

    a = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    b = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    pa = a.vertices[np.argmax(a.vertices[:, 2])]
    pb = b.vertices[np.argmin(b.vertices[:, 2])]
    b.apply_translation(pa - pb)  # b's bottom pole lands exactly on a's top
    both = trimesh.util.concatenate([a, b])
    both.merge_vertices()  # welds the poles into a single pinch vertex
    return MeshArrays(
        vertices=np.asarray(both.vertices, dtype=np.float64),
        triangles=np.asarray(both.faces, dtype=np.int64),
    )


def test_repair_splits_pinch_vertex_and_survives_reweld():
    """The fan split must beat every later weld, or it never took effect."""
    from src.mesh_repair import mesh_health, normalize_mesh, repair_mesh

    mesh = _pinched_spheres()
    before = mesh_health(mesh, check_self_intersections=False)
    assert before.watertight
    assert not before.vertex_manifold  # sanity: the pinch is real

    repaired = repair_mesh(mesh)
    after = mesh_health(repaired, check_self_intersections=False)
    assert after.ok, after.problems
    # exact-duplicate split copies would fuse straight back into the pinch,
    # so the fix must still show after another weld pass:
    again = normalize_mesh(repaired)
    assert mesh_health(again, check_self_intersections=False).vertex_manifold


# --------------------------------------------------------------------- #
# MeshLike shape guard
# --------------------------------------------------------------------- #
def test_raw_trimesh_operand_is_refused():
    """trimesh.Trimesh.triangles are corner coordinates, not indices.

    An int cast would silently scramble them into a garbage mesh, so every
    repair-module verb must raise instead of corrupting the input.
    """
    import pytest
    import trimesh

    from src.mesh_repair import (
        find_floating_fragments,
        is_watertight,
        mesh_health,
        normalize_mesh,
        remove_floating_fragments,
        repair_mesh,
    )

    tm = trimesh.creation.box()
    assert tm.triangles.shape == (12, 3, 3)  # the dangerous representation
    for fn in (
        is_watertight,
        mesh_health,
        find_floating_fragments,
        remove_floating_fragments,
        normalize_mesh,
        repair_mesh,
    ):
        with pytest.raises(TypeError, match="integer face indices"):
            fn(tm)
        assert len(tm.triangles) == 12  # input left intact
