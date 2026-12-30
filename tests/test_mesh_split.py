"""Tests for split_components (multi-part detection on import).

The behaviour guarded here was validated empirically against trimesh 4.11.5:
shells joined only at a point still separate (faces group by shared *edges*),
interpenetrating shells separate (no topological weld), and exactly coincident
duplicate shells collapse to single-triangle debris and are dropped whole.
"""

import numpy as np

from src.mesh_like import MeshArrays
from src.mesh_split import DEFAULT_MIN_TRIANGLES, SplitResult, split_components


def _sphere(radius=1.0, center=(0.0, 0.0, 0.0), subdivisions=2):
    """Watertight geodesic sphere as MeshArrays (subdiv 2 = 320 faces)."""
    import trimesh

    m = trimesh.creation.icosphere(subdivisions=subdivisions, radius=radius)
    verts = np.asarray(m.vertices, dtype=np.float64) + np.asarray(center, dtype=np.float64)
    return MeshArrays(vertices=verts, triangles=np.asarray(m.faces, dtype=np.int64))


def _raw_cube(offset=(0.0, 0.0, 0.0)):
    """Closed cube stored raw-STL style: three unshared vertices per triangle.

    36 vertices / 12 triangles - exactly what an unwelded export looks like.
    """
    h = 1.0
    corners = np.array(
        [
            [-h, -h, -h], [h, -h, -h], [h, h, -h], [-h, h, -h],
            [-h, -h, h], [h, -h, h], [h, h, h], [-h, h, h],
        ],
        dtype=np.float64,
    ) + np.asarray(offset, dtype=np.float64)
    faces = np.array(
        [
            [0, 2, 1], [0, 3, 2],  # bottom
            [4, 5, 6], [4, 6, 7],  # top
            [0, 1, 5], [0, 5, 4],  # front
            [1, 2, 6], [1, 6, 5],  # right
            [3, 7, 6], [3, 6, 2],  # back
            [0, 4, 7], [0, 7, 3],  # left
        ],
        dtype=np.int64,
    )
    verts = corners[faces].reshape(-1, 3)
    tris = np.arange(len(verts)).reshape(-1, 3)
    return MeshArrays(vertices=verts, triangles=tris)


def _bbox_center(verts):
    return (verts.min(axis=0) + verts.max(axis=0)) / 2.0


# --------------------------------------------------------------------- #
# single-mesh cases: nothing to offer
# --------------------------------------------------------------------- #
def test_single_solid_reports_single():
    res = split_components(_sphere())
    assert isinstance(res, SplitResult)
    assert res.single
    assert res.dropped == 0
    # The lone qualifying part is still handed back, whole.
    assert len(res.parts) == 1
    assert len(res.parts[0].triangles) == 320


def test_unwelded_raw_cube_is_one_part():
    # Welding is what keeps a raw STL from shattering into one component
    # per triangle.
    res = split_components(_raw_cube(), min_triangles=4)
    assert res.single
    assert len(res.parts) == 1
    assert len(res.parts[0].triangles) == 12
    assert res.dropped == 0


def test_empty_mesh_is_single():
    empty = MeshArrays(vertices=np.empty((0, 3)), triangles=np.empty((0, 3), dtype=np.int64))
    res = split_components(empty)
    assert res.single
    assert res.parts == []


def test_coincident_duplicate_shells_offer_nothing():
    # Exactly overlapping shells weld into degenerate single-triangle debris,
    # all of it under threshold: no split offered, the file loads unchanged.
    dup = MeshArrays(
        vertices=np.vstack([_sphere().vertices, _sphere().vertices]),
        triangles=np.vstack(
            [_sphere().triangles, _sphere().triangles + len(_sphere().vertices)]
        ),
    )
    res = split_components(dup)
    assert res.single
    assert res.parts == []


# --------------------------------------------------------------------- #
# multi-part cases
# --------------------------------------------------------------------- #
def test_two_separated_spheres_split_largest_first():
    big = _sphere(radius=6.0, center=(25.0, 0.0, 6.0), subdivisions=3)  # 1280 faces
    small = _sphere(radius=3.0, center=(-15.0, 10.0, 3.0))              # 320 faces
    debris = _sphere(radius=0.5, center=(0.0, 40.0, 0.5), subdivisions=0)  # 20 faces
    combined = MeshArrays(
        vertices=np.vstack([big.vertices, small.vertices, debris.vertices]),
        triangles=np.vstack(
            [
                big.triangles,
                small.triangles + len(big.vertices),
                debris.triangles + len(big.vertices) + len(small.vertices),
            ]
        ),
    )
    res = split_components(combined)
    assert not res.single
    assert [len(p.triangles) for p in res.parts] == [1280, 320]  # largest first
    assert res.dropped == 1  # the 20-face speck under DEFAULT_MIN_TRIANGLES
    assert DEFAULT_MIN_TRIANGLES > 20


def test_parts_keep_relative_placement():
    big = _sphere(radius=6.0, center=(25.0, 0.0, 6.0), subdivisions=3)
    small = _sphere(radius=3.0, center=(-15.0, 10.0, 3.0))
    combined = MeshArrays(
        vertices=np.vstack([big.vertices, small.vertices]),
        triangles=np.vstack([big.triangles, small.triangles + len(big.vertices)]),
    )
    res = split_components(combined)
    centres = np.array([_bbox_center(p.vertices) for p in res.parts])
    # Parts are returned largest first: big, then small - and no part is
    # re-centred; their offset to each other is exactly the authored one.
    np.testing.assert_allclose(centres, [[25.0, 0.0, 6.0], [-15.0, 10.0, 3.0]])


def test_parts_are_plain_mesharrays():
    big = _sphere(radius=6.0, center=(20.0, 0.0, 6.0), subdivisions=3)
    small = _sphere(radius=3.0, center=(-20.0, 0.0, 3.0))
    combined = MeshArrays(
        vertices=np.vstack([big.vertices, small.vertices]),
        triangles=np.vstack([big.triangles, small.triangles + len(big.vertices)]),
    )
    part = split_components(combined).parts[0]
    assert isinstance(part, MeshArrays)
    assert part.vertices.dtype == np.float64
    assert part.triangles.dtype == np.int64


def test_point_touching_shells_separate():
    # Faces group along shared edges, so shells meeting at a single point are
    # still independent parts.
    a = _sphere(center=(0.0, 0.0, 1.0))
    b = _sphere(center=(2.0, 0.0, 1.0))  # touches a at (1, 0, 1)
    combined = MeshArrays(
        vertices=np.vstack([a.vertices, b.vertices]),
        triangles=np.vstack([a.triangles, b.triangles + len(a.vertices)]),
    )
    res = split_components(combined)
    assert not res.single
    assert len(res.parts) == 2


def test_interpenetrating_shells_separate():
    # Overlapping geometry without a boolean union stays topologically two
    # components - the CAD program fused nothing, so neither do we.
    a = _sphere(center=(0.0, 0.0, 1.0))
    b = _sphere(center=(1.0, 0.0, 1.0))  # radius 1 each: shells cross
    combined = MeshArrays(
        vertices=np.vstack([a.vertices, b.vertices]),
        triangles=np.vstack([a.triangles, b.triangles + len(a.vertices)]),
    )
    res = split_components(combined)
    assert not res.single
    assert len(res.parts) == 2
    assert res.dropped == 0


# --------------------------------------------------------------------- #
# threshold
# --------------------------------------------------------------------- #
def test_min_triangles_threshold_is_honoured():
    big = _sphere(radius=6.0, center=(20.0, 0.0, 6.0), subdivisions=3)   # 1280
    small = _sphere(radius=3.0, center=(-20.0, 0.0, 3.0))                # 320
    combined = MeshArrays(
        vertices=np.vstack([big.vertices, small.vertices]),
        triangles=np.vstack([big.triangles, small.triangles + len(big.vertices)]),
    )
    res = split_components(combined, min_triangles=1000)
    assert [len(p.triangles) for p in res.parts] == [1280]
    assert res.dropped == 1
    assert res.single  # only one qualifier left: nothing to split
    assert res.min_triangles == 1000  # the result carries the threshold it cut at
