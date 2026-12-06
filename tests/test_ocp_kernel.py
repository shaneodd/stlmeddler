"""Seam tests for the OCP kernel (src/ocp_kernel.py).

Tests drive the kernel's public verbs only; where a test needs raw mechanism
(a plain box to boolean against) it goes through the ``bindings()`` escape
hatch, the same door clients use. Skips cleanly when cadquery-ocp is absent.
"""

import numpy as np
import pytest

trimesh = pytest.importorskip("trimesh")


@pytest.fixture(scope="module")
def ocp_available():
    from src.ocp_kernel import bindings

    try:
        bindings()
    except RuntimeError as e:
        pytest.skip(str(e))


# --------------------------------------------------------------------- #
# solid_from_triangles -> BuiltSolid
# --------------------------------------------------------------------- #
def test_closed_cube_builds_one_solid(ocp_available):
    from src.ocp_kernel import solid_from_triangles

    box = trimesh.creation.box(extents=[10.0, 8.0, 6.0])
    built = solid_from_triangles(box.vertices, box.faces, 1e-4)

    assert built.solids == 1
    assert built.closed is True


def test_open_patch_builds_no_solid(ocp_available):
    from src.ocp_kernel import solid_from_triangles

    verts = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, 10.0, 0.0], [0.0, 10.0, 0.0]])
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    built = solid_from_triangles(verts, faces, 1e-4)

    assert built.closed is False
    assert built.solids == 0


# --------------------------------------------------------------------- #
# cut / common — validated booleans (the IsDone trap buried)
# --------------------------------------------------------------------- #
def _box(x_offset: float = 0.0):
    """A 10mm cube with its corner at (x_offset, 0, 0), via the escape hatch."""
    from src.ocp_kernel import bindings

    gp = bindings().gp
    prim = bindings().prim
    return prim.BRepPrimAPI_MakeBox(
        gp.gp_Pnt(x_offset, 0.0, 0.0), gp.gp_Pnt(x_offset + 10.0, 10.0, 10.0)
    ).Shape()


def test_common_of_overlapping_boxes_keeps_overlap(ocp_available):
    from src.ocp_kernel import common, volume

    result = common(_box(0.0), _box(5.0))

    assert result is not None
    # Overlap of two 10mm cubes offset 5 along x: 10 x 10 x 5.
    assert volume(result) == pytest.approx(500.0, rel=1e-6)


def test_common_of_disjoint_boxes_is_none(ocp_available):
    from src.ocp_kernel import common

    assert common(_box(0.0), _box(50.0)) is None


def test_cut_removes_the_tool(ocp_available):
    from src.ocp_kernel import cut, volume

    result = cut(_box(0.0), _box(5.0))

    assert result is not None
    # 1000 - the same 10 x 10 x 5 overlap.
    assert volume(result) == pytest.approx(500.0, rel=1e-6)


def test_cut_with_disjoint_tool_keeps_solid(ocp_available):
    from src.ocp_kernel import cut, volume

    result = cut(_box(0.0), _box(50.0))

    assert result is not None
    assert volume(result) == pytest.approx(1000.0, rel=1e-6)


def test_cut_leaving_nothing_is_none(ocp_available):
    from src.ocp_kernel import cut

    # Cutting a solid with itself leaves no material: the validated boolean
    # refuses the empty result instead of handing back an empty compound.
    assert cut(_box(0.0), _box(0.0)) is None


# --------------------------------------------------------------------- #
# try_cylinder — MakeCylinder variant of the same trap
# --------------------------------------------------------------------- #
def test_try_cylinder_builds_measurable_cylinder(ocp_available):
    import math

    from src.ocp_kernel import try_cylinder, volume

    shape = try_cylinder((0.0, 0.0, -3.0), (0.0, 0.0, 1.0), radius=2.0, height=5.0)

    assert shape is not None
    assert volume(shape) == pytest.approx(math.pi * 2.0**2 * 5.0, rel=1e-6)


def test_try_cylinder_degenerate_radius_is_none(ocp_available):
    from src.ocp_kernel import try_cylinder

    assert try_cylinder((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), radius=0.0, height=5.0) is None


def test_try_cylinder_degenerate_height_is_none(ocp_available):
    from src.ocp_kernel import try_cylinder

    assert try_cylinder((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), radius=2.0, height=0.0) is None


# --------------------------------------------------------------------- #
# describe / write_and_verify — counting and the write→re-read ritual
# --------------------------------------------------------------------- #
def test_describe_counts_shape_subshapes(ocp_available):
    from src.ocp_kernel import describe, solid_from_triangles

    box = trimesh.creation.box(extents=[4.0, 4.0, 4.0])
    built = solid_from_triangles(box.vertices, box.faces, 1e-4)
    counts = describe(built.shape)

    assert counts.solids == 1
    assert counts.shells == 1
    assert counts.faces == 12  # one planar face per triangle; sewing keeps them split


def test_write_and_verify_round_trips_counts(tmp_path, ocp_available):
    from src.ocp_kernel import solid_from_triangles, write_and_verify

    box = trimesh.creation.box(extents=[10.0, 8.0, 6.0])
    built = solid_from_triangles(box.vertices, box.faces, 1e-4)
    written = write_and_verify(built.shape, str(tmp_path / "cube.step"))

    assert written.path == str(tmp_path / "cube.step")
    assert written.counts.solids == 1
    assert written.counts.shells >= 1
    assert written.counts.faces == 12


# --------------------------------------------------------------------- #
# holes_skipped — kernel rejections are reported, not swallowed
# --------------------------------------------------------------------- #
def _features_with_holes(holes):
    """A bare 20 x 20 x 10 mm bbox feature set carrying ``holes``."""
    from src.reconstruct import FeatureSet

    return FeatureSet(
        planes=[],
        holes=holes,
        bbox_min=(-10.0, -10.0, -5.0),
        bbox_max=(10.0, 10.0, 5.0),
        triangles=12,
    )


def _hole(axis_z=True, diameter=6.0):
    from src.reconstruct import DetectedHole

    return DetectedHole(
        center=(0.0, 0.0, 0.0),
        axis=(0.0, 0.0, 1.0) if axis_z else (1.0, 0.0, 0.0),
        raw_diameter=diameter,
        diameter=diameter,
        depth=10.0,
        is_through=True,
        concave=True,
        inlier_fraction=0.9,
        arc_deg=355.0,
    )


def test_zero_radius_hole_is_skipped_with_reason(tmp_path, ocp_available):
    from src.cad_build import features_to_step

    features = _features_with_holes([_hole(diameter=0.0)])
    result = features_to_step(features, str(tmp_path / "zero.step"))

    assert result.holes_cut == 0
    assert result.holes_skipped == ("zero radius",)
    assert "1 hole(s) skipped (zero radius)" in result.summary


def test_kernel_rejected_boolean_is_skipped_with_reason(tmp_path, ocp_available):
    from src.cad_build import features_to_step

    # A Ø60 through-cut swallows the whole 20 x 20 mm base: the kernel hands
    # back an empty result, which the validated boolean refuses.
    features = _features_with_holes([_hole(diameter=60.0)])
    result = features_to_step(features, str(tmp_path / "swallowed.step"))

    assert result.holes_cut == 0
    assert result.holes_skipped == ("boolean rejected by kernel",)
    assert "1 hole(s) skipped (boolean rejected by kernel)" in result.summary
    # The untouched bbox base still exports as a sound solid.
    assert result.watertight


def test_clean_build_reports_no_skipped_holes(tmp_path, ocp_available):
    from src.cad_build import features_to_step

    features = _features_with_holes([_hole(diameter=6.0)])
    result = features_to_step(features, str(tmp_path / "clean.step"))

    assert result.holes_cut == 1
    assert result.holes_skipped == ()
    assert "skipped" not in result.summary
