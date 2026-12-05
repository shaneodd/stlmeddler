"""Headless tests for the multi-object SceneModel backing the viewer.

These exercise object management, per-object transform isolation, cut
integration and export consistency without instantiating any Qt/OpenGL widget.
"""

import os
import tempfile

import numpy as np
import pytest


def _cube(size=1.0):
    from src.primitives import create_primitive
    return create_primitive("cube", size=size)


# --------------------------------------------------------------------- #
# Cut / boolean application (the composition MainWindow performs)
#
# The scene no longer owns composite cut/boolean methods: the GUI runs pure
# the mesh modules on a worker thread and applies results through notifying mutators.
# These helpers mirror that flow so the behavioral contract stays pinned at
# the model level without Qt.
# --------------------------------------------------------------------- #
def _unique_name(m, base):
    existing = {o.name for o in m.objects}
    if base not in existing:
        return base
    i = 1
    while f"{base}_{i}" in existing:
        i += 1
    return f"{base}_{i}"


def _apply_cut(m, z_height):
    """Cut the active object at ``z_height``; returns added names."""
    from src.mesh_boolean import cut_mesh_at_z

    obj = m.objects[m.active_index]
    base_name = obj.name
    bottom, top = cut_mesh_at_z(obj.world_mesh(), z_height)
    m.remove_object(m.active_index)
    added = []
    for piece, suffix in ((bottom, "_bottom"), (top, "_top")):
        if piece is not None and len(piece.vertices):
            idx = m.add_object(
                piece, name=_unique_name(m, f"{base_name}{suffix}"), auto_align=False
            )
            added.append(m.objects[idx].name)
    return added


def _apply_boolean(m, other_index, kind):
    """Boolean the active object (A) with another (B); returns result name.

    Invalid operands return None with the scene unchanged.
    """
    from src.mesh_boolean import boolean_difference, boolean_union

    active = m.active_index
    if not (0 <= active < len(m.objects)):
        return None
    if other_index == active or not (0 <= other_index < len(m.objects)):
        return None

    name_a = m.objects[active].name
    name_b = m.objects[other_index].name
    func = boolean_difference if kind == "difference" else boolean_union
    result = func(m.objects[active].world_mesh(), m.objects[other_index].world_mesh())

    m.remove_by_name(name_a)
    m.remove_by_name(name_b)
    idx = m.add_object(result, name=_unique_name(m, name_a), auto_align=False)
    return m.objects[idx].name


# --------------------------------------------------------------------- #
# Object management
# --------------------------------------------------------------------- #
def test_add_get_set_active_roundtrip():
    from src.gui.scene import SceneModel

    s = SceneModel()
    i0 = s.add_object(_cube(), name="A")
    i1 = s.add_object(_cube(), name="B")

    assert (i0, i1) == (0, 1)
    assert len(s.get_objects()) == 2
    assert s.active_index == i1  # last added becomes active
    assert s.get_index("A") == 0 and s.get_index("B") == 1

    s.set_active(0)
    assert s.active_index == 0


def test_remove_object_updates_selection():
    from src.gui.scene import SceneModel

    s = SceneModel()
    s.add_object(_cube(), name="A")
    s.add_object(_cube(), name="B")
    s.add_object(_cube(), name="C")
    s.set_active(2)

    s.remove_object(2)
    assert len(s.get_objects()) == 2
    assert s.active_index == 1
    assert s.get_index("C") == -1

    # remove_by_name path
    assert s.remove_by_name("A") is True
    assert s.get_index("A") == -1
    assert s.remove_by_name("missing") is False


def test_add_object_rejects_non_mesh():
    from src.gui.scene import SceneModel

    s = SceneModel()
    with pytest.raises(TypeError):
        s.add_object(object())


# --------------------------------------------------------------------- #
# Transform isolation
# --------------------------------------------------------------------- #
def test_translate_only_affects_active_object():
    from src.gui.scene import SceneModel

    s = SceneModel()
    s.add_object(_cube(), name="A")
    s.add_object(_cube(), name="B")  # active

    before_a = s.transformed_vertices(0).copy()
    s.translate([5.0, 0.0, 0.0])  # applies to active (B)

    after_a = s.transformed_vertices(0)
    assert np.allclose(before_a, after_a), "object A must not move"

    moved_x = s.transformed_vertices(1)[:, 0] - before_a[:, 0]
    assert np.allclose(moved_x, 5.0)


def test_rotate_only_affects_active_object():
    from src.gui.scene import SceneModel

    s = SceneModel()
    s.add_object(_cube(), name="A")
    s.add_object(_cube(size=1.5), name="B")  # active

    before_a = s.transformed_vertices(0).copy()
    s.rotate([0, 0, 1], np.pi / 2)  # rotate B by 90 deg about Z

    assert np.allclose(before_a, s.transformed_vertices(0)), "A must be untouched"
    # A rotated cube's world vertices differ from its unrotated ones.
    assert not np.allclose(s.transformed_vertices(1), before_a)


def test_align_active_to_plate_sets_min_z_zero():
    from src.gui.scene import SceneModel
    from src.mesh_like import MeshArrays

    s = SceneModel()
    cube = _cube(size=2.0)
    # Lift the mesh so it floats above the plate.
    v = np.asarray(cube.vertices).copy()
    v[:, 2] += 10.0
    lifted = MeshArrays(v, np.asarray(cube.triangles))

    s.add_object(lifted, auto_align=False)
    assert s.transformed_vertices(0)[:, 2].min() == pytest.approx(10.0)

    s.align_active_to_plate()
    assert s.transformed_vertices(0)[:, 2].min() == pytest.approx(0.0)


# --------------------------------------------------------------------- #
# Cut integration
# --------------------------------------------------------------------- #
def test_cut_produces_two_distinct_named_objects():
    from src.gui.scene import SceneModel

    s = SceneModel()
    s.add_object(_cube(size=2.0), name="block")  # spans z[0,2] after align
    added = _apply_cut(s, 1.0)

    assert len(added) == 2
    names = {o.name for o in s.get_objects()}
    assert "block_bottom" in names and "block_top" in names
    assert "block" not in names  # original replaced


def test_cut_outside_bounds_yields_single_part():
    from src.gui.scene import SceneModel

    s = SceneModel()
    s.add_object(_cube(size=2.0), name="block")
    added = _apply_cut(s, 100.0)  # plane above the whole mesh

    assert len(added) == 1
    assert s.get_index("block_bottom") >= 0


# --------------------------------------------------------------------- #
# Export consistency
# --------------------------------------------------------------------- #
def test_export_reflects_transformed_arrangement():
    from src.gui.scene import SceneModel
    from src.mesh_io import load_mesh, save_mesh

    s = SceneModel()
    s.add_object(_cube(size=1.0), name="A")
    world_before = s.transformed_vertices(0)

    path = tempfile.mktemp(suffix=".stl")
    try:
        save_mesh(s.merged_mesh(), path)
        reloaded = np.asarray(load_mesh(path).vertices)
        # Reloaded bounds match the on-screen (transformed) geometry.
        assert reloaded.min(axis=0) == pytest.approx(world_before.min(axis=0), abs=1e-3)
        assert reloaded.max(axis=0) == pytest.approx(world_before.max(axis=0), abs=1e-3)

        # Move the object and confirm the exported geometry follows it.
        s.translate([5.0, 0.0, 0.0])
        save_mesh(s.merged_mesh(), path)
        reloaded2 = np.asarray(load_mesh(path).vertices)
        assert reloaded2.max(axis=0)[0] == pytest.approx(
            world_before.max(axis=0)[0] + 5.0, abs=1e-3
        )
    finally:
        if os.path.exists(path):
            os.unlink(path)


def test_merged_mesh_combines_all_objects():
    from src.gui.scene import SceneModel

    s = SceneModel()
    s.add_object(_cube(), name="A")   # 8 verts
    s.add_object(_cube(), name="B")   # 8 verts
    merged = s.merged_mesh()
    assert len(merged.vertices) == 16
    assert len(merged.triangles) == 24


# --------------------------------------------------------------------- #
# Project persistence (.stlproj)
# --------------------------------------------------------------------- #
def test_project_roundtrip_preserves_state(tmp_path):
    from src.gui.scene import SceneModel

    m = SceneModel()
    m.add_object(_cube(), name="A")
    m.add_object(_cube(size=1.5), name="B")  # active
    m.rotate([0, 0, 1], np.pi / 4)
    m.translate([3.0, -2.0, 5.0])
    m.set_active(0)

    snap = [
        (o.name, tuple(o.color), o.rot_x, o.trans_z, np.asarray(o.verts).copy())
        for o in m.objects
    ]
    path = str(tmp_path / "proj.stlproj")
    m.save_project(path)
    loaded = SceneModel.load_project(path)

    assert len(loaded.objects) == 2
    assert loaded.active_index == 0
    for (name, color, rx, tz, verts), obj in zip(snap, loaded.objects, strict=True):
        assert obj.name == name
        assert np.allclose(color, obj.color)
        assert obj.rot_x == pytest.approx(rx)
        assert obj.trans_z == pytest.approx(tz)
        assert np.allclose(verts, obj.verts)


def test_project_roundtrip_with_cut_parts(tmp_path):
    from src.gui.scene import SceneModel

    m = SceneModel()
    m.add_object(_cube(size=2.0), name="block")  # spans z[0,2] after align
    added = _apply_cut(m, 1.0)
    assert len(added) == 2

    before_bounds = np.asarray(m.merged_mesh().vertices).max(axis=0)
    path = str(tmp_path / "cut.stlproj")
    m.save_project(path)
    loaded = SceneModel.load_project(path)

    names = {o.name for o in loaded.objects}
    assert {"block_bottom", "block_top"} == names
    after_bounds = np.asarray(loaded.merged_mesh().vertices).max(axis=0)
    assert np.allclose(before_bounds, after_bounds, atol=1e-6)


def test_empty_project_roundtrip(tmp_path):
    from src.gui.scene import SceneModel

    m = SceneModel()
    path = str(tmp_path / "empty.stlproj")
    m.save_project(path)
    loaded = SceneModel.load_project(path)
    assert len(loaded.objects) == 0
    assert loaded.active_index == -1


def test_matrix_override_baked_on_save(tmp_path):
    from src.gui.scene import SceneModel

    m = SceneModel()
    m.add_object(_cube(), name="C")
    M = np.eye(4)
    M[0, 3] = 10.0  # translate +X via override
    m.apply_transform(M)

    world_before = m.transformed_vertices(0).copy()
    path = str(tmp_path / "override.stlproj")
    m.save_project(path)
    loaded = SceneModel.load_project(path)

    # Override baked into base geometry; transform emitted as identity.
    assert np.allclose(loaded.objects[0].verts, world_before)
    assert loaded.objects[0].trans_x == pytest.approx(0.0)


# --------------------------------------------------------------------- #
# Object-to-object booleans
# --------------------------------------------------------------------- #
def _two_overlapping_boxes():
    from src.gui.scene import SceneModel

    m = SceneModel()
    # Native-cornered boxes overlap; auto_align=False keeps their coordinates.
    m.add_object(_cube(size=2.0), name="A", auto_align=False)
    m.add_object(_cube(size=1.0), name="B", auto_align=False)
    m.set_active(0)  # A is operand A, B (index 1) is the other operand
    return m


def test_boolean_union_consumes_both_operands():
    m = _two_overlapping_boxes()
    result = _apply_boolean(m, 1, "union")

    assert result == "A"
    assert len(m.objects) == 1
    assert m.objects[0].name == "A"
    assert len(m.objects[0].verts) > 0


def test_boolean_difference_consumes_both_operands():
    m = _two_overlapping_boxes()
    result = _apply_boolean(m, 1, "difference")

    assert result == "A"
    assert len(m.objects) == 1
    assert len(m.objects[0].verts) > 0


def test_boolean_removal_is_index_order_independent():
    # Active is the LAST object (B); operand A has a lower index. Removal by name
    # must still consume both and name the result after the active operand (B).
    from src.gui.scene import SceneModel

    m = SceneModel()
    m.add_object(_cube(size=2.0), name="A", auto_align=False)
    m.add_object(_cube(size=1.0), name="B", auto_align=False)
    m.set_active(1)  # B active, A (index 0) is the other operand

    result = _apply_boolean(m, 0, "union")
    assert result == "B"
    assert len(m.objects) == 1


def test_boolean_invalid_operand_index_is_noop():
    m = _two_overlapping_boxes()
    before = [o.name for o in m.objects]

    # self index (active is 0) and out-of-range both return None, scene unchanged.
    assert _apply_boolean(m, 0, "union") is None
    assert _apply_boolean(m, 99, "difference") is None
    assert [o.name for o in m.objects] == before


def test_cut_pieces_are_watertight_volumes():
    """Regression: cut halves must be proper volumes (consistent winding) so they can
    feed booleans/slicers. The old per-face flip heuristic broke winding."""
    import trimesh

    from src.gui.scene import SceneModel

    m = SceneModel()
    m.add_object(_cube(size=2.0), name="A")
    added = _apply_cut(m, 1.0)
    assert len(added) == 2
    for i, o in enumerate(m.objects):
        tri = trimesh.Trimesh(vertices=m.transformed_vertices(i), faces=o.tris, process=False)
        assert tri.is_watertight and tri.is_volume, (o.name, tri.is_winding_consistent)


def test_boolean_after_cut_and_move_succeeds():
    """Regression: cutting then moving a part and booleaning it with another object
    used to raise 'Not all meshes are volumes!'."""
    from src.gui.scene import SceneModel

    for kind in ("union", "difference"):
        m = SceneModel()
        m.add_object(_cube(size=2.0), name="A")
        added = _apply_cut(m, 1.0)
        m.add_object(_cube(size=3.0), name="B", auto_align=False)

        part = added[0]
        m.set_active(m.get_index(part))
        m.translate([4.0, -2.0, 1.5])
        result = _apply_boolean(m, m.get_index("B"), kind)

        names = [o.name for o in m.objects]
        assert result == part, (kind, result)
        assert len(names) == 2 and "B" not in names, (kind, names)


# --------------------------------------------------------------------- #
# Click-to-select ray casting (SceneModel.hit_test)
# --------------------------------------------------------------------- #
def test_hit_test_selects_nearest_object():
    from src.gui.scene import SceneModel

    m = SceneModel()
    m.add_object(_cube(size=2.0), name="A", auto_align=False)  # near: z 0..2
    m.add_object(_cube(size=2.0), name="B", auto_align=False)
    m.set_active(1)
    m.translate([0, 0, -5])  # B far: z -5..-3

    origin = np.array([1.0, 1.0, 5.0])
    direction = np.array([0.0, 0.0, -1.0])
    hit = m.hit_test(origin, direction)  # A is nearer along the ray
    assert hit is not None and hit[0] == 0

    m.remove_by_name("A")
    hit = m.hit_test(origin, direction)  # now B (index 0)
    assert hit is not None and hit[0] == 0


def test_hit_test_miss_and_empty():
    from src.gui.scene import SceneModel

    m = SceneModel()
    m.add_object(_cube(size=2.0), name="A", auto_align=False)
    assert m.hit_test(np.array([50.0, 50.0, 5.0]), np.array([0.0, 0.0, -1.0])) is None
    assert SceneModel().hit_test(np.array([0.0, 0.0, 5.0]), np.array([0.0, 0.0, -1.0])) is None


def test_hit_test_degenerate_direction_is_none():
    from src.gui.scene import SceneModel

    m = SceneModel()
    m.add_object(_cube(size=2.0), name="A", auto_align=False)
    assert m.hit_test(np.array([1.0, 1.0, 5.0]), np.array([0.0, 0.0, 0.0])) is None


# --------------------------------------------------------------------- #
# Face-to-plate alignment (SceneModel.align_face_to_plate)
# --------------------------------------------------------------------- #
def _box():
    """2(x) x 2(y) x 3(z) axis-aligned box, z 0..3, outward winding.

    Triangle rows: 0-1 bottom (-Z), 2-3 top (+Z), 4-5 y=0 (-Y),
    6-7 y=2 (+Y), 8-9 x=0 (-X), 10-11 x=2 (+X).
    """
    from types import SimpleNamespace

    verts = np.array(
        [
            [0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0],
            [0, 0, 3], [2, 0, 3], [2, 2, 3], [0, 2, 3],
        ], dtype=float
    )
    tris = np.array(
        [
            [0, 2, 1], [0, 3, 2],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [0, 4, 7], [0, 7, 3],
            [1, 2, 6], [1, 6, 5],
        ]
    )
    return SimpleNamespace(vertices=verts, triangles=tris)


def _face_world_normal(m, obj_index, tri_index):
    obj = m.objects[obj_index]
    M = obj.model_matrix()
    tri = obj.tris[tri_index]
    v = obj.verts
    n = np.cross(v[tri[1]] - v[tri[0]], v[tri[2]] - v[tri[0]])
    n = (M[:3, :3] @ n)
    return n / np.linalg.norm(n)


def test_align_face_to_plate_top_face_flips_box_flat():
    from src.gui.scene import SceneModel

    m = SceneModel()
    m.add_object(_box(), name="box", auto_align=False)
    assert m.align_face_to_plate(2)  # top face (normal +Z) becomes the bottom

    world = m.transformed_vertices(0)
    assert np.allclose(_face_world_normal(m, 0, 2), [0.0, 0.0, -1.0], atol=1e-9)
    tri_verts = world[m.objects[0].tris[2]]
    assert np.allclose(tri_verts[:, 2], 0.0, atol=1e-9)  # clicked face on the plate
    assert world[:, 2].min() >= -1e-9  # nothing below the plate
    extents = sorted(world.max(axis=0) - world.min(axis=0))
    assert np.allclose(extents, [2.0, 2.0, 3.0])  # box still axis-aligned


def test_align_face_to_plate_side_face_lays_box_down():
    from src.gui.scene import SceneModel

    m = SceneModel()
    m.add_object(_box(), name="box", auto_align=False)
    assert m.align_face_to_plate(10)  # x=2 side face

    world = m.transformed_vertices(0)
    assert np.allclose(_face_world_normal(m, 0, 10), [0.0, 0.0, -1.0], atol=1e-9)
    tri_verts = world[m.objects[0].tris[10]]
    assert np.allclose(tri_verts[:, 2], 0.0, atol=1e-9)
    assert world[:, 2].min() >= -1e-9
    extents = sorted(world.max(axis=0) - world.min(axis=0))
    assert np.allclose(extents, [2.0, 2.0, 3.0])
    # longest face edge snapped to an axis -> rotation columns are +-unit axes
    R = m.objects[0].model_matrix()[:3, :3]
    assert np.allclose(np.sort(np.abs(R), axis=0)[-1], 1.0, atol=1e-9)
    assert np.allclose(np.sort(np.abs(R), axis=0)[:-1], 0.0, atol=1e-9)


def test_align_face_to_plate_snaps_yaw_of_rotated_object():
    from src.gui.scene import SceneModel

    m = SceneModel()
    m.add_object(_box(), name="box", auto_align=False)
    a = np.pi / 4.0
    yaw = np.eye(4)
    yaw[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    m.apply_transform(yaw)

    assert m.align_face_to_plate(10)
    world = m.transformed_vertices(0)
    extents = sorted(world.max(axis=0) - world.min(axis=0))
    assert np.allclose(extents, [2.0, 2.0, 3.0])  # snapped back to axis-aligned


def test_align_face_to_plate_view_dir_fixes_inside_out_winding():
    from types import SimpleNamespace

    from src.gui.scene import SceneModel

    box = _box()
    inside_out = SimpleNamespace(
        vertices=box.vertices,
        triangles=box.triangles[:, ::-1],  # flip winding: normals point inward
    )
    m = SceneModel()
    m.add_object(inside_out, name="box", auto_align=False)

    # Top face clicked from above; without the hint its (inward) normal already
    # matches the target, so the box stays put with the face on top.
    assert m.align_face_to_plate(2)
    world = m.transformed_vertices(0)
    assert np.allclose(world[m.objects[0].tris[2]][:, 2], 3.0, atol=1e-9)

    # With the view direction (looking down), the normal is treated as inside-out.
    assert m.align_face_to_plate(2, view_dir=(0.0, 0.0, -1.0))
    world = m.transformed_vertices(0)
    assert np.allclose(world[m.objects[0].tris[2]][:, 2], 0.0, atol=1e-9)
    assert world[:, 2].min() >= -1e-9


def test_align_face_to_plate_invalid_inputs_return_false():
    from src.gui.scene import SceneModel

    m = SceneModel()
    m.add_object(_box(), name="box", auto_align=False)
    assert not m.align_face_to_plate(999)
    assert not m.align_face_to_plate(0, index=5)
    assert SceneModel().align_face_to_plate(0) is False


def test_align_face_to_plate_keeps_euler_transform_in_sync():
    from src.gui.scene import SceneModel

    m = SceneModel()
    m.add_object(_box(), name="box", auto_align=False)
    m.apply_transform(np.eye(4))  # force a matrix_override first
    assert m.objects[0].matrix_override is not None
    assert m.align_face_to_plate(10)
    assert m.objects[0].matrix_override is None  # decomposed back to euler + translation
    # Euler + translation still reproduce the aligned pose: clicked face on the plate.
    world = m.transformed_vertices(0)
    tri_verts = world[m.objects[0].tris[10]]
    assert np.allclose(tri_verts[:, 2], 0.0, atol=1e-9)


# --------------------------------------------------------------------- #
# Center-on-plate (SceneModel.center_active_on_plate)
# --------------------------------------------------------------------- #
def _centered_bounds(m, idx=0):
    world = m.transformed_vertices(idx)
    bmin, bmax = world.min(axis=0), world.max(axis=0)
    return (bmin + bmax) / 2.0, float(bmin[2])


def test_center_on_plate_moves_offcenter_object_to_origin():
    from src.gui.scene import SceneModel

    m = SceneModel()
    m.add_object(_box(), name="box", auto_align=False)
    m.translate([10.0, 20.0, 5.0])
    assert m.center_active_on_plate()

    center, min_z = _centered_bounds(m)
    assert np.allclose(center[:2], [0.0, 0.0], atol=1e-9)
    assert abs(min_z) < 1e-9  # resting on the plate
    # Box spans 0..2 in its local frame, so its centre sits at local (1, 1).
    t = m.get_transform()
    assert abs(t.trans_x - (-1.0)) < 1e-9 and abs(t.trans_y - (-1.0)) < 1e-9


def test_center_on_plate_keeps_rotation():
    from src.gui.scene import SceneModel

    m = SceneModel()
    m.add_object(_box(), name="box", auto_align=False)
    m.rotate([0.0, 0.0, 1.0], np.pi / 4.0)
    rot_before = (m.objects[0].rot_x, m.objects[0].rot_y, m.objects[0].rot_z)
    m.translate([7.0, -3.0, 0.0])

    assert m.center_active_on_plate()
    assert (m.objects[0].rot_x, m.objects[0].rot_y, m.objects[0].rot_z) == rot_before
    center, min_z = _centered_bounds(m)
    assert np.allclose(center[:2], [0.0, 0.0], atol=1e-9)
    assert abs(min_z) < 1e-9


def test_center_on_plate_decomposes_matrix_override():
    from src.gui.scene import SceneModel

    m = SceneModel()
    m.add_object(_box(), name="box", auto_align=False)
    a = np.pi / 4.0
    yaw = np.eye(4)
    yaw[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    yaw[0, 3] = 50.0
    m.apply_transform(yaw)  # forces matrix_override
    assert m.objects[0].matrix_override is not None

    assert m.center_active_on_plate()
    assert m.objects[0].matrix_override is None
    center, min_z = _centered_bounds(m)
    assert np.allclose(center[:2], [0.0, 0.0], atol=1e-9)
    assert abs(min_z) < 1e-9


def test_center_on_plate_only_moves_active_object():
    from src.gui.scene import SceneModel

    m = SceneModel()
    m.add_object(_box(), name="A", auto_align=False)
    m.add_object(_box(), name="B", auto_align=False)
    m.translate([9.0, 9.0, 0.0])  # applies to active (B)
    before_a = m.transformed_vertices(0).copy()

    assert m.center_active_on_plate()
    assert np.allclose(m.transformed_vertices(0), before_a)  # A untouched
    center, _ = _centered_bounds(m, 1)
    assert np.allclose(center[:2], [0.0, 0.0], atol=1e-9)


def test_center_on_plate_invalid_returns_false():
    from src.gui.scene import SceneModel

    assert SceneModel().center_active_on_plate() is False
    m = SceneModel()
    m.add_object(_box(), name="box", auto_align=False)
    assert m.center_active_on_plate(index=7) is False


# --------------------------------------------------------------------- #
# pick_surface (exact hit point for measuring)
# --------------------------------------------------------------------- #
def test_pick_surface_returns_exact_world_point():
    from src.gui.scene import SceneModel

    m = SceneModel()
    m.add_object(_box(), name="box", auto_align=False)  # spans z 0..3
    hit = m.pick_surface(np.array([1.0, 1.0, 10.0]), np.array([0.0, 0.0, -1.0]))
    assert hit is not None
    obj_index, tri_row, point = hit
    assert obj_index == 0 and 0 <= tri_row < len(m.objects[0].tris)
    assert np.allclose(point, [1.0, 1.0, 3.0], atol=1e-9)  # lands on the top face


def test_pick_surface_miss_returns_none():
    from src.gui.scene import SceneModel

    m = SceneModel()
    m.add_object(_box(), name="box", auto_align=False)
    assert m.pick_surface(np.array([99.0, 99.0, 5.0]), np.array([0.0, 0.0, -1.0])) is None
    assert m.pick_surface(np.array([1.0, 1.0, 5.0]), np.array([0.0, 0.0, 0.0])) is None


# --------------------------------------------------------------------- #
# Resize: per-axis scale and mm dimensions (SceneModel)
# --------------------------------------------------------------------- #
def test_new_object_defaults_to_unit_scale():
    from src.gui.scene import SceneModel

    s = SceneModel()
    s.add_object(_box(), name="box", auto_align=False)
    t = s.get_transform()
    assert (t.scale_x, t.scale_y, t.scale_z) == (1.0, 1.0, 1.0)
    assert s.get_dimensions() == pytest.approx((2.0, 2.0, 3.0))


def test_set_scale_scales_world_vertices():
    from src.gui.scene import SceneModel

    s = SceneModel()
    s.add_object(_box(), name="box", auto_align=False)
    s.set_scale(sx=2.0)
    world = s.transformed_vertices(0)
    assert np.allclose(world.max(axis=0), [4.0, 2.0, 3.0])
    assert s.get_dimensions() == pytest.approx((4.0, 2.0, 3.0))


def test_set_scale_ignores_non_positive_factors():
    from src.gui.scene import SceneModel

    s = SceneModel()
    s.add_object(_box(), name="box", auto_align=False)
    s.set_scale(sx=0.0, sy=-1.0)
    assert s.get_dimensions() == pytest.approx((2.0, 2.0, 3.0))


def test_scale_only_affects_active_object():
    from src.gui.scene import SceneModel

    s = SceneModel()
    s.add_object(_box(), name="A", auto_align=False)
    s.add_object(_box(), name="B", auto_align=False)  # active
    before_a = s.transformed_vertices(0).copy()

    s.set_scale(sx=3.0)
    assert np.allclose(s.transformed_vertices(0), before_a)
    assert s.get_dimensions(0) == pytest.approx((2.0, 2.0, 3.0))
    assert s.get_dimensions(1) == pytest.approx((6.0, 2.0, 3.0))


def test_set_dimensions_hits_exact_mm_size():
    from src.gui.scene import SceneModel

    s = SceneModel()
    s.add_object(_box(), name="box", auto_align=False)
    assert s.set_dimensions(width=10.0, depth=5.0, height=6.0)
    assert s.get_dimensions() == pytest.approx((10.0, 5.0, 6.0))
    world = s.transformed_vertices(0)
    assert np.allclose(world.max(axis=0) - world.min(axis=0), [10.0, 5.0, 6.0], atol=1e-9)


def test_dimensions_rotation_independent():
    from src.gui.scene import SceneModel

    s = SceneModel()
    s.add_object(_box(), name="box", auto_align=False)
    before = s.get_dimensions()
    s.rotate([0, 0, 1], np.pi / 3)
    assert s.get_dimensions() == pytest.approx(before)


def test_dimensions_roundtrip_after_scale():
    from src.gui.scene import SceneModel

    s = SceneModel()
    s.add_object(_box(), name="box", auto_align=False)
    s.set_scale(sy=0.25)
    w, d, h = s.get_dimensions()
    assert s.set_dimensions(width=w, depth=d, height=h)
    assert s.get_dimensions() == pytest.approx((w, d, h))


def test_set_dimensions_skips_degenerate_axis():
    from src.gui.scene import SceneModel

    s = SceneModel()
    s.add_object(_box(), name="plate")
    # Flatten Z so the local extent is zero.
    flat = s.objects[0].verts.copy()
    flat[:, 2] = 0.0
    s.objects[0].set_geometry(flat, s.objects[0].tris)

    assert s.set_dimensions(width=4.0, height=2.0)  # height must be skipped
    assert s.objects[0].scale_z == pytest.approx(1.0)
    w, _d, h = s.get_dimensions()
    assert w == pytest.approx(4.0) and h == pytest.approx(0.0)


def test_set_dimensions_no_object_returns_false():
    from src.gui.scene import SceneModel

    assert SceneModel().set_dimensions(width=5.0) is False


def test_project_scale_roundtrip(tmp_path):
    from src.gui.scene import SceneModel

    m = SceneModel()
    m.add_object(_box(), name="box", auto_align=False)
    m.set_scale(sx=2.0, sy=0.5)
    path = str(tmp_path / "scaled.stlproj")
    m.save_project(path)

    loaded = SceneModel.load_project(path)
    obj = loaded.objects[0]
    assert (obj.scale_x, obj.scale_y, obj.scale_z) == (2.0, 0.5, 1.0)
    assert loaded.get_dimensions() == pytest.approx((4.0, 1.0, 3.0))


def test_project_without_scale_loads_as_unit(tmp_path):
    import io
    import json
    import zipfile

    import numpy as np

    from src.gui.scene import SceneModel

    # Hand-build a v1 manifest that predates the scale fields.
    m = SceneModel()
    m.add_object(_box(), name="box", auto_align=False)
    verts, tris = m.objects[0].verts, m.objects[0].tris
    path = str(tmp_path / "legacy.stlproj")
    with zipfile.ZipFile(path, "w") as zf:
        buf = io.BytesIO()
        np.savez(buf, verts=verts, tris=tris)
        zf.writestr("parts/0.npz", buf.getvalue())
        entry = {
            "name": "box", "color": [1.0, 1.0, 1.0],
            "rot_x": 0.0, "rot_y": 0.0, "rot_z": 0.0,
            "trans_x": 0.0, "trans_y": 0.0, "trans_z": 0.0,
            "mesh": "parts/0.npz",
        }
        zf.writestr(
            "manifest.json", json.dumps({"version": 1, "active_index": 0, "objects": [entry]})
        )

    loaded = SceneModel.load_project(path)
    obj = loaded.objects[0]
    assert (obj.scale_x, obj.scale_y, obj.scale_z) == (1.0, 1.0, 1.0)
    assert loaded.get_dimensions() == pytest.approx((2.0, 2.0, 3.0))


def test_matrix_override_bake_clears_scale_on_save(tmp_path):
    from src.gui.scene import SceneModel

    m = SceneModel()
    m.add_object(_box(), name="box", auto_align=False)
    m.set_scale(sx=3.0)
    M = np.eye(4)
    M[0, 3] = 7.0
    m.apply_transform(M)  # override composes the pending scale: x 0..6 then +7

    path = str(tmp_path / "override_scale.stlproj")
    m.save_project(path)
    loaded = SceneModel.load_project(path)
    obj = loaded.objects[0]
    assert (obj.scale_x, obj.scale_y, obj.scale_z) == (1.0, 1.0, 1.0)
    assert np.allclose(loaded.transformed_vertices(0)[:, 0].max(), 13.0)  # 3*2 + 7


# --------------------------------------------------------------------- #
# Untrusted project files (security hardening: malformed input + zip bombs)
# --------------------------------------------------------------------- #
def _write_raw_project(path, manifest_json, parts=None):
    """Hand-build a .stlproj zip with arbitrary manifest bytes and mesh parts."""
    import zipfile

    with zipfile.ZipFile(path, "w") as zf:
        if manifest_json is not None:
            zf.writestr("manifest.json", manifest_json)
        for name, blob in (parts or {}).items():
            zf.writestr(name, blob)


def _npz_blob(verts=None, tris=None):
    import io

    import numpy as np

    buf = io.BytesIO()
    np.savez(
        buf,
        verts=np.zeros((4, 3)) if verts is None else verts,
        tris=np.array([[0, 1, 2]]) if tris is None else tris,
    )
    return buf.getvalue()


def test_load_project_rejects_missing_manifest(tmp_path):
    from src.gui.scene import SceneModel

    path = tmp_path / "no_manifest.stlproj"
    _write_raw_project(path, None)
    with pytest.raises(ValueError, match="no manifest.json"):
        SceneModel.load_project(str(path))


def test_load_project_rejects_bad_json(tmp_path):
    from src.gui.scene import SceneModel

    path = tmp_path / "bad_json.stlproj"
    _write_raw_project(path, "{not json")
    with pytest.raises(ValueError, match="unreadable manifest"):
        SceneModel.load_project(str(path))


def test_load_project_rejects_non_dict_manifest(tmp_path):
    from src.gui.scene import SceneModel

    path = tmp_path / "list_manifest.stlproj"
    _write_raw_project(path, "[1, 2, 3]")
    with pytest.raises(ValueError, match="not a JSON object"):
        SceneModel.load_project(str(path))


def test_load_project_rejects_non_list_objects(tmp_path):
    from src.gui.scene import SceneModel

    path = tmp_path / "bad_objects.stlproj"
    _write_raw_project(path, '{"version": 1, "objects": "nope"}')
    with pytest.raises(ValueError, match="'objects' is not a list"):
        SceneModel.load_project(str(path))


def test_load_project_rejects_entry_missing_keys(tmp_path):
    """Regression: raw KeyError leaked from the manifest loop (PoC A)."""
    from src.gui.scene import SceneModel

    path = tmp_path / "missing_key.stlproj"
    _write_raw_project(path, '{"version": 1, "objects": [{"name": "x"}]}')
    with pytest.raises(ValueError, match="missing key"):
        SceneModel.load_project(str(path))


def test_load_project_rejects_missing_mesh_part(tmp_path):
    from src.gui.scene import SceneModel

    path = tmp_path / "missing_part.stlproj"
    _write_raw_project(
        path, '{"version": 1, "objects": [{"name": "x", "color": [1, 0, 0], "mesh": "gone.npz"}]}'
    )
    with pytest.raises(ValueError, match="unreadable mesh part"):
        SceneModel.load_project(str(path))


def test_load_project_rejects_garbage_mesh_bytes(tmp_path):
    from src.gui.scene import SceneModel

    path = tmp_path / "garbage_part.stlproj"
    _write_raw_project(
        path,
        '{"version": 1, "objects": [{"name": "x", "color": [1, 0, 0], "mesh": "p.npz"}]}',
        parts={"p.npz": b"definitely not an npz"},
    )
    with pytest.raises(ValueError, match="is invalid"):
        SceneModel.load_project(str(path))


def test_load_project_rejects_non_nx3_arrays(tmp_path):
    from src.gui.scene import SceneModel

    path = tmp_path / "bad_shape.stlproj"
    _write_raw_project(
        path,
        '{"version": 1, "objects": [{"name": "x", "color": [1, 0, 0], "mesh": "p.npz"}]}',
        parts={"p.npz": _npz_blob(verts=np.zeros((4, 2)))},
    )
    with pytest.raises(ValueError, match="Nx3"):
        SceneModel.load_project(str(path))


def test_load_project_rejects_bad_color_length(tmp_path):
    from src.gui.scene import SceneModel

    path = tmp_path / "bad_color.stlproj"
    _write_raw_project(
        path,
        '{"version": 1, "objects": [{"name": "x", "color": [1, 0], "mesh": "p.npz"}]}',
        parts={"p.npz": _npz_blob()},
    )
    with pytest.raises(ValueError, match="3 components"):
        SceneModel.load_project(str(path))


def test_load_project_rejects_zip_bomb_budget(tmp_path, monkeypatch):
    """Regression: a small file could decompress without limit (PoC B).

    Instead of writing 512 MiB of zeros in the test, shrink the budget so an
    ordinary project exceeds it; the check happens on the *declared* size
    before any decompression.
    """
    import src.gui.scene as scene_mod
    from src.gui.scene import SceneModel
    from src.primitives import create_primitive

    path = tmp_path / "bomb.stlproj"
    m = SceneModel()
    m.add_object(create_primitive("cube"), name="A")
    m.save_project(str(path))

    monkeypatch.setattr(scene_mod, "_MAX_PROJECT_MESH_BYTES", 64)
    with pytest.raises(ValueError, match="too large"):
        SceneModel.load_project(str(path))
