"""Change-notification contract of SceneModel (Candidate 2, stage 2).

SceneModel is the sanctioned mutation interface; subscribers learn *what kind*
of change happened through one dispatch with a single implication rule:
STRUCTURE fans out to structure+pose+active hooks, POSE and ACTIVE stay in
their lane. Every mutator emits exactly once no matter how many domains it
touches (e.g. add_object also moves the selection). Qt-free by construction.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from src.gui.scene import SceneChange, SceneChangeKind, SceneModel, SceneObject


def _box(size: float = 2.0):
    s = size
    verts = np.array(
        [
            [0, 0, 0], [s, 0, 0], [s, s, 0], [0, s, 0],
            [0, 0, s], [s, 0, s], [s, s, s], [0, s, s],
        ],
        dtype=float,
    )
    tris = np.array(
        [
            [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
            [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
        ]
    )
    return SimpleNamespace(vertices=verts, triangles=tris)


class Recorder:
    """Subscriber double: records the SceneChange each hook receives."""

    def __init__(self, scene: SceneModel) -> None:
        self.events: dict[str, list[SceneChange]] = {"structure": [], "pose": [], "active": []}
        scene.on_structure(self.events["structure"].append)
        scene.on_pose(self.events["pose"].append)
        scene.on_active(self.events["active"].append)

    def kinds(self, hook: str) -> list[SceneChangeKind]:
        return [c.kind for c in self.events[hook]]


def test_add_object_emits_one_structure_with_name_hint():
    scene = SceneModel()
    rec = Recorder(scene)
    idx = scene.add_object(_box(), name="brick")
    assert rec.kinds("structure") == [SceneChangeKind.STRUCTURE]
    # add_object also moves the selection: one STRUCTURE event covers it — the
    # pose/active hooks see exactly that fan-out delivery, nothing extra.
    assert rec.kinds("pose") == [SceneChangeKind.STRUCTURE]
    assert rec.kinds("active") == [SceneChangeKind.STRUCTURE]
    assert rec.events["structure"][0].name_hint == "brick"
    assert scene.active_index == idx


def test_remove_object_emits_one_structure_even_when_selection_shifts():
    scene = SceneModel()
    scene.add_object(_box(), name="a")
    scene.add_object(_box(), name="b")
    rec = Recorder(scene)  # register after setup: only the remove is observed
    scene.remove_object(0)
    assert rec.kinds("structure") == [SceneChangeKind.STRUCTURE]
    assert rec.kinds("pose") == [SceneChangeKind.STRUCTURE]
    assert rec.kinds("active") == [SceneChangeKind.STRUCTURE]


def test_structure_fans_out_to_pose_and_active_hooks():
    """The implication rule in one place: STRUCTURE reaches every hook."""
    scene = SceneModel()
    rec = Recorder(scene)
    scene.add_object(_box(), name="a")
    assert rec.kinds("pose") == [SceneChangeKind.STRUCTURE]
    assert rec.kinds("active") == [SceneChangeKind.STRUCTURE]


def test_pose_event_reaches_only_pose_hook():
    scene = SceneModel()
    scene.add_object(_box(), name="a")
    rec = Recorder(scene)
    scene.translate([1.0, 0.0, 0.0])
    assert rec.kinds("pose") == [SceneChangeKind.POSE]
    assert rec.events["structure"] == []
    assert rec.events["active"] == []


def test_active_event_reaches_only_active_hook_with_name_hint():
    scene = SceneModel()
    scene.add_object(_box(), name="a")
    scene.add_object(_box(), name="b")
    rec = Recorder(scene)
    scene.set_active(0)
    assert rec.kinds("active") == [SceneChangeKind.ACTIVE]
    assert rec.events["structure"] == []
    assert rec.events["pose"] == []
    assert rec.events["active"][0].name_hint == "a"


def test_set_active_is_quiet_when_selection_does_not_change():
    scene = SceneModel()
    idx = scene.add_object(_box(), name="a")
    rec = Recorder(scene)
    scene.set_active(idx)  # already active
    assert rec.events["structure"] == []
    assert rec.events["pose"] == []
    assert rec.events["active"] == []


@pytest.mark.parametrize(
    ("call", "hook"),
    [
        (lambda s: s.apply_transform(np.eye(4)), "pose"),
        (lambda s: s.rotate([0, 0, 1], 0.5), "pose"),
        (lambda s: s.set_rotation(rx=10.0), "pose"),
        (lambda s: s.set_translation(tz=2.0), "pose"),
        (lambda s: s.set_scale(sx=2.0), "pose"),
        (lambda s: s.set_dimensions(width=5.0), "pose"),
        (lambda s: s.align_active_to_plate(), "pose"),
        (lambda s: s.center_active_on_plate(), "pose"),
    ],
)
def test_pose_mutators_emit_exactly_one_pose_event(call, hook):
    scene = SceneModel()
    scene.add_object(_box(), name="a")
    rec = Recorder(scene)
    call(scene)
    assert rec.kinds(hook) == [SceneChangeKind.POSE]


def test_noop_pose_mutators_stay_silent():
    """A mutator that changed nothing emits no event (change-notification)."""
    scene = SceneModel()  # empty: every pose mutator is a no-op here
    rec = Recorder(scene)
    scene.translate([1.0, 0.0, 0.0])
    scene.set_rotation(rx=10.0)
    assert scene.center_active_on_plate() is False
    assert scene.set_dimensions(width=5.0) is False
    assert rec.events["pose"] == []


def test_replace_all_keeps_identity_and_emits_structure_once():
    scene = SceneModel()
    scene.add_object(_box(), name="old")
    rec = Recorder(scene)

    fresh = SceneModel()
    fresh.add_object(_box(), name="new_a")
    fresh.add_object(_box(), name="new_b")
    scene.replace_all(fresh.objects, fresh.active_index)

    assert scene is not None  # same instance: subscribers stay attached
    assert [o.name for o in scene.objects] == ["new_a", "new_b"]
    assert scene.active_index == fresh.active_index
    assert rec.kinds("structure") == [SceneChangeKind.STRUCTURE]


def test_replace_all_clamps_active_index():
    scene = SceneModel()
    objs = [SceneObject(np.zeros((0, 3)), np.zeros((0, 3), dtype=int), "x", (1.0, 1.0, 1.0))]
    scene.replace_all(objs, active_index=7)
    assert scene.active_index == 0
    scene.replace_all([], active_index=5)
    assert scene.active_index == -1


def test_set_object_geometry_notifies_structure_and_bumps_version():
    scene = SceneModel()
    idx = scene.add_object(_box(), name="a")
    rec = Recorder(scene)
    before = scene.objects[idx].geometry_version

    verts, tris = _box(3.0).vertices, _box(3.0).triangles
    scene.set_object_geometry(idx, np.asarray(verts), np.asarray(tris))

    assert scene.objects[idx].geometry_version == before + 1
    assert rec.kinds("structure") == [SceneChangeKind.STRUCTURE]
    assert rec.events["structure"][0].name_hint == "a"


def test_set_object_geometry_invalid_index_is_silent():
    scene = SceneModel()
    scene.add_object(_box(), name="a")
    rec = Recorder(scene)
    scene.set_object_geometry(3, np.zeros((0, 3)), np.zeros((0, 3), dtype=int))
    assert rec.events["structure"] == []


def test_reads_emit_nothing():
    scene = SceneModel()
    scene.add_object(_box(), name="a")
    rec = Recorder(scene)
    scene.get_objects()
    scene.get_index("a")
    scene.transformed_vertices(0)
    scene.get_transform()
    scene.get_dimensions()
    scene.hit_test(np.array([1.0, 1.0, -5.0]), np.array([0.0, 0.0, 1.0]))
    assert rec.events["structure"] == []
    assert rec.events["pose"] == []
    assert rec.events["active"] == []


def test_scene_change_is_frozen():
    import dataclasses

    change = SceneChange(SceneChangeKind.POSE, name_hint="a")
    with pytest.raises(dataclasses.FrozenInstanceError):
        change.kind = SceneChangeKind.ACTIVE  # type: ignore[misc]
