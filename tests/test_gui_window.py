"""Offscreen tests for MainWindow's action wiring (triggered -> decorated slot).

These drive the real window through the exact path a user click takes:
``QAction.triggered`` -> ``@report_errors``-wrapped slot -> scene mutation.
The regression class guarded here (found manually, missed by unit tests):
PyQt passes ``triggered``'s ``checked`` payload into slot wrappers, so every
decorated zero-arg slot wired to ``triggered`` must survive it and do its job.

Dialogs never open for real: QMessageBox / QFileDialog / QInputDialog are
monkeypatched (an invisible native file dialog hangs forever) and
``run_busy`` runs its work synchronously on the test thread.
"""

import os
import types

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from src.mesh_io import load_mesh  # noqa: E402

pytest.importorskip("PyQt5")

from PyQt5.QtWidgets import (  # noqa: E402
    QApplication,
    QDialog,
    QFileDialog,
    QInputDialog,
    QMessageBox,
)

FIXTURES = Path(__file__).parent / "fixtures"


# --------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


class DialogController:
    """Answers every dialog the window can open, and records what was asked."""

    def __init__(self):
        self.messages: list[tuple[str, str, str]] = []  # (kind, title, text)
        self.open_path = ""
        self.save_path = ""
        self.list_item = ("", False)  # QInputDialog.getItem answer
        self.question_answer = QMessageBox.Yes
        self.open_calls = 0
        self.save_calls = 0

    def titles(self, kind=None):
        return [t for k, t, _ in self.messages if kind is None or k == kind]


@pytest.fixture
def dialogs(monkeypatch):
    ctl = DialogController()

    def record(kind, ret):
        def fake(*args, **kwargs):
            title = args[1] if len(args) > 1 else ""
            text = args[2] if len(args) > 2 else ""
            ctl.messages.append((kind, title, text))
            return ret

        return staticmethod(fake)

    monkeypatch.setattr(QMessageBox, "information", record("information", QMessageBox.Ok))
    monkeypatch.setattr(QMessageBox, "warning", record("warning", QMessageBox.Ok))
    monkeypatch.setattr(QMessageBox, "critical", record("critical", QMessageBox.Ok))
    def fake_question(*args, **kwargs):
        # Record the body too: prompts whose text is built conditionally
        # (like the split prompt's debris line) must be exercised end-to-end.
        title = args[1] if len(args) > 1 else ""
        text = args[2] if len(args) > 2 else ""
        ctl.messages.append(("question", title, text))
        return ctl.question_answer

    monkeypatch.setattr(QMessageBox, "question", staticmethod(fake_question))
    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        staticmethod(lambda *a, **k: (ctl.open_path, "") if not ctl._exhaust_open() else ("", "")),
    )
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (ctl.save_path, ""))
    )
    monkeypatch.setattr(QInputDialog, "getItem", staticmethod(lambda *a, **k: ctl.list_item))
    monkeypatch.setattr(QInputDialog, "getText", staticmethod(lambda *a, **k: ("", False)))

    def _exhaust_open(self=ctl):
        self.open_calls += 1
        return False

    ctl._exhaust_open = _exhaust_open
    return ctl


@pytest.fixture
def win(qapp, monkeypatch, dialogs):
    """Real MainWindow; run_busy executes its work inline on this thread."""
    import src.gui.window as window_module
    from src.gui.window import MainWindow

    monkeypatch.setattr(window_module, "run_busy", lambda parent, label, work: work())
    w = MainWindow()
    yield w
    w.close()
    w.deleteLater()


def add_mesh(win, mesh, name):
    win.viewer.scene.add_object(mesh, name=name)
    return win.viewer.scene


def make_cube(size=1.0, z_offset=0.0, hole=False):
    """Axis-aligned cube as a bare mesh-like namespace (scene needs no class).

    ``hole=True`` drops one face so the mesh is open (repairable) but clean.
    """
    h = size / 2
    v = np.array(
        [
            (-h, -h, -h + z_offset), (h, -h, -h + z_offset),
            (h, h, -h + z_offset), (-h, h, -h + z_offset),
            (-h, -h, h + z_offset), (h, -h, h + z_offset),
            (h, h, h + z_offset), (-h, h, h + z_offset),
        ],
        dtype=np.float64,
    )
    f = np.array(
        [
            (4, 0, 1), (4, 1, 5), (2, 3, 6), (3, 7, 6),
            (0, 3, 2), (0, 2, 1), (4, 5, 6), (4, 6, 7),
            (0, 4, 7), (0, 7, 3), (1, 2, 6), (1, 6, 5),
        ],
        dtype=np.int32,
    )
    if hole:
        f = f[:-1]
    return types.SimpleNamespace(vertices=v, triangles=f)


# --------------------------------------------------------------------- #
# File management
# --------------------------------------------------------------------- #
def test_open_action_loads_mesh(win, dialogs, monkeypatch):
    dialogs.open_path = str(FIXTURES / "test_cube.stl")
    win.open_action.trigger()

    objs = win.viewer.scene.get_objects()
    assert len(objs) == 1
    assert objs[0].name == "test_cube"
    assert len(objs[0].tris) > 0


def test_open_action_cancel_is_silent(win, dialogs):
    dialogs.open_path = ""
    win.open_action.trigger()
    assert win.viewer.scene.get_objects() == []
    assert dialogs.titles("warning") == []
    assert dialogs.titles("critical") == []


def test_open_action_broken_mesh_asks_once_and_yes_caps(win, dialogs):
    """Import normalises silently; open holes get one consent prompt.

    Yes runs the full repair, so the object lands watertight - the old
    contract (load broken with advice, no repair) is deliberately replaced.
    """
    from src.mesh_repair import is_watertight

    dialogs.open_path = str(FIXTURES / "test_cube_broken.stl")
    dialogs.question_answer = QMessageBox.Yes
    win.open_action.trigger()

    objs = win.viewer.scene.get_objects()
    assert len(objs) == 1
    assert len(dialogs.titles("question")) == 1  # asked once, at import
    assert is_watertight(objs[0].local_mesh())
    assert dialogs.titles("critical") == []


def test_open_action_broken_mesh_no_keeps_it_open_with_advisory(win, dialogs):
    """No declines capping: the normalised-but-open mesh loads with advice."""
    from src.mesh_repair import is_watertight

    dialogs.open_path = str(FIXTURES / "test_cube_broken.stl")
    dialogs.question_answer = QMessageBox.No
    win.open_action.trigger()

    objs = win.viewer.scene.get_objects()
    assert len(objs) == 1
    assert not is_watertight(objs[0].local_mesh())  # holes stay open
    assert "not watertight" in win.statusBar().currentMessage()


def test_open_action_clean_mesh_never_asks(win, dialogs):
    """A watertight file loads without any dialog or advisory."""
    dialogs.open_path = str(FIXTURES / "test_cube.stl")
    win.open_action.trigger()

    assert len(win.viewer.scene.get_objects()) == 1
    assert dialogs.titles("question") == []
    assert win.statusBar().currentMessage() == ""


def test_open_action_normalise_failure_loads_raw_mesh(win, dialogs, monkeypatch):
    """A raising normalisation must not lose the import: raw mesh + advisory."""
    import src.mesh_repair as mesh_repair_module

    def boom(mesh):
        raise RuntimeError("synthetic normalise failure")

    monkeypatch.setattr(mesh_repair_module, "normalize_mesh", boom)
    dialogs.open_path = str(FIXTURES / "test_cube_broken.stl")
    win.open_action.trigger()

    assert len(win.viewer.scene.get_objects()) == 1
    assert dialogs.titles("critical") == []
    assert "could not be normalised" in win.statusBar().currentMessage()


# --------------------------------------------------------------------- #
# Multi-part import: detect separate solids, offer to split
# --------------------------------------------------------------------- #
def _sphere_stl(tmp_path, name, open_holes=False, debris=False):
    """Two separated watertight spheres (320+ faces each) packed into one STL.

    Written via trimesh, so the file stores raw per-face vertices exactly like
    a CAD export; the loader's normalisation welds them back together.
    ``debris=True`` adds a 20-face micro sphere: sub-threshold scan junk that
    a split discards (and the prompt must disclose).
    """
    import trimesh

    big = trimesh.creation.icosphere(subdivisions=3, radius=6.0)
    big.apply_translation((30.0, 0.0, 6.0))
    small = trimesh.creation.icosphere(subdivisions=2, radius=3.0)
    small.apply_translation((-20.0, 12.0, 3.0))
    shells = [big, small]
    if open_holes:  # punch openings so the capping prompt precedes the split one
        for shell in (big, small):
            shell.update_faces([i >= 5 for i in range(len(shell.faces))])
        assert not big.is_watertight
    if debris:
        junk = trimesh.creation.icosphere(subdivisions=0, radius=0.5)
        junk.apply_translation((0.0, 40.0, 0.5))
        shells.append(junk)
    path = tmp_path / name
    trimesh.util.concatenate(shells).export(str(path), file_type="stl")
    return path


def test_open_multi_part_yes_splits_into_named_siblings(win, dialogs, tmp_path):
    dialogs.open_path = str(_sphere_stl(tmp_path, "two_up.stl"))
    dialogs.question_answer = QMessageBox.Yes
    win.open_action.trigger()

    objs = win.viewer.scene.get_objects()
    assert [o.name for o in objs] == ["two_up 1", "two_up 2"]
    # Largest part first, and it is the one left active.
    assert len(objs[0].tris) > len(objs[1].tris)
    assert win.viewer.scene.active_index == 0
    assert "Split 'two_up' into 2 objects" in win.statusBar().currentMessage()

    # Relative placement survives: one group offset moves both parts alike,
    # so the authored 50-unit x / 12-unit y separation between centres holds.
    ca = objs[0].local_mesh().vertices.mean(axis=0)
    cb = objs[1].local_mesh().vertices.mean(axis=0)
    np.testing.assert_allclose(np.abs(ca[:2] - cb[:2]), [50.0, 12.0], atol=1e-6)


def test_open_multi_part_declined_loads_single_object(win, dialogs, tmp_path):
    dialogs.open_path = str(_sphere_stl(tmp_path, "two_up.stl"))
    dialogs.question_answer = QMessageBox.No
    win.open_action.trigger()

    objs = win.viewer.scene.get_objects()
    assert len(objs) == 1
    assert objs[0].name == "two_up"
    # Kept whole: both shells' faces (1280 + 320) are in the single object.
    assert len(objs[0].tris) == 1600


def test_open_multi_part_with_debris_prompts_and_drops_junk(win, dialogs, tmp_path):
    """Sub-threshold fragments must not break the split prompt.

    Regression: the prompt's debris line once referenced a name that was only
    in scope inside open_file, so any real-world file with scan junk aborted
    the whole import with a NameError."""
    dialogs.open_path = str(_sphere_stl(tmp_path, "scan_two_up.stl", debris=True))
    dialogs.question_answer = QMessageBox.Yes
    win.open_action.trigger()

    assert dialogs.titles("critical") == []
    objs = win.viewer.scene.get_objects()
    assert [o.name for o in objs] == ["scan_two_up 1", "scan_two_up 2"]
    # The 20-face blob is disclosed in the prompt and dropped from the scene.
    prompts = [m for kind, _, m in dialogs.messages if kind == "question"]
    assert "1 tiny fragment(s) under 100 triangles will be discarded" in prompts[0]
    assert sum(len(o.tris) for o in objs) == 1600


def test_open_split_probe_failure_still_loads_whole(win, dialogs, tmp_path, monkeypatch):
    """Detection is advisory: a crashing probe only removes the offer."""

    def raiser(*args, **kwargs):
        raise RuntimeError("synthetic split probe failure")

    monkeypatch.setattr("src.mesh_split.split_components", raiser)
    dialogs.open_path = str(_sphere_stl(tmp_path, "two_up.stl"))
    win.open_action.trigger()

    assert dialogs.titles("critical") == []
    assert dialogs.titles("question") == []  # no split prompt was possible
    objs = win.viewer.scene.get_objects()
    assert len(objs) == 1
    assert len(objs[0].tris) == 1600  # both shells kept whole


def test_open_multi_part_split_asks_after_the_capping_prompt(win, dialogs, tmp_path):
    """Open surfaces ask about capping first, then about parts: normalisation
    flows into Repair consent, and the split decision comes last (ADR-0002)."""
    dialogs.open_path = str(_sphere_stl(tmp_path, "busy.stl", open_holes=True))
    dialogs.question_answer = QMessageBox.Yes
    win.open_action.trigger()

    titles = dialogs.titles("question")
    assert titles == ["Holes in busy", "Multiple parts in busy"]
    assert len(win.viewer.scene.get_objects()) == 2


def test_open_clean_single_part_mesh_offers_no_split(win, dialogs):
    dialogs.open_path = str(FIXTURES / "test_cube.stl")
    dialogs.question_answer = QMessageBox.Yes  # would accept a split if asked
    win.open_action.trigger()

    objs = win.viewer.scene.get_objects()
    assert len(objs) == 1
    assert objs[0].name == "test_cube"
    assert dialogs.titles("question") == []


def test_split_parts_export_merged_stl(win, dialogs, tmp_path):
    """Split siblings export back out as one merged STL without complaint."""
    dialogs.open_path = str(_sphere_stl(tmp_path, "two_up.stl"))
    dialogs.question_answer = QMessageBox.Yes
    win.open_action.trigger()
    assert len(win.viewer.scene.get_objects()) == 2

    out = tmp_path / "out.stl"
    dialogs.save_path = str(out)
    win.save_action.trigger()

    assert out.exists() and out.stat().st_size > 0
    assert dialogs.titles("critical") == []


def test_split_parts_project_roundtrip(win, dialogs, tmp_path):
    dialogs.open_path = str(_sphere_stl(tmp_path, "two_up.stl"))
    dialogs.question_answer = QMessageBox.Yes
    win.open_action.trigger()

    project = tmp_path / "proj.stlproj"
    dialogs.save_path = str(project)
    win.project_save_action.trigger()
    assert project.exists()

    win.viewer.scene.replace_all([], -1)
    dialogs.open_path = str(project)
    win.project_open_action.trigger()

    assert [o.name for o in win.viewer.scene.get_objects()] == ["two_up 1", "two_up 2"]


def test_export_mesh_saves_file(win, dialogs, tmp_path):
    add_mesh(win, make_cube(), "Cube")
    out = tmp_path / "out.stl"
    dialogs.save_path = str(out)
    win.save_action.trigger()

    assert out.exists() and out.stat().st_size > 0
    assert dialogs.titles("information") == ["Saved"]


def test_project_roundtrip(win, dialogs, tmp_path):
    add_mesh(win, make_cube(), "Alpha")
    add_mesh(win, make_cube(), "Beta")
    project = tmp_path / "proj.stlproj"

    dialogs.save_path = str(project)
    win.project_save_action.trigger()
    assert project.exists()

    win.viewer.scene.replace_all([], -1)
    assert win.viewer.scene.get_objects() == []

    dialogs.open_path = str(project)
    win.project_open_action.trigger()
    names = [o.name for o in win.viewer.scene.get_objects()]
    assert names == ["Alpha", "Beta"]


# --------------------------------------------------------------------- #
# Mesh operations
# --------------------------------------------------------------------- #
def test_cut_action_replaces_object_with_pieces(win):
    add_mesh(win, make_cube(size=4.0), "Block")  # auto-align puts it at Z 0..4
    win.cut_z_spin.setValue(2.0)
    win.cut_action.trigger()

    names = sorted(o.name for o in win.viewer.scene.get_objects())
    assert names == ["Block_bottom", "Block_top"]
    bottoms = [o for o in win.viewer.scene.get_objects() if o.name == "Block_bottom"]
    assert len(bottoms[0].tris) > 0


def test_cut_requires_active(win):
    win.cut_action.trigger()
    assert win.viewer.scene.get_objects() == []


def test_boolean_difference_subtracts_other(win, dialogs):
    add_mesh(win, make_cube(size=4.0, z_offset=0.2), "A")
    add_mesh(win, make_cube(size=1.0, z_offset=0.2), "B")
    win.viewer.scene.set_active(0)
    dialogs.list_item = ("B", True)

    win.diff_action.trigger()

    objs = win.viewer.scene.get_objects()
    assert [o.name for o in objs] == ["A"]
    # A minus the small interior cube: more triangles than A alone
    assert len(objs[0].tris) > 12


def test_boolean_no_other_object(win, dialogs):
    add_mesh(win, make_cube(), "Solo")
    dialogs.list_item = ("", False)  # user cancels the pick
    win.diff_action.trigger()
    assert [o.name for o in win.viewer.scene.get_objects()] == ["Solo"]


def test_boolean_needs_two_objects(win, dialogs):
    add_mesh(win, make_cube(), "Solo")
    win.union_action.trigger()
    warnings = [msg for kind, _, msg in dialogs.messages if kind == "warning"]
    assert "Need at least two objects to perform a boolean." in warnings


def test_boolean_union_merges(win, dialogs):
    add_mesh(win, make_cube(size=4.0, z_offset=0.2), "A")
    add_mesh(win, make_cube(size=1.0, z_offset=0.2), "B")
    b = win.viewer.scene.get_objects()[1]
    b.trans_x = 2.0  # straddles A's +X wall (x 1.5..2.5 vs A -2..2)
    b.trans_z = 1.5  # clear of the shared plate plane
    win.viewer.scene.set_active(0)
    dialogs.list_item = ("B", True)

    win.union_action.trigger()

    objs = win.viewer.scene.get_objects()
    assert [o.name for o in objs] == ["A"]  # both operands consumed
    world = objs[0].world_verts()
    assert world[:, 0].max() == pytest.approx(2.5)  # B's extent merged in


def test_open_same_file_twice_gets_unique_name(win, dialogs):
    dialogs.open_path = str(FIXTURES / "test_cube.stl")
    win.open_action.trigger()
    win.open_action.trigger()
    assert [o.name for o in win.viewer.scene.get_objects()] == [
        "test_cube",
        "test_cube_1",
    ]


def test_delete_selected_object(win, dialogs):
    add_mesh(win, make_cube(), "Keep")
    add_mesh(win, make_cube(), "Drop")
    assert win.delete_button.isEnabled()
    win.object_list.setCurrentRow(1)
    win.delete_button.click()
    assert [o.name for o in win.viewer.scene.get_objects()] == ["Keep"]


# --------------------------------------------------------------------- #
# Health and repair
# --------------------------------------------------------------------- #
def test_health_ok_dialog(win, dialogs):
    add_mesh(win, make_cube(), "Good")
    win.health_action.trigger()
    titles = dialogs.titles("information")
    assert titles and "Mesh Health" in titles[0]
    assert dialogs.titles("critical") == []


def test_health_problem_fix_declined(win, dialogs):
    add_mesh(win, make_cube(hole=True), "Leaky")
    dialogs.question_answer = QMessageBox.No
    win.health_action.trigger()
    question_titles = dialogs.titles("question")
    assert question_titles and "Mesh Health" in question_titles[0]
    # declined: no repair dialogs, object count untouched
    assert dialogs.titles("information") == []
    assert len(win.viewer.scene.get_objects()) == 1


def test_health_problem_fix_accepted(win, dialogs):
    add_mesh(win, make_cube(hole=True), "Leaky")
    dialogs.question_answer = QMessageBox.Yes
    win.health_action.trigger()
    complete = dialogs.titles("information")
    assert complete and "Repair complete" in complete[0]


def test_health_repair_incomplete_keeps_mesh(win, dialogs):
    # The broken fixture repairs into a self-intersecting mesh, so the
    # slot must warn and leave it untouched rather than apply a bad fix.
    add_mesh(win, load_mesh(str(FIXTURES / "test_cube_broken.stl")), "Bad")
    before = win.viewer.scene.get_objects()[0].tris.copy()
    dialogs.question_answer = QMessageBox.Yes
    win.health_action.trigger()
    warnings = dialogs.titles("warning")
    assert warnings and "Repair incomplete" in warnings[0]
    assert np.array_equal(win.viewer.scene.get_objects()[0].tris, before)


def test_health_requires_active(win, dialogs):
    win.health_action.trigger()
    assert "Select an object first." in [
        msg for kind, _, msg in dialogs.messages if kind == "warning"
    ]


# --------------------------------------------------------------------- #
# Removing floating fragments
# --------------------------------------------------------------------- #
def _cube_with_debris():
    """Watertight cube plus a small open patch floating far away (debris).

    The patch is open and tiny relative to the cube, so it is the only
    thing the fragment classifier flags (glossary "Floating fragment").
    """
    cube = make_cube()
    verts = np.vstack(
        [cube.vertices, [(10.0, 0.0, 0.0), (10.05, 0.0, 0.0),
                         (10.05, 0.05, 0.0), (10.0, 0.05, 0.0)]]
    )
    tris = np.vstack([cube.triangles, [(8, 9, 10), (8, 10, 11)]])
    return types.SimpleNamespace(vertices=verts, triangles=tris)


def test_prune_fragments_requires_active(win, dialogs):
    win.prune_fragments_action.trigger()
    assert "Select an object first." in [
        msg for kind, _, msg in dialogs.messages if kind == "warning"
    ]


def test_prune_fragments_clean_mesh_reports_none(win, dialogs):
    """Nothing flagged means an information box, not a consent prompt."""
    add_mesh(win, make_cube(), "Clean")
    before = win.viewer.scene.get_objects()[0].tris.copy()
    win.prune_fragments_action.trigger()
    infos = dialogs.titles("information")
    assert infos and "No floating fragments" in infos[0]
    assert dialogs.titles("question") == []
    assert np.array_equal(win.viewer.scene.get_objects()[0].tris, before)


def test_prune_fragments_yes_prunes_debris(win, dialogs):
    add_mesh(win, _cube_with_debris(), "Scruffy")
    dialogs.question_answer = QMessageBox.Yes
    win.prune_fragments_action.trigger()
    asks = dialogs.titles("question")
    assert asks and "Floating fragments in Scruffy" in asks[0]
    assert len(win.viewer.scene.get_objects()[0].tris) == 12  # debris gone
    assert "Removed 1 floating fragment(s)" in win.statusBar().currentMessage()


def test_prune_fragments_no_keeps_everything(win, dialogs):
    add_mesh(win, _cube_with_debris(), "Scruffy")
    before = win.viewer.scene.get_objects()[0].tris.copy()
    dialogs.question_answer = QMessageBox.No
    win.prune_fragments_action.trigger()
    assert dialogs.titles("question")
    assert np.array_equal(win.viewer.scene.get_objects()[0].tris, before)
    assert "Kept 1 floating fragment(s)" in win.statusBar().currentMessage()


def test_open_action_offers_fragment_removal_first(win, dialogs, tmp_path):
    """Debris prompts at import; removing it lands a clean watertight solid.

    The fragment prompt precedes the hole-capping prompt, and pruning the
    open patch makes capping unnecessary - so exactly one question is asked.
    """
    from src.mesh_io import save_mesh
    from src.mesh_repair import is_watertight

    path = tmp_path / "debris.stl"
    save_mesh(_cube_with_debris(), str(path))
    dialogs.open_path = str(path)
    dialogs.question_answer = QMessageBox.Yes
    win.open_action.trigger()
    asks = dialogs.titles("question")
    assert asks and "Floating fragments in debris" in asks[0]
    assert len(asks) == 1  # watertight after pruning: no capping prompt
    objs = win.viewer.scene.get_objects()
    assert len(objs[0].tris) == 12
    assert is_watertight(objs[0].local_mesh())


def test_open_action_declined_fragments_stay_with_advisory(win, dialogs, tmp_path):
    """Declining the fragment prompt leaves the open mesh loaded with advice."""
    from src.mesh_io import save_mesh
    from src.mesh_repair import is_watertight

    path = tmp_path / "debris.stl"
    save_mesh(_cube_with_debris(), str(path))
    dialogs.open_path = str(path)
    dialogs.question_answer = QMessageBox.No
    win.open_action.trigger()
    asks = dialogs.titles("question")
    assert any("Floating fragments" in t for t in asks)
    objs = win.viewer.scene.get_objects()
    assert len(objs[0].tris) == 14  # debris kept
    assert not is_watertight(objs[0].local_mesh())
    assert "not watertight" in win.statusBar().currentMessage()


# --------------------------------------------------------------------- #
# STEP export
# --------------------------------------------------------------------- #
def test_export_step_scene(win, dialogs, tmp_path):
    add_mesh(win, make_cube(), "A")
    add_mesh(win, make_cube(), "B")
    out = tmp_path / "scene.step"
    dialogs.save_path = str(out)
    win.export_step_action.trigger()
    assert out.exists() and out.stat().st_size > 0
    assert dialogs.titles("critical") == []


def test_export_active_step(win, dialogs, tmp_path):
    add_mesh(win, make_cube(), "A")
    add_mesh(win, make_cube(), "B")
    out = tmp_path / "active.step"
    dialogs.save_path = str(out)
    win.export_step_active_action.trigger()
    assert out.exists()


def test_export_step_cancel_writes_nothing(win, dialogs, tmp_path):
    add_mesh(win, make_cube(), "A")
    dialogs.save_path = ""  # user cancels the save dialog
    win.export_step_action.trigger()
    assert list(tmp_path.iterdir()) == []


# --------------------------------------------------------------------- #
# Primitive creation
# --------------------------------------------------------------------- #
def test_create_primitive_adds_shape(win, dialogs, monkeypatch):
    import src.gui.primitive_dialog as pd_mod

    class FakeDlg:
        def __init__(self, parent=None):
            pass

        def exec_(self):
            return QDialog.Accepted

        def values(self):
            return ("sphere", {"radius": 2.0})

    monkeypatch.setattr(pd_mod, "PrimitiveDialog", FakeDlg)
    win.primitive_action.trigger()
    objs = win.viewer.scene.get_objects()
    assert [o.name for o in objs] == ["sphere"]
    # 2 mm radius sphere: diameter spans 4 mm
    world = objs[0].world_verts()
    assert world[:, 0].max() - world[:, 0].min() == pytest.approx(4.0, abs=0.05)


def test_create_primitive_cancel(win, dialogs, monkeypatch):
    import src.gui.primitive_dialog as pd_mod

    class FakeDlg:
        def __init__(self, parent=None):
            pass

        def exec_(self):
            return QDialog.Rejected

    monkeypatch.setattr(pd_mod, "PrimitiveDialog", FakeDlg)
    win.primitive_action.trigger()
    assert win.viewer.scene.get_objects() == []


def test_primitive_dialog_field_switching_and_values(qapp):
    from src.gui.primitive_dialog import PrimitiveDialog

    dlg = PrimitiveDialog()
    assert dlg.shape_combo.currentText() == "cube"
    assert dlg.spin_size.isVisibleTo(dlg)
    assert not dlg.spin_radius.isVisibleTo(dlg)

    dlg.shape_combo.setCurrentText("cylinder")
    assert not dlg.spin_size.isVisibleTo(dlg)
    assert dlg.spin_radius.isVisibleTo(dlg)
    assert dlg.spin_height.isVisibleTo(dlg)

    dlg.spin_radius.setValue(3.0)
    dlg.spin_height.setValue(7.0)
    shape, kwargs = dlg.values()
    assert shape == "cylinder"
    assert kwargs == {"radius": 3.0, "height": 7.0}


# --------------------------------------------------------------------- #
# Transform actions
# --------------------------------------------------------------------- #
def test_center_on_plate(win, dialogs):
    add_mesh(win, make_cube(), "Off-Centre")
    obj = win.viewer.scene.get_objects()[0]
    obj.trans_x, obj.trans_y, obj.trans_z = 50.0, 30.0, 10.0
    win.center_action.trigger()
    world = win.viewer.scene.get_objects()[0].world_verts()
    assert (world[:, 0].min() + world[:, 0].max()) / 2 == pytest.approx(0.0)
    assert (world[:, 1].min() + world[:, 1].max()) / 2 == pytest.approx(0.0)
    assert world[:, 2].min() == pytest.approx(0.0)


def test_center_on_plate_requires_active(win, dialogs):
    win.center_action.trigger()
    assert "Select an object first." in [
        msg for kind, _, msg in dialogs.messages if kind == "warning"
    ]


def test_dimension_spin_resizes_object(win, dialogs):
    add_mesh(win, make_cube(size=4.0), "Cube")
    win.lock_ratio_check.setChecked(False)
    win.spin_w.setValue(8.0)
    world = win.viewer.scene.get_objects()[0].world_verts()
    assert world[:, 0].max() - world[:, 0].min() == pytest.approx(8.0)
    # other axes untouched
    assert world[:, 2].max() - world[:, 2].min() == pytest.approx(4.0)


def test_dimension_spin_locked_scales_all_axes(win, dialogs):
    add_mesh(win, make_cube(size=4.0), "Cube")
    win.lock_ratio_check.setChecked(True)
    win.spin_w.setValue(8.0)  # 2x, ratio-locked
    world = win.viewer.scene.get_objects()[0].world_verts()
    assert world[:, 0].max() - world[:, 0].min() == pytest.approx(8.0)
    assert world[:, 2].max() - world[:, 2].min() == pytest.approx(8.0)


def test_align_face_enters_pick_mode(win, dialogs):
    add_mesh(win, make_cube(), "Cube")
    win.align_face_action.trigger()
    assert win.viewer.face_pick_mode
    assert "Click a face" in win.statusBar().currentMessage()


def test_measure_enters_pick_mode(win, dialogs):
    add_mesh(win, make_cube(), "Cube")
    win.measure_action.trigger()
    assert win.viewer.measure_mode
    assert "Measure mode" in win.statusBar().currentMessage()


def test_pick_modes_require_objects(win, dialogs):
    win.align_face_action.trigger()
    win.measure_action.trigger()
    warnings = [msg for kind, _, msg in dialogs.messages if kind == "warning"]
    assert warnings.count("Load an object first.") == 2
    assert not win.viewer.face_pick_mode
    assert not win.viewer.measure_mode


def test_open_project_declined_keeps_scene(win, dialogs, tmp_path):
    add_mesh(win, make_cube(), "Mine")
    (tmp_path / "other.stlproj").write_bytes(b"not a project")  # must not be read
    dialogs.question_answer = QMessageBox.No
    dialogs.open_path = str(tmp_path / "other.stlproj")
    win.project_open_action.trigger()
    assert [o.name for o in win.viewer.scene.get_objects()] == ["Mine"]
    assert dialogs.titles("critical") == []


def test_reconstruct_requires_active_object(win, dialogs):
    win.reconstruct_action.trigger()
    warnings = [msg for kind, _, msg in dialogs.messages if kind == "warning"]
    assert "Select an object first." in warnings


def test_step_export_failure_shows_critical(win, dialogs, tmp_path):
    add_mesh(win, make_cube(), "Cube")
    win.viewer.scene.set_active(0)
    dialogs.save_path = str(tmp_path / "out.step")

    import src.step_ops as step_ops  # lazily imported inside the slot

    def boom(*a, **k):
        raise RuntimeError("kernel failed")

    orig = step_ops.mesh_to_step
    step_ops.mesh_to_step = boom
    try:
        win.export_step_action.trigger()
    finally:
        step_ops.mesh_to_step = orig
    criticals = [m for kind, _, m in dialogs.messages if kind == "critical"]
    assert criticals and "Failed to export STEP" in criticals[0]


def test_open_project_confirm_replaces_scene(win, dialogs, tmp_path):
    add_mesh(win, make_cube(), "Saved")
    project = tmp_path / "scene.stlproj"
    dialogs.save_path = str(project)
    win.project_save_action.trigger()
    assert project.exists()

    add_mesh(win, make_cube(), "Temporary")
    assert len(win.viewer.scene.get_objects()) == 2

    dialogs.question_answer = QMessageBox.Yes
    dialogs.open_path = str(project)
    win.project_open_action.trigger()
    assert [o.name for o in win.viewer.scene.get_objects()] == ["Saved"]


def test_transform_spin_moves_object(win, dialogs):
    add_mesh(win, make_cube(), "Cube")
    win.spin_tx.setValue(5.0)
    world = win.viewer.scene.get_objects()[0].world_verts()
    assert world[:, 0].mean() == pytest.approx(5.0)


def test_save_file_writes_mesh(win, dialogs, tmp_path):
    add_mesh(win, make_cube(), "Cube")
    out = tmp_path / "saved.stl"
    dialogs.save_path = str(out)
    win.save_action.trigger()
    assert out.exists()


def test_save_actions_require_objects(win, dialogs):
    win.save_action.trigger()
    win.project_save_action.trigger()
    warnings = [msg for kind, _, msg in dialogs.messages if kind == "warning"]
    assert warnings.count("Load an object first.") == 2


def test_save_project_appends_extension(win, dialogs, tmp_path):
    add_mesh(win, make_cube(), "Cube")
    dialogs.save_path = str(tmp_path / "scene")  # no .stlproj suffix
    win.project_save_action.trigger()
    assert (tmp_path / "scene.stlproj").exists()


def test_export_guards_on_empty_scene(win, dialogs):
    win.export_step_action.trigger()
    win.export_step_active_action.trigger()
    win.union_action.trigger()
    warnings = [msg for kind, _, msg in dialogs.messages if kind == "warning"]
    assert warnings.count("Load an object first.") == 1  # scene-level export
    assert warnings.count("Select an object first.") == 2  # active-only + boolean


def test_step_export_non_watertight_warns(win, dialogs, tmp_path):
    add_mesh(win, make_cube(hole=True), "Open")
    win.viewer.scene.set_active(0)
    dialogs.save_path = str(tmp_path / "out.step")
    win.export_step_active_action.trigger()
    infos = [m for kind, _, m in dialogs.messages if kind == "information"]
    assert infos and "not watertight" in infos[0]


def test_open_project_cancelled_at_file_dialog(win, dialogs):
    dialogs.open_path = ""  # user cancels the file picker
    win.project_open_action.trigger()
    assert dialogs.titles("critical") == []
