"""Headless tests for the feature-review dialog (Qt glue, offscreen platform).

Covers table population, diameter override/drop, the inline snap-list editor
(parse/import/export/reset) and the re-detect loop wired into MainWindow.
"""

import os
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PyQt5")

from PyQt5.QtWidgets import QApplication, QDialog, QFileDialog, QMessageBox  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _hole(raw, snapped, *, through, depth, axis_z=True):
    from src.reconstruct import DetectedHole

    axis = np.array([0.0, 0.0, 1.0]) if axis_z else np.array([1.0, 0.0, 0.0])
    return DetectedHole(
        center=(0.0, 0.0, 0.0),
        axis=tuple(float(v) for v in axis),
        raw_diameter=raw,
        diameter=snapped,
        depth=depth,
        is_through=through,
        concave=True,
        inlier_fraction=0.9,
        arc_deg=355.0,
    )


def _features():
    from src.reconstruct import FeatureSet

    return FeatureSet(
        planes=[],
        holes=[_hole(5.994, 6.0, through=True, depth=10.0),
               _hole(7.991, 8.0, through=False, depth=6.0)],
        bbox_min=(-20.0, -15.0, -5.0),
        bbox_max=(20.0, 15.0, 5.0),
        triangles=200,
    )


def _dialog(qapp, **kwargs):
    from src.gui.review_dialog import FeatureReviewDialog
    from src.reconstruct import DetectOptions, SnapList

    return FeatureReviewDialog(
        _features(),
        kwargs.get("snap", SnapList.default()),
        kwargs.get("opts", DetectOptions(plane_distance=0.2, cylinder_distance=0.2)),
    )


# --------------------------------------------------------------------- #
# Table population / approval
# --------------------------------------------------------------------- #
def test_table_rows_and_combos(qapp):
    dialog = _dialog(qapp)
    assert dialog.table.rowCount() == 2
    assert dialog.table.item(0, 0).text() == "Hole (through)"
    assert dialog.table.item(1, 0).text() == "Hole (blind)"
    assert dialog.table.item(0, 1).text() == "5.994"
    assert dialog.table.cellWidget(0, 2).currentText() == "6"
    assert dialog.table.cellWidget(1, 2).currentText() == "8"
    assert "3.2" in [dialog.table.cellWidget(0, 2).itemText(i) for i in
                     range(dialog.table.cellWidget(0, 2).count())]
    assert dialog.table.cellWidget(0, 4).isChecked()


def test_override_and_drop(qapp):
    dialog = _dialog(qapp)
    dialog.table.cellWidget(0, 2).setCurrentText("5.5")
    dialog.table.cellWidget(1, 4).setChecked(False)
    result = dialog.feature_set()
    assert len(result.holes) == 1
    assert result.holes[0].diameter == pytest.approx(5.5)


# --------------------------------------------------------------------- #
# Snap-list editor
# --------------------------------------------------------------------- #
def test_snap_edit_updates_list_without_clobbering_text(qapp):
    dialog = _dialog(qapp)
    dialog.table.cellWidget(0, 2).setCurrentText("5.5")  # hand-typed override
    dialog.snap_edit.setPlainText("6.5\n8.5")
    assert dialog.snap_list().hole_diameters == (6.5, 8.5)
    # dropdown items follow the editor...
    assert "6.5" in [dialog.table.cellWidget(0, 2).itemText(i) for i in
                     range(dialog.table.cellWidget(0, 2).count())]
    # ...but typed overrides survive live edits
    assert dialog.table.cellWidget(0, 2).currentText() == "5.5"


def test_snap_list_validation(qapp):
    dialog = _dialog(qapp)
    dialog.snap_edit.setPlainText("abc")
    with pytest.raises(ValueError):
        dialog.snap_list()
    dialog.snap_edit.setPlainText("")
    with pytest.raises(ValueError, match="at least one"):
        dialog.snap_list()
    dialog.snap_edit.setPlainText("-2")
    with pytest.raises(ValueError, match="positive"):
        dialog.snap_list()


def test_reset_defaults(qapp):
    from src.reconstruct import SnapList

    dialog = _dialog(qapp)
    dialog.snap_edit.setPlainText("1.1")
    dialog._reset_snap()
    assert dialog.snap_list() == SnapList.default()


def test_import_export_json(qapp, tmp_path, monkeypatch):
    from src.reconstruct import SnapList

    path = tmp_path / "my_snap.json"
    SnapList(hole_diameters=(5.9, 8.0), tolerance=0.2).save(path)

    dialog = _dialog(qapp)
    monkeypatch.setattr(QFileDialog, "getOpenFileName",
                        staticmethod(lambda *a, **k: (str(path), "")))
    dialog._import_snap()
    assert dialog.snap_list().hole_diameters == (5.9, 8.0)
    assert dialog.snap_tol_spin.value() == pytest.approx(0.2)
    # import re-snaps the whole table through the imported list
    assert dialog.table.cellWidget(0, 2).currentText() == "5.9"
    assert dialog.table.cellWidget(1, 2).currentText() == "8"

    out = tmp_path / "out.json"
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(out), "")))
    dialog.snap_edit.setPlainText("3.3\n4.4")
    dialog._export_snap()
    assert SnapList.load(out).hole_diameters == (3.3, 4.4)


# --------------------------------------------------------------------- #
# Tuning + re-detect plumbing
# --------------------------------------------------------------------- #
def test_detect_options_merge(qapp):
    from src.reconstruct import DetectOptions

    dialog = _dialog(qapp)
    dialog.plane_spin.setValue(0.35)
    opts = dialog.detect_options()
    base = DetectOptions()
    assert opts.plane_distance == pytest.approx(0.35)
    assert opts.cylinder_distance == pytest.approx(0.2)
    assert opts.plane_min_seed_faces == base.plane_min_seed_faces


def test_redetect_button_accepts_dialog(qapp):
    dialog = _dialog(qapp)
    dialog.redetect_button.click()
    assert dialog.result() == QDialog.Accepted


# --------------------------------------------------------------------- #
# Wall checkbox defaults follow the shared rebuild predicate
# --------------------------------------------------------------------- #
def _features_with_wall(arc_deg):
    from dataclasses import replace as dreplace

    wall = dreplace(_hole(9.98, 10.0, through=False, depth=5.0), concave=False, arc_deg=arc_deg)
    fs = _features()
    return dreplace(fs, holes=[*fs.holes, wall])


def test_partial_wall_defaults_unchecked_full_wall_checked(qapp):
    from src.gui.review_dialog import FeatureReviewDialog
    from src.reconstruct import DetectOptions, SnapList

    partial = FeatureReviewDialog(
        _features_with_wall(180.0), SnapList.default(), DetectOptions()
    )
    full = FeatureReviewDialog(
        _features_with_wall(350.0), SnapList.default(), DetectOptions()
    )
    # Row 2 is the convex wall: below the threshold it starts unticked,
    # at/above it ticked — the same predicate cad_build applies.
    assert partial.table.cellWidget(2, 4).isChecked() is False
    assert full.table.cellWidget(2, 4).isChecked() is True


# --------------------------------------------------------------------- #
# QtFeatureReviewer: dialog outcome -> session decision
# --------------------------------------------------------------------- #
def _reviewer():
    from src.gui.review_dialog import QtFeatureReviewer

    return QtFeatureReviewer()


def _run_review(qapp, monkeypatch, features=None, exec_side_effect=None):
    """Drive QtFeatureReviewer with a scripted dialog interaction."""
    from src.reconstruct import DetectOptions, SnapList

    def fake_exec(dialog_self):
        if exec_side_effect is not None:
            exec_side_effect(dialog_self)
        return dialog_self.result()  # real Qt state set by accept()/reject()

    monkeypatch.setattr(
        "src.gui.review_dialog.FeatureReviewDialog.exec_", fake_exec
    )
    features = features or _features()
    decision = _reviewer().review(
        features,
        SnapList.default(),
        DetectOptions(plane_distance=0.2, cylinder_distance=0.2),
    )
    return decision


def _accept(dialog_self):
    dialog_self.accept()


def _reject(dialog_self):
    dialog_self.reject()


def test_reviewer_reject_maps_to_cancel(qapp, monkeypatch):
    from src.reconstruct_session import Cancel

    decision = _run_review(qapp, monkeypatch, exec_side_effect=_reject)
    assert isinstance(decision, Cancel)


def test_reviewer_accept_maps_approved_feature_set(qapp, monkeypatch):
    from src.reconstruct_session import Accept

    def edit_then_accept(dialog_self):
        dialog_self.table.cellWidget(0, 2).setCurrentText("5.5")  # override
        dialog_self.table.cellWidget(1, 4).setChecked(False)  # drop blind hole
        _accept(dialog_self)

    decision = _run_review(qapp, monkeypatch, exec_side_effect=edit_then_accept)
    assert isinstance(decision, Accept)
    assert len(decision.features.holes) == 1
    assert decision.features.holes[0].diameter == pytest.approx(5.5)


def test_reviewer_redetect_carries_opts_and_snap(qapp, monkeypatch):
    from src.reconstruct_session import Redetect

    def redetect(dialog_self):
        dialog_self.plane_spin.setValue(0.35)
        dialog_self.snap_edit.setPlainText("6.25\n8.0")
        dialog_self.redetect_button.click()  # Re-detect accepts the dialog

    decision = _run_review(qapp, monkeypatch, exec_side_effect=redetect)
    assert isinstance(decision, Redetect)
    assert decision.opts.plane_distance == pytest.approx(0.35)
    assert decision.snap.hole_diameters == (6.25, 8.0)


def test_reviewer_invalid_snap_list_yields_none_and_warns(qapp, monkeypatch):
    from src.reconstruct_session import Redetect

    warnings = []
    monkeypatch.setattr(
        QMessageBox, "warning",
        staticmethod(lambda parent, title, text: warnings.append(text)),
    )

    def redetect_with_bad_snap(dialog_self):
        dialog_self.snap_edit.setPlainText("not-a-number")
        dialog_self.redetect_button.click()

    decision = _run_review(qapp, monkeypatch, exec_side_effect=redetect_with_bad_snap)
    assert isinstance(decision, Redetect)
    assert decision.snap is None  # session policy: keep the previous list
    assert warnings and "Keeping the previous list" in warnings[0]


# --------------------------------------------------------------------- #
# MainWindow loop
# --------------------------------------------------------------------- #
def test_window_redetect_loop_uses_edited_settings(qapp, monkeypatch, tmp_path):
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("open3d")
    from src.ocp_kernel import bindings

    try:
        bindings()
    except RuntimeError as e:  # pragma: no cover - env without cadquery-ocp
        pytest.skip(str(e))

    import src.reconstruct as reconstruct

    part = trimesh.creation.box(extents=[40.0, 30.0, 10.0])
    cutter = trimesh.creation.cylinder(radius=3.0, height=40.0, sections=48)
    cutter.apply_translation([10.0, 5.0, 0.0])
    part = part.difference(cutter)
    verts, faces = np.asarray(part.vertices), np.asarray(part.faces)

    calls = []
    real_detect = reconstruct.detect_features

    def spy(verts_, faces_, snap=None, opts=None):
        calls.append((snap, opts))
        return real_detect(verts_, faces_, snap=snap, opts=opts)

    # The session holds its own reference; patch where it looks it up.
    monkeypatch.setattr("src.reconstruct_session.detect_features", spy)

    from PyQt5.QtWidgets import QWidget

    from src.gui.scene import SceneModel
    from src.gui.window import MainWindow

    # A bare QWidget acts as the dialog parent; the handler only touches
    # self.viewer.scene and self, so MainWindow.__init__ (GL viewer) is not needed.
    window = QWidget()
    scene = SceneModel()
    # MeshLike with open3d semantics: .triangles are indices, not coordinates.
    scene.add_object(
        SimpleNamespace(vertices=verts, triangles=faces), name="part", auto_align=False
    )
    window.viewer = SimpleNamespace(scene=scene)

    seen = []

    def fake_exec(dialog_self):
        seen.append(dialog_self)
        if len(seen) == 1:
            dialog_self.plane_spin.setValue(0.3)
            dialog_self.snap_edit.setPlainText("2.0\n6.25\n8.0")
            dialog_self.redetect_button.click()  # first pass asks for a re-detect
        return QDialog.Accepted

    monkeypatch.setattr(
        "src.gui.review_dialog.FeatureReviewDialog.exec_", fake_exec
    )
    out = tmp_path / "recon.step"
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(out), ""))
    )
    infos = []
    monkeypatch.setattr(
        QMessageBox, "information",
        staticmethod(lambda parent, title, text: infos.append(text)),
    )
    monkeypatch.setattr(
        QMessageBox, "critical",
        staticmethod(lambda parent, title, text: (_ for _ in ()).throw(
            AssertionError(text))),
    )

    MainWindow.reconstruct_active_cad(window)

    assert len(calls) == 2
    second_snap, second_opts = calls[1]
    assert second_opts.plane_distance == pytest.approx(0.3)
    assert 6.25 in second_snap.hole_diameters
    assert out.exists()
    assert infos and "STEP written" in infos[0]
