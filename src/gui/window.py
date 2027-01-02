"""
MainWindow definition for the STL/OBJ Processing Tool desktop GUI.

Uses PyQt5 and embeds a :class:`MeshViewer` widget for 3-D visualisation. The
:class:`~src.gui.scene.SceneModel` behind the viewer is the sanctioned model
interface: this window reads and mutates ``viewer.scene`` directly and keeps
its object list, selection highlight and transform spin boxes in sync by
subscribing to scene changes — it never refreshes them by hand.
"""

import contextlib
from pathlib import Path

import numpy as np
from PyQt5.QtCore import QSize
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import (
    QAction,
    QCheckBox,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from .busy import run_busy
from .errors import report_errors, require_active_object, require_objects
from .icons import icon
from .scene import SceneModel
from .viewer import MeshViewer


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("STL/OBJ Processing Tool")
        self.resize(1200, 768)

        central = QWidget(self)
        main_layout = QVBoxLayout(central)
        content_layout = QHBoxLayout()

        # Left: viewer
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        self.viewer = MeshViewer(parent=left_widget)
        left_layout.addWidget(self.viewer)

        # Right: control panels (Objects / Cut Plane / Transform)
        right_widget = QWidget()
        right_widget.setObjectName("sidebar")
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(10, 10, 10, 10)
        right_layout.setSpacing(12)

        objects_group = QGroupBox("Objects")
        objects_layout = QVBoxLayout(objects_group)
        self.object_list = QListWidget()
        self.object_list.setMinimumWidth(180)
        self.object_list.setMaximumWidth(260)
        self.object_list.itemSelectionChanged.connect(self._on_list_selection_changed)
        objects_layout.addWidget(self.object_list)

        self.delete_button = QPushButton("Delete Selected Object")
        self.delete_button.setEnabled(False)
        self.delete_button.clicked.connect(self._delete_selected_object)
        objects_layout.addWidget(self.delete_button)
        right_layout.addWidget(objects_group)

        # Cut plane panel
        cut_group = QGroupBox("Cut Plane")
        cut_layout = QVBoxLayout(cut_group)
        self.cut_z_spin = QDoubleSpinBox()
        self.cut_z_spin.setRange(-100000.0, 100000.0)
        self.cut_z_spin.setSingleStep(0.1)
        self.cut_z_spin.setValue(0.0)
        cut_layout.addWidget(QLabel("Z Height:"))
        cut_layout.addWidget(self.cut_z_spin)
        self.cut_z_spin.valueChanged.connect(self._update_cut_plane_position)

        show_cut_btn = QPushButton("Show Cut Plane")
        show_cut_btn.setCheckable(True)
        show_cut_btn.toggled.connect(self._toggle_cut_plane_preview)
        cut_layout.addWidget(show_cut_btn)

        cut_btn = QPushButton("Cut Object Here")
        cut_btn.clicked.connect(self.perform_cut)
        cut_layout.addWidget(cut_btn)
        right_layout.addWidget(cut_group)

        content_layout.addWidget(left_widget, stretch=3)
        content_layout.addWidget(right_widget, stretch=1)
        main_layout.addLayout(content_layout)

        # Transform control panel (edits the active object)
        transform_group = QGroupBox("Transform")
        panel_layout = QGridLayout(transform_group)
        self.spin_x = self._add_spin(panel_layout, 0, "Rotate X (\u00b0):", -180.0, 180.0, 1.0)
        self.spin_y = self._add_spin(panel_layout, 1, "Rotate Y (\u00b0):", -180.0, 180.0, 1.0)
        self.spin_z = self._add_spin(panel_layout, 2, "Rotate Z (\u00b0):", -180.0, 180.0, 1.0)
        self.spin_tx = self._add_spin(panel_layout, 3, "Move X:", -100000.0, 100000.0, 0.1)
        self.spin_ty = self._add_spin(panel_layout, 4, "Move Y:", -100000.0, 100000.0, 0.1)
        self.spin_tz = self._add_spin(panel_layout, 5, "Move Z:", -100000.0, 100000.0, 0.1)
        self.spin_w = self._add_spin(
            panel_layout, 6, "Width X (mm):", 0.001, 100000.0, 0.1, default=1.0
        )
        self.spin_d = self._add_spin(
            panel_layout, 7, "Depth Y (mm):", 0.001, 100000.0, 0.1, default=1.0
        )
        self.spin_h = self._add_spin(
            panel_layout, 8, "Height Z (mm):", 0.001, 100000.0, 0.1, default=1.0
        )
        self.lock_ratio_check = QCheckBox("Lock proportions")
        panel_layout.addWidget(self.lock_ratio_check, 9, 0, 1, 2)
        right_layout.addWidget(transform_group)
        right_layout.addStretch(1)

        central.setLayout(main_layout)
        self.setCentralWidget(central)

        # Guard to avoid feedback loops when populating UI from object state.
        self._syncing = False

        for spin in (self.spin_x, self.spin_y, self.spin_z,
                     self.spin_tx, self.spin_ty, self.spin_tz):
            spin.valueChanged.connect(self._on_transform_edited)
        for spin in (self.spin_w, self.spin_d, self.spin_h):
            spin.valueChanged.connect(lambda _v, s=spin: self._on_dimension_edited(s))

        # Mirror the scene: every list/selection/spin refresh flows from a
        # scene notification — no manual refresh calls at any mutation site.
        # (STRUCTURE's fan-out reaches all three hooks, so structural changes
        # rebuild rows *and* sync selection *and* reload the transform UI.)
        scene = self.viewer.scene
        scene.on_structure(self._on_scene_structure)
        scene.on_pose(self._on_scene_pose)
        scene.on_active(self._on_scene_active)
        self.viewer.face_pick_done.connect(lambda: self.statusBar().clearMessage())
        self.viewer.measure_done.connect(lambda: self.statusBar().clearMessage())

        self._create_actions()
        self._setup_menu()
        self._setup_toolbar()

    # ------------------------------------------------------------------ #
    # Toolbar / theme hot-reload
    # ------------------------------------------------------------------ #
    def _setup_toolbar(self) -> None:
        """Icon toolbar reusing the menu actions; menus keep everything."""
        toolbar = QToolBar("Main", self)
        toolbar.setObjectName("mainToolbar")
        toolbar.setMovable(False)
        toolbar.setFloatable(False)
        toolbar.setIconSize(QSize(20, 20))
        self.addToolBar(toolbar)

        entries = (
            (self.open_action, "folder-open"),
            (self.project_open_action, "folder-input"),
            (self.project_save_action, "folder-output"),
            None,
            (self.diff_action, "circle-minus"),
            (self.union_action, "merge"),
            (self.primitive_action, "box"),
            (self.cut_action, "scissors"),
            None,
            (self.align_face_action, "align-horizontal-distribute-center"),
            (self.center_action, "crosshair"),
            None,
            (self.measure_action, "ruler"),
            (self.health_action, "activity"),
            (self.prune_fragments_action, "trash-2"),
            None,
            (self.reconstruct_action, "scan"),
        )
        for entry in entries:
            if entry is None:
                toolbar.addSeparator()
            else:
                action, icon_name = entry
                action.setIcon(icon(icon_name))
                toolbar.addAction(action)

        # Dev-only stylesheet hot-reload; invisible in the toolbar itself.
        self.reload_theme_action = QAction("Reload Stylesheet", self)
        self.reload_theme_action.setShortcut(QKeySequence("Ctrl+Shift+R"))
        self.reload_theme_action.triggered.connect(self._reload_theme)
        self.addAction(self.reload_theme_action)

    def _reload_theme(self) -> bool:
        from . import theme

        ok = theme.reload_stylesheet()
        self.statusBar().showMessage("Stylesheet reloaded" if ok else "Stylesheet reload failed")
        return ok

    @staticmethod
    def _add_spin(layout, row, label, lo, hi, step, default=0.0):
        layout.addWidget(QLabel(label), row, 0)
        spin = QDoubleSpinBox()
        spin.setRange(lo, hi)
        spin.setSingleStep(step)
        spin.setValue(default)
        layout.addWidget(spin, row, 1)
        return spin

    # ------------------------------------------------------------------ #
    # Menu / actions
    # ------------------------------------------------------------------ #
    def _create_actions(self) -> None:
        self.open_action = QAction("&Open", self)
        self.open_action.triggered.connect(self.open_file)

        self.project_open_action = QAction("Open Project...", self)
        self.project_open_action.triggered.connect(self.open_project)
        self.project_save_action = QAction("Save Project As...", self)
        self.project_save_action.triggered.connect(self.save_project)

        self.save_action = QAction("Export Mesh...", self)
        self.save_action.triggered.connect(self.save_file)

        self.export_step_action = QAction("Export STEP...", self)
        self.export_step_action.setStatusTip(
            "Convert the whole scene to a STEP (B-rep) file for CAD applications"
        )
        self.export_step_action.triggered.connect(self.export_step)

        self.export_step_active_action = QAction("Export Active Object as STEP...", self)
        self.export_step_active_action.setStatusTip(
            "Convert only the selected object to a STEP (B-rep) file"
        )
        self.export_step_active_action.triggered.connect(self.export_active_step)

        self.reconstruct_action = QAction("Reconstruct CAD from Active Object...", self)
        self.reconstruct_action.setStatusTip(
            "Detect planes and holes, review/snap the dimensions, build a clean STEP solid"
        )
        self.reconstruct_action.triggered.connect(self.reconstruct_active_cad)

        self.diff_action = QAction("Boolean Difference", self)
        self.diff_action.triggered.connect(self.boolean_difference)
        self.union_action = QAction("Boolean Union", self)
        self.union_action.triggered.connect(self.boolean_union)
        self.primitive_action = QAction("Create Primitive", self)
        self.primitive_action.triggered.connect(self.create_primitive)

        self.cut_action = QAction("Cut at Z Height...", self)
        self.cut_action.triggered.connect(self.perform_cut)

        self.align_face_action = QAction("Align Face to Build Plate", self)
        self.align_face_action.setStatusTip(
            "Click a face in the viewer, then that face is laid flat on the plate"
        )
        self.align_face_action.triggered.connect(self.align_face_to_plate)

        self.center_action = QAction("Center on Build Plate", self)
        self.center_action.setStatusTip(
            "Move the active object so it is centred over the plate origin"
        )
        self.center_action.triggered.connect(self.center_on_plate)

        self.health_action = QAction("Check Mesh Health...", self)
        self.health_action.setStatusTip(
            "Validate the active object: watertight, manifold, self-intersections, winding"
        )
        self.health_action.triggered.connect(self.check_mesh_health)

        self.prune_fragments_action = QAction("Remove Floating Fragments...", self)
        self.prune_fragments_action.setStatusTip(
            "Delete small open pieces detached from the main body (scan debris); "
            "closed solids and large open surfaces are kept"
        )
        self.prune_fragments_action.triggered.connect(self.remove_fragments)

        self.measure_action = QAction("Measure Distance", self)
        self.measure_action.setStatusTip(
            "Click two points on the model to read the distance between them"
        )
        self.measure_action.triggered.connect(self.measure_distance)

    def _setup_menu(self) -> None:
        menubar = self.menuBar()
        file_menu = menubar.addMenu("&File")
        file_menu.addAction(self.open_action)
        file_menu.addAction(self.project_open_action)
        file_menu.addAction(self.project_save_action)
        file_menu.addAction(self.save_action)
        file_menu.addAction(self.export_step_action)
        file_menu.addAction(self.export_step_active_action)
        file_menu.addSeparator()
        file_menu.addAction(self.reconstruct_action)
        ops_menu = menubar.addMenu("&Operations")
        ops_menu.addAction(self.diff_action)
        ops_menu.addAction(self.union_action)
        ops_menu.addAction(self.primitive_action)
        ops_menu.addAction(self.cut_action)
        ops_menu.addSeparator()
        ops_menu.addAction(self.align_face_action)
        ops_menu.addAction(self.center_action)
        ops_menu.addSeparator()
        ops_menu.addAction(self.measure_action)
        ops_menu.addAction(self.health_action)
        ops_menu.addAction(self.prune_fragments_action)

    # ------------------------------------------------------------------ #
    # Object list <-> viewer sync
    # ------------------------------------------------------------------ #
    # ------------------------------------------------------------------ #
    # Scene subscription (list + selection + transform UI are model mirrors)
    # ------------------------------------------------------------------ #
    def _on_scene_structure(self, change) -> None:
        """Rebuild list rows; select the new/renamed part when hinted."""
        scene = self.viewer.scene
        row = scene.active_index
        if change.name_hint is not None:
            hint_row = scene.get_index(change.name_hint)
            if hint_row >= 0:
                row = hint_row
        self._syncing = True
        self.object_list.clear()
        for obj in scene.get_objects():
            self.object_list.addItem(obj.name)
        if 0 <= row < self.object_list.count():
            self.object_list.setCurrentRow(row)
        self._syncing = False
        self._update_delete_button_state()

    def _on_scene_pose(self, _change) -> None:
        # Guarded like the list sync: a spin-box edit writes the model, and the
        # resulting POSE event must not echo back into the spins mid-edit.
        if self._syncing:
            return
        self._load_active_transform_into_ui()

    def _on_scene_active(self, _change) -> None:
        if self._syncing:
            return
        self._syncing = True
        row = self.viewer.scene.active_index
        if not 0 <= row < self.object_list.count():
            row = -1
        self.object_list.setCurrentRow(row)
        self._syncing = False
        self._update_delete_button_state()
        self._load_active_transform_into_ui()

    def _on_list_selection_changed(self) -> None:
        if self._syncing:
            return
        row = self.object_list.currentRow()
        self.viewer.scene.set_active(row)  # ACTIVE notification syncs everything
        self._update_delete_button_state()

    def _update_delete_button_state(self) -> None:
        self.delete_button.setEnabled(len(self.object_list.selectedItems()) > 0)

    # ------------------------------------------------------------------ #
    # Transform UI <-> active object
    # ------------------------------------------------------------------ #
    def _load_active_transform_into_ui(self) -> None:
        t = self.viewer.scene.get_transform()
        w, d, h = self.viewer.scene.get_dimensions()
        self._syncing = True
        for spin, val in ((self.spin_x, t.rot_x), (self.spin_y, t.rot_y),
                          (self.spin_z, t.rot_z), (self.spin_tx, t.trans_x),
                          (self.spin_ty, t.trans_y), (self.spin_tz, t.trans_z)):
            spin.setValue(val)
        for spin, val in ((self.spin_w, w), (self.spin_d, d), (self.spin_h, h)):
            spin.setValue(val)
        self._syncing = False

    def _on_transform_edited(self) -> None:
        if self._syncing or self.viewer.scene.active_index < 0:
            return
        # Write the model under the guard so the POSE notifications do not echo
        # back into the spins while both calls are in flight.
        self._syncing = True
        try:
            self.viewer.scene.set_rotation(
                rx=self.spin_x.value(), ry=self.spin_y.value(), rz=self.spin_z.value()
            )
            self.viewer.scene.set_translation(
                tx=self.spin_tx.value(), ty=self.spin_ty.value(), tz=self.spin_tz.value()
            )
        finally:
            self._syncing = False

    def _on_dimension_edited(self, changed) -> None:
        if self._syncing or self.viewer.scene.active_index < 0:
            return
        w, d, h = self.viewer.scene.get_dimensions()
        if self.lock_ratio_check.isChecked():
            current = {id(self.spin_w): w, id(self.spin_d): d, id(self.spin_h): h}[id(changed)]
            if current > 0.0:
                ratio = changed.value() / current
                w, d, h = w * ratio, d * ratio, h * ratio
        else:
            w, d, h = self.spin_w.value(), self.spin_d.value(), self.spin_h.value()
        self._syncing = True
        try:
            self.viewer.scene.set_dimensions(width=w, depth=d, height=h)
        finally:
            self._syncing = False
        self._resync_dimension_spins()

    def _resync_dimension_spins(self) -> None:
        """Snap the W/D/H boxes back to the object's true dimensions after an edit."""
        w, d, h = self.viewer.scene.get_dimensions()
        self._syncing = True
        self.spin_w.setValue(w)
        self.spin_d.setValue(d)
        self.spin_h.setValue(h)
        self._syncing = False

    def align_face_to_plate(self) -> None:
        if not require_objects(self.viewer.scene, self):
            return
        self.statusBar().showMessage(
            "Click a face to lay on the build plate (Esc to cancel)", 8000
        )
        self.viewer.start_face_pick_mode()

    def measure_distance(self) -> None:
        if not require_objects(self.viewer.scene, self):
            return
        self.statusBar().showMessage(
            "Measure mode: click two points on the model (Esc to cancel)", 8000
        )
        self.viewer.start_measure_mode()

    def center_on_plate(self) -> None:
        if require_active_object(self.viewer.scene, self) is None:
            return
        self.viewer.scene.center_active_on_plate()

    @report_errors("Health check failed")
    def check_mesh_health(self) -> None:
        index = require_active_object(self.viewer.scene, self)
        if index is None:
            return
        from src.mesh_repair import mesh_health

        obj = self.viewer.scene.get_objects()[index]
        work = obj.local_mesh()  # snapshot on the GUI thread for the worker
        report = run_busy(self, "Checking mesh health\u2026", lambda: mesh_health(work))
        # The report is the whole verdict: problems render the detail, ok decides
        # the dialog. Self-intersection SKIP stays visible - an unchecked mesh
        # must not read as a checked-and-healthy one.
        body = f"Signed volume: {report.volume:.3f}   Pieces: {report.components}"
        if not report.self_intersection_checked:
            body += "\n(Self-intersection check skipped: mesh too large.)"
        if report.ok:
            QMessageBox.information(
                self, f"Mesh Health - {obj.name}",
                "This mesh is valid.\n\n" + body,
            )
        else:
            detail = "\n".join(f"- {p}" for p in report.problems)
            answer = QMessageBox.question(
                self, f"Mesh Health - {obj.name}",
                "This mesh has problems:\n" + detail + "\n\n" + body
                + "\n\nAttempt automatic repair?\n"
                  "(Welds vertices, removes degenerate/duplicate faces and floating\n"
                  "fragments, caps holes and splits pinched vertices;\n"
                  "self-intersections between existing faces need manual editing.)",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if answer == QMessageBox.Yes:
                self._repair_active_object(index)

    @report_errors("Automatic repair failed")
    def _repair_active_object(self, index: int) -> None:
        """Run repair_mesh on the object at ``index`` and apply it via the scene."""
        from src.mesh_repair import mesh_health, repair_mesh

        obj = self.viewer.scene.get_objects()[index]
        work = obj.local_mesh()  # snapshot on the GUI thread for the worker

        def _work():
            repaired = repair_mesh(work)
            return repaired, mesh_health(repaired)

        repaired, after = run_busy(self, "Repairing mesh\u2026", _work)
        if after.ok:
            # Apply through the model so every subscriber hears about it; the
            # STRUCTURE notification rebuilds render caches and repaints.
            # Transforms stay untouched so the object keeps its placement.
            self.viewer.scene.set_object_geometry(
                index,
                np.asarray(repaired.vertices).copy(),
                np.asarray(repaired.triangles).copy(),
            )
            QMessageBox.information(
                self, f"Repair complete - {obj.name}",
                "The mesh was repaired successfully.\n\n"
                f"Watertight: yes   Pieces: {after.components}   "
                f"Volume: {after.volume:.3f}\n\n"
                "Save the file to keep the fixed version.",
            )
        else:
            remaining = "\n".join(f"- {p}" for p in after.problems)
            QMessageBox.warning(
                self, f"Repair incomplete - {obj.name}",
                "The mesh was left unchanged; automatic repair could not fix:\n"
                + remaining,
            )

    @report_errors("Removing floating fragments failed")
    def remove_fragments(self) -> None:
        """Delete small open pieces detached from the active object's body.

        Removal deletes geometry, so it is Repair (glossary "Repair"): the
        candidate set is computed first, but nothing is applied until the
        user confirms. Closed separate solids and large open surfaces are
        never flagged, so intentional geometry survives the scan.
        """
        index = require_active_object(self.viewer.scene, self)
        if index is None:
            return
        from src.mesh_repair import remove_floating_fragments

        obj = self.viewer.scene.get_objects()[index]
        work = obj.local_mesh()  # snapshot on the GUI thread for the worker
        pruned, report = run_busy(
            self, "Searching for floating fragments\u2026",
            lambda: remove_floating_fragments(work),
        )
        if report.fragments_removed == 0:
            QMessageBox.information(
                self, f"No floating fragments - {obj.name}",
                "No small open pieces detached from the main body were found.\n"
                "The mesh was left unchanged.",
            )
            return
        answer = QMessageBox.question(
            self, f"Floating fragments in {obj.name}",
            f"{report.fragments_removed} floating fragment(s) found: small open "
            f"pieces detached from the main body ({report.faces_removed} face(s)).\n\n"
            "Remove them?\n"
            "(Closed separate solids and large open surfaces are kept.)",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.Yes,
        )
        if answer != QMessageBox.Yes:
            self.statusBar().showMessage(
                f"Kept {report.fragments_removed} floating fragment(s) in "
                f"'{obj.name}'", 8000,
            )
            return
        self.viewer.scene.set_object_geometry(
            index,
            np.asarray(pruned.vertices).copy(),
            np.asarray(pruned.triangles).copy(),
        )
        self.statusBar().showMessage(
            f"Removed {report.fragments_removed} floating fragment(s) from "
            f"'{obj.name}'", 8000,
        )

    # ------------------------------------------------------------------ #
    # File operations
    # ------------------------------------------------------------------ #
    @report_errors("Failed to open file")
    def open_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open Mesh", "", "Mesh Files (*.stl *.obj)")
        if not path:
            return
        from src.mesh_io import load_mesh
        from src.mesh_repair import (
            is_watertight,
            normalize_mesh,
            remove_floating_fragments,
            repair_mesh,
        )
        from src.mesh_split import split_components

        mesh = run_busy(
            self, f"Loading {Path(path).name}\u2026", lambda: load_mesh(path)
        )
        name = self._unique_name(Path(path).stem)

        # Normalise silently on import (glossary "Normalization"): weld, drop
        # unusable faces, unify winding - geometry-preserving, so no consent
        # prompt is needed. A failure here must never lose the user's file,
        # so the raw mesh is kept and only an advisory is shown.
        try:
            mesh = run_busy(self, f"Normalising {name}\u2026", lambda: normalize_mesh(mesh))
        except Exception:
            self.viewer.scene.add_object(mesh, name=name)  # STRUCTURE refreshes UI
            self.statusBar().showMessage(
                f"'{name}' could not be normalised - booleans may fail; run "
                "Operations > Check Mesh Health for details", 8000,
            )
            return

        # Floating scan debris is a Repair, not Normalization: the candidate
        # set is computed (nothing applied yet), then removal asks first - the
        # same consent rule as hole capping below (glossary "Repair"). A
        # single-piece mesh is never flagged, so clean files see no prompt.
        try:
            pruned, frag_report = run_busy(
                self, f"Checking {name} for floating fragments\u2026",
                lambda: remove_floating_fragments(mesh),
            )
        except Exception:
            pruned, frag_report = None, None  # advisory probe only
        if frag_report is not None and frag_report.fragments_removed:
            answer = QMessageBox.question(
                self, f"Floating fragments in {name}",
                f"'{name}' contains {frag_report.fragments_removed} floating "
                f"fragment(s): small open pieces detached from the main body "
                f"({frag_report.faces_removed} face(s)).\n\nRemove them?\n"
                "(Closed separate solids and large open surfaces are kept.)",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.Yes,
            )
            if answer == QMessageBox.Yes:
                mesh = pruned

        try:
            sealed = is_watertight(mesh)
        except Exception:
            sealed = True  # advisory probe only - never prompts on a broken probe

        if not sealed:
            # Capping adds material, so it is Repair, not Normalization: ask
            # first (glossary "Repair" - user-initiated, never silent).
            answer = QMessageBox.question(
                self, f"Holes in {name}",
                f"'{name}' loaded, but its surface is not a closed solid.\n\n"
                "Cap the holes to make it watertight?\n"
                "(Capping adds flat faces over the openings; booleans need a "
                "watertight mesh.)",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.Yes,
            )
            if answer == QMessageBox.Yes:
                # A failed repair keeps the normalised mesh; the advisory
                # below reports the still-open surface.
                with contextlib.suppress(Exception):
                    mesh = run_busy(
                        self, f"Repairing {name}\u2026", lambda: repair_mesh(mesh)
                    )

        # Several independent solids packed into one file is common; splitting
        # changes how the file enters the scene, so it asks first. A failed
        # probe only costs the offer - the mesh still loads whole.
        try:
            split = run_busy(
                self, f"Checking {name} for separate parts\u2026",
                lambda: split_components(mesh),
            )
        except Exception:
            split = None  # advisory probe only

        if split is not None and not split.single and self._ask_split_parts(name, split):
            self._add_split_parts(name, split)
            return

        self.viewer.scene.add_object(mesh, name=name)  # STRUCTURE refreshes UI
        try:
            if not is_watertight(mesh):
                self.statusBar().showMessage(
                    f"'{name}' is not watertight - booleans may fail; run "
                    "Operations > Check Mesh Health for details", 8000,
                )
        except Exception:
            pass  # advisory probe only — never blocks a successful load

    def _ask_split_parts(self, name: str, split) -> bool:
        """Offer to split a multi-part mesh; True when the user accepts."""
        n = len(split.parts)
        listing = "\n".join(
            f"  Part {i}: {len(p.triangles):,} triangles"
            for i, p in enumerate(split.parts, 1)
        )
        debris = (
            f"{split.dropped} tiny fragment(s) under {split.min_triangles} "
            "triangles will be discarded.\n\n"
            if split.dropped
            else ""
        )
        answer = QMessageBox.question(
            self, f"Multiple parts in {name}",
            f"'{name}' contains {n} separate parts:\n\n{listing}\n\n{debris}"
            f"Split into {n} objects?\n"
            "(Parts keep their relative placement.)",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.Yes,
        )
        return answer == QMessageBox.Yes

    def _add_split_parts(self, name: str, split) -> None:
        """Add the split parts as flat scene siblings, named ``name 1..N``.

        One group-level offset centers the whole assembly the way a single
        object would be centered; every part shares it, so their relative
        placement survives. The largest part (first) becomes active.
        """
        all_verts = np.concatenate([p.vertices for p in split.parts])
        centroid = all_verts.mean(axis=0)
        offset = (
            -float(centroid[0]),
            -float(centroid[1]),
            -float(all_verts[:, 2].min()),
        )
        stem = name
        first = len(self.viewer.scene.objects)
        for i, part in enumerate(split.parts, 1):
            self.viewer.scene.add_object(
                part,
                name=self._unique_name(f"{stem} {i}"),
                translation=offset,
            )
        self.viewer.scene.set_active(first)
        self.statusBar().showMessage(
            f"Split '{stem}' into {len(split.parts)} objects", 5000,
        )

    @report_errors("Failed to save file")
    def save_file(self) -> None:
        if not require_objects(self.viewer.scene, self):
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Mesh As", "", "Mesh Files (*.stl *.obj *.3mf)"
        )
        if not path:
            return
        from src.mesh_io import save_mesh

        merged = self.viewer.scene.merged_mesh()
        save_mesh(merged, path)
        QMessageBox.information(self, "Saved", f"Mesh saved to {path}")

    # ------------------------------------------------------------------ #
    # STEP export
    # ------------------------------------------------------------------ #
    def export_step(self) -> None:
        if not require_objects(self.viewer.scene, self):
            return
        merged = self.viewer.scene.merged_mesh()
        self._export_step_dialog(
            np.asarray(merged.vertices), np.asarray(merged.triangles)
        )

    def export_active_step(self) -> None:
        index = require_active_object(self.viewer.scene, self)
        if index is None:
            return
        obj = self.viewer.scene.get_objects()[index]
        self._export_step_dialog(
            self.viewer.scene.transformed_vertices(index), obj.tris
        )

    @report_errors("Failed to export STEP")
    def _export_step_dialog(self, verts, faces) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Export STEP", "", "STEP Files (*.step *.stp)"
        )
        if not path:
            return
        from src.reconstruct_session import normalize_step_path

        path = normalize_step_path(path)
        from src.step_ops import mesh_to_step

        result = run_busy(
            self, "Exporting STEP\u2026", lambda: mesh_to_step(verts, faces, path)
        )
        message = f"STEP exported to {result.path}\n{result.summary}"
        if not result.watertight:
            message += (
                "\n\nThe mesh is not watertight so it was written as a surface "
                "shell; CAD applications will import it as a surface body."
            )
        QMessageBox.information(self, "Export STEP", message)

    # ------------------------------------------------------------------ #
    # CAD reconstruction (detect -> review -> rebuild as B-rep)
    # ------------------------------------------------------------------ #
    @report_errors("Failed to reconstruct CAD")
    def reconstruct_active_cad(self) -> None:
        index = require_active_object(self.viewer.scene, self)
        if index is None:
            return
        obj = self.viewer.scene.get_objects()[index]
        verts = self.viewer.scene.transformed_vertices(index)

        # The session owns the detect -> review loop and its policy; this slot
        # only gathers input, shows dialogs, and builds on acceptance.
        from src.gui.review_dialog import QtFeatureReviewer
        from src.reconstruct_session import (
            Cancelled,
            Failed,
            normalize_step_path,
            run_reconstruction_session,
        )

        result = run_reconstruction_session(verts, obj.tris, QtFeatureReviewer(self))
        if isinstance(result, Cancelled):
            return
        if isinstance(result, Failed):
            QMessageBox.critical(
                self, "Error", f"Feature detection failed: {result.reason}"
            )
            return

        path, _ = QFileDialog.getSaveFileName(
            self, "Reconstruct CAD as STEP", "", "STEP Files (*.step *.stp)"
        )
        if not path:
            return
        from src.cad_build import features_to_step

        # Reviewed build: the reviewer already dropped or ticked every
        # partial wall, so the rebuild threshold must not re-apply.
        built = features_to_step(
            result.features, normalize_step_path(path), verts=verts, reviewed=True
        )
        QMessageBox.information(
            self, "Reconstruct CAD", f"STEP written to {built.path}\n{built.summary}"
        )

    # ------------------------------------------------------------------ #
    # Project persistence (.stlproj)
    # ------------------------------------------------------------------ #
    @report_errors("Failed to open project")
    def open_project(self) -> None:
        if self.viewer.scene.get_objects():
            resp = QMessageBox.question(
                self,
                "Open Project",
                "Replace current scene?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if resp != QMessageBox.Yes:
                return
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Project", "", "STL Meddler Project (*.stlproj)"
        )
        if not path:
            return
        loaded = SceneModel.load_project(path)
        # In-place swap keeps the scene instance (and every subscription)
        # alive; its STRUCTURE notification refreshes list, view and UI.
        self.viewer.scene.replace_all(loaded.objects, loaded.active_index)

    @report_errors("Failed to save project")
    def save_project(self) -> None:
        if not require_objects(self.viewer.scene, self):
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Project As", "", "STL Meddler Project (*.stlproj)"
        )
        if not path:
            return
        if not path.lower().endswith(".stlproj"):
            path += ".stlproj"
        self.viewer.scene.save_project(path)
        QMessageBox.information(self, "Saved", f"Project saved to {path}")

    def _unique_name(self, base):
        existing = {o.name for o in self.viewer.scene.get_objects()}
        if base not in existing:
            return base
        i = 1
        while f"{base}_{i}" in existing:
            i += 1
        return f"{base}_{i}"

    # ------------------------------------------------------------------ #
    # Operations
    # ------------------------------------------------------------------ #
    @report_errors("Failed to create primitive")
    def create_primitive(self) -> None:
        from PyQt5.QtWidgets import QDialog

        from src.gui.primitive_dialog import PrimitiveDialog

        dialog = PrimitiveDialog(self)
        if dialog.exec_() != QDialog.Accepted:
            return
        shape, kwargs = dialog.values()
        from src.primitives import create_primitive as make_primitive

        mesh = make_primitive(shape, **kwargs)
        name = self._unique_name(shape)
        self.viewer.scene.add_object(mesh, name=name)  # STRUCTURE refreshes UI

    def _boolean_op(self, kind):
        scene = self.viewer.scene
        active = require_active_object(scene, self)
        if active is None:
            return
        objs = scene.get_objects()
        others = [o.name for i, o in enumerate(objs) if i != active]
        if not others:
            QMessageBox.warning(
                self, "Warning", "Need at least two objects to perform a boolean."
            )
            return

        from PyQt5.QtWidgets import QInputDialog

        active_name = objs[active].name
        if kind == "difference":
            title = "Boolean Difference"
            prompt = f"Subtract which object from '{active_name}'?"
        else:
            title = "Boolean Union"
            prompt = f"Union '{active_name}' with which object?"

        other_name, ok = QInputDialog.getItem(
            self, title, prompt, others, 0, False
        )
        if not ok or not other_name:
            return
        from src.mesh_boolean import boolean_difference, boolean_union

        other_index = scene.get_index(other_name)
        # Snapshot the operands as detached world-space meshes on the GUI
        # thread; the worker only ever sees plain arrays.
        mesh_a = objs[active].world_mesh()
        mesh_b = objs[other_index].world_mesh()
        func = boolean_difference if kind == "difference" else boolean_union
        result = run_busy(self, f"Running {title}\u2026", lambda: func(mesh_a, mesh_b))

        # Apply on the GUI thread through notifying mutators only. Both
        # operands are consumed; the result is named after A (world-space
        # geometry, so no auto-align).
        name_a = objs[active].name
        scene.remove_by_name(name_a)
        scene.remove_by_name(other_name)
        scene.add_object(result, name=self._unique_name(name_a), auto_align=False)

    @report_errors("Boolean Difference failed")
    def boolean_difference(self) -> None:
        self._boolean_op("difference")

    @report_errors("Boolean Union failed")
    def boolean_union(self) -> None:
        self._boolean_op("union")

    # ------------------------------------------------------------------ #
    # Cut (single unified implementation)
    # ------------------------------------------------------------------ #
    @report_errors("Failed to cut mesh")
    def perform_cut(self) -> None:
        scene = self.viewer.scene
        index = require_active_object(scene, self)
        if index is None:
            return
        z_height = self.cut_z_spin.value()
        from src.mesh_boolean import cut_mesh_at_z

        obj = scene.get_objects()[index]
        base_name = obj.name
        work = obj.world_mesh()  # snapshot on the GUI thread for the worker
        bottom, top = run_busy(
            self, f"Cutting mesh at Z={z_height}\u2026", lambda: cut_mesh_at_z(work, z_height)
        )

        # Apply on the GUI thread through notifying mutators only. The
        # pieces are already world-space geometry, so no auto-align.
        scene.remove_object(index)
        added: list[str] = []
        for piece, suffix in ((bottom, "_bottom"), (top, "_top")):
            if piece is not None and len(piece.vertices):
                idx = scene.add_object(
                    piece, name=self._unique_name(f"{base_name}{suffix}"),
                    auto_align=False,
                )
                added.append(scene.get_objects()[idx].name)
        if added:
            msg = f"Mesh cut at Z={z_height}. Parts: {', '.join(added)}."
            QMessageBox.information(self, "Cut Complete", msg)
        else:
            QMessageBox.warning(
                self, "Cut Result", f"Mesh cut at Z={z_height} but no parts remain."
            )

    # ------------------------------------------------------------------ #
    # Delete
    # ------------------------------------------------------------------ #
    def _delete_selected_object(self) -> None:
        selected = self.object_list.selectedItems()
        if not selected:
            return
        name = selected[0].text()
        idx = self.viewer.scene.get_index(name)
        if idx >= 0:
            self.viewer.scene.remove_object(idx)  # STRUCTURE syncs list + UI

    # ------------------------------------------------------------------ #
    # Cut plane preview
    # ------------------------------------------------------------------ #
    def _toggle_cut_plane_preview(self, checked):
        self.viewer.set_show_cut_plane(checked)

    def _update_cut_plane_position(self, z_value):
        self.viewer.set_cut_plane(z_value)
