"""run_busy call sites must hand workers plain snapshots (offscreen Qt).

The Candidate 7 invariant: everything a worker touches is captured on the
GUI thread before ``run_busy`` starts — scene objects are never read or
mutated from the worker thread. These tests drive the real window handlers
(bare QWidget as fake self, the test_review_dialog pattern) with spies that
record which thread touched what.
"""
import os
import threading

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    from PyQt5.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _window_with_cube(qapp):
    """A bare QWidget standing in for MainWindow, holding one healthy cube."""
    pytest.importorskip("open3d")
    from types import SimpleNamespace

    from PyQt5.QtWidgets import QWidget

    from src.gui.scene import SceneModel
    from src.primitives import create_primitive

    window = QWidget()
    scene = SceneModel()
    cube = create_primitive("cube", size=1.0)
    scene.add_object(cube, name="cube", auto_align=False)
    window.viewer = SimpleNamespace(scene=scene)
    return window, scene


def _spy_local_mesh(monkeypatch) -> list[int]:
    """Record which thread calls SceneObject.local_mesh."""
    from src.gui.scene import SceneObject

    idents: list[int] = []
    real = SceneObject.local_mesh

    def spy(self):
        mesh = real(self)
        idents.append(threading.get_ident())
        return mesh

    monkeypatch.setattr(SceneObject, "local_mesh", spy)
    return idents


def _spy_worker_call(monkeypatch, func_name: str) -> list[tuple[int, object]]:
    """Wrap a ``src.mesh_repair`` function to record ``(thread ident, argument)``."""
    import src.mesh_repair as mesh_repair

    calls: list[tuple[int, object]] = []
    real = getattr(mesh_repair, func_name)

    def spy(mesh):
        calls.append((threading.get_ident(), mesh))
        return real(mesh)

    monkeypatch.setattr(mesh_repair, func_name, spy)
    return calls


def _assert_snapshot_contract(
    local_mesh_idents: list[int],
    worker_calls: list[tuple[int, object]],
    main_ident: int,
    what: str,
) -> None:
    """The shared two-phase shape: GUI-thread snapshot, off-thread work."""
    from src.mesh_like import MeshArrays

    assert local_mesh_idents == [main_ident], (
        "the worker's input must be snapshotted on the GUI thread"
    )
    assert len(worker_calls) == 1
    worker_ident, mesh_arg = worker_calls[0]
    assert worker_ident != main_ident, f"{what} must run off the GUI thread"
    assert isinstance(mesh_arg, MeshArrays), (
        "the worker receives plain arrays, not a scene object"
    )


def test_health_check_snapshots_on_gui_thread(qapp, monkeypatch):
    """local_mesh() runs on the GUI thread; mesh_health gets plain arrays."""
    from PyQt5.QtWidgets import QMessageBox

    window, _scene = _window_with_cube(qapp)

    main_ident = threading.get_ident()
    local_mesh_idents = _spy_local_mesh(monkeypatch)
    health_calls = _spy_worker_call(monkeypatch, "mesh_health")
    infos = []
    monkeypatch.setattr(
        QMessageBox, "information",
        staticmethod(lambda parent, title, text: infos.append(text)),
    )
    # A repair prompt may appear for an unhealthy mesh; answer No — this
    # test is about the threading contract, not the verdict.
    monkeypatch.setattr(QMessageBox, "question", staticmethod(
        lambda *a, **k: QMessageBox.No))

    from src.gui.window import MainWindow

    MainWindow.check_mesh_health(window)

    _assert_snapshot_contract(local_mesh_idents, health_calls, main_ident,
                              "mesh work")


def test_repair_snapshots_on_gui_thread_and_applies_via_scene(qapp, monkeypatch):
    """Repair reads its input on the GUI thread, computes off-thread, and
    applies through ``set_object_geometry`` so every subscriber hears."""
    from types import SimpleNamespace

    from PyQt5.QtWidgets import QMessageBox

    import src.mesh_repair as mesh_repair

    window, scene = _window_with_cube(qapp)
    index = scene.active_index
    obj = scene.get_objects()[index]
    version_before = obj.geometry_version
    verts_before = obj.verts

    main_ident = threading.get_ident()
    local_mesh_idents = _spy_local_mesh(monkeypatch)
    repair_calls = _spy_worker_call(monkeypatch, "repair_mesh")
    # Canned healthy verdict keeps the apply path deterministic; the repair
    # maths is tested in test_mesh_repair.py.
    monkeypatch.setattr(
        mesh_repair, "mesh_health",
        lambda mesh: SimpleNamespace(ok=True, components=1, volume=2.0, problems=[]),
    )
    infos = []
    monkeypatch.setattr(
        QMessageBox, "information",
        staticmethod(lambda parent, title, text: infos.append(text)),
    )
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(
        lambda parent, title, text: (_ for _ in ()).throw(AssertionError(text))))

    from src.gui.window import MainWindow

    MainWindow._repair_active_object(window, index)

    _assert_snapshot_contract(local_mesh_idents, repair_calls, main_ident, "repair")
    # Applied through the model: version bumped, geometry replaced.
    assert obj.geometry_version == version_before + 1
    assert obj.verts is not verts_before
    assert infos and "repaired" in infos[0]
