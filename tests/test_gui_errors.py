"""Headless tests for the GUI error dialect (Candidate 8, offscreen Qt).

One boundary owns how exceptions become dialogs: a pure classifier maps an
exception to severity + reason (``ValueError``/``OSError`` are recoverable
refusals -> warning; everything else is unexpected -> critical), the show
glue renders exactly one dialog, and ``@report_errors`` wraps whole slots so
they never propagate into Qt. Named guards replace the drifted precondition
warnings.

Seams under test (settled design, docs/architecture-review.md Candidate 8):
``classify``, ``report_exception``, the ``report_errors`` decorator on a bare
QWidget slot, and ``require_active_object`` / ``require_objects``.
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

pytest.importorskip("PyQt5")

from PyQt5.QtWidgets import QApplication, QMessageBox, QWidget  # noqa: E402

from src.gui.errors import report_errors  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def dialogs(monkeypatch):
    """Record every dialect dialog instead of showing it."""
    shown: list[tuple[str, object, str, str]] = []
    monkeypatch.setattr(
        QMessageBox, "warning",
        staticmethod(lambda parent, title, text: shown.append(("warning", parent, title, text))),
    )
    monkeypatch.setattr(
        QMessageBox, "critical",
        staticmethod(lambda parent, title, text: shown.append(("critical", parent, title, text))),
    )
    return shown


# --------------------------------------------------------------------- #
# Pure classifier — no Qt needed
# --------------------------------------------------------------------- #
def test_value_error_is_a_warning_showing_the_reason():
    from src.gui.errors import classify

    report = classify(ValueError("operands must be watertight volumes"))

    assert report.severity == "warning"
    assert report.reason == "operands must be watertight volumes"


def test_os_error_is_a_warning_showing_the_reason():
    from src.gui.errors import classify

    report = classify(OSError(2, "No such file or directory", "/nope/thing.stl"))

    assert report.severity == "warning"
    assert "No such file or directory" in report.reason


def test_unexpected_exception_is_critical():
    from src.gui.errors import classify

    report = classify(RuntimeError("kernel returned a null shape"))

    assert report.severity == "critical"
    assert report.reason == "kernel returned a null shape"


def test_messageless_exception_still_has_a_reportable_reason():
    from src.gui.errors import classify

    report = classify(RuntimeError())

    assert report.severity == "critical"
    assert report.reason == "RuntimeError"


# --------------------------------------------------------------------- #
# Show glue — exactly one dialog per exception
# --------------------------------------------------------------------- #
def test_warning_dialog_is_titled_by_the_context_and_bodies_the_reason(qapp, dialogs):
    from src.gui.errors import report_exception

    report_exception(None, "Failed to open file", ValueError("unsupported format 'ply'"))

    assert dialogs == [
        ("warning", None, "Failed to open file", "unsupported format 'ply'")
    ]


def test_note_is_appended_to_the_reason(qapp, dialogs):
    from src.gui.errors import report_exception

    report_exception(
        None, "Invalid snap list", ValueError("the snap list needs at least one diameter"),
        note="Keeping the previous list.",
    )

    assert len(dialogs) == 1
    severity, _parent, title, text = dialogs[0]
    assert (severity, title) == ("warning", "Invalid snap list")
    assert text == "the snap list needs at least one diameter\nKeeping the previous list."


def test_critical_dialog_has_the_uniform_title_and_a_reportable_body(qapp, dialogs):
    from src.gui.errors import report_exception

    report_exception(None, "Failed to open file", RuntimeError("null shape"))

    assert dialogs == [("critical", None, "Unexpected error", "Failed to open file: null shape")]


def test_critical_logs_the_traceback_with_zero_config(qapp, dialogs, caplog):
    from src.gui.errors import report_exception

    try:
        raise RuntimeError("null shape")
    except RuntimeError as exc:
        report_exception(None, "Failed to cut mesh", exc)

    assert caplog.records, "critical errors must reach the log (stderr via lastResort)"
    record = caplog.records[-1]
    assert record.levelname == "ERROR"
    assert "Failed to cut mesh" in record.getMessage()
    assert record.exc_info is not None, "the traceback rides on the log record"


def test_warnings_are_not_logged(qapp, dialogs, caplog):
    from src.gui.errors import report_exception

    with caplog.at_level("WARNING"):
        report_exception(None, "Failed to open file", OSError(2, "No such file"))

    assert not [r for r in caplog.records if r.levelname == "ERROR"]


# --------------------------------------------------------------------- #
# Slot decorator — the boundary that never propagates
# --------------------------------------------------------------------- #
class _SlotHost(QWidget):
    """Bare QWidget standing in for MainWindow (the test_busy_threading pattern)."""

    @report_errors("Failed to open file")
    def open_file(self, path: str) -> None:
        self.opened = path

    @report_errors("Failed to open file")
    def broken_open(self, path: str) -> None:
        raise OSError(2, "No such file or directory", path)

    @report_errors("Failed to cut mesh")
    def exploding_cut(self) -> None:
        raise RuntimeError("null shape")


def test_happy_slot_runs_untouched_and_shows_nothing(qapp, dialogs):
    host = _SlotHost()

    host.open_file("/tmp/ok.stl")  # must not raise, must not dialog

    assert host.opened == "/tmp/ok.stl"
    assert dialogs == []


def test_refusing_slot_warns_once_against_the_widget_and_swallows(qapp, dialogs):
    host = _SlotHost()

    host.broken_open("/nope/thing.stl")  # must not propagate into Qt

    assert len(dialogs) == 1
    severity, parent, title, text = dialogs[0]
    assert (severity, parent, title) == ("warning", host, "Failed to open file")
    assert "No such file or directory" in text


def test_exploding_slot_goes_critical_and_swallows(qapp, dialogs):
    host = _SlotHost()

    host.exploding_cut()  # must not propagate into Qt

    assert len(dialogs) == 1
    severity, parent, title, text = dialogs[0]
    assert (severity, parent, title) == ("critical", host, "Unexpected error")
    assert text == "Failed to cut mesh: null shape"
