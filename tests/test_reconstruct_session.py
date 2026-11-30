"""Headless tests for the reconstruction session (src/reconstruct_session.py).

The session owns the detect -> review -> re-detect loop and its policy
(scan defaults, snap-list recovery, detection-failure outcome) behind a
narrow Reviewer seam. Detection is stubbed here: these tests exercise the
loop, not the detector (that has its own suite in test_reconstruct.py).
"""

from types import SimpleNamespace

import numpy as np
import pytest


def _features():
    """A minimal feature set — enough for the session loop, no geometry needed."""
    from src.reconstruct import FeatureSet

    return FeatureSet(
        planes=[],
        holes=[],
        bbox_min=(-1.0, -1.0, -1.0),
        bbox_max=(1.0, 1.0, 1.0),
        triangles=12,
    )


class ScriptedReviewer:
    """Returns queued decisions in order; records what it was shown."""

    def __init__(self, *decisions):
        self.decisions = list(decisions)
        self.seen: list[tuple] = []

    def review(self, features, snap, opts):
        self.seen.append((features, snap, opts))
        return self.decisions.pop(0)


@pytest.fixture
def stub_detect(monkeypatch):
    """Replace the session's detect_features; record calls, hand back fixtures."""

    import src.reconstruct_session as session

    calls: list[dict] = []
    queue: list = []  # FeatureSet to return, or Exception to raise per call

    def fake_detect(verts, faces, snap=None, opts=None):
        calls.append({"verts": verts, "faces": faces, "snap": snap, "opts": opts})
        outcome = queue.pop(0) if queue else _features()
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(session, "detect_features", fake_detect)
    return SimpleNamespace(calls=calls, queue=queue)


# --------------------------------------------------------------------- #
# Accept / result mapping
# --------------------------------------------------------------------- #
def test_accept_first_pass_returns_completed(stub_detect):
    from src.reconstruct_session import Accept, Completed, run_reconstruction_session

    accepted = _features()
    reviewer = ScriptedReviewer(Accept(accepted))

    result = run_reconstruction_session(np.zeros((4, 3)), np.array([[0, 1, 2]]), reviewer)

    assert isinstance(result, Completed)
    assert result.features is accepted
    assert len(stub_detect.calls) == 1


def test_session_starts_with_scan_defaults(stub_detect):
    from src.reconstruct import SnapList
    from src.reconstruct_session import SCAN_DEFAULTS, Accept, run_reconstruction_session

    reviewer = ScriptedReviewer(Accept(_features()))
    run_reconstruction_session(np.zeros((4, 3)), np.array([[0, 1, 2]]), reviewer)

    first = stub_detect.calls[0]
    assert first["opts"] == SCAN_DEFAULTS
    assert first["opts"].plane_distance == pytest.approx(0.2)
    assert first["opts"].cylinder_distance == pytest.approx(0.2)
    assert first["snap"] == SnapList.default()


# --------------------------------------------------------------------- #
# Re-detect loop
# --------------------------------------------------------------------- #
def test_redetect_once_then_accept(stub_detect):
    from src.reconstruct import DetectOptions, SnapList
    from src.reconstruct_session import (
        Accept,
        Completed,
        Redetect,
        run_reconstruction_session,
    )

    new_opts = DetectOptions(plane_distance=0.35, cylinder_distance=0.2)
    new_snap = SnapList(hole_diameters=(6.25,), tolerance=0.1)
    accepted = _features()
    reviewer = ScriptedReviewer(Redetect(opts=new_opts, snap=new_snap), Accept(accepted))

    result = run_reconstruction_session(np.zeros((4, 3)), np.array([[0, 1, 2]]), reviewer)

    assert isinstance(result, Completed)
    assert result.features is accepted
    assert len(stub_detect.calls) == 2
    second = stub_detect.calls[1]
    assert second["opts"] == new_opts
    assert second["snap"] == new_snap


def test_redetect_carries_forward_across_rounds(stub_detect):
    """A re-detect's options persist into later rounds until changed again."""
    from src.reconstruct import DetectOptions, SnapList
    from src.reconstruct_session import (
        Accept,
        Completed,
        Redetect,
        run_reconstruction_session,
    )

    loose = DetectOptions(plane_distance=0.4, cylinder_distance=0.3)
    wide_snap = SnapList(hole_diameters=(4.0, 8.0), tolerance=0.2)
    reviewer = ScriptedReviewer(
        Redetect(opts=loose, snap=wide_snap),
        Redetect(opts=loose, snap=None),  # only tolerances change this round
        Accept(_features()),
    )

    result = run_reconstruction_session(np.zeros((4, 3)), np.array([[0, 1, 2]]), reviewer)

    assert isinstance(result, Completed)
    third = stub_detect.calls[2]
    assert third["opts"] == loose
    assert third["snap"] == wide_snap


# --------------------------------------------------------------------- #
# Cancel and failure outcomes
# --------------------------------------------------------------------- #
def test_cancel_ends_session_after_one_detection(stub_detect):
    from src.reconstruct_session import Cancel, Cancelled, run_reconstruction_session

    reviewer = ScriptedReviewer(Cancel())
    result = run_reconstruction_session(np.zeros((4, 3)), np.array([[0, 1, 2]]), reviewer)

    assert isinstance(result, Cancelled)
    assert len(stub_detect.calls) == 1
    assert len(reviewer.seen) == 1


def test_detection_failure_is_failed_outcome(stub_detect):
    from src.reconstruct_session import Failed, run_reconstruction_session

    stub_detect.queue.append(ValueError("mesh has no triangles"))
    reviewer = ScriptedReviewer()  # must never be consulted

    result = run_reconstruction_session(np.zeros((4, 3)), np.array([[0, 1, 2]]), reviewer)

    assert isinstance(result, Failed)
    assert "mesh has no triangles" in result.reason
    assert reviewer.seen == []


def test_reviewer_sees_current_features_snap_and_opts(stub_detect):
    """Each review call is shown the candidate and the state behind it."""
    from src.reconstruct import DetectOptions, SnapList
    from src.reconstruct_session import Accept, Redetect, run_reconstruction_session

    candidate = _features()
    stub_detect.queue.extend([candidate, candidate])
    edited_snap = SnapList(hole_diameters=(5.0,), tolerance=0.1)
    edited_opts = DetectOptions(plane_distance=0.3, cylinder_distance=0.25)
    reviewer = ScriptedReviewer(
        Redetect(opts=edited_opts, snap=edited_snap), Accept(candidate)
    )

    run_reconstruction_session(np.zeros((4, 3)), np.array([[0, 1, 2]]), reviewer)

    shown_features, shown_snap, shown_opts = reviewer.seen[1]
    assert shown_features is candidate
    assert shown_snap == edited_snap
    assert shown_opts == edited_opts


# --------------------------------------------------------------------- #
# Snap-list recovery policy
# --------------------------------------------------------------------- #
def test_invalid_snap_list_keeps_previous(stub_detect):
    """A re-detect without a usable snap list keeps the one already in force."""
    from src.reconstruct import DetectOptions, SnapList
    from src.reconstruct_session import (
        Accept,
        Completed,
        Redetect,
        run_reconstruction_session,
    )

    good_snap = SnapList(hole_diameters=(6.25,), tolerance=0.1)
    reviewer = ScriptedReviewer(
        Redetect(opts=DetectOptions(), snap=good_snap),
        Redetect(opts=DetectOptions(), snap=None),  # reviewer's edit was invalid
        Accept(_features()),
    )

    result = run_reconstruction_session(np.zeros((4, 3)), np.array([[0, 1, 2]]), reviewer)

    assert isinstance(result, Completed)
    assert stub_detect.calls[2]["snap"] == good_snap


# --------------------------------------------------------------------- #
# STEP path policy
# --------------------------------------------------------------------- #
def test_normalize_step_path_appends_default_suffix():
    from src.reconstruct_session import normalize_step_path

    assert normalize_step_path("/tmp/part") == "/tmp/part.step"
    assert normalize_step_path("/tmp/PART.STEP") == "/tmp/PART.STEP"
    assert normalize_step_path("/tmp/part.stp") == "/tmp/part.stp"
    assert normalize_step_path("/tmp/part.txt") == "/tmp/part.txt.step"

