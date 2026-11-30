"""
Reconstruction session: scan geometry -> accepted feature set.

One pass from ``(verts, tris)`` to a human-approved :class:`FeatureSet`:
detect features, ask a :class:`Reviewer` to judge them, re-detect with the
reviewer's new options until it accepts, cancels, or detection fails. All
session policy lives here -- the scan-tuning defaults (:data:`SCAN_DEFAULTS`)
and snap-list recovery (an invalid list keeps the previous one) -- so the GUI
stays thin and the loop is testable without a display.

No Qt, no filesystem I/O: the reviewer arrives as a one-method Protocol and
the outcome is a result union, never an exception::

    Completed(features) | Cancelled() | Failed(reason)

A :class:`Reviewer` is satisfied in production by the Qt review dialog and in
tests by scripted fakes. A detection error mid-loop is a domain outcome
(:class:`Failed`), not a raised exception.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .reconstruct import DetectOptions, FeatureSet, SnapList, detect_features

# Slightly looser tolerances than the strict detection defaults: scans rarely
# sit perfectly on their nominal geometry. The review dialog exposes both knobs.
SCAN_DEFAULTS = DetectOptions(plane_distance=0.2, cylinder_distance=0.2)


# --------------------------------------------------------------------- #
# Reviewer seam: decisions
# --------------------------------------------------------------------- #
@dataclass(frozen=True)
class Accept:
    """The reviewer approves this feature set; the session is done."""

    features: FeatureSet


@dataclass(frozen=True)
class Redetect:
    """Re-run detection with these options.

    ``snap`` is the reviewer's new snap list, or ``None`` when it could not
    provide a valid one -- the session then keeps the previous list.
    """

    opts: DetectOptions
    snap: SnapList | None = None


@dataclass(frozen=True)
class Cancel:
    """The reviewer walked away; nothing is built."""


ReviewDecision = Accept | Redetect | Cancel


class Reviewer(Protocol):
    """Judges one candidate feature set per call (see GLOSSARY.md)."""

    def review(
        self, features: FeatureSet, snap: SnapList, opts: DetectOptions
    ) -> ReviewDecision: ...


# --------------------------------------------------------------------- #
# Session outcome
# --------------------------------------------------------------------- #
@dataclass(frozen=True)
class Completed:
    """The reviewer accepted this feature set."""

    features: FeatureSet


@dataclass(frozen=True)
class Cancelled:
    """The reviewer cancelled before accepting."""


@dataclass(frozen=True)
class Failed:
    """Detection raised mid-loop; ``reason`` is fit to show the user."""

    reason: str


SessionResult = Completed | Cancelled | Failed


# --------------------------------------------------------------------- #
# STEP path policy (pure; exported for the GUI's save dialogs)
# --------------------------------------------------------------------- #
_STEP_SUFFIXES = (".step", ".stp")


def normalize_step_path(path: str) -> str:
    """Return ``path`` with a STEP suffix, appending ``.step`` when missing."""
    if path.lower().endswith(_STEP_SUFFIXES):
        return path
    return path + ".step"


def run_reconstruction_session(
    verts: np.ndarray, tris: np.ndarray, reviewer: Reviewer
) -> SessionResult:
    """Detect, review and re-detect until accepted, cancelled or failed.

    Args:
        verts: (N,3) vertex coordinates in millimetres.
        tris: (M,3) triangle indices into ``verts``.
        reviewer: Judge of each candidate feature set; see :class:`Reviewer`.

    Returns:
        :class:`Completed` with the accepted features, :class:`Cancelled`, or
        :class:`Failed` when detection raised.
    """
    opts = SCAN_DEFAULTS
    snap = SnapList.default()
    while True:  # re-detect until a decision ends the loop; Cancel is the exit
        try:
            features = detect_features(verts, tris, snap=snap, opts=opts)
        except Exception as e:
            return Failed(str(e))

        match reviewer.review(features, snap, opts):
            case Accept(features=accepted):
                return Completed(accepted)
            case Cancel():
                return Cancelled()
            case Redetect(opts=new_opts, snap=new_snap):
                opts = new_opts
                if new_snap is not None:
                    snap = new_snap
