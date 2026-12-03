"""Canonical lightweight mesh adapter.

The helpers in :mod:`src.mesh_ops` consume anything exposing ``.vertices`` /
``.triangles`` arrays (the structural ``MeshLike`` protocol defined there).
:class:`MeshArrays` is the one concrete fabrication of that shape, so scene
objects and GUI call sites never hand-roll a throwaway mesh object again.

Deliberately dependency-free (numpy only) so both the headless scene model and
the GUI can import it cheaply.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MeshArrays:
    """A frozen ``(vertices, triangles)`` pair satisfying ``src.mesh_ops.MeshLike``."""

    vertices: np.ndarray
    triangles: np.ndarray
