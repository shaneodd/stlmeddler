"""Mesh vocabulary shared by the mesh modules and the scene model.

``MeshLike`` is the structural contract consumed wherever a ``(vertices,
triangles)`` pair suffices; ``MeshArrays`` is the one concrete fabrication of
that shape, so scene objects and GUI call sites never hand-roll a throwaway
mesh object again.

Deliberately dependency-free (numpy only) so both the headless scene model and
the GUI can import it cheaply.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np


class MeshLike(Protocol):
    """Minimal structural contract consumed by the mesh verbs.

    Anything exposing ``.vertices`` / ``.triangles`` arrays (an Open3D
    TriangleMesh, a frozen :class:`MeshArrays`, or any other lightweight
    adapter) is a valid operand. The members are declared read-only: consumers
    only ever consume them, so immutable adapters satisfy the protocol too.
    """

    @property
    def vertices(self) -> Any: ...

    @property
    def triangles(self) -> Any: ...


@dataclass(frozen=True)
class MeshArrays:
    """A frozen ``(vertices, triangles)`` pair satisfying :class:`MeshLike`."""

    vertices: np.ndarray
    triangles: np.ndarray
