"""Splitting a mesh into its separate parts (connected components).

A single STL file can hold several independent models. :func:`split_components`
groups triangles into shells — faces joined along shared edges, after welding
coincident vertices — and hands back :class:`~src.mesh_like.MeshArrays` copies
that keep the original coordinates: the parts stay exactly where they were
relative to each other.

This is neither I/O nor Repair (see the glossary): the mesh is not changed,
only grouped. The trimesh backend is loaded lazily, mirroring
:mod:`src.mesh_repair`.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import ModuleType

import numpy as np

from src.mesh_like import MeshArrays, MeshLike

#: Components below this many triangles are scan debris, not parts.
DEFAULT_MIN_TRIANGLES = 100


def _load_trimesh() -> ModuleType:
    try:
        import trimesh
        return trimesh
    except ImportError as e:
        raise RuntimeError("trimesh is required for mesh operations") from e


@dataclass(frozen=True)
class SplitResult:
    """The outcome of :func:`split_components`.

    ``parts`` are the components with at least ``min_triangles`` triangles,
    largest first, each a :class:`~src.mesh_like.MeshArrays` in the original
    coordinates. ``dropped`` counts the smaller components (scan debris) that
    were left out. ``single`` means no split is needed: the mesh holds at most
    one qualifying part. ``min_triangles`` is the threshold that produced this
    result, so callers describing ``dropped`` quote the number actually used.
    """

    parts: list[MeshArrays]
    dropped: int
    min_triangles: int = DEFAULT_MIN_TRIANGLES

    @property
    def single(self) -> bool:
        return len(self.parts) < 2


def split_components(
    mesh: MeshLike, min_triangles: int = DEFAULT_MIN_TRIANGLES
) -> SplitResult:
    """Split ``mesh`` into connected components (parts).

    Vertices are welded first (by position): raw STLs store three vertices per
    triangle, so unwelded coincident vertices would make every triangle its
    own component. Shells are then grouped by faces joined along shared
    edges, which means parts fused into one continuous shell by a boolean
    union in the source CAD program cannot be separated here, and a pile of
    exactly coincident duplicate shells collapses to single-triangle debris
    and is dropped as a whole (so nothing is offered and the mesh loads
    unchanged).

    Components with fewer than ``min_triangles`` triangles are dropped as
    debris and only counted. Parts keep their relative placement — no
    re-centering per part.
    """
    trimesh = _load_trimesh()

    tm = trimesh.Trimesh(
        vertices=np.asarray(mesh.vertices, dtype=np.float64).copy(),
        faces=np.asarray(mesh.triangles, dtype=np.int64).copy(),
        process=False,
    )
    tm.merge_vertices()

    # split() partitions faces and remaps them onto each component's own
    # compacted vertex list; the face count is preserved across the split.
    groups = [
        (int(len(np.asarray(comp.faces))), comp)
        for comp in tm.split(only_watertight=False)
    ]

    qualifying = [(count, comp) for count, comp in groups if count >= min_triangles]
    dropped = len(groups) - len(qualifying)

    parts: list[MeshArrays] = []
    for _, comp in sorted(qualifying, key=lambda g: -g[0]):
        parts.append(
            MeshArrays(
                vertices=np.asarray(comp.vertices, dtype=np.float64),
                triangles=np.asarray(comp.faces, dtype=np.int64),
            )
        )
    return SplitResult(parts=parts, dropped=dropped, min_triangles=min_triangles)
