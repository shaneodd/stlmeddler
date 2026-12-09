"""Mesh health and repair on raw arrays.

One verdict about a mesh's printability (:func:`mesh_health` → ``MeshHealth``),
a fast watertight probe, the geometry-preserving :func:`normalize_mesh`, and
the user-initiated :func:`repair_mesh`. The
backends — trimesh topology, Open3D manifold checks, mapbox-earcut cap
triangulation — are private to this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import ModuleType
from typing import Any

import numpy as np

from src.mesh_like import MeshArrays, MeshLike

# Heavy third-party imports are loaded lazily via the _load_* helpers below so
# importing this module stays cheap and optional dependencies stay optional.


def _load_open3d() -> ModuleType:
    try:
        import open3d as o3d
        return o3d
    except ImportError as e:
        raise RuntimeError("Open3D is required for mesh operations") from e


def _load_trimesh() -> ModuleType:
    try:
        import trimesh
        return trimesh
    except ImportError as e:
        raise RuntimeError("trimesh is required for mesh operations") from e


def _load_mapbox_earcut() -> ModuleType:
    try:
        import mapbox_earcut
        return mapbox_earcut
    except ImportError as e:
        raise RuntimeError("mapbox-earcut is required to fill mesh holes") from e


def is_watertight(mesh: Any) -> bool:
    """Fast watertightness test for any mesh-like object.

    Uses trimesh's sort-based edge pairing; linear-ish and safe for scans with
    hundreds of thousands of facets (Open3D's equivalent stalls on those).
    """
    verts = np.asarray(mesh.vertices, dtype=float)
    tris = np.asarray(mesh.triangles, dtype=np.int64)
    if len(verts) == 0 or len(tris) == 0:
        return False
    tm = _load_trimesh().Trimesh(vertices=verts, faces=tris, process=False)
    tm.merge_vertices()
    return bool(tm.is_watertight)


@dataclass(frozen=True)
class MeshHealth:
    """Validity report for a triangle mesh; see :func:`mesh_health`."""

    watertight: bool
    edge_manifold: bool
    vertex_manifold: bool
    self_intersecting: bool
    self_intersection_pairs: int
    self_intersection_checked: bool
    winding_consistent: bool
    components: int
    degenerate_faces: int
    duplicate_faces: int
    volume: float

    @property
    def ok(self) -> bool:
        return (
            self.watertight
            and self.edge_manifold
            and self.vertex_manifold
            and not self.self_intersecting
            and self.winding_consistent
            and self.degenerate_faces == 0
            and self.duplicate_faces == 0
            and self.volume > 0.0
        )

    @property
    def problems(self) -> list[str]:
        out: list[str] = []
        if not self.watertight:
            out.append("Not watertight: the surface has holes or open edges.")
        if not self.edge_manifold:
            out.append("Non-manifold edges: edges shared by more than two faces.")
        if not self.vertex_manifold:
            out.append("Non-manifold vertices.")
        if self.self_intersecting:
            out.append(
                f"Self-intersections: {self.self_intersection_pairs} "
                "triangle pair(s) cut through each other."
            )
        if not self.winding_consistent:
            out.append(
                "Inconsistent face winding: neighbours disagree about which side is outside."
            )
        if self.degenerate_faces:
            out.append(f"{self.degenerate_faces} degenerate (zero-area) face(s).")
        if self.duplicate_faces:
            out.append(f"{self.duplicate_faces} duplicated face(s).")
        if self.volume <= 0.0:
            out.append("Non-positive volume: inverted or flat mesh.")
        if self.components > 1:
            out.append(f"{self.components} disconnected pieces.")
        return out


def mesh_health(mesh: Any, check_self_intersections: bool | None = None) -> MeshHealth:
    """Validate any mesh-like object (``vertices``/``triangles`` attributes).

    Combines Open3D (watertight / manifold / self-intersection), trimesh (winding
    consistency, connected components) and numpy (degenerate faces, geometrically
    duplicate faces, signed volume) into a single report. Open3D's own
    ``get_volume()`` refuses non-watertight input, so signed volume is computed
    here via the divergence theorem and works for any mesh.

    The self-intersection test is quadratic in triangle count (minutes on a
    500k-facet scan), so it is skipped by default above 100k triangles; pass
    ``check_self_intersections=True`` to force it or ``False`` to skip.
    Skipped runs report ``self_intersection_checked=False`` and never fail on it.
    """
    verts = np.asarray(mesh.vertices, dtype=float)
    tris = np.asarray(mesh.triangles, dtype=np.int64)
    if len(verts) == 0 or len(tris) == 0:
        return MeshHealth(False, False, False, False, 0, False, False, 0, 0, 0, 0.0)

    trimesh_mod = _load_trimesh()
    tm = trimesh_mod.Trimesh(vertices=verts, faces=tris, process=False)
    tm.merge_vertices()
    # trimesh for watertightness: sort-based and linear. Open3D's own
    # is_watertight() takes over 30s on a 600k-triangle scan.
    watertight = bool(tm.is_watertight)
    winding_consistent = bool(tm.is_winding_consistent)
    components = int(tm.body_count)

    o3d = _load_open3d()
    tri_mesh = o3d.geometry.TriangleMesh()
    tri_mesh.vertices = o3d.utility.Vector3dVector(verts)
    tri_mesh.triangles = o3d.utility.Vector3iVector(tris)
    # STL/OBJ files often store per-face vertices; weld first, otherwise the
    # Open3D topology checks see unshared edges everywhere. The numpy checks
    # below still run on the raw arrays so duplicates remain visible.
    tri_mesh.remove_duplicated_vertices()
    tri_mesh.remove_degenerate_triangles()
    # get_non_manifold_edges(): edges shared by >2 faces (unlike
    # is_edge_manifold, it does not conflate these with open boundary edges,
    # which the watertight check already covers).
    non_manifold_edges = int(len(tri_mesh.get_non_manifold_edges()))
    vertex_manifold = bool(tri_mesh.is_vertex_manifold())
    if check_self_intersections is None:
        check_self_intersections = len(tris) <= 100_000
    self_intersection_pairs = (
        int(len(tri_mesh.get_self_intersecting_triangles())) if check_self_intersections else 0
    )

    v0, v1, v2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    degenerate_faces = int(np.sum(np.linalg.norm(cross, axis=1) < 1e-12))
    # Geometric duplicates: unwelded STL vertices make index-based comparison useless,
    # so compare rounded corner coordinates, made independent of vertex order by
    # sorting the three corners of each triangle (not the flattened xyz values).
    corners = np.round(np.sort(np.stack([v0, v1, v2], axis=1), axis=1), 9).reshape(len(tris), 9)
    _, counts = np.unique(corners, axis=0, return_counts=True)
    repeated = counts[counts > 1]
    duplicate_faces = int(repeated.sum() - len(repeated))
    volume = float(np.einsum("ij,ij->i", v0, cross).sum() / 6.0)

    return MeshHealth(
        watertight=watertight,
        edge_manifold=non_manifold_edges == 0,
        vertex_manifold=vertex_manifold,
        self_intersecting=self_intersection_pairs > 0,
        self_intersection_pairs=self_intersection_pairs,
        self_intersection_checked=check_self_intersections,
        winding_consistent=winding_consistent,
        components=components,
        degenerate_faces=degenerate_faces,
        duplicate_faces=duplicate_faces,
        volume=volume,
    )


# ---------------------------------------------------------------------- #
# Repair
# ---------------------------------------------------------------------- #

def _weld_and_clean(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weld duplicate vertices, then drop degenerate and duplicated faces.

    Shared core of :func:`normalize_mesh` and :func:`repair_mesh`; returns new
    arrays and passes empty input through. STL files store per-face vertex
    copies, so welding must happen before any topology analysis sees shared
    edges.
    """
    if not (len(verts) and len(faces)):
        return verts, faces

    trimesh_mod = _load_trimesh()
    welded = trimesh_mod.Trimesh(vertices=verts, faces=faces, process=False)
    welded.merge_vertices()
    verts = np.asarray(welded.vertices, dtype=np.float64).copy()
    faces = np.asarray(welded.faces, dtype=np.int64).copy()

    # Drop zero-area faces (they poison winding repair and boolean engines).
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    areas_ok = np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1) >= 1e-12
    faces = faces[areas_ok]
    # Drop duplicated faces: after welding they share vertex indices, so keep
    # one of each. The surface stays closed because the surviving copy remains.
    if len(faces):
        _, first_of_group = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
        faces = faces[np.sort(first_of_group)]
    return verts, faces


def _fix_winding(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Unify face winding and orient the shell outward; returns new faces.

    A divergence-theorem sign check flips the whole shell even when the
    trimesh helpers abstain.
    """
    if not len(faces):
        return faces
    trimesh_mod = _load_trimesh()
    result = trimesh_mod.Trimesh(vertices=verts, faces=faces, process=False)
    trimesh_mod.repair.fix_normals(result)
    faces = np.asarray(result.faces, dtype=np.int64).copy()
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    signed_volume = float(np.einsum("ij,ij->i", v0, np.cross(v1 - v0, v2 - v0)).sum() / 6.0)
    if signed_volume < 0.0:
        faces = faces[:, ::-1]
    return faces


def _boundary_loops(verts: np.ndarray, faces: np.ndarray) -> list[list[int]]:
    """Closed vertex loops around the open edges of a welded face array.

    Boundary edges - those used by exactly one face - form an undirected graph in
    which every vertex has degree 2, except where several holes touch each other
    at a single corner (a common scan/boolean artifact; beanpod STLs have two
    holes sharing one vertex). With no branch vertices each component is already
    one closed loop. Otherwise the graph is split into paths between branch
    vertices and greedily rejoined by directional continuity, so touching holes
    are capped separately instead of as one tangled ring. Loops that cannot be
    closed (e.g. dangling edges) are dropped rather than producing bad caps.

    ``faces`` must already have welded (shared) vertex indices.
    """
    if len(faces) == 0:
        return []
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    uniq, counts = np.unique(edges, axis=0, return_counts=True)
    boundary = uniq[counts == 1]
    if len(boundary) == 0:
        return []

    adjacency: dict[int, list[int]] = {}
    for a, b in boundary:
        adjacency.setdefault(int(a), []).append(int(b))
        adjacency.setdefault(int(b), []).append(int(a))

    def edge_key(x: int, y: int) -> tuple[int, int]:
        return (x, y) if x < y else (y, x)

    remaining = {edge_key(int(a), int(b)) for a, b in boundary}
    branch = {v for v, nbrs in adjacency.items() if len(nbrs) != 2}

    def walk(start: int, first: int) -> tuple[list[int], bool]:
        """Follow unused edges from ``start``, stopping at any branch vertex.

        Returns the visited path and whether it closed back onto ``start``; a
        closed walk is already a complete loop, an open one runs between two
        branch vertices (possibly the same pair) and needs rejoining.
        """
        path = [start]
        prev, cur = start, first
        while True:
            remaining.discard(edge_key(prev, cur))
            path.append(cur)
            if cur == start or cur in branch:
                return path, cur == start
            nxts = [n for n in adjacency[cur] if edge_key(cur, n) in remaining and n != prev]
            if not nxts:  # dangling chain end; cannot be capped cleanly
                return path, False
            prev, cur = cur, nxts[0]

    loops: list[list[int]] = []
    if not branch:
        # Every component is a simple cycle: walk it closed.
        for start in adjacency:
            if not any(edge_key(start, n) in remaining for n in adjacency[start]):
                continue
            path, closed = walk(start, adjacency[start][0])
            if closed and len(path) > 2:
                loops.append(path[:-1])  # drop the repeated start vertex
        return loops

    # Split into maximal paths between branch vertices. A walk that closes back
    # onto its own branch vertex (two holes touching at one corner, as in the
    # beanpod samples) is already a complete loop; open runs are joined below.
    paths: list[list[int]] = []
    for b in sorted(branch):
        for nb in adjacency[b]:
            if edge_key(b, nb) not in remaining:
                continue
            path, closed = walk(b, nb)
            if closed and len(path) > 2:
                loops.append(path[:-1])
            elif not closed and len(path) >= 2:
                paths.append(path)

    # ...then rejoin them into closed loops. At each branch vertex the next path
    # is chosen to best preserve travel direction (max dot product of edge vectors).
    used = [False] * len(paths)
    for i, path in enumerate(paths):
        if used[i]:
            continue
        used[i] = True
        loop = list(path)
        while not (len(loop) > 2 and loop[0] == loop[-1]):
            end = loop[-1]
            best: tuple[float, int, list[int]] | None = None
            for j, other in enumerate(paths):
                if used[j]:
                    continue
                if other[0] == end:
                    continuation = other[1:]
                elif other[-1] == end:
                    continuation = other[-2::-1]
                else:
                    continue
                if not continuation or len(loop) < 2:
                    continue
                d_in = verts[end] - verts[loop[-2]]
                d_out = verts[continuation[0]] - verts[end]
                n_in, n_out = float(np.linalg.norm(d_in)), float(np.linalg.norm(d_out))
                score = 0.0
                if n_in > 0 and n_out > 0:
                    score = float(np.dot(d_in, d_out) / (n_in * n_out))
                if best is None or score > best[0]:
                    best = (score, j, continuation)
            if best is None:
                break
            _, j, continuation = best
            used[j] = True
            loop.extend(continuation)
        if len(loop) > 2 and loop[0] == loop[-1]:
            loops.append(loop[:-1])
    return loops


def _fill_loop(verts: np.ndarray, loop: list[int]) -> np.ndarray:
    """Triangulate one boundary loop as a flat cap; returns new faces (may be empty).

    The loop is projected onto its best-fit plane (SVD) and ear-clipped with
    mapbox-earcut. Loops that project to a degenerate polygon yield no faces.
    """
    if len(loop) < 3:
        return np.empty((0, 3), dtype=np.int64)
    points = verts[loop]
    centroid = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - centroid)
    basis = vt[:2].T  # 3x2: projects the 3-D loop points onto the plane's axes
    uv = (points - centroid) @ basis
    earcut = _load_mapbox_earcut()
    ring_ends = np.array([len(loop)], dtype=np.uint32)  # single outer ring, no holes
    triangles = np.asarray(earcut.triangulate_float64(np.ascontiguousarray(uv), ring_ends))
    if len(triangles) == 0:
        return np.empty((0, 3), dtype=np.int64)
    return np.asarray(loop, dtype=np.int64)[triangles.reshape(-1, 3)]


def normalize_mesh(mesh: MeshLike) -> MeshArrays:
    """Normalise a mesh without moving or adding any geometry.

    Welds duplicate vertices, drops degenerate (zero-area) and duplicated
    faces, and unifies face winding so the enclosed volume is positive - the
    geometry-preserving half of :func:`repair_mesh`, which the GUI runs
    silently on import (see GLOSSARY "Normalization"). Open boundary holes
    stay open: closing them adds material and belongs to Repair, which the
    user consents to separately (see :func:`repair_mesh`).

    Returns ``(vertices, triangles)`` arrays; the input is not modified.
    """
    verts = np.asarray(mesh.vertices, dtype=np.float64).reshape(-1, 3)
    faces = np.asarray(mesh.triangles, dtype=np.int64).reshape(-1, 3)

    verts, faces = _weld_and_clean(verts, faces)
    if len(faces):
        faces = _fix_winding(verts, faces)
    return MeshArrays(verts, faces.astype(np.int64))


def repair_mesh(mesh: MeshLike) -> MeshArrays:
    """Repair a mesh so it becomes a watertight printable volume.

    Welds duplicate vertices, drops degenerate (zero-area) and duplicated faces,
    caps every boundary hole with an ear-clipped flat patch, and normalises face
    winding so the enclosed volume is positive. Existing triangles are never
    moved - repair only removes unusable faces and adds cap faces - so a valid
    mesh passes through geometrically unchanged.

    Returns ``(vertices, triangles)`` arrays; the input is not modified. Self-
    intersections between pre-existing triangles cannot be fixed without moving
    geometry, so they are left for manual editing (see :func:`mesh_health`).
    """
    verts = np.asarray(mesh.vertices, dtype=np.float64).reshape(-1, 3)
    faces = np.asarray(mesh.triangles, dtype=np.int64).reshape(-1, 3)

    verts, faces = _weld_and_clean(verts, faces)
    if len(verts) and len(faces):
        caps = [_fill_loop(verts, lp) for lp in _boundary_loops(verts, faces)]
        cap_faces = [c for c in caps if len(c)]
        if cap_faces:
            faces = np.vstack([faces, *cap_faces])
        faces = _fix_winding(verts, faces)

    return MeshArrays(verts, faces.astype(np.int64))
