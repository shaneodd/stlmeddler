"""Mesh health and repair on raw arrays.

One verdict about a mesh's printability (:func:`mesh_health` → ``MeshHealth``),
a fast watertight probe, the geometry-preserving :func:`normalize_mesh`, and
the user-initiated Repair verbs (:func:`repair_mesh`,
:func:`remove_floating_fragments`). The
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


def _require_mesh_like(mesh: Any, fn: str) -> tuple[np.ndarray, np.ndarray]:
    """Pull ``(vertices, triangles)`` arrays out of a MeshLike operand.

    The app's mesh values (``MeshArrays`` from :func:`src.mesh_io.load_mesh`,
    Open3D meshes) store *face indices* in ``.triangles`` as an integer
    ``(n, 3)`` array. A ``trimesh.Trimesh`` instead exposes ``.triangles`` as
    ``(n, 3, 3)`` float corner coordinates, which an int cast would silently
    scramble into a garbage mesh - so operands whose ``.triangles`` are not
    integer indices are refused loudly here.
    """
    tris = np.asarray(mesh.triangles)
    if tris.ndim != 2 or tris.shape[1] != 3 or np.issubdtype(tris.dtype, np.floating):
        raise TypeError(
            f"{fn}: expected a MeshLike whose `.triangles` are integer face "
            f"indices (e.g. MeshArrays or an Open3D TriangleMesh); got shape "
            f"{tris.shape} dtype {tris.dtype}. A trimesh.Trimesh stores corner "
            "coordinates in `.triangles` - wrap its `.vertices`/`.faces` in "
            "MeshArrays instead."
        )
    verts = np.asarray(mesh.vertices, dtype=np.float64).reshape(-1, 3)
    faces = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    return verts, faces


def is_watertight(mesh: MeshLike) -> bool:
    """Fast watertightness test for any mesh-like object.

    Uses trimesh's sort-based edge pairing; linear-ish and safe for scans with
    hundreds of thousands of facets (Open3D's equivalent stalls on those).
    """
    verts, tris = _require_mesh_like(mesh, "is_watertight")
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
    # Appended with defaults: MeshHealth is also constructed positionally.
    floating_fragments: int = 0
    floating_faces: int = 0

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
            and self.floating_fragments == 0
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
        if self.floating_fragments:
            out.append(
                f"{self.floating_fragments} floating fragment(s): small open "
                f"pieces detached from the main body ({self.floating_faces} face(s))."
            )
        if self.volume <= 0.0:
            out.append("Non-positive volume: inverted or flat mesh.")
        if self.components > 1:
            out.append(f"{self.components} disconnected pieces.")
        return out


FRAGMENT_AREA_FRACTION = 0.002
"""Relative-area threshold below which an open component is floating fragments.

See :func:`remove_floating_fragments` and GLOSSARY "Floating fragment".
"""


@dataclass(frozen=True)
class FragmentReport:
    """What fragment detection found (:func:`find_floating_fragments`), i.e.
    what :func:`remove_floating_fragments` would delete - or did delete."""

    fragments_removed: int
    faces_removed: int


def _classify_fragments(
    verts: np.ndarray,
    faces: np.ndarray,
    area_fraction: float = FRAGMENT_AREA_FRACTION,
    tm: Any = None,
) -> tuple[np.ndarray, FragmentReport]:
    """Flag floating fragments among the face-adjacency components.

    Returns ``(keep_mask, report)``. ``verts``/``faces`` must already be
    welded (shared vertex indices) - on per-face STL copies every face would
    look like its own open component. A component is kept when it is closed
    (no boundary edges) or open but large (area >= ``area_fraction`` of the
    mesh total): closed solids are intentional bodies and large open surfaces
    are legitimate cuts; only small open pieces - scan debris - are flagged.

    ``tm`` may be an already-built welded trimesh object, reused for its face
    adjacency graph.
    """
    n = len(faces)
    keep = np.ones(n, dtype=bool)
    if n == 0:
        return keep, FragmentReport(0, 0)
    trimesh_mod = _load_trimesh()
    if tm is None:
        tm = trimesh_mod.Trimesh(vertices=verts, faces=faces, process=False)
    comps = trimesh_mod.graph.connected_components(
        tm.face_adjacency, nodes=np.arange(n), min_len=1
    )
    if len(comps) <= 1:
        return keep, FragmentReport(0, 0)

    labels = np.empty(n, dtype=np.int64)
    for i, comp in enumerate(comps):
        labels[np.asarray(comp, dtype=np.int64)] = i

    # A component is open when one of its faces owns a boundary edge (an edge
    # used by exactly one face overall; components cannot share an edge without
    # being face-adjacent, so per-component edge counts are exact).
    edges = np.sort(
        np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1
    )
    _, inverse, counts = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    boundary = counts[inverse] == 1  # per edge-row; rows are grouped by edge type
    # Row i is face i's first edge, row n+i the second, row 2n+i the third.
    open_faces = boundary[:n] | boundary[n : 2 * n] | boundary[2 * n :]

    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    face_area = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)

    comp_open = np.bincount(labels[open_faces], minlength=len(comps)) > 0
    comp_area = np.bincount(labels, weights=face_area, minlength=len(comps))
    fragments = comp_open & (comp_area < area_fraction * float(face_area.sum()))
    if not fragments.any():
        return keep, FragmentReport(0, 0)
    removed = fragments[labels]
    keep[removed] = False
    return keep, FragmentReport(int(fragments.sum()), int(removed.sum()))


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
    verts, tris = _require_mesh_like(mesh, "mesh_health")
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
    # Floating-fragment classification needs the welded faces (shared indices);
    # tm.merge_vertices() rewrites them in place, tm.faces keeps face order.
    welded = np.asarray(tm.faces, dtype=np.int64)
    _, fragments = _classify_fragments(
        np.asarray(tm.vertices, dtype=np.float64), welded, tm=tm
    )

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
        floating_fragments=fragments.fragments_removed,
        floating_faces=fragments.faces_removed,
    )


def find_floating_fragments(mesh: MeshLike) -> FragmentReport:
    """Report what :func:`remove_floating_fragments` would delete, without
    changing anything."""
    verts, tris = _require_mesh_like(mesh, "find_floating_fragments")
    if len(verts) == 0 or len(tris) == 0:
        return FragmentReport(0, 0)
    tm = _load_trimesh().Trimesh(vertices=verts, faces=tris, process=False)
    tm.merge_vertices()
    welded = np.asarray(tm.faces, dtype=np.int64)
    _, report = _classify_fragments(
        np.asarray(tm.vertices, dtype=np.float64), welded, tm=tm
    )
    return report


def remove_floating_fragments(mesh: MeshLike) -> tuple[MeshArrays, FragmentReport]:
    """Drop scan debris: small open pieces detached from the main body.

    A *floating fragment* (see GLOSSARY) is a face-adjacency component that
    both has boundary edges and covers less than
    :data:`FRAGMENT_AREA_FRACTION` of the total surface area. Closed
    components (separate solids) and large open surfaces (legitimate cuts)
    are kept, so a clean mesh - or a deliberately cut one - comes back
    untouched.

    Returns the pruned mesh and a :class:`FragmentReport`. Like
    :func:`repair_mesh` this removes geometry and needs the user's consent;
    :func:`normalize_mesh` never prunes.
    """
    verts, tris = _require_mesh_like(mesh, "remove_floating_fragments")
    if len(verts) == 0 or len(tris) == 0:
        return MeshArrays(vertices=verts, triangles=tris), FragmentReport(0, 0)
    tm = _load_trimesh().Trimesh(vertices=verts, faces=tris, process=False)
    tm.merge_vertices()
    welded = np.asarray(tm.faces, dtype=np.int64)
    wv = np.asarray(tm.vertices, dtype=np.float64)
    keep, report = _classify_fragments(wv, welded, tm=tm)
    if report.fragments_removed == 0:
        return MeshArrays(vertices=verts, triangles=tris), report
    kept_faces = welded[keep]
    used = np.zeros(len(wv), dtype=bool)
    used[kept_faces.ravel()] = True
    if not used.all():  # fragment vertices would otherwise dangle unreferenced
        remap = np.full(len(wv), -1, dtype=np.int64)
        remap[used] = np.arange(int(used.sum()))
        wv = wv[used]
        kept_faces = remap[kept_faces]
    return MeshArrays(vertices=wv, triangles=kept_faces), report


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


def _split_pinch_vertices(
    verts: np.ndarray, faces: np.ndarray, offset: float = 1e-6
) -> tuple[np.ndarray, np.ndarray, int]:
    """Split non-manifold "pinch" vertices; returns ``(verts, faces, splits)``.

    A pinch vertex is where a face-adjacency component touches itself at a
    single vertex - a vertex fan that is not one topological disc, so no
    consistent face ordering exists around it and slicers cannot decide how
    the surface continues. Each extra fan after the first gets its own copy
    of the vertex and keeps its faces, which makes every fan a separate disc.

    The copies sit ``offset`` apart along the x axis rather than exactly on
    top of each other: a later weld (trimesh's ``merge_vertices`` tolerance
    is ~1e-8, Open3D's ``remove_duplicated_vertices`` similar) would fuse
    exact duplicates straight back into one pinch and undo the split. Repair
    already moves and adds geometry with consent, so this microscopic gap is
    within the operation's contract.

    ``faces`` must be welded; unused vertices are dropped so the result
    stays clean.
    """
    trimesh_mod = _load_trimesh()
    tm = trimesh_mod.Trimesh(vertices=verts, faces=faces, process=False)
    tm.merge_vertices()
    v = np.asarray(tm.vertices, dtype=np.float64).copy()
    f = np.asarray(tm.faces, dtype=np.int64).copy()
    used = np.zeros(len(v), dtype=bool)
    used[f.ravel()] = True
    if not used.all():
        remap = np.full(len(v), -1, dtype=np.int64)
        remap[used] = np.arange(int(used.sum()))
        v = v[used]
        f = remap[f]

    n_verts = len(v)
    # Pass 1: find pinch vertices on the pristine array; a vertex is a pinch
    # when its faces form more than one fan (face groups connected through
    # shared neighbours). Splitting one pinch must not influence how another
    # vertex is grouped, so planning is finished before anything is moved.
    faces_at_vertex: dict[int, list[int]] = {}
    for fi, tri in enumerate(f.tolist()):
        for vi in tri:
            faces_at_vertex.setdefault(vi, []).append(fi)

    def find(parent: list[int], x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    plan: list[tuple[int, list[list[int]]]] = []  # (vid, fans of face indices)
    for vid, faces_at in faces_at_vertex.items():
        if len(faces_at) < 2:
            continue
        parent = list(range(len(faces_at)))
        nbr_owner: dict[int, int] = {}
        for i, fi in enumerate(faces_at):
            for w in f[fi]:
                w = int(w)
                if w == vid:
                    continue
                # Two faces at this vertex are in the same fan when they share
                # a neighbour (an edge); transitive closure gives the fans.
                if w in nbr_owner:
                    ri, rj = find(parent, i), find(parent, nbr_owner[w])
                    if ri != rj:
                        parent[ri] = rj
                else:
                    nbr_owner[w] = i
        groups: dict[int, list[int]] = {}
        for i in range(len(faces_at)):
            groups.setdefault(find(parent, i), []).append(i)
        if len(groups) <= 1:
            continue  # manifold fan: one disc around the vertex
        fans = [
            [faces_at[i] for i in grp] for grp in list(groups.values())[1:]
        ]
        plan.append((vid, fans))

    # Pass 2: rewrite faces in place (never reorder them) and append a
    # duplicate vertex per extra fan.
    new_rows: list[np.ndarray] = []
    for vid, fans in plan:
        for fan in fans:
            new_id = n_verts + len(new_rows)
            rows = np.asarray(fan, dtype=np.int64)
            sub = f[rows]
            sub[sub == vid] = new_id
            f[rows] = sub
            pos = v[vid].copy()
            pos[0] += offset  # keep the copy from being re-welded (see above)
            new_rows.append(pos)
    if new_rows:
        v = np.vstack([v, np.stack(new_rows)])
    return v, f, len(new_rows)


def normalize_mesh(mesh: MeshLike) -> MeshArrays:
    """Normalise a mesh without moving or adding any geometry.

    Welds duplicate vertices, drops degenerate (zero-area) and duplicated
    faces, and unifies face winding so the enclosed volume is positive - the
    geometry-preserving half of :func:`repair_mesh`, which the GUI runs
    silently on import (see GLOSSARY "Normalization"). Open boundary holes
    stay open and floating fragments stay in place: closing holes adds
    material and pruning deletes geometry, both belonging to Repair, which
    the user consents to separately (see :func:`repair_mesh`).

    Returns ``(vertices, triangles)`` arrays; the input is not modified.
    """
    verts, faces = _require_mesh_like(mesh, "normalize_mesh")

    verts, faces = _weld_and_clean(verts, faces)
    if len(faces):
        faces = _fix_winding(verts, faces)
    return MeshArrays(verts, faces.astype(np.int64))


def repair_mesh(mesh: MeshLike) -> MeshArrays:
    """Repair a mesh so it becomes a watertight printable volume.

    Welds duplicate vertices, prunes floating fragments (see
    :func:`remove_floating_fragments` - their holes are gone, not capped),
    caps every remaining boundary hole with an ear-clipped flat patch,
    splits pinch vertices so each vertex fan is one topological disc (see
    :func:`_split_pinch_vertices`), and normalises face winding so the
    enclosed volume is positive. Existing triangles are never moved apart -
    repair removes unusable faces, adds cap faces, and duplicates pinch
    vertices (with a microscopic offset that keeps the split from being
    re-welded) - so a valid mesh passes through geometrically unchanged.

    Returns ``(vertices, triangles)`` arrays; the input is not modified. Self-
    intersections between pre-existing triangles cannot be fixed without moving
    geometry, so they are left for manual editing (see :func:`mesh_health`).
    """
    verts, faces = _require_mesh_like(mesh, "repair_mesh")

    verts, faces = _weld_and_clean(verts, faces)
    if len(verts) and len(faces):
        keep, report = _classify_fragments(verts, faces)
        if report.fragments_removed:
            faces = faces[keep]
        caps = [_fill_loop(verts, lp) for lp in _boundary_loops(verts, faces)]
        cap_faces = [c for c in caps if len(c)]
        if cap_faces:
            faces = np.vstack([faces, *cap_faces])
        verts, faces, _ = _split_pinch_vertices(verts, faces)
        faces = _fix_winding(verts, faces)

    return MeshArrays(verts, faces.astype(np.int64))
