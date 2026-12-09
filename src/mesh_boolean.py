"""Volume-safe boolean combination of meshes: difference, union, planar cut.

The gate governs Booleans; a Cut is not a Boolean. Both booleans pass their
operands through one Volume gate (:func:`_as_volume`) — the single place that
decides whether a mesh may enter the manifold3d engine. The gate normalizes
its operands (welded vertices, consistent outward winding) but never repairs
them: an operand still unusable after normalization is rejected with a reason.
A Cut takes only one mesh: watertight volumes are split exactly by the plane,
and open surfaces fall through to trimesh's slicer. Results come back as
plain ``(vertices, triangles)`` arrays; manifold3d is private to this module.
"""

from __future__ import annotations

import contextlib
from types import ModuleType
from typing import Any

import numpy as np

from src.mesh_like import MeshArrays, MeshLike

# Heavy third-party imports are loaded lazily via the _load_* helpers below so
# importing this module stays cheap and optional dependencies stay optional.


def _load_trimesh() -> ModuleType:
    try:
        import trimesh
        return trimesh
    except ImportError as e:
        raise RuntimeError("trimesh is required for mesh operations") from e


def _load_manifold() -> ModuleType:
    try:
        import manifold3d
        return manifold3d
    except ImportError as e:
        raise RuntimeError("manifold3d is required for mesh booleans") from e


def _as_volume(
    trimesh_module: ModuleType, vertices: np.ndarray, faces: np.ndarray
) -> Any:
    """Normalize a mesh into a volume: weld duplicate vertices, wind consistently outward.

    Manifold self-repairs within epsilon and never rejects an operand, so this
    trimesh-based gate stays as the validator: it normalizes its operands, but
    never repairs them — an operand still unusable after normalization is
    rejected with a clear error.
    """
    tri = trimesh_module.Trimesh(vertices=vertices, faces=faces, process=False)
    tri.merge_vertices()
    trimesh_module.repair.fix_normals(tri)
    if not tri.is_volume:
        raise ValueError(
            "Boolean operands must be watertight volumes; a mesh could not be repaired "
            f"(watertight={tri.is_watertight}, winding_consistent={tri.is_winding_consistent})."
        )
    return tri


def _to_manifold(vertices: np.ndarray, faces: np.ndarray) -> Any:
    """Convert gated ``(vertices, faces)`` arrays to a ``manifold3d.Mesh``.

    Manifold's native layout: float32 vertex properties, uint32 triangles.
    """
    manifold3d = _load_manifold()
    return manifold3d.Mesh(
        np.ascontiguousarray(vertices, dtype=np.float32),
        np.ascontiguousarray(faces, dtype=np.uint32),
    )


def _to_arrays(manifold: Any) -> MeshArrays:
    """Convert a Manifold result to plain arrays, matching trimesh's dtypes.

    An empty result yields empty arrays; no exception.
    """
    mesh = manifold.to_mesh()
    return MeshArrays(
        np.asarray(mesh.vert_properties, dtype=np.float64).copy(),
        np.asarray(mesh.tri_verts, dtype=np.int64).copy(),
    )


def boolean_difference(mesh_a: MeshLike, mesh_b: MeshLike) -> MeshArrays:
    """Compute Boolean difference (mesh_a minus mesh_b) with manifold3d.
    Returns ``(vertices, triangles)`` arrays of the resulting solid.
    """
    trimesh = _load_trimesh()
    tri_a = _as_volume(trimesh, np.asarray(mesh_a.vertices), np.asarray(mesh_a.triangles))
    tri_b = _as_volume(trimesh, np.asarray(mesh_b.vertices), np.asarray(mesh_b.triangles))
    manifold3d = _load_manifold()
    result = manifold3d.Manifold(_to_manifold(tri_a.vertices, tri_a.faces)) - manifold3d.Manifold(
        _to_manifold(tri_b.vertices, tri_b.faces)
    )
    return _to_arrays(result)


def boolean_union(mesh_a: MeshLike, mesh_b: MeshLike) -> MeshArrays:
    """Compute Boolean union of two meshes with manifold3d.
    Returns ``(vertices, triangles)`` arrays of the resulting solid.
    """
    trimesh = _load_trimesh()
    tri_a = _as_volume(trimesh, np.asarray(mesh_a.vertices), np.asarray(mesh_a.triangles))
    tri_b = _as_volume(trimesh, np.asarray(mesh_b.vertices), np.asarray(mesh_b.triangles))
    manifold3d = _load_manifold()
    result = manifold3d.Manifold(_to_manifold(tri_a.vertices, tri_a.faces)) + manifold3d.Manifold(
        _to_manifold(tri_b.vertices, tri_b.faces)
    )
    return _to_arrays(result)


def cut_mesh_at_z(
    mesh: MeshLike, z_height: float
) -> tuple[MeshArrays | None, MeshArrays | None]:
    """Cut a mesh horizontally at the given Z height.

    Returns ``(bottom, top)`` as ``(vertices, triangles)`` arrays, either half
    ``None`` when empty. A watertight volume passes the Volume gate and is
    split exactly by the plane with manifold3d ``split_by_plane`` — caps are
    exact and, unlike trimesh's slicer, free of zero-area sliver faces when
    the cross-section has collinear cut vertices (washers, tubes and prisms
    whose walls are diagonally triangulated, toroids, ...); each capped half
    is outward-wound by Manifold's guarantee. Meshes that fail the gate fall
    back to trimesh ``slice_mesh_plane``, which keeps working on open
    surfaces — a Cut is not a Boolean, so an open surface is legitimate here.
    """
    import trimesh
    from trimesh import intersections

    tri_mesh = trimesh.Trimesh(
        vertices=np.asarray(mesh.vertices).copy(),
        faces=np.asarray(mesh.triangles).copy()
    )

    z_coords = np.asarray(tri_mesh.vertices)[:, 2]

    all_below = np.all(z_coords <= z_height)
    all_above = np.all(z_coords >= z_height)

    if all_below or all_above:
        whole = MeshArrays(
            np.asarray(mesh.vertices).copy(),
            np.asarray(mesh.triangles).copy(),
        )
        return (whole, None) if all_below else (None, whole)

    # Primary path: exact half-space split of a gated volume.
    try:
        manifold3d = _load_manifold()
        vol = _as_volume(trimesh, np.asarray(tri_mesh.vertices), np.asarray(tri_mesh.faces))
        solid = manifold3d.Manifold(_to_manifold(vol.vertices, vol.faces))
        top_manifold, bottom_manifold = solid.split_by_plane(
            [0.0, 0.0, 1.0], float(z_height)
        )
        bottom = None if bottom_manifold.is_empty() else _to_arrays(bottom_manifold)
        top = None if top_manifold.is_empty() else _to_arrays(top_manifold)
        if bottom is not None or top is not None:
            return (bottom, top)
    except Exception:  # gate rejection or engine failure — slicer covers open surfaces
        pass

    # Fallback: trimesh slicer with capped halves; works on open surfaces but
    # its capping can leave zero-area sliver faces on collinear cross-sections.
    def from_trimesh(tri_geom: Any | None) -> MeshArrays | None:
        """Convert a sliced half to arrays with consistent outward winding."""
        if tri_geom is None or len(np.asarray(tri_geom.faces)) == 0:
            return None
        with contextlib.suppress(Exception):  # best-effort winding repair
            trimesh.repair.fix_normals(tri_geom)
        return MeshArrays(
            np.asarray(tri_geom.vertices).copy(), np.asarray(tri_geom.faces).copy()
        )

    top_tri = intersections.slice_mesh_plane(tri_mesh, [0, 0, 1], [0, 0, z_height], None, True)
    bottom_tri = intersections.slice_mesh_plane(tri_mesh, [0, 0, -1], [0, 0, z_height], None, True)

    return (from_trimesh(bottom_tri), from_trimesh(top_tri))
