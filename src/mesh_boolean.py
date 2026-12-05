"""Volume-safe boolean combination of meshes: difference, union, planar cut.

Every verb passes its operands through one Volume gate (:func:`_as_volume`) —
the single place that decides whether a mesh may enter the boolean engine,
rejecting with a reason instead of silently repairing. Results come back as
plain ``(vertices, triangles)`` arrays; the trimesh/manifold3d engine is
private to this module.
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


def _as_volume(
    trimesh_module: ModuleType, vertices: np.ndarray, faces: np.ndarray
) -> Any:
    """Build a trimesh mesh with consistent outward winding so it qualifies as a volume.

    Boolean engines (manifold3d) reject operands that are not watertight volumes; this
    welds duplicate vertices and repairs winding, raising a clear error if still unusable.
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


def boolean_difference(mesh_a: MeshLike, mesh_b: MeshLike) -> MeshArrays:
    """Compute Boolean difference (mesh_a minus mesh_b) using trimesh.
    Returns ``(vertices, triangles)`` arrays of the resulting solid.
    """
    trimesh = _load_trimesh()
    tri_a = _as_volume(trimesh, np.asarray(mesh_a.vertices), np.asarray(mesh_a.triangles))
    tri_b = _as_volume(trimesh, np.asarray(mesh_b.vertices), np.asarray(mesh_b.triangles))
    result = tri_a.difference(tri_b)
    return MeshArrays(
        np.asarray(result.vertices).copy(), np.asarray(result.faces).copy()
    )


def boolean_union(mesh_a: MeshLike, mesh_b: MeshLike) -> MeshArrays:
    """Compute Boolean union of two meshes using trimesh.
    Returns ``(vertices, triangles)`` arrays of the resulting solid.
    """
    trimesh = _load_trimesh()
    tri_a = _as_volume(trimesh, np.asarray(mesh_a.vertices), np.asarray(mesh_a.triangles))
    tri_b = _as_volume(trimesh, np.asarray(mesh_b.vertices), np.asarray(mesh_b.triangles))
    result = tri_a.union(tri_b)
    return MeshArrays(
        np.asarray(result.vertices).copy(), np.asarray(result.faces).copy()
    )


def cut_mesh_at_z(
    mesh: MeshLike, z_height: float
) -> tuple[MeshArrays | None, MeshArrays | None]:
    """Cut a mesh horizontally at the given Z height.

    Returns ``(bottom, top)`` as ``(vertices, triangles)`` arrays, either half
    ``None`` when empty. Watertight volumes are cut by boolean-intersecting
    them with oversized boxes (manifold3d engine, the same path as the Boolean
    menu). Those caps are exact and, unlike trimesh's slicer, free of zero-area
    sliver faces when the cross-section has collinear cut vertices (washers,
    tubes and prisms whose walls are diagonally triangulated, toroids, ...).
    Meshes that are not watertight volumes fall back to trimesh
    ``slice_mesh_plane``, which keeps working on open surfaces.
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

    if all_below:
        return (MeshArrays(np.asarray(mesh.vertices).copy(), np.asarray(mesh.triangles).copy()), None)
    if all_above:
        return (None, MeshArrays(np.asarray(mesh.vertices).copy(), np.asarray(mesh.triangles).copy()))

    def from_trimesh(tri_geom: Any | None) -> MeshArrays | None:
        """Convert a boolean/slice half to arrays with consistent outward winding."""
        if tri_geom is None or len(np.asarray(tri_geom.faces)) == 0:
            return None
        with contextlib.suppress(Exception):  # best-effort winding repair
            trimesh.repair.fix_normals(tri_geom)
        return MeshArrays(
            np.asarray(tri_geom.vertices).copy(), np.asarray(tri_geom.faces).copy()
        )

    # Primary path: robust boolean against half-space boxes.
    try:
        vol = _as_volume(trimesh, np.asarray(tri_mesh.vertices), np.asarray(tri_mesh.faces))
        lo = vol.vertices.min(axis=0)
        hi = vol.vertices.max(axis=0)
        big = 10.0 * max(float((hi - lo).max()), 1.0)
        cx, cy = float((lo[0] + hi[0]) / 2.0), float((lo[1] + hi[1]) / 2.0)
        below = trimesh.creation.box(extents=[big, big, z_height - (float(lo[2]) - big)])
        below.apply_translation([cx, cy, (float(lo[2]) - big + z_height) / 2.0])
        above = trimesh.creation.box(extents=[big, big, (float(hi[2]) + big) - z_height])
        above.apply_translation([cx, cy, (z_height + float(hi[2]) + big) / 2.0])
        bottom = from_trimesh(vol.intersection(below))
        top = from_trimesh(vol.intersection(above))
        if bottom is not None or top is not None:
            return (bottom, top)
    except Exception:  # boolean engine unusable (e.g. not a watertight volume)
        pass

    # Fallback: trimesh slicer with capped halves; works on open surfaces but
    # its capping can leave zero-area sliver faces on collinear cross-sections.
    top_tri = intersections.slice_mesh_plane(tri_mesh, [0, 0, 1], [0, 0, z_height], None, True)
    bottom_tri = intersections.slice_mesh_plane(tri_mesh, [0, 0, -1], [0, 0, z_height], None, True)

    return (from_trimesh(bottom_tri), from_trimesh(top_tri))
