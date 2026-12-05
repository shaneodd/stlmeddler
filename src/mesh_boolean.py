"""Volume-safe boolean combination of meshes: difference, union, planar cut.

Every verb passes its operands through one Volume gate (:func:`_as_volume`) —
the single place that decides whether a mesh may enter the boolean engine,
rejecting with a reason instead of silently repairing. The trimesh/manifold3d
engine is private to this module.
"""

from __future__ import annotations

import contextlib
from types import ModuleType
from typing import TYPE_CHECKING, Any

import numpy as np

from src.mesh_like import MeshLike

if TYPE_CHECKING:  # imported for static analysis only, never at runtime here
    import open3d as o3d

    type TriangleMesh = "o3d.geometry.TriangleMesh"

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


# Helper to ensure vertex normals are present
def ensure_normals(mesh: TriangleMesh) -> TriangleMesh:
    """Compute vertex normals if they are missing.
    Open3D STL export requires normals; this function makes sure they exist.
    Returns the same mesh (modified in-place).
    """
    if not mesh.has_vertex_normals():
        mesh.compute_vertex_normals()
    return mesh


def boolean_difference(mesh_a: MeshLike, mesh_b: MeshLike) -> TriangleMesh:
    """Compute Boolean difference (mesh_a minus mesh_b) using trimesh.
    Returns a new Open3D TriangleMesh.
    """
    trimesh = _load_trimesh()
    tri_a = _as_volume(trimesh, np.asarray(mesh_a.vertices), np.asarray(mesh_a.triangles))
    tri_b = _as_volume(trimesh, np.asarray(mesh_b.vertices), np.asarray(mesh_b.triangles))
    result = tri_a.difference(tri_b)
    o3d = _load_open3d()
    new_mesh = o3d.geometry.TriangleMesh()
    new_mesh.vertices = o3d.utility.Vector3dVector(result.vertices)
    new_mesh.triangles = o3d.utility.Vector3iVector(result.faces)
    return new_mesh


def boolean_union(mesh_a: MeshLike, mesh_b: MeshLike) -> TriangleMesh:
    """Compute Boolean union of two meshes using trimesh.
    Returns a new Open3D TriangleMesh.
    """
    trimesh = _load_trimesh()
    tri_a = _as_volume(trimesh, np.asarray(mesh_a.vertices), np.asarray(mesh_a.triangles))
    tri_b = _as_volume(trimesh, np.asarray(mesh_b.vertices), np.asarray(mesh_b.triangles))
    result = tri_a.union(tri_b)
    o3d = _load_open3d()
    new_mesh = o3d.geometry.TriangleMesh()
    new_mesh.vertices = o3d.utility.Vector3dVector(result.vertices)
    new_mesh.triangles = o3d.utility.Vector3iVector(result.faces)
    return new_mesh


def cut_mesh_at_z(
    mesh: MeshLike, z_height: float
) -> tuple[MeshLike | None, MeshLike | None]:
    """Cut a mesh horizontally at the given Z height.

    Watertight volumes are cut by boolean-intersecting them with oversized
    boxes (manifold3d engine, the same path as the Boolean menu). Those caps
    are exact and, unlike trimesh's slicer, free of zero-area sliver faces
    when the cross-section has collinear cut vertices (washers, tubes and
    prisms whose walls are diagonally triangulated, toroids, ...). Meshes
    that are not watertight volumes fall back to trimesh
    ``slice_mesh_plane``, which keeps working on open surfaces.
    """
    import open3d as o3d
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
        return (mesh, None)
    if all_above:
        return (None, mesh)

    def to_open3d(verts: np.ndarray, faces: np.ndarray) -> TriangleMesh | None:
        if verts is None or len(verts) == 0:
            return None
        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(verts)
        mesh.triangles = o3d.utility.Vector3iVector(faces)
        ensure_normals(mesh)
        return mesh

    def from_trimesh(tri_geom: Any | None) -> TriangleMesh | None:
        """Convert a boolean/slice half to Open3D with consistent outward winding."""
        if tri_geom is None or len(np.asarray(tri_geom.faces)) == 0:
            return None
        with contextlib.suppress(Exception):  # best-effort winding repair
            trimesh.repair.fix_normals(tri_geom)
        return to_open3d(np.asarray(tri_geom.vertices).copy(), np.asarray(tri_geom.faces).copy())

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
