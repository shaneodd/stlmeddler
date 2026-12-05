"""Mesh file I/O: reading STL/OBJ within size budgets and writing mesh files.

The only module that turns files into meshes and back; the output format is
inferred from the extension (trimesh serves 3MF). Open3D stays a private
implementation detail — the interface speaks paths in, ``(vertices, triangles)``
arrays out, so no caller ever imports either backend.
"""

from __future__ import annotations

from pathlib import Path
from types import ModuleType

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


# Budgets for untrusted files handed to load_mesh; see its docstring.
_MAX_MESH_FILE_BYTES = 1024 * 1024 * 1024   # 1 GiB on disk (binary STL is ~50 B/tri)
_MAX_MESH_VERTICES = 5_000_000              # generous vs. real scans (~1e6), bounds DoS
_MAX_MESH_TRIANGLES = 10_000_000


def load_mesh(file_path: str) -> MeshArrays:
    """Load a mesh from STL or OBJ, returning ``(vertices, triangles)`` arrays.

    The file is untrusted input, so it is bounded twice: on disk before
    parsing (a multi-gigabyte file would be swallowed whole by the native
    reader) and on vertex/triangle counts after (huge meshes wedge rendering
    and boolean ops in C++ code that cannot be interrupted). Both limits sit
    far above any realistic scan.
    """
    try:
        size = Path(file_path).stat().st_size
    except OSError as e:
        raise ValueError(f"Failed to load mesh from {file_path}: {e}") from e
    if size > _MAX_MESH_FILE_BYTES:
        raise ValueError(
            f"Mesh file is too large ({size / 2**20:.0f} MiB; limit "
            f"{_MAX_MESH_FILE_BYTES // 2**20} MiB)"
        )
    o3d = _load_open3d()
    mesh = o3d.io.read_triangle_mesh(file_path)
    verts = np.asarray(mesh.vertices)
    tris = np.asarray(mesh.triangles)
    if len(verts) == 0:
        raise ValueError(f"Failed to load mesh from {file_path}")
    if len(verts) > _MAX_MESH_VERTICES or len(tris) > _MAX_MESH_TRIANGLES:
        raise ValueError(
            f"Mesh is too large ({len(verts):,} vertices / {len(tris):,} triangles; limits "
            f"{_MAX_MESH_VERTICES:,} / {_MAX_MESH_TRIANGLES:,})"
        )
    return MeshArrays(verts.copy(), tris.copy())


def save_mesh(mesh: MeshLike, file_path: str) -> None:
    """Save a mesh (anything with ``vertices``/``triangles`` arrays) to
    STL/OBJ/3MF. The output format is inferred from the extension.
    """
    ext = Path(file_path).suffix.lower()
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    tris = np.asarray(mesh.triangles, dtype=np.int64)
    if ext == ".3mf":
        # trimesh serves 3MF export straight from the arrays.
        try:
            trimesh = _load_trimesh()
            tri = trimesh.Trimesh(vertices=verts, faces=tris)
            tri.export(file_path)
        except Exception as e:
            raise RuntimeError(f"Export to 3MF failed: {e}") from e
    elif ext in (".stl", ".obj"):
        o3d = _load_open3d()
        out = o3d.geometry.TriangleMesh()
        out.vertices = o3d.utility.Vector3dVector(verts)
        out.triangles = o3d.utility.Vector3iVector(tris.astype(np.uint32))
        # Open3D's writers require normals; they are derived, never stored.
        out.compute_vertex_normals()
        o3d.io.write_triangle_mesh(file_path, out)
    else:
        raise ValueError(f"Unsupported output format: {ext}")
