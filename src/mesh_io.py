"""Mesh file I/O: reading STL/OBJ within size budgets and writing mesh files.

The only module that turns files into meshes and back; the output format is
inferred from the extension (trimesh serves 3MF). Open3D stays a private
implementation detail — callers hand paths in and receive meshes without
importing either backend themselves.
"""

from __future__ import annotations

from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

import numpy as np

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


# Budgets for untrusted files handed to load_mesh; see its docstring.
_MAX_MESH_FILE_BYTES = 1024 * 1024 * 1024   # 1 GiB on disk (binary STL is ~50 B/tri)
_MAX_MESH_VERTICES = 5_000_000              # generous vs. real scans (~1e6), bounds DoS
_MAX_MESH_TRIANGLES = 10_000_000


def load_mesh(file_path: str) -> TriangleMesh:
    """Load a mesh from STL or OBJ using Open3D.

    Returns an Open3D TriangleMesh object. The file is untrusted input, so it
    is bounded twice: on disk before parsing (a multi-gigabyte file would be
    swallowed whole by the native reader) and on vertex/triangle counts after
    (huge meshes wedge rendering and boolean ops in C++ code that cannot be
    interrupted). Both limits sit far above any realistic scan.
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
    if not mesh.has_vertices():
        raise ValueError(f"Failed to load mesh from {file_path}")
    n_verts, n_tris = len(mesh.vertices), len(mesh.triangles)
    if n_verts > _MAX_MESH_VERTICES or n_tris > _MAX_MESH_TRIANGLES:
        raise ValueError(
            f"Mesh is too large ({n_verts:,} vertices / {n_tris:,} triangles; limits "
            f"{_MAX_MESH_VERTICES:,} / {_MAX_MESH_TRIANGLES:,})"
        )
    return mesh


def save_mesh(mesh: TriangleMesh, file_path: str) -> None:
    """Save a TriangleMesh to STL/OBJ/3MF.
    The output format is inferred from the extension.
    """
    o3d = _load_open3d()
    # Compute vertex normals unconditionally before saving (Open3D requires them)
    mesh.compute_vertex_normals()
    ext = Path(file_path).suffix.lower()
    if ext == ".stl":
        o3d.io.write_triangle_mesh(file_path, mesh)
    elif ext == ".obj":
        # Open3D can write OBJ directly; ensure normals are present as well
        mesh.compute_vertex_normals()  # redundant but safe
        o3d.io.write_triangle_mesh(file_path, mesh)
    elif ext == ".3mf":
        # Use trimesh fallback for 3MF export
        try:
            trimesh = _load_trimesh()
            tri = trimesh.Trimesh(
                vertices=np.asarray(mesh.vertices), faces=np.asarray(mesh.triangles)
            )
            tri.export(file_path)
        except Exception as e:
            raise RuntimeError(f"Export to 3MF failed: {e}") from e
    else:
        raise ValueError(f"Unsupported output format: {ext}")
