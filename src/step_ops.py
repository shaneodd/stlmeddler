"""
STEP (B-rep) export module.

Wraps tessellated meshes (STL/OBJ scans, merged scenes) as faceted B-rep shapes
and writes ISO-10303 STEP files in millimetres for SolidWorks, Fusion 360,
FreeCAD and other STEP-capable CAD applications.

Each triangle becomes one planar B-rep face; adjacent faces are sewn into
shells and closed shells into solids. Open (non-watertight) meshes are
exported as surface shells rather than failing. Decimation is available as a
pre-step because raw scans with hundreds of thousands of triangles produce
STEP files CAD applications cannot open comfortably.

The heavy Open Cascade bindings (cadquery-ocp) live behind the named OCP
kernel (:mod:`src.ocp_kernel`), loaded lazily so importing this module stays
cheap and the dependency stays optional.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .ocp_kernel import (
    bindings,
    count_subshapes,
    is_valid,
    read_step,
    solid_from_triangles,
    write_step,
)
from .ocp_kernel import (
    volume as shape_volume,
)


@dataclass(frozen=True)
class StepExportResult:
    """Summary of a mesh -> STEP export; see :func:`mesh_to_step`."""

    path: str
    triangles_in: int
    faces_written: int
    solids: int
    shells: int
    watertight: bool
    valid: bool
    volume: float
    decimated_from: int | None

    @property
    def summary(self) -> str:
        parts = [f"{self.faces_written} faces"]
        parts.append(f"solid ({self.volume:.2f} mm3)" if self.watertight else "open shell")
        if self.decimated_from is not None:
            parts.append(f"decimated from {self.decimated_from} triangles")
        if not self.valid:
            parts.append("warning: kernel flagged the shape as invalid")
        return ", ".join(parts)


@dataclass(frozen=True)
class StepInfo:
    """Contents of a STEP file as reported by :func:`step_info`."""

    path: str
    solids: int
    shells: int
    faces: int
    volume: float
    bbox_min: tuple[float, float, float]
    bbox_max: tuple[float, float, float]


def _validate_arrays(verts: np.ndarray, faces: np.ndarray) -> None:
    verts = np.asarray(verts)
    faces = np.asarray(faces)
    if verts.ndim != 2 or verts.shape[1] != 3 or len(verts) < 3:
        raise ValueError("verts must be an (N,3) array with N >= 3")
    if faces.ndim != 2 or faces.shape[1] != 3 or len(faces) == 0:
        raise ValueError("faces must be a non-empty (M,3) index array")
    if faces.min() < 0 or faces.max() >= len(verts):
        raise ValueError("faces reference vertex indices outside verts")


def _clean_mesh(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weld duplicate vertices, drop degenerate faces and fix winding.

    STL files typically store three unshared vertices per triangle; welding
    first keeps the OCCT sewing step cheap and consistent. Winding is repaired
    best-effort so closed meshes end up outward-facing.
    """
    try:
        import trimesh
    except ImportError as e:  # pragma: no cover - trimesh is a core dependency
        raise RuntimeError("trimesh is required for STEP export") from e

    tri = trimesh.Trimesh(vertices=np.asarray(verts), faces=np.asarray(faces), process=False)
    tri.merge_vertices()
    with contextlib.suppress(Exception):
        trimesh.repair.fix_normals(tri)
    return np.asarray(tri.vertices), np.asarray(tri.faces)


def _decimate(
    verts: np.ndarray, faces: np.ndarray, target_faces: int
) -> tuple[np.ndarray, np.ndarray]:
    """Quadric-decimate a triangle mesh down to ``target_faces`` using Open3D."""
    import open3d as o3d

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(np.asarray(verts, dtype=float))
    mesh.triangles = o3d.utility.Vector3iVector(np.asarray(faces, dtype=np.int32))
    mesh.compute_vertex_normals()
    reduced = mesh.simplify_quadric_decimation(
        target_number_of_triangles=max(int(target_faces), 4)
    )
    return np.asarray(reduced.vertices), np.asarray(reduced.triangles)


def mesh_to_step(
    verts: np.ndarray,
    faces: np.ndarray,
    path: str,
    decimate_to: int | None = None,
    tolerance: float = 1e-4,
    verify: bool = True,
) -> StepExportResult:
    """Convert a triangle mesh into a millimetre-unit STEP file.

    Args:
        verts: (N,3) vertex coordinates in millimetres.
        faces: (M,3) triangle indices into ``verts``.
        path: Output ``.step`` / ``.stp`` path.
        decimate_to: When set and the mesh is larger, quadric-decimate to this
            many triangles before conversion (raw scans otherwise produce STEP
            files CAD applications struggle to open).
        tolerance: Edge sewing tolerance in mm; raise it for coarse or noisy
            scans whose welded triangles leave small gaps.
        verify: Re-read the written file and report the shape found there.

    Returns:
        :class:`StepExportResult`; ``watertight=False`` means the mesh did not
        close and was exported as a surface shell (CAD imports it as a surface
        body rather than a solid).

    Raises:
        ValueError: On invalid arrays or a non-STEP output extension.
        RuntimeError: When cadquery-ocp is missing or the write fails.
    """
    _validate_arrays(verts, faces)
    ocp = bindings()
    out = Path(path)
    if out.suffix.lower() not in (".step", ".stp"):
        raise ValueError(f"Output path must end in .step or .stp, got {out.suffix!r}")

    triangles_in = len(faces)
    wverts, wfaces = _clean_mesh(verts, faces)

    decimated_from: int | None = None
    if decimate_to is not None and len(wfaces) > decimate_to:
        decimated_from = len(wfaces)
        wverts, wfaces = _decimate(wverts, wfaces, decimate_to)
        wverts, wfaces = _clean_mesh(wverts, wfaces)

    shape, shells, solids, all_closed = solid_from_triangles(wverts, wfaces, tolerance, ocp)
    valid = is_valid(shape, ocp)
    volume = shape_volume(shape, ocp)

    write_step(shape, str(out), ocp)

    if verify:
        reimported = read_step(str(out), ocp)
        solids = count_subshapes(
            reimported, ocp, ocp.topabs.TopAbs_ShapeEnum.TopAbs_SOLID
        )
        shells = count_subshapes(
            reimported, ocp, ocp.topabs.TopAbs_ShapeEnum.TopAbs_SHELL
        )
        faces_written = count_subshapes(
            reimported, ocp, ocp.topabs.TopAbs_ShapeEnum.TopAbs_FACE
        )
    else:
        faces_written = len(wfaces)

    watertight = all_closed and solids >= 1 and volume > 0.0
    return StepExportResult(
        path=str(out),
        triangles_in=triangles_in,
        faces_written=faces_written,
        solids=solids,
        shells=shells,
        watertight=watertight,
        valid=valid,
        volume=volume,
        decimated_from=decimated_from,
    )


def step_info(path: str) -> StepInfo:
    """Inspect a STEP file: solid/shell/face counts, volume (mm3) and bounding box."""
    ocp = bindings()
    shape = read_step(str(path), ocp)

    box = ocp.bndbox.Bnd_Box()
    ocp.bndlib.BRepBndLib.Add_s(shape, box)

    return StepInfo(
        path=str(path),
        solids=count_subshapes(
            shape, ocp, ocp.topabs.TopAbs_ShapeEnum.TopAbs_SOLID
        ),
        shells=count_subshapes(
            shape, ocp, ocp.topabs.TopAbs_ShapeEnum.TopAbs_SHELL
        ),
        faces=count_subshapes(
            shape, ocp, ocp.topabs.TopAbs_ShapeEnum.TopAbs_FACE
        ),
        volume=shape_volume(shape, ocp),
        bbox_min=(float(box.GetXMin()), float(box.GetYMin()), float(box.GetZMin())),
        bbox_max=(float(box.GetXMax()), float(box.GetYMax()), float(box.GetZMax())),
    )
