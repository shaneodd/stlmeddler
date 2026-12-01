"""
OCP kernel: the named module wrapping the Open Cascade (cadquery-ocp) bindings.

Kernel folklore — IsDone traps, validate-by-use, the write→re-read ritual —
lives here once; callers cannot use a trap wrongly. Clients are
:mod:`src.step_ops` and :mod:`src.cad_build`; nothing crosses this seam except
the verbs below plus :func:`bindings`, the escape hatch for trap-free
mechanism (MakeBox, gp math/half-space transforms, Bnd_Box).

The bindings are loaded lazily so importing this module stays cheap and the
dependency stays optional.
"""

from __future__ import annotations

import contextlib
import ctypes
import functools
import os
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np

#: The Open Cascade module bundle. Deliberately loosely typed: this is the
#: honest escape-hatch boundary, not a re-export of OCP's surface.
OcpBindings = SimpleNamespace


@dataclass(frozen=True)
class BuiltSolid:
    """Result of :func:`solid_from_triangles`: the sewn shape plus its fate.

    ``closed`` is True only when every shell closed into a solid; an open
    mesh still yields a usable surface shape, just not a watertight one.
    """

    shape: Any
    shells: int
    solids: int
    closed: bool


@dataclass(frozen=True)
class ShapeCounts:
    """Subshape census of a TopoDS shape from :func:`describe`."""

    solids: int
    shells: int
    faces: int


@dataclass(frozen=True)
class WrittenShape:
    """What the STEP file on disk actually holds, per :func:`write_and_verify`."""

    path: str
    counts: ShapeCounts


@functools.lru_cache(maxsize=1)
def bindings() -> OcpBindings:
    """Import the Open Cascade (OCP) modules needed for STEP I/O.

    Cached; raises a clear RuntimeError when cadquery-ocp is not installed.
    """
    try:
        import OCP.Bnd as _bndbox
        import OCP.BRep as _brep
        import OCP.BRepAlgoAPI as _algo
        import OCP.BRepBndLib as _bndlib
        import OCP.BRepBuilderAPI as _builder
        import OCP.BRepCheck as _check
        import OCP.BRepGProp as _gprop
        import OCP.BRepPrimAPI as _prim
        import OCP.gp as _gp
        import OCP.GProp as _gprops
        import OCP.IFSelect as _ifselect
        import OCP.Interface as _interface
        import OCP.STEPControl as _step
        import OCP.TopAbs as _topabs
        import OCP.TopExp as _topexp
        import OCP.TopoDS as _topods
    except ImportError as e:
        raise RuntimeError(
            "cadquery-ocp is required for STEP export. Install it with: "
            "pip install cadquery-ocp"
        ) from e
    return SimpleNamespace(
        brep=_brep,
        algo=_algo,
        bndlib=_bndlib,
        bndbox=_bndbox,
        builder=_builder,
        check=_check,
        gprop=_gprop,
        gprops=_gprops,
        gp=_gp,
        ifselect=_ifselect,
        interface=_interface,
        prim=_prim,
        step=_step,
        topabs=_topabs,
        topexp=_topexp,
        topods=_topods,
    )


@contextlib.contextmanager
def _quiet_native_stdout() -> Iterator[None]:
    """Silence C++-level stdout/stderr chatter emitted by the OCCT STEP writer.

    The statistics the writer prints go to the process file descriptors, so
    Python-level redirect_stdout is not enough; dup2 /dev/null over them for
    the duration of the block and restore afterwards. glibc is flushed before
    the redirect and again before the restore so output buffered in the C++
    runtime lands on /dev/null instead of leaking out after restoration.
    """
    libc = ctypes.CDLL(None)
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        out_fd, err_fd = sys.stdout.fileno(), sys.stderr.fileno()
    except (AttributeError, ValueError, OSError):
        os.close(devnull)
        yield
        return
    old_out, old_err = os.dup(out_fd), os.dup(err_fd)
    try:
        libc.fflush(None)
        os.dup2(devnull, out_fd)
        os.dup2(devnull, err_fd)
        yield
    finally:
        libc.fflush(None)
        os.dup2(old_out, out_fd)
        os.dup2(old_err, err_fd)
        os.close(old_out)
        os.close(old_err)
        os.close(devnull)


def _count_subshapes(shape: Any, ocp: OcpBindings, shape_type: Any) -> int:
    n = 0
    exp = ocp.topexp.TopExp_Explorer(shape, shape_type)
    while exp.More():
        n += 1
        exp.Next()
    return n


def describe(shape: Any) -> ShapeCounts:
    """Subshape census of ``shape``: the explorer-counting loop, written once."""
    ocp = bindings()
    topabs = ocp.topabs.TopAbs_ShapeEnum
    return ShapeCounts(
        solids=_count_subshapes(shape, ocp, topabs.TopAbs_SOLID),
        shells=_count_subshapes(shape, ocp, topabs.TopAbs_SHELL),
        faces=_count_subshapes(shape, ocp, topabs.TopAbs_FACE),
    )


def volume(shape: Any) -> float:
    """Solid volume of ``shape`` in mm3; 0.0 when the kernel cannot measure it."""
    ocp = bindings()
    try:
        props = ocp.gprops.GProp_GProps()
        ocp.gprop.BRepGProp.VolumeProperties_s(shape, props)
        return float(props.Mass())
    except Exception:
        return 0.0


def is_valid(shape: Any) -> bool:
    """Kernel validity check against top-level solids, else shells, else faces.

    BRepCheck_Analyzer on a bare compound can flag the container itself even
    when every contained shell/face is fine, so the check descends to the
    top-level subshapes and ANDs their results.
    """
    ocp = bindings()
    analyzer = ocp.check.BRepCheck_Analyzer
    for shape_type in (
        ocp.topabs.TopAbs_ShapeEnum.TopAbs_SOLID,
        ocp.topabs.TopAbs_ShapeEnum.TopAbs_SHELL,
        ocp.topabs.TopAbs_ShapeEnum.TopAbs_FACE,
    ):
        found = False
        exp = ocp.topexp.TopExp_Explorer(shape, shape_type)
        while exp.More():
            found = True
            if not analyzer(exp.Current()).IsValid():
                return False
            exp.Next()
        if found:
            return True
    return False


def _guarded(op: Any) -> Any | None:
    """Harvest a boolean op's result, rejecting what the kernel botched.

    ``IsDone`` lies on these bindings (same trap as MakeSolid), so the result
    is validated by use: guarded ``.Shape()``, kernel-valid, positive volume.
    """
    try:
        shape = op.Shape()
    except Exception:
        return None
    if not is_valid(shape) or volume(shape) <= 0.0:
        return None
    return shape


def cut(a: Any, b: Any) -> Any | None:
    """Boolean difference ``a - b``; None when the kernel rejects the result."""
    algo = bindings().algo
    return _guarded(algo.BRepAlgoAPI_Cut(a, b))


def common(a: Any, b: Any) -> Any | None:
    """Boolean intersection ``a & b``; None when the kernel rejects the result."""
    algo = bindings().algo
    return _guarded(algo.BRepAlgoAPI_Common(a, b))


def try_cylinder(
    point: Any, direction: Any, radius: float, height: float
) -> Any | None:
    """Cylinder from ``point`` along ``direction``; None when rejected.

    Same trap as the booleans: IsDone lies False on these bindings even for a
    good cylinder, so the result is validated by use, not by the flag.
    Degenerate dimensions and directions are refused up front.
    """
    if radius <= 0.0 or height <= 0.0:
        return None
    ocp = bindings()
    try:
        ax2 = ocp.gp.gp_Ax2(
            ocp.gp.gp_Pnt(float(point[0]), float(point[1]), float(point[2])),
            ocp.gp.gp_Dir(float(direction[0]), float(direction[1]), float(direction[2])),
        )
        op = ocp.prim.BRepPrimAPI_MakeCylinder(ax2, float(radius), float(height))
    except Exception:  # degenerate direction (gp_Dir refuses a zero axis)
        return None
    return _guarded(op)


def _compound(shapes: list[Any], ocp: OcpBindings) -> Any:
    brep_builder = ocp.brep.BRep_Builder()
    compound = ocp.topods.TopoDS_Compound()
    brep_builder.MakeCompound(compound)
    for item in shapes:
        brep_builder.Add(compound, item)
    return compound


def _shell_is_closed(shell: Any, ocp: OcpBindings) -> bool:
    """True when every edge of ``shell`` is shared by at least two faces.

    ``BRepBuilderAPI_MakeSolid`` happily "builds" an open shell, and
    ``ShapeAnalysis_Shell.HasFreeEdges`` misses free edges on sewn results, so
    closedness is decided from the edge/face incidence map instead. Faces are
    walked per shell and edges keyed by their rounded endpoint coordinates --
    sewn shared edges are literally the same underlying geometry, so the keys
    match exactly and an edge touched by a single face is a boundary edge.
    """
    topabs = ocp.topabs.TopAbs_ShapeEnum
    counts: dict[tuple[Any, ...], int] = {}
    face_exp = ocp.topexp.TopExp_Explorer(shell, topabs.TopAbs_FACE)
    while face_exp.More():
        face = ocp.topods.TopoDS.Face(face_exp.Current())
        edge_keys: set[tuple[Any, ...]] = set()
        edge_exp = ocp.topexp.TopExp_Explorer(face, topabs.TopAbs_EDGE)
        while edge_exp.More():
            points: list[tuple[float, float, float]] = []
            vert_exp = ocp.topexp.TopExp_Explorer(
                edge_exp.Current(), topabs.TopAbs_VERTEX
            )
            while vert_exp.More():
                p = ocp.brep.BRep_Tool.Pnt_s(
                    ocp.topods.TopoDS.Vertex(vert_exp.Current())
                )
                points.append(
                    (round(p.X(), 6), round(p.Y(), 6), round(p.Z(), 6))
                )
                vert_exp.Next()
            if len(points) == 2:
                edge_keys.add(tuple(sorted([points[0], points[1]])))
            edge_exp.Next()
        for key in edge_keys:
            counts[key] = counts.get(key, 0) + 1
        face_exp.Next()
    return bool(counts) and all(n >= 2 for n in counts.values())


def solid_from_triangles(
    verts: np.ndarray, faces: np.ndarray, tolerance: float
) -> BuiltSolid:
    """Convert a cleaned triangle mesh into a TopoDS shape.

    Closed shells are built into solids (compounded when several exist); if no
    shell closes, the sewn shape is returned as-is for surface-body import and
    ``closed`` is False. Raises ValueError when nothing survives construction.
    """
    ocp = bindings()
    b = ocp.builder

    vertex_shapes = [
        b.BRepBuilderAPI_MakeVertex(ocp.gp.gp_Pnt(float(x), float(y), float(z))).Vertex()
        for x, y, z in verts
    ]

    sewing = b.BRepBuilderAPI_Sewing(tolerance)
    faces_added = 0
    for a, mid, c in faces:
        try:
            wire = b.BRepBuilderAPI_MakeWire(
                b.BRepBuilderAPI_MakeEdge(vertex_shapes[a], vertex_shapes[mid]).Edge(),
                b.BRepBuilderAPI_MakeEdge(vertex_shapes[mid], vertex_shapes[c]).Edge(),
                b.BRepBuilderAPI_MakeEdge(vertex_shapes[c], vertex_shapes[a]).Edge(),
            ).Wire()
            sewing.Add(b.BRepBuilderAPI_MakeFace(wire, True).Face())
            faces_added += 1
        except Exception:  # skip triangles the kernel refuses (zero-area, coincident pts)
            continue
    if faces_added == 0:
        raise ValueError("No usable faces: every triangle failed B-rep construction")
    sewing.Perform()

    shells: list[Any] = []
    exp = ocp.topexp.TopExp_Explorer(
        sewing.SewedShape(), ocp.topabs.TopAbs_ShapeEnum.TopAbs_SHELL
    )
    while exp.More():
        shells.append(ocp.topods.TopoDS.Shell(exp.Current()))
        exp.Next()

    # Attempt solid construction only on shells that actually close: calling
    # BRepBuilderAPI_MakeSolid on an open shell mutates the shell's type flag
    # into an invalid "solid", which would break downstream CAD import.
    solids: list[Any] = []
    open_shells: list[Any] = []
    for shell in shells:
        if not _shell_is_closed(shell, ocp):
            open_shells.append(shell)
            continue
        maker = b.BRepBuilderAPI_MakeSolid(shell)
        if maker.IsDone():
            solids.append(maker.Solid())
        else:
            open_shells.append(shell)

    all_closed = bool(solids) and not open_shells
    if solids:
        parts: list[Any] = list(solids)
        parts.extend(open_shells)
        if len(parts) == 1:
            return BuiltSolid(parts[0], len(shells), len(solids), all_closed)
        return BuiltSolid(_compound(parts, ocp), len(shells), len(solids), all_closed)

    # Fully open mesh: export the sewn shells (or loose faces) as a surface model.
    if shells:
        return BuiltSolid(_compound(shells, ocp), len(shells), 0, False)
    faces_out = []
    exp = ocp.topexp.TopExp_Explorer(
        sewing.SewedShape(), ocp.topabs.TopAbs_ShapeEnum.TopAbs_FACE
    )
    while exp.More():
        faces_out.append(ocp.topods.TopoDS.Face(exp.Current()))
        exp.Next()
    if not faces_out:
        raise ValueError("Sewing produced no usable shapes")
    return BuiltSolid(_compound(faces_out, ocp), 0, 0, False)


def write_step(shape: Any, path: str) -> None:
    """Write ``shape`` as a millimetre-unit STEP file at ``path``."""
    ocp = bindings()
    ocp.interface.Interface_Static.SetCVal_s("write.step.unit", "MM")
    writer = ocp.step.STEPControl_Writer()
    with _quiet_native_stdout():
        # Transfer prints the statistics chatter; Write prints the filename line.
        writer.Transfer(shape, ocp.step.STEPControl_StepModelType.STEPControl_AsIs)
        status = writer.Write(path)
    if status != ocp.ifselect.IFSelect_ReturnStatus.IFSelect_RetDone:
        raise RuntimeError(f"STEP write failed (status {status})")


def read_step(path: str) -> Any:
    """Read a STEP file into a TopoDS shape."""
    ocp = bindings()
    reader = ocp.step.STEPControl_Reader()
    with _quiet_native_stdout():
        status = reader.ReadFile(path)
    if status != ocp.ifselect.IFSelect_ReturnStatus.IFSelect_RetDone:
        raise RuntimeError(f"Failed to read STEP file: {path} (status {status})")
    reader.TransferRoots()
    return reader.OneShape()


def write_and_verify(shape: Any, path: str) -> WrittenShape:
    """Write the STEP file, then report what re-reading it actually finds.

    The write→re-read ritual is the kernel's own acceptance test: CAD apps
    import what the file holds, not what the writer intended.
    """
    write_step(shape, path)
    return WrittenShape(path=path, counts=describe(read_step(path)))
