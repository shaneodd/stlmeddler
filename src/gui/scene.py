"""
Pure-Python scene model backing :class:`src.gui.viewer.MeshViewer`.

Holds an ordered list of independent objects (geometry + per-object transform +
colour) with no dependency on Qt or OpenGL, so the object-management and
transform logic can be unit-tested headlessly.
"""

from __future__ import annotations

import io
import json
import math
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING

import numpy as np

from src.mesh_like import MeshArrays

from .picking import ray_aabb, ray_triangles_nearest

if TYPE_CHECKING:  # imported for static analysis only, never at runtime here
    from src.mesh_like import MeshLike


class SceneChangeKind(Enum):
    """Domain of a scene mutation; drives which subscribers are notified."""

    STRUCTURE = auto()  # object list membership or geometry changed
    POSE = auto()       # an object's transform changed
    ACTIVE = auto()     # the selected object changed


# The implication rule, in exactly one place: a STRUCTURE change may move the
# selection and every derived view, so it fans out to all three hook kinds;
# POSE and ACTIVE changes stay in their own lane.
_FANOUT: dict[SceneChangeKind, frozenset[SceneChangeKind]] = {
    SceneChangeKind.STRUCTURE: frozenset(SceneChangeKind),
    SceneChangeKind.POSE: frozenset({SceneChangeKind.POSE}),
    SceneChangeKind.ACTIVE: frozenset({SceneChangeKind.ACTIVE}),
}


@dataclass(frozen=True)
class SceneChange:
    """One scene mutation. ``name_hint`` names the new/renamed part (when the
    dispatcher knows one) so listeners can, e.g., select its list row."""

    kind: SceneChangeKind
    name_hint: str | None = None


# A subscriber callback; receives every change its hook kind is reached by.
SceneListener = Callable[[SceneChange], None]


class SceneObject:
    """One scene object: mesh geometry + pose + colour, with behaviour attached.

    Geometry is read-only through :attr:`verts` / :attr:`tris`; the only way to
    change it is :meth:`set_geometry`, which bumps :attr:`geometry_version` so
    derived caches (see :meth:`render_arrays`) invalidate themselves without any
    caller having to remember to clear them.

    Pose is Euler angles + translation with per-axis scale (``M = T * R * S``);
    ``matrix_override``, when set, replaces that decomposition until something
    bakes it back out.
    """

    def __init__(
        self,
        verts: np.ndarray,
        tris: np.ndarray,
        name: str,
        color: tuple[float, ...],
        rot_x: float = 0.0,
        rot_y: float = 0.0,
        rot_z: float = 0.0,
        trans_x: float = 0.0,
        trans_y: float = 0.0,
        trans_z: float = 0.0,
        scale_x: float = 1.0,
        scale_y: float = 1.0,
        scale_z: float = 1.0,
    ) -> None:
        self._verts = verts
        self._tris = tris
        self.name = name
        self.color = color
        self.rot_x = float(rot_x)
        self.rot_y = float(rot_y)
        self.rot_z = float(rot_z)
        self.trans_x = float(trans_x)
        self.trans_y = float(trans_y)
        self.trans_z = float(trans_z)
        self.scale_x = float(scale_x)
        self.scale_y = float(scale_y)
        self.scale_z = float(scale_z)
        # Optional raw 4x4 matrix that overrides the Euler+translation model when set.
        self.matrix_override: np.ndarray | None = None
        # Bumped by every set_geometry(); derived caches key on it.
        self.geometry_version = 0
        self._render_cache: tuple[int, tuple[np.ndarray, np.ndarray]] | None = None

    @property
    def verts(self) -> np.ndarray:
        """Local-space vertices (Nx3); transform via :meth:`model_matrix`."""
        return self._verts

    @property
    def tris(self) -> np.ndarray:
        """Triangle indices (Mx3) into the *local* ``verts``."""
        return self._tris

    def set_geometry(self, verts: np.ndarray, tris: np.ndarray) -> None:
        """Replace the mesh and bump :attr:`geometry_version`.

        The single mutation path for geometry: transforms live on separate
        attributes, so an in-place repair keeps the object's pose.
        """
        self._verts = verts
        self._tris = tris
        self.geometry_version += 1

    def model_matrix(self) -> np.ndarray:
        """The object's current pose as a 4x4 matrix.

        Returns ``matrix_override`` verbatim when set — otherwise builds
        ``T * Rz*Ry*Rx * S`` from the Euler/translation/scale attributes. This
        is the one place the dual pose representation is resolved; every reader
        of an object's world placement goes through here (via :meth:`world_verts`).
        """
        if self.matrix_override is not None:
            return self.matrix_override
        M = np.eye(4)
        S = np.diag([self.scale_x, self.scale_y, self.scale_z])
        M[:3, :3] = rotation_matrix(self.rot_x, self.rot_y, self.rot_z) @ S
        M[0, 3] = self.trans_x
        M[1, 3] = self.trans_y
        M[2, 3] = self.trans_z
        return M

    def world_verts(self) -> np.ndarray:
        """Vertices transformed into world space by :meth:`model_matrix`."""
        M = np.asarray(self.model_matrix(), dtype=float)
        h = np.hstack([self._verts, np.ones((len(self._verts), 1))])
        return (M @ h.T).T[:, :3]

    def local_mesh(self) -> MeshArrays:
        """The mesh as authored — untransformed verts with their own tris.

        The arrays alias this object's buffers; geometry changes replace them
        via :meth:`set_geometry` and never mutate in place, so a ``MeshArrays``
        captured on the GUI thread is a stable snapshot for worker threads.
        """
        return MeshArrays(self._verts, self._tris)

    def world_mesh(self) -> MeshArrays:
        """The mesh placed in world space: transformed verts, still-local tris.

        Names the convention every boolean/cut/export call site used to
        re-derive by hand (``transformed_vertices(i)`` + ``obj["tris"]``).
        Fresh vertex array; shares ``tris`` under :meth:`local_mesh`'s
        snapshot convention.
        """
        return MeshArrays(self.world_verts(), self._tris)

    def render_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """Expanded ``(positions, normals)`` float32 arrays for vertex-array draws.

        Triangles are expanded once (face normals duplicated to their three
        vertices for flat shading) and cached on the object, keyed by
        :attr:`geometry_version` — a mesh with hundreds of thousands of facets
        costs a single ``glDrawArrays`` per frame instead of millions of
        immediate-mode calls, and any geometry change rebuilds them.
        """
        cached = self._render_cache
        if cached is not None and cached[0] == self.geometry_version:
            return cached[1]
        tris = self._tris
        v0 = self._verts[tris[:, 0]]
        v1 = self._verts[tris[:, 1]]
        v2 = self._verts[tris[:, 2]]
        normals = np.cross(v1 - v0, v2 - v0)
        lengths = np.linalg.norm(normals, axis=1, keepdims=True)
        lengths[lengths == 0.0] = 1.0
        normals = normals / lengths
        positions = np.ascontiguousarray(
            np.concatenate([v0[:, None], v1[:, None], v2[:, None]], axis=1).reshape(-1, 3),
            dtype=np.float32,
        )
        normals = np.ascontiguousarray(np.repeat(normals, 3, axis=0), dtype=np.float32)
        arrays = (positions, normals)
        self._render_cache = (self.geometry_version, arrays)
        return arrays


@dataclass(frozen=True)
class Transform:
    """Immutable snapshot of an object's pose attributes.

    What the transform UI reads to populate its spin boxes; defaults are the
    identity pose so a "no active object" read needs no special case.
    """

    rot_x: float = 0.0
    rot_y: float = 0.0
    rot_z: float = 0.0
    trans_x: float = 0.0
    trans_y: float = 0.0
    trans_z: float = 0.0
    scale_x: float = 1.0
    scale_y: float = 1.0
    scale_z: float = 1.0


# Budgets applied to untrusted .stlproj input; see SceneModel.load_project.
# A project is a zip of small JSON + Nx3 float/int arrays, so anything beyond
# these bounds indicates a malformed or hostile file (e.g. a zip bomb).
_MAX_MANIFEST_BYTES = 1 * 1024 * 1024        # manifest.json is tiny by construction
_MAX_PROJECT_OBJECTS = 10_000                # sanity cap on objects per project
_MAX_PROJECT_MESH_BYTES = 512 * 1024 * 1024  # total decompressed mesh data (budget)


def rotation_matrix(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    """Return a 3x3 rotation matrix combining Rx, Ry, Rz (applied X then Y then Z)."""
    rx, ry, rz = np.radians([rx_deg, ry_deg, rz_deg])
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    R_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    R_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    R_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return R_z @ R_y @ R_x


def rotation_from_to(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Shortest-arc 3x3 rotation mapping unit vector ``a`` onto unit vector ``b``."""
    v = np.cross(a, b)
    s = float(np.linalg.norm(v))
    c = float(np.dot(a, b))
    if s < 1e-12:
        if c > 0.0:
            return np.eye(3)
        axis = np.cross(a, np.array([1.0, 0.0, 0.0]))
        if float(np.linalg.norm(axis)) < 1e-6:
            axis = np.array([0.0, 1.0, 0.0])
        axis = axis / np.linalg.norm(axis)
        K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        return np.eye(3) + 2.0 * (K @ K)  # exact Rodrigues at 180 degrees
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + (K @ K) * ((1.0 - c) / (s * s))


def matrix_to_euler(R: np.ndarray) -> tuple[float, float, float]:
    """Extract (rx, ry, rz) degrees from a 3x3 rotation matrix (Z*Y*X order)."""
    sy = np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    if sy > 1e-6:
        rx = np.arctan2(R[2, 1], R[2, 2])
        ry = np.arctan2(-R[2, 0], sy)
        rz = np.arctan2(R[1, 0], R[0, 0])
    else:
        rx = np.arctan2(-R[1, 2], R[1, 1])
        ry = np.arctan2(-R[2, 0], sy)
        rz = 0.0
    return float(np.degrees(rx)), float(np.degrees(ry)), float(np.degrees(rz))


class SceneModel:
    """Ordered collection of independently transformable mesh objects.

    The sanctioned mutation interface for the scene: every mutator emits a
    :class:`SceneChange` once (no matter how many domains it touches), and
    subscribers registered through :meth:`on_structure` / :meth:`on_pose` /
    :meth:`on_active` react. Mutations must happen on the GUI thread — the
    callbacks run synchronously from here.
    """

    def __init__(self) -> None:
        self.objects: list[SceneObject] = []
        self.active_index: int = -1
        # One subscriber list; each entry is (kinds it listens to, callback).
        self._subscribers: list[tuple[frozenset[SceneChangeKind], SceneListener]] = []

    # ------------------------------------------------------------------ #
    # Change notification
    # ------------------------------------------------------------------ #
    def on_structure(self, listener: SceneListener) -> None:
        """Listen for object-list/geometry changes (also hears the fan-out)."""
        self._subscribers.append((frozenset({SceneChangeKind.STRUCTURE}), listener))

    def on_pose(self, listener: SceneListener) -> None:
        """Listen for transform changes."""
        self._subscribers.append((frozenset({SceneChangeKind.POSE}), listener))

    def on_active(self, listener: SceneListener) -> None:
        """Listen for selection changes."""
        self._subscribers.append((frozenset({SceneChangeKind.ACTIVE}), listener))

    def _notify(self, change: SceneChange) -> None:
        reached = _FANOUT[change.kind]
        for interests, listener in list(self._subscribers):
            if reached & interests:
                listener(change)

    # ------------------------------------------------------------------ #
    # Object management
    # ------------------------------------------------------------------ #
    def add_object(
        self,
        mesh: MeshLike,
        name: str | None = None,
        auto_align: bool = True,
        translation: tuple[float, float, float] | None = None,
    ) -> int:
        """Add a mesh-like object (anything with vertex/triangle arrays) as an
        independent object and make it active. Returns index.

        ``translation`` is an explicit initial (x, y, z) offset that replaces
        the per-object auto-alignment; it lets a caller place a group of parts
        with one shared offset so their relative placement survives import.
        """
        if not hasattr(mesh, "vertices") or not hasattr(mesh, "triangles"):
            raise TypeError("Expected a mesh object with vertices and triangles attributes")
        verts = np.asarray(mesh.vertices).copy()
        tris = np.asarray(mesh.triangles).copy()

        if translation is not None:
            trans_x, trans_y, trans_z = (float(t) for t in translation)
        else:
            trans_x = trans_y = trans_z = 0.0
            if auto_align and verts.size:
                centroid = verts.mean(axis=0)
                min_z = float(verts[:, 2].min())
                trans_x, trans_y = -float(centroid[0]), -float(centroid[1])
                trans_z = -min_z

        final_name = name or f"object_{len(self.objects)}"
        obj = SceneObject(
            verts=verts,
            tris=tris,
            name=final_name,
            color=tuple(float(c) for c in np.random.uniform(0.45, 1.0, 3)),
            trans_x=trans_x, trans_y=trans_y, trans_z=trans_z,
        )
        self.objects.append(obj)
        # Selection moves with the new object; STRUCTURE's fan-out covers it,
        # so this composite mutator still emits exactly one event.
        self.active_index = len(self.objects) - 1
        self._notify(SceneChange(SceneChangeKind.STRUCTURE, name_hint=final_name))
        return len(self.objects) - 1

    def remove_object(self, index: int) -> None:
        if not (0 <= index < len(self.objects)):
            return
        self.objects.pop(index)
        if not self.objects:
            self.active_index = -1
        elif index <= self.active_index:
            self.active_index = max(0, min(self.active_index - 1, len(self.objects) - 1))
        self._notify(SceneChange(SceneChangeKind.STRUCTURE))

    def remove_by_name(self, name: str) -> bool:
        for i, obj in enumerate(self.objects):
            if obj.name == name:
                self.remove_object(i)
                return True
        return False

    def get_objects(self) -> list[SceneObject]:
        return self.objects

    def get_index(self, name: str) -> int:
        for i, obj in enumerate(self.objects):
            if obj.name == name:
                return i
        return -1

    def set_active(self, index: int) -> None:
        if not (-1 <= index < len(self.objects)) or index == self.active_index:
            return
        self.active_index = index
        hint = self.objects[index].name if index >= 0 else None
        self._notify(SceneChange(SceneChangeKind.ACTIVE, name_hint=hint))

    def replace_all(self, objects: Sequence[SceneObject], active_index: int) -> None:
        """Swap the whole object list in place (STRUCTURE mutator).

        Keeps this instance's identity — and therefore its subscriptions —
        intact, so loading a project never orphans a viewer or window hook.
        """
        self.objects = list(objects)
        n = len(self.objects)
        if n == 0:
            self.active_index = -1
        else:
            self.active_index = min(max(active_index, 0), n - 1)
        hint = self.objects[self.active_index].name if self.active_index >= 0 else None
        self._notify(SceneChange(SceneChangeKind.STRUCTURE, name_hint=hint))

    def set_object_geometry(self, index: int, verts: np.ndarray, tris: np.ndarray) -> None:
        """Replace one object's mesh (STRUCTURE mutator; pose is kept)."""
        obj = self._resolve(index)
        if obj is None:
            return
        obj.set_geometry(verts, tris)
        self._notify(SceneChange(SceneChangeKind.STRUCTURE, name_hint=obj.name))

    # ------------------------------------------------------------------ #
    # Transforms (default to active object)
    # ------------------------------------------------------------------ #
    def _resolve(self, index: int | None) -> SceneObject | None:
        if index is None:
            index = self.active_index
        if not (0 <= index < len(self.objects)):
            return None
        return self.objects[index]

    def apply_transform(self, matrix: np.ndarray, index: int | None = None) -> None:
        obj = self._resolve(index)
        if obj is None:
            return
        new_M = np.asarray(matrix, dtype=float) @ obj.model_matrix()
        obj.matrix_override = new_M
        self._notify(SceneChange(SceneChangeKind.POSE, name_hint=obj.name))

    def translate(self, vec: Sequence[float], index: int | None = None) -> None:
        obj = self._resolve(index)
        if obj is None:
            return
        obj.trans_x += float(vec[0])
        obj.trans_y += float(vec[1])
        obj.trans_z += float(vec[2])
        self._notify(SceneChange(SceneChangeKind.POSE, name_hint=obj.name))

    def rotate(self, axis: Sequence[float], angle_rad: float, index: int | None = None) -> None:
        obj = self._resolve(index)
        if obj is None:
            return
        axis_arr = np.asarray(axis, dtype=float)
        n = np.linalg.norm(axis_arr)
        if n == 0:
            return
        axis_arr = axis_arr / n
        a = float(angle_rad)
        K = np.array([[0, -axis_arr[2], axis_arr[1]],
                      [axis_arr[2], 0, -axis_arr[0]],
                      [-axis_arr[1], axis_arr[0], 0]])
        R_inc = np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * (K @ K)
        new_R = R_inc @ rotation_matrix(obj.rot_x, obj.rot_y, obj.rot_z)
        obj.rot_x, obj.rot_y, obj.rot_z = matrix_to_euler(new_R)
        self._notify(SceneChange(SceneChangeKind.POSE, name_hint=obj.name))

    def set_rotation(
        self,
        rx: float | None = None,
        ry: float | None = None,
        rz: float | None = None,
        index: int | None = None,
    ) -> None:
        obj = self._resolve(index)
        if obj is None:
            return
        applied = False
        if rx is not None:
            obj.rot_x = float(rx)
            applied = True
        if ry is not None:
            obj.rot_y = float(ry)
            applied = True
        if rz is not None:
            obj.rot_z = float(rz)
            applied = True
        if applied:
            self._notify(SceneChange(SceneChangeKind.POSE, name_hint=obj.name))

    def set_translation(
        self,
        tx: float | None = None,
        ty: float | None = None,
        tz: float | None = None,
        index: int | None = None,
    ) -> None:
        obj = self._resolve(index)
        if obj is None:
            return
        applied = False
        if tx is not None:
            obj.trans_x = float(tx)
            applied = True
        if ty is not None:
            obj.trans_y = float(ty)
            applied = True
        if tz is not None:
            obj.trans_z = float(tz)
            applied = True
        if applied:
            self._notify(SceneChange(SceneChangeKind.POSE, name_hint=obj.name))

    def set_scale(
        self,
        sx: float | None = None,
        sy: float | None = None,
        sz: float | None = None,
        index: int | None = None,
    ) -> None:
        """Set absolute per-axis scale factors (defaults 1.0; non-positive ignored)."""
        obj = self._resolve(index)
        if obj is None:
            return
        applied = False
        if sx is not None and float(sx) > 0.0:
            obj.scale_x = float(sx)
            applied = True
        if sy is not None and float(sy) > 0.0:
            obj.scale_y = float(sy)
            applied = True
        if sz is not None and float(sz) > 0.0:
            obj.scale_z = float(sz)
            applied = True
        if applied:
            self._notify(SceneChange(SceneChangeKind.POSE, name_hint=obj.name))

    @staticmethod
    def _local_extent(obj: SceneObject) -> np.ndarray:
        """Unscaled bounding-box extent of the object's base geometry."""
        if obj.verts.size == 0:
            return np.zeros(3)
        return obj.verts.max(axis=0) - obj.verts.min(axis=0)

    def get_dimensions(self, index: int | None = None) -> tuple[float, float, float]:
        """Intrinsic size (width, depth, height) in mm: local AABB extent x scale."""
        obj = self._resolve(index)
        if obj is None:
            return (0.0, 0.0, 0.0)
        extent = self._local_extent(obj)
        s = np.array([obj.scale_x, obj.scale_y, obj.scale_z])
        dims = (extent * s).tolist()
        return float(dims[0]), float(dims[1]), float(dims[2])

    def set_dimensions(
        self,
        width: float | None = None,
        depth: float | None = None,
        height: float | None = None,
        index: int | None = None,
    ) -> bool:
        """Scale the object so its intrinsic dimensions match the given mm sizes.

        Each axis sets ``scale = desired / local extent``; axes with a degenerate
        (flat) extent or a non-positive target are skipped. Returns True if any
        axis was applied.
        """
        obj = self._resolve(index)
        if obj is None:
            return False
        extent = self._local_extent(obj)
        applied = False
        scales = [obj.scale_x, obj.scale_y, obj.scale_z]
        for i, (want, ext) in enumerate(
            ((width, extent[0]), (depth, extent[1]), (height, extent[2]))
        ):
            if want is None or float(want) <= 0.0 or ext <= 1e-12:
                continue
            scales[i] = float(want) / float(ext)
            applied = True
        obj.scale_x, obj.scale_y, obj.scale_z = scales
        if applied:
            self._notify(SceneChange(SceneChangeKind.POSE, name_hint=obj.name))
        return applied

    def get_transform(self, index: int | None = None) -> Transform:
        """Pose snapshot of the resolved object (identity when there is none)."""
        obj = self._resolve(index)
        if obj is None:
            return Transform()
        return Transform(
            rot_x=obj.rot_x, rot_y=obj.rot_y, rot_z=obj.rot_z,
            trans_x=obj.trans_x, trans_y=obj.trans_y, trans_z=obj.trans_z,
            scale_x=obj.scale_x, scale_y=obj.scale_y, scale_z=obj.scale_z,
        )

    def align_active_to_plate(self, index: int | None = None) -> None:
        """Drop an object onto Z=0 keeping its current rotation."""
        obj = self._resolve(index)
        if obj is None or obj.verts.size == 0:
            return
        R = rotation_matrix(obj.rot_x, obj.rot_y, obj.rot_z)
        t = np.array([obj.trans_x, obj.trans_y, obj.trans_z])
        world_z = (R @ obj.verts.T).T[:, 2] + t[2]
        obj.trans_z -= float(world_z.min())
        self._notify(SceneChange(SceneChangeKind.POSE, name_hint=obj.name))

    def center_active_on_plate(self, index: int | None = None) -> bool:
        """Centre the object's bounding box over the plate origin, resting on Z=0.

        Only the translation changes: the rotation is kept, the XY bounding-box
        centre is moved to (0, 0), and the lowest point is set down on the plate.
        Any ``matrix_override`` is decomposed back to euler + translation so the
        transform spin boxes stay in sync. Returns False if there is nothing to do.
        """
        idx = self.active_index if index is None else index
        if not (0 <= idx < len(self.objects)):
            return False
        obj = self.objects[idx]
        if obj.verts.size == 0:
            return False
        world = self.transformed_vertices(idx)
        bmin = world.min(axis=0)
        bmax = world.max(axis=0)
        center = (bmin + bmax) / 2.0
        dx, dy, dz = -float(center[0]), -float(center[1]), -float(bmin[2])
        if obj.matrix_override is not None:
            M = np.asarray(obj.matrix_override, dtype=float).copy()
            M[0, 3] += dx
            M[1, 3] += dy
            M[2, 3] += dz
            obj.rot_x, obj.rot_y, obj.rot_z = matrix_to_euler(M[:3, :3])
            obj.trans_x, obj.trans_y, obj.trans_z = (
                float(M[0, 3]), float(M[1, 3]), float(M[2, 3]),
            )
            obj.matrix_override = None
        else:
            obj.trans_x += dx
            obj.trans_y += dy
            obj.trans_z += dz
        self._notify(SceneChange(SceneChangeKind.POSE, name_hint=obj.name))
        return True

    def align_face_to_plate(
        self,
        tri_index: int,
        index: int | None = None,
        view_dir: Sequence[float] | None = None,
    ) -> bool:
        """Rotate the object so the given face rests flat on the build plate (Z=0).

        The face's outward normal is turned to point straight down (-Z), its longest
        edge is yaw-snapped to the nearest horizontal axis, and the object is dropped
        so its lowest point sits on Z=0. ``view_dir`` (the picking ray direction)
        disambiguates inside-out winding: the camera-facing side is treated as
        outside. Returns False if there is nothing to align.
        """
        idx = self.active_index if index is None else index
        if not (0 <= idx < len(self.objects)):
            return False
        obj = self.objects[idx]
        if obj.verts.size == 0 or not (0 <= tri_index < len(obj.tris)):
            return False
        tri = obj.tris[tri_index]
        v = obj.verts
        n = np.cross(v[tri[1]] - v[tri[0]], v[tri[2]] - v[tri[0]])
        n_len = float(np.linalg.norm(n))
        if n_len < 1e-12:
            return False
        n = n / n_len

        M = np.asarray(obj.model_matrix(), dtype=float)
        n_world = M[:3, :3] @ n
        n_world /= max(float(np.linalg.norm(n_world)), 1e-12)
        if view_dir is not None and float(np.dot(n_world, np.asarray(view_dir, dtype=float))) > 0:
            n_world = -n_world  # normal points away from the viewer -> inside-out

        R_a = rotation_from_to(n_world, np.array([0.0, 0.0, -1.0]))
        world = self.transformed_vertices(idx)
        rotated = (R_a @ world.T).T

        # Dominant-edge snap: yaw so the clicked planar region's longest boundary
        # edge hits the nearest horizontal axis. The region merges triangles that
        # share the clicked plane, so quad-face triangulation diagonals are ignored.
        tris = obj.tris
        w_tri = world[tris]
        nrm = np.cross(w_tri[:, 1] - w_tri[:, 0], w_tri[:, 2] - w_tri[:, 0])
        ln = np.linalg.norm(nrm, axis=1)
        nrm[ln > 1e-12] /= ln[ln > 1e-12][:, None]
        same_plane = (
            (np.abs(nrm @ n_world) > 1.0 - 1e-6)
            & (np.abs((w_tri[:, 0] - world[tri[0]]) @ n_world) < 1e-6)
        )
        edge_count: dict[tuple[int, int], int] = {}
        for face in tris[same_plane]:
            for a, b in ((0, 1), (1, 2), (2, 0)):
                key = (int(face[a]), int(face[b]))
                key = (min(key), max(key))
                edge_count[key] = edge_count.get(key, 0) + 1

        theta = 0.0
        best_len = 1e-9
        for (i, j), count in edge_count.items():
            if count != 1:  # interior edge (e.g. triangulation diagonal)
                continue
            e = (R_a @ (world[j] - world[i]))[:2]
            length = float(np.linalg.norm(e))
            if length > best_len:
                best_len = length
                phi = float(np.arctan2(e[1], e[0]))
                theta = round(phi / (math.pi / 2.0)) * (math.pi / 2.0) - phi
        c, s = math.cos(theta), math.sin(theta)
        R_z = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

        R_new = R_z @ R_a @ M[:3, :3]
        t_new = R_z @ R_a @ M[:3, 3]
        t_new[2] -= float(rotated[:, 2].min())

        obj.rot_x, obj.rot_y, obj.rot_z = matrix_to_euler(R_new)
        obj.trans_x, obj.trans_y, obj.trans_z = (float(t_new[0]),
                                                 float(t_new[1]),
                                                 float(t_new[2]))
        obj.matrix_override = None
        self._notify(SceneChange(SceneChangeKind.POSE, name_hint=obj.name))
        return True

    # ------------------------------------------------------------------ #
    # Geometry helpers
    # ------------------------------------------------------------------ #
    def transformed_vertices(self, index: int) -> np.ndarray:
        return self.objects[index].world_verts()

    def merged_mesh(self) -> MeshArrays:
        """Combine all objects into one ``(vertices, triangles)`` pair with transforms baked in."""
        all_verts, all_tris = [], []
        offset = 0
        for i in range(len(self.objects)):
            obj = self.objects[i]
            if obj.tris.size == 0:
                continue
            verts = self.transformed_vertices(i)
            all_verts.append(verts)
            all_tris.append(obj.tris + offset)
            offset += len(verts)
        if not all_verts:
            return MeshArrays(np.empty((0, 3)), np.empty((0, 3), dtype=np.int64))
        return MeshArrays(np.vstack(all_verts), np.vstack(all_tris))

    # ------------------------------------------------------------------ #
    # Selection / picking
    # ------------------------------------------------------------------ #
    def hit_test(
        self, ray_origin: np.ndarray, ray_dir: np.ndarray
    ) -> tuple[int, int] | None:
        """Return ``(object_index, triangle_row)`` of the nearest object a ray hits.

        AABB broad phase then two-sided Moeller-Trumbore per triangle; the closest hit
        across all objects wins. Returns None when nothing is hit.
        """
        hit = self.pick_surface(ray_origin, ray_dir)
        return None if hit is None else (hit[0], hit[1])

    def pick_surface(
        self, ray_origin: np.ndarray, ray_dir: np.ndarray
    ) -> tuple[int, int, np.ndarray] | None:
        """Return ``(object_index, triangle_row, world_point)`` of the nearest hit.

        Same search as :meth:`hit_test` but also reports the exact intersection
        point, used by interactive tools like distance measurement.
        """
        origin = np.asarray(ray_origin, dtype=float)
        direction = np.asarray(ray_dir, dtype=float)
        norm = float(np.linalg.norm(direction))
        if not np.isfinite(norm) or norm < 1e-12:
            return None
        direction = direction / norm

        best: tuple[float, int, int] | None = None
        for i in range(len(self.objects)):
            obj = self.objects[i]
            if obj.tris.size == 0 or obj.verts.size == 0:
                continue
            verts = self.transformed_vertices(i)
            bmin = verts.min(axis=0)
            bmax = verts.max(axis=0)
            if not ray_aabb(origin, direction, bmin, bmax):
                continue
            hit = ray_triangles_nearest(origin, direction, verts, obj.tris)
            if hit is not None and (best is None or hit[0] < best[0]):
                best = (hit[0], i, hit[1])
        if best is None:
            return None
        t, obj_index, tri_index = best
        point = origin + t * direction
        return obj_index, tri_index, point

    # ------------------------------------------------------------------ #
    # Project persistence (.stlproj zip bundle)
    # ------------------------------------------------------------------ #
    def save_project(self, path: str) -> None:
        """Serialise the whole scene to a self-contained ``.stlproj`` zip bundle."""
        objects_meta = []
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
            for i, obj in enumerate(self.objects):
                if obj.matrix_override is not None:
                    # Bake the override into base geometry; emit an identity transform.
                    verts = obj.world_verts()
                    rot_x = rot_y = rot_z = 0.0
                    trans_x = trans_y = trans_z = 0.0
                    scale_x = scale_y = scale_z = 1.0
                else:
                    verts = obj.verts
                    rot_x, rot_y, rot_z = obj.rot_x, obj.rot_y, obj.rot_z
                    trans_x, trans_y, trans_z = obj.trans_x, obj.trans_y, obj.trans_z
                    scale_x, scale_y, scale_z = obj.scale_x, obj.scale_y, obj.scale_z
                tris = obj.tris

                buf = io.BytesIO()
                np.savez(buf, verts=verts, tris=tris)
                arcname = f"parts/{i}.npz"
                zf.writestr(arcname, buf.getvalue())

                entry = {
                    "name": obj.name,
                    "color": list(obj.color),
                    "rot_x": rot_x, "rot_y": rot_y, "rot_z": rot_z,
                    "trans_x": trans_x, "trans_y": trans_y, "trans_z": trans_z,
                    "scale_x": scale_x, "scale_y": scale_y, "scale_z": scale_z,
                    "mesh": arcname,
                }
                objects_meta.append(entry)

            manifest = {
                "version": 1,
                "active_index": self.active_index,
                "objects": objects_meta,
            }
            zf.writestr("manifest.json", json.dumps(manifest, indent=2))

    @classmethod
    def load_project(cls, path: str) -> SceneModel:
        """Rebuild a :class:`SceneModel` from a ``.stlproj`` zip bundle.

        Project files are untrusted input (they arrive via download or email),
        so every read is bounded *before* it happens: the manifest must be small
        and well-formed, object counts sane, and each mesh entry is checked
        against its declared uncompressed size -- and a shared budget across all
        entries -- before decompression. Python's zipfile stops reading at the
        declared size, so a lying header cannot make ``zf.read`` return more
        than :meth:`zipfile.ZipFile.getinfo` reported. Malformed or explosive
        bundles raise ``ValueError`` instead of leaking ``KeyError`` /
        ``MemoryError`` to the caller.
        """
        model = cls()
        with zipfile.ZipFile(path, "r") as zf:
            try:
                raw_manifest = zf.read("manifest.json")
            except KeyError as exc:
                raise ValueError("Malformed project file: no manifest.json") from exc
            if len(raw_manifest) > _MAX_MANIFEST_BYTES:
                raise ValueError("Malformed project file: manifest is implausibly large")
            try:
                manifest = json.loads(raw_manifest.decode("utf-8"))
            except (UnicodeDecodeError, ValueError) as exc:  # JSONDecodeError subclasses ValueError
                raise ValueError(f"Malformed project file: unreadable manifest ({exc})") from exc
            if not isinstance(manifest, dict):
                raise ValueError("Malformed project file: manifest is not a JSON object")
            if manifest.get("version") != 1:
                raise ValueError(f"Unsupported project version: {manifest.get('version')!r}")
            entries = manifest.get("objects", [])
            if not isinstance(entries, list):
                raise ValueError("Malformed project file: 'objects' is not a list")
            if len(entries) > _MAX_PROJECT_OBJECTS:
                raise ValueError(
                    f"Project has too many objects ({len(entries)}; limit {_MAX_PROJECT_OBJECTS})"
                )

            budget = _MAX_PROJECT_MESH_BYTES
            for i, entry in enumerate(entries):
                if not isinstance(entry, dict):
                    raise ValueError(f"Malformed project file: object {i} is not a JSON object")
                missing = {"name", "color", "mesh"} - set(entry)
                if missing:
                    keys = ", ".join(sorted(missing))
                    raise ValueError(f"Malformed project file: object {i} missing key(s): {keys}")

                # Zip-bomb defence: bound the declared uncompressed size against
                # the shared budget before decompressing anything.
                try:
                    info = zf.getinfo(entry["mesh"])
                except Exception as exc:  # KeyError, or non-str/unhashable arcname
                    raise ValueError(
                        f"Malformed project file: object {i} references an unreadable mesh part"
                    ) from exc
                if info.file_size > budget:
                    raise ValueError(
                        "Project file is too large once decompressed (limit "
                        f"{_MAX_PROJECT_MESH_BYTES // 1024 // 1024} MiB)"
                    )

                try:
                    data = np.load(io.BytesIO(zf.read(entry["mesh"])), allow_pickle=False)
                    verts = np.asarray(data["verts"])
                    tris = np.asarray(data["tris"])
                    if (
                        verts.ndim != 2 or verts.shape[1:] != (3,)
                        or tris.ndim != 2 or tris.shape[1:] != (3,)
                    ):
                        raise ValueError("mesh arrays must be Nx3")
                    color = tuple(float(c) for c in entry["color"])
                    if len(color) != 3:
                        raise ValueError("color must have 3 components")
                    obj = SceneObject(
                        verts=verts,
                        tris=tris,
                        name=str(entry["name"]),
                        color=color,
                        rot_x=float(entry.get("rot_x", 0.0)),
                        rot_y=float(entry.get("rot_y", 0.0)),
                        rot_z=float(entry.get("rot_z", 0.0)),
                        trans_x=float(entry.get("trans_x", 0.0)),
                        trans_y=float(entry.get("trans_y", 0.0)),
                        trans_z=float(entry.get("trans_z", 0.0)),
                        scale_x=float(entry.get("scale_x", 1.0)),
                        scale_y=float(entry.get("scale_y", 1.0)),
                        scale_z=float(entry.get("scale_z", 1.0)),
                    )
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Malformed project file: object {i} is invalid ({exc})"
                    ) from exc
                budget -= info.file_size
                model.objects.append(obj)

        n = len(model.objects)
        active = int(manifest.get("active_index", -1))
        if not (0 <= active < n):
            active = -1 if n == 0 else min(max(active, 0), n - 1)
        model.active_index = active
        return model
