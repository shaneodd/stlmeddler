"""Primitive shape generation: parametric solids from plain dimensions.

Open3D builds the meshes; callers receive TriangleMeshes without importing it.
The parameter mapping (:func:`primitive_kwargs`) is pure and validated here so
the Qt primitive dialog stays thin glue.
"""

from __future__ import annotations

from types import ModuleType
from typing import TYPE_CHECKING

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


def create_primitive(shape: str, **kwargs: float) -> TriangleMesh:
    """Generate a primitive shape mesh using Open3D.

    Args:
        shape: Primitive type - 'cube', 'sphere', 'cylinder', or 'cone'.
        **kwargs: Shape parameters (size, radius, height).

    Returns:
        TriangleMesh with the requested primitive geometry.

    Raises:
        ValueError: If an unsupported shape is specified.

    Example:
        >>> cube = create_primitive("cube", size=2.0)
        >>> sphere = create_primitive("sphere", radius=1.0)
    """
    o3d = _load_open3d()
    if shape == "cube":
        size = kwargs.get("size", 1.0)
        mesh = o3d.geometry.TriangleMesh.create_box(width=size, height=size, depth=size)
    elif shape == "sphere":
        radius = kwargs.get("radius", 1.0)
        mesh = o3d.geometry.TriangleMesh.create_sphere(radius=radius)
    elif shape == "cylinder":
        radius = kwargs.get("radius", 1.0)
        height = kwargs.get("height", 2.0)
        mesh = o3d.geometry.TriangleMesh.create_cylinder(radius=radius, height=height)
    elif shape == "cone":
        radius = kwargs.get("radius", 1.0)
        height = kwargs.get("height", 2.0)
        mesh = o3d.geometry.TriangleMesh.create_cone(radius=radius, height=height)
    else:
        raise ValueError(f"Unsupported primitive shape: {shape}")
    return mesh


def primitive_kwargs(
    shape: str, size: float = 1.0, radius: float = 1.0, height: float = 2.0
) -> dict[str, float]:
    """Map a shape + user parameters to :func:`create_primitive` keyword arguments.

    Only the dimensions relevant to ``shape`` are returned (cube->size; sphere->radius;
    cylinder/cone->radius+height). Raises ValueError for an unsupported shape or a
    non-positive dimension.
    """
    if shape == "cube":
        params = {"size": size}
    elif shape == "sphere":
        params = {"radius": radius}
    elif shape in ("cylinder", "cone"):
        params = {"radius": radius, "height": height}
    else:
        raise ValueError(f"Unsupported primitive shape: {shape}")
    if any(value <= 0 for value in params.values()):
        raise ValueError("Primitive dimensions must be positive")
    return params
