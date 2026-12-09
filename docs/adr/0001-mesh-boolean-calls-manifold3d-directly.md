# Mesh booleans call manifold3d directly

Mesh booleans went through trimesh's boolean wrapper even though trimesh 5.x delegates to manifold3d anyway — the only available engine. We now build `manifold3d.Mesh` and `Manifold` objects directly in `src/mesh_boolean.py`; the motivation is explicitness (declare the engine, drop the wrapper), not dependency removal, and results are unchanged because the engine never was. Manifold self-repairs within epsilon and never rejects an operand, so the trimesh-based Volume gate stays as the validator in front of it.

## Consequences

- trimesh is retained (runtime + dev dependency): 3MF export (`mesh_io`), repair diagnostics and `fix_normals` (`mesh_repair`, `step_ops`), the Volume gate itself, and open-surface slicing (`slice_mesh_plane` fallback for Cuts) all still need it.
- A watertight Cut is an exact `Manifold.split_by_plane` half-space split instead of intersections with oversized boxes; the semantic edge to watch is tangent-plane cuts. Rollback is one function: restore the box path.
