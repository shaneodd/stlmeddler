# stlmeddler

Scan-to-CAD reconstruction of STL/OBJ meshes: detected features are reviewed by a human and rebuilt as clean CAD solids exported to STEP.

## Language

**Feature set**:
The holes, planes and walls detected from a scan mesh, with hole diameters snapped to the drill list.
_Avoid_: detection result, feature list

**Snap list**:
The canonical drill-diameter list that detected hole sizes are snapped to during review.
_Avoid_: drill table, diameter list

**Reconstruction session**:
One pass from scan geometry to an accepted feature set — detect, review, re-detect until the reviewer is satisfied. Owns detection-tuning defaults and snap-list recovery policy; ends in acceptance, cancellation or failure.
_Avoid_: workflow, reconstruct callback

**Reviewer**:
A human or scripted judge of a candidate feature set that returns exactly one decision: accept, re-detect (with new options), or cancel.
_Avoid_: dialog, review flag

**Wall rebuild threshold**:
The minimum sweep angle (270°) at which a convex cylindrical feature counts as a wall worth rebuilding; below it the feature is dropped — unless the build is reviewed.
_Avoid_: arc policy, convex_arc_min (implementation name only)

**Reviewed build**:
A build from an accepted feature set that does not re-apply the wall rebuild threshold — selection was already judged by the reviewer.
_Avoid_: raw build, unreviewed build

**OCP kernel**:
The named module (`src/ocp_kernel.py`) wrapping the Open Cascade bindings: validated booleans and primitives, mesh-to-solid construction, and STEP read/write with re-read verification. Kernel folklore — IsDone traps, validate-by-use, the write→re-read ritual — lives here once; callers cannot use a trap wrongly.
_Avoid_: step helpers, the privates

**Volume gate**:
The single precondition every mesh boolean and cut passes through: operands must be watertight volumes with consistent outward winding. An unusable operand is rejected with a reason — the gate never repairs silently.
_Avoid_: auto-repair, watertight check (display probes are a different thing)

**Repair**:
A user-initiated act of making a mesh into a watertight printable volume. Repair never happens inside another operation; other operations reject unhealthy meshes instead of fixing them.
_Avoid_: auto-fix, silent repair
