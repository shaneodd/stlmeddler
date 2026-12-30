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

**Cut**:
A horizontal split of a mesh at a Z height into capped top and bottom halves. A Cut is not a Boolean — it combines nothing, and an open surface is legitimate cut input.
_Avoid_: slice, section

**Volume gate**:
The single precondition every Boolean passes through: operands must be watertight volumes with consistent outward winding. The gate normalizes its operands, but never repairs them — an operand still unusable after normalization is rejected with a reason. Cuts are not gated.
_Avoid_: auto-repair, watertight check (display probes are a different thing)

**Normalization**:
Making a mesh's representation canonical without changing the shape it describes: welding duplicate vertices, dropping degenerate and duplicated faces, and making winding consistently outward. Preserves geometry — never adds or removes material; winding flips are Normalization, not Repair. Performed silently on boolean operands and on import (see `repair_mesh`/`normalize_mesh`).
_Avoid_: repair (for gate-side cleanup), auto-fix

**Repair**:
A user-initiated act of making a mesh into a watertight printable volume. Repair never happens inside another operation; other operations reject unhealthy meshes instead of fixing them. The automatic repair (`repair_mesh`) welds vertices, removes degenerate and duplicate faces, prunes floating fragments, caps holes, splits pinch vertices and unifies winding — every step that adds or removes geometry happens only under this consent umbrella (see `docs/adr/0002-import-normalizes-hole-capping-stays-consented.md`).
_Avoid_: auto-fix, silent repair

**Floating fragment**:
A connected component of a scan mesh that is open and tiny relative to the whole (below 0.2% of total surface area): scan debris detached from the main body. Closed separate solids and large open surfaces are never fragments, so a Cut's open halves and intentional separate parts survive. Detection (`find_floating_fragments`) is read-only; removal (`remove_floating_fragments`) deletes geometry and is a Repair — consented, never silent on import.
_Avoid_: debris, noise component, islands

**Separate part**:
A connected component of a mesh file that is a solid in its own right — distinct from a Floating fragment by size (≥100 triangles, the split threshold). Import probes for them after normalization (`split_components`: weld vertices, then connected components) and, when a file packs two or more, offers to split it into scene siblings named `<file> 1…N`, largest first, sharing one group offset so relative placement survives. Declining loads the file whole; the probe is advisory — its failure only removes the offer.
_Avoid_: object (a Part becomes Objects only after a consented split), multi-mesh

**Pinch vertex**:
A vertex where two otherwise-separate closed surfaces touch at a single point — the mesh stays watertight but is not vertex-manifold, so booleans can mishandle it. Automatic repair splits each pinch into two vertices offset by a microscopic distance (1e-6) so the split survives re-welding; the offset keeps the split durable at the cost of a geometrically negligible displacement, which only consented Repair may do.
_Avoid_: non-manifold vertex (too broad), bowtie
