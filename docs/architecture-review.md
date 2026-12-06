# Architecture Review — Deepening Opportunities

**Date:** 2026-11-29 · **Method:** fresh-context codebase walk + line-level verification against source.
**Vocabulary:** module / interface / depth / seam / adapter / leverage / locality (see `/codebase-design`).

This is a living checklist. Tick boxes as candidates are completed; record decisions inline so future reviews don't re-litigate them (or promote them to ADRs via `/domain-modeling`).

## Status overview

| # | Candidate | Strength | Status |
|---|-----------|----------|--------|
| 1 | Lift the reconstruct workflow out of the Qt slot | Strong | **Done — built 2026-11-29** |
| 2 | Reshape the MeshViewer facade | Strong | **Done — built 2026-12-03** |
| 3 | Name the OCP kernel behind step_ops' privates | Strong | **Done — built 2026-11-30** |
| 4 | Give SceneObject behaviour, not a dict | Strong | **Done — built 2026-12-02** |
| 5 | Narrow the review dialog to a decision | Worth exploring | **Done — folded into #1** |
| 6 | Split mesh_ops: four contracts, one name | Worth exploring | **Done — built 2026-12-05** |
| 7 | Make run_busy's contract mechanical | Worth exploring | **Done — built 2026-12-05** |
| 8 | One error dialect instead of five | Worth exploring | **Done — built 2026-12-05** |

**Suggested order:** 1 (+5) → 3 → 4 → 2 → 7 → 6 → 8 — all built.

---

## Candidate 1 — Lift the reconstruct workflow out of the Qt slot ✅ Built 2026-11-29 (design settled same day)

**Settled design** (grilling rounds 1–2; terms live in `GLOSSARY.md`):

- **Reconstruction session**: new module `src/reconstruct_session.py`. Input `(verts, tris)` + a Reviewer; output result union `Completed(features) | Cancelled | Failed(reason)`. No Qt, no filesystem I/O. Detection failure mid-loop is a domain outcome (`Failed`), not an exception.
- **Review seam**: one-method `Reviewer` Protocol returning frozen-dataclass decisions `Accept(features) / Redetect(opts, snap) / Cancel()`. Two adapters from day one: Qt dialog (prod), scripted fake (tests). The mutable-flag protocol dies.
- Policy owned by the session: named constant `SCAN_DEFAULTS = DetectOptions(plane_distance=0.2, cylinder_distance=0.2)` (`reconstruct.py`'s strict defaults untouched); snap-list ValueError fallback ("keep previous list"); pure helper `normalize_step_path()` exported for GUI use — window owns only the QFileDialog call.
- **Wall rebuild threshold** single-sourced: `cad_build.wall_worth_rebuilding(hole)` predicate feeds the dialog checkbox default; `features_to_step(..., reviewed=True)` (**Reviewed build**) replaces the magic `convex_arc_min=0.0` at `window.py:584`.
- Session boundary: stops at the accepted FeatureSet — window then runs save-dialog → `normalize_step_path` → `features_to_step(reviewed=True)` in its own try/except, and maps the result union to dialogs at its boundary (first taste of Candidate 8).
- Qt side: separate adapter `QtFeatureReviewer` in `review_dialog.py` constructs a fresh dialog per `review()` call; `redetect_requested` becomes private.
- Redetect loop stays unbounded — Cancel is the exit (YAGNI on guards).

**Build steps:**

- [x] Create `src/reconstruct_session.py`: Reviewer Protocol, decision + result dataclasses, session loop, `SCAN_DEFAULTS`, `normalize_step_path`
- [x] `cad_build`: export `wall_worth_rebuilding(hole)`; add `reviewed: bool = False` to `features_to_step`, retire the magic-0.0 call pattern
- [x] `review_dialog`: add `QtFeatureReviewer` adapter; privatize `redetect_requested`; checkbox default uses the shared predicate
- [x] Shrink `window.reconstruct_active_cad` to: gather input → run session → map result (save dialog + build on Completed)
- [x] New `tests/test_reconstruct_session.py`: scripted fake Reviewers — accept-first, redetect-once-then-accept, cancel, invalid-snap-list recovery, detection-failure → Failed
- [x] Follow-up tick: migrate `test_review_dialog.py` off privates (`dialog._combos[0]`, `dialog._uses[1]`) — now via public `table.cellWidget(row, col)`

**Build notes (2026-11-29):**

- The snap-list `ValueError` → `Redetect(snap=None)` translation lives in `QtFeatureReviewer`, not the session loop: frozen decisions cannot carry an exception across the seam. The *keep-previous* decision itself stays session policy (`snap=None` means "carry the last list forward").
- `normalize_step_path` is also reused by the mesh STEP export (`_export_step_dialog`) — same suffix rule, one owner.
- `src.reconstruct_session` joined the strict-mypy tier in `pyproject.toml` (consistent with the other pure modules).

**Files:** `src/gui/window.py:536–592` · `src/cad_build.py:42` · `src/gui/review_dialog.py:78, 131, 206–249`

**Problem.** The product's core workflow is a Qt slot with no test surface (`test_workflow.py` never touches the GUI). Real policy — option defaults, snap recovery, arc rebuild threshold, path suffixes — lives in the callback; bugs hide in *how* `features_to_step` is called, not in any function body. No locality.

**Solution.** A deep headless session module owns loop + policy behind a small interface; the Qt dialog satisfies a narrow Review seam (two adapters: real dialog, scripted fake — a real seam).

**Wins:** workflow testable without a display · arc policy 3 sites → 1 · re-detect loop in one module · fake adapter = headless workflow tests.

---

## Candidate 2 — Reshape the MeshViewer facade ✅ Built 2026-12-03 (design settled same day)

**Settled design** (approved by Shane 2026-12-03; grilling round 1 + Q3 follow-up):

- **Radical facade reduction.** Once notification is load-bearing, mutating `viewer.scene` directly is *correct*, not a bypass. Declare `SceneModel` the sanctioned model interface for reads and mutations; shrink `MeshViewer`'s interface to view-level behaviour only — interaction modes (face-pick, measure), camera/fit policy, cut-plane preview, its three Qt signals (`active_changed`, `face_pick_done`, `measure_done`). Delete every pure delegation, including the seven already dead per grep: `remove_by_name`, `apply_transform`, `translate`, `rotate`, `set_scale`, and the facade `cut_active_at_z`/`boolean_active_with`. One way to do each thing: mutate the scene; the viewer follows.
- **Notification mechanism.** `SceneModel` stays Qt-free, strict-mypy tier. Single internal dispatch `_notify(SceneChange(kind, name_hint))` with selective registration sugar `on_structure(cb)` / `on_pose(cb)` / `on_active(cb)` — kind-filtered views over one subscriber list. The dispatcher fans STRUCTURE out to structure+pose+active subscribers (implication rule in exactly one place); every mutator emits once no matter how many domains it touches. Raw independent hook lists rejected: they'd make multi-domain mutators (`remove_object`, `replace_all`) fire 2–3 lists and re-open the forget-to-notify drift this candidate exists to kill.
- **Viewer policy.** Viewer subscribes in `__init__`: STRUCTURE → fit + repaint, POSE → repaint, ACTIVE → `active_changed.emit()` + repaint. SceneModel says *what kind* happened; the viewer alone decides what that means visually.
- **Threading split (lands half of Candidate 7).** Two-phase slow ops: pure `mesh_ops` compute (`cut_mesh_at_z`, boolean ops) runs on the `run_busy` worker thread over plain arrays; results are applied to the scene on the main thread through notifying mutators. New invariant: *SceneModel mutation happens on the GUI thread only* — synchronous callbacks depend on it. The `viewer.scene.cut_active_at_z`/`boolean_active_with` bypasses (`window.py:686, 712`) and `refresh_after_model_change` die together.
- **Stable scene identity.** `scene.replace_all(objects, active_index)` as a STRUCTURE mutator replaces the viewer's `self.scene = SceneModel.load_project(...)` object-swap (which would orphan subscriptions). Instance identity stable after construction; load gets fit + repaint + signals via notification; viewer save/load wrappers deleted.
- **Window subscribes too.** MainWindow registers on the same hooks — the ~8 manual `_refresh_object_list(select_name=...)` call sites disappear; the event's name hint drives row selection ("select the new/renamed part"). The `_syncing` guard stays (it guards Qt signal echo between list and viewer, a different problem). "One change-notification hook" isn't satisfied while window still refreshes by hand.
- **CameraState module.** New Qt-free `src/gui/camera.py` (strict-mypy tier): holds zoom/rot xyz/center with `frustum(w, h)`, `modelview()`, `distance` (the 3.0×zoom orbit constant, single-sourced — today it appears 4×), and `world_per_pixel(h)` derived from the frustum instead of re-hardcoding the 45° fov (today 3×). `paintGL` replaces its translate/rotate chain with one `glMultMatrixf(camera.modelview())`; `picking.modelview_matrix` is absorbed/delegates — GL setup and picking share one matrix by construction, drift becomes impossible.
- **Repair path through the model.** Add `scene.set_object_geometry(index, verts, tris)` (notifies); window's repair drops its direct `obj.set_geometry(...)` + manual `viewer.update()` (`window.py:~415–420`). Invariant with no exceptions: every scene-visible change flows through SceneModel and all subscribers hear about it.
- **Tests (pragmatic strictness).** Interaction contract moves inside the interface: QTest mouse events through real handlers (works offscreen — `paintGL` no-ops without a GL context) plus public readback `viewer.measurement -> Measurement | None`. Pure statics become public in Qt-free modules and are tested there: `_world_per_pixel` → camera, `_snap_to_vertex` → picking/camera, `_plate_metrics` → camera. Hover-throttle internals (`_last_hover_at`) stay poked in tests — a clock seam for 30 ms of simulated wall time buys ceremony, not leverage.
- **Staging.** Three commits, green at each: ① `camera.py` extraction + shared modelview (independent, bisectable); ② notification + threading split + facade deletion + window rewiring (mutually dependent — wrappers can't die before notification exists, and notification without deleting them is dead weight); ③ test relocation. Checklist tick + build notes in the final commit.

**Build steps:**

- [x] `src/gui/camera.py`: CameraState (`frustum`/`modelview`/`distance`/`world_per_pixel`); `paintGL` via single `glMultMatrixf`; `picking.modelview_matrix` delegates; join strict-mypy tier; headless camera-math tests
- [x] SceneModel: `SceneChange` kinds + single `_notify` dispatch + `on_structure`/`on_pose`/`on_active` sugar; add `replace_all`, `set_object_geometry`
- [x] Threading split: window cut/boolean run pure `mesh_ops` on the worker, apply results main-thread via notifying mutators; delete `refresh_after_model_change`
- [x] Viewer subscribes (fit/repaint/`active_changed`); delete all pass-throughs + the seven dead methods; viewer interface = modes, camera/fit, cut-plane preview, signals
- [x] Window rewiring: direct scene reads/mutations, subscribe for list refresh, drop the manual `_refresh_object_list` ritual and save/load wrappers
- [x] Public `viewer.measurement` readback; QTest-driven interaction tests; relocate pure statics + their tests
- [x] Tick this checklist + build notes

**Build notes (2026-12-03):**

- Landed as three green commits: ① `camera.py` extraction + shared modelview (`918a8e6`, plus `c72aff1` moving vertex snapping into `picking`), ② notification + threading split + facade deletion + window rewiring (`03e790a`), ③ QTest interaction tests + this tick.
- `screen_to_world_ray` now takes the `CameraState` and un-projects through `inv(perspective_from_frustum(*camera.frustum(w, h)) @ camera.modelview())` — GL setup and picking share one matrix by construction; the old kwargs form and `modelview_matrix` are gone.
- QTest reality on offscreen: synthetic *clicks* and *keys* reach hidden widgets' real handlers, but `QTest.mouseMove` delivers nothing without a shown window — hover tests keep direct `_update_hover` calls (throttle internals stay poked, as designed).
- A ray through an exact vertex pixel is degenerate for the Möller–Trumbore hit test; interaction tests aim slightly inside corners and let the snap threshold absorb the offset. `tests/test_viewer_interaction.py` projects world points forward through the same frustum/modelview pair — pinning render↔pick consistency from the other side.
- The two-phase cut/boolean flow is window policy, not model behaviour: `tests/test_scene.py` mirrors it with module-level `_apply_cut`/`_apply_boolean` helpers that pin the contract on a bare `SceneModel` without Qt.
- Pre-existing interface quirk (left as-is): `SceneModel.add_object` follows open3d semantics — `.triangles` must be an index array, so trimesh objects cannot be passed directly; test fakes use `SimpleNamespace(vertices=..., triangles=<index array>)`.

**Files:** `src/gui/viewer.py:114–206, 370–413, 385–391, 615–641` · `src/gui/window.py:686, 712 (+~415 repair)` · `src/gui/picking.py:30–41` · new `src/gui/camera.py`

**Problem.** Textbook shallow module: interface (25+ methods, inconsistent emit behaviour, invisible refresh-ordering constraint) nearly as complex as the implementation; callers bypass it inconsistently. Deletion test: removing pass-throughs moves complexity nowhere — they're noise.

**Solution.** SceneModel emits change → viewer repaints; one camera source; view-level interface only.

---

## Candidate 3 — Name the OCP kernel behind step_ops' privates ✅ Built 2026-11-30 (design settled same day)

**Settled design** (grilling rounds 1–3; term **OCP kernel** added to `GLOSSARY.md`):

- **Module**: new `src/ocp_kernel.py`, deep interface — verbs with the traps buried, plus one escape hatch. Dependency direction `step_ops → ocp_kernel ← cad_build`; zero private cross-module imports. No back-compat shim in `step_ops`: the three test `_load_ocp` probe imports move to the kernel.
- **Public interface** (nothing else crosses the seam; verbs call `bindings()` themselves — the `(shape, ocp)` threading dies):

  | Verb | Buries |
  |---|---|
  | `bindings() -> OcpBindings` | cached `_load_ocp`; RuntimeError when cadquery-ocp missing; escape hatch for trap-free mechanism (MakeBox, gp math/half-space transforms, `Bnd_Box`) |
  | `solid_from_triangles(verts, faces, tolerance) -> BuiltSolid(shape, shells, solids, closed)` | `_build_shape` + sewing/solid-build folklore |
  | `cut(a, b) / common(a, b) -> Shape \| None` | the IsDone trap: build → guarded `.Shape()` → valid → volume > 0 |
  | `try_cylinder(point, dir, radius, height) -> Shape \| None` | MakeCylinder variant of the same trap |
  | `is_valid(shape)` / `volume(shape)` | descend-to-subshapes validity trick; both builders report them |
  | `describe(shape) -> ShapeCounts(solids, shells, faces)` | explorer-counting loop (verify + `step_info`) |
  | `read_step(path)` / `write_step(shape, path)` / `write_and_verify(shape, path) -> WrittenShape` | `_quiet_native_stdout`; two write verbs instead of a verify flag |

- **Kernel-internal** (not exported): `_compound`, `_shell_is_closed`, `_quiet_native_stdout`.
- **Contract**: validation is kernel mechanism; recovery policy (keep previous solid, bbox fallback, skip hole) stays with the caller. `_base_solid`'s intersect chain adopts per-step `common()` validation — fail-fast replaces today's end-of-chain check and fixes its unguarded `.Shape()` (`cad_build.py:178`); since Common shrinks volume monotonically, no recoverable result is lost.
- **Ownership**: mesh preprocessing stays out of the kernel — `_clean_mesh`/`_decimate`/`_validate_arrays` in `step_ops`, convex hull in `cad_build._hull_solid`. `step_ops`' public API (`mesh_to_step`, `step_info`) keeps byte-identical signatures as a kernel client.
- **#8 weave-in (minimal)**: `BuildResult.holes_skipped: tuple[str, ...]` with reasons ("boolean rejected by kernel", "zero radius"), mentioned in `summary`. GUI error dialect deferred to a dedicated #8 pass.
- **Typing**: `src.ocp_kernel` joins the strict-mypy tier; `OcpBindings` stays loosely typed — the honest escape-hatch boundary.
- **Staging**: two commits — pure move (suite green, only probe-import edits), then deepen-to-verbs.

**Build steps:**

- [x] Pure-move commit: create `src/ocp_kernel.py` with the seven promoted functions (+ `_compound`, `_shell_is_closed`, `_quiet_native_stdout`) renamed public; `step_ops` and `cad_build` import it; update the three test probe imports; full suite green with zero behavior edits
- [x] Deepen commit: verbs per inventory (`BuiltSolid`, `ShapeCounts`, `WrittenShape`); `cut`/`common`/`try_cylinder` validation contract; `write_and_verify` used by both builders; `describe` used by `step_info`; `(shape, ocp)` threading removed
- [x] Collapse the three IsDone sites in `cad_build` onto kernel verbs; per-step validation in `_base_solid`'s chain
- [x] `BuildResult.holes_skipped` reasons + summary mention (#8 weave-in)
- [x] New `tests/test_ocp_kernel.py` at the settled seams: closed cube → `BuiltSolid(solids=1, closed=True)` / open patch → `closed=False`; `cut`/`common` None paths on rejected booleans; `write_and_verify` round-trip counts; `try_cylinder` degenerate radius — plus `holes_skipped` through `features_to_step`
- [x] `GLOSSARY.md` OCP kernel term ✅ (settled with design); add `src.ocp_kernel` to the strict-mypy tier in `pyproject.toml`

**Files:** `src/cad_build.py:32–40, 129, 161, 219–221, 264–300` · `src/step_ops.py:427–458`

**Problem.** cad_build's only dependency on step_ops is seven underscore-private functions — a module trying to exist with no name and no interface; two siblings reach around each other into shared privates.

**Wins:** IsDone workaround fixed once when cadquery-ocp changes · verification ritual written once · leverage for future builders.

---

## Candidate 4 — Give SceneObject behaviour, not a dict ✅ Built 2026-12-02

- [x] Move cache invalidation behind the object: version counter bumped by `set_geometry()`; delete window's `obj.pop("render_arrays", None)` (`window.py:427`) and distrust viewer's length heuristic (`viewer.py:625`)
- [x] Add named accessors: `world_verts()`, `local_mesh()`, `set_geometry()` — names the world-verts-with-local-tris convention callers currently re-derive (`window.py:542`, `scene.py:~576–586`)
- [x] One canonical MeshLike adapter module (today three inline `SimpleNamespace` fabrications: `window.py:359, 412`; `scene.py:~617`)
- [x] Stop declaring the viewer's private cache key in scene's schema (`scene.py:50`)

**Build notes (2026-12-02):**

- `SceneObject` is now a class: read-only `verts`/`tris` properties, geometry mutation only via `set_geometry()` (bumps `geometry_version`); the expanded render arrays moved from viewer's `_render_cache` static onto the object (`render_arrays()`, cached keyed by version). Dual pose resolved in one place: `model_matrix()` honours `matrix_override`.
- New `src/mesh_like.py`: frozen `MeshArrays(vertices, triangles)` — the single fabrication of `mesh_ops.MeshLike`; all three inline `SimpleNamespace` sites deleted. `MeshLike` protocol members became read-only properties so the frozen adapter satisfies it (consumers only ever read).
- Named accessors `world_verts()` / `local_mesh()` / `world_mesh()` name the world-verts-with-local-tris convention; `SceneModel.transformed_vertices` delegates to the object.
- Beyond the checklist: `get_transform()` returns a frozen `Transform` dataclass (identity defaults) instead of a string-keyed dict — the last implicit dict contract between scene and the transform UI; `cut_mesh_at_z` / `add_object` retyped to accept `MeshLike`, so callers stop needing o3d meshes as boolean/cut operands (prep for #6).
- Tests: new `tests/test_scene_object.py` covers version-keyed cache rebuild/hit headless; `test_viewer_render_cache.py` slimmed to the viewer path; fake viewers now inject real `SceneObject`s.

**Files:** `src/gui/scene.py:28–51` · `src/gui/viewer.py:615–641` · `src/gui/window.py:349–437`

**Problem.** One plain dict read/written by three modules under an implicit contract; two invalidation mechanisms for one cache; dual pose representation (`matrix_override` vs euler) every reader must know. SceneModel itself is deep — the dict sharing is why its test surface is 967 lines wide.

---

## Candidate 5 — Narrow the review dialog to a decision (folds into #1)

Covered by Candidate 1's Review seam. Extra steps tracked there: drop `redetect_requested` flag protocol (`review_dialog.py:206, 238`), stop re-implementing policy inside the dialog (270° default :131, resnap :228, SnapList JSON schema knowledge :251–269), and get `test_review_dialog.py` off privates (`dialog._combos[0]`, `dialog._uses[1]`).

---

## Candidate 6 — Split mesh_ops: four contracts wearing one name ✅ Done — built 2026-12-05

**Rescoped at grilling.** #2/#4/#7 already moved cut/boolean callers to raw `MeshArrays` snapshots, so the original "callers pre-build o3d meshes for `cut_mesh_at_z`" motivation is gone. What remains: four contracts in one module (I/O · booleans · health/repair · **primitives** — the unnamed fourth), an interface that returns Open3D meshes on every path (`scene.merged_mesh()` builds an o3d mesh just to hand it to `save_mesh`), and the watertight verdict answered in three places (`_as_volume` raise, load-time status probe, health checklist) plus window's hand-rolled 8-item checklist duplicating `MeshHealth.problems`.

**Settled design** (grilling rounds 1–2; terms **Volume gate** and **Repair** added to `GLOSSARY.md`):

- **Four modules, `mesh_ops` dies**: `src/mesh_io.py` (load/save + size budgets; `ensure_normals` becomes module-private), `src/mesh_boolean.py` (`boolean_difference`/`boolean_union`/`cut_mesh_at_z`, owns the Volume gate `_as_volume`), `src/mesh_repair.py` (`is_watertight`, `mesh_health`/`MeshHealth`, `repair_mesh`, capping internals `_boundary_loops`/`_fill_loop`), `src/primitives.py` (`create_primitive`, `primitive_kwargs`). Each answers one question: get meshes in/out · combine volumes · judge and fix health · generate shapes.
- **Array currency** (the #3 move applied to meshes): every verb takes raw arrays / `MeshArrays` in *and returns them* — `load_mesh → MeshArrays`, booleans/cut/repair return arrays, `save_mesh` accepts arrays. Open3D becomes a private implementation detail of whichever module needs it; `scene.merged_mesh()` returns `MeshArrays` and scene's TYPE_CHECKING `TriangleMesh` import dies with it.
- **Vocabulary home**: the `MeshLike` protocol moves to `src/mesh_like.py`, beside frozen `MeshArrays` — one named mesh-vocabulary module imported by all four modules and the scene.
- **Volume gate ownership** (one gate, not hidden repair): exactly one precondition lives in `mesh_boolean._as_volume`, raising with a reason; Repair stays user-initiated (health dialog), never silent inside another operation. The load-time `is_watertight` probe and health checklist become *display* of the same verdict rather than competing answers — window's hand-rolled checklist folds into `MeshHealth.problems`/`.ok`, so checklist logic has one owner.
- **#8 weave-in (minimal, per #3 precedent)**: reason-bearing `ValueError`s at every reshaped interface; no new exception taxonomy and no GUI dialog mapper — those stay for the dedicated #8 pass.
- **No back-compat shim**: `src.mesh_ops` is deleted, not re-exported (#2/#3 precedent); all imports move in the same commit series.
- **Typing**: all four modules join the strict-mypy tier replacing `src.mesh_ops`; `mesh_like` stays strict. No new leniency.
- **Staging**: three green commits — ① pure move (interfaces unchanged, suite green), ② deepen to array currency + checklist fold, ③ test relocation + tick + build notes.

**Build steps:**

- [x] ① Pure-move commit: split `mesh_ops` verbatim into `mesh_io` / `mesh_boolean` / `mesh_repair` / `primitives`; update every import (`window.py` ×7, `primitive_dialog`, `scene` TYPE_CHECKING, ten test files); swap the strict-tier entry; README module map + test list follow in ③; suite green with zero behavior edits
- [x] ② Array currency: `load_mesh → MeshArrays`; booleans/cut/repair return arrays; `save_mesh` accepts arrays; `ensure_normals` privatized into `mesh_io`; `MeshLike` moves to `mesh_like.py`; `scene.merged_mesh()` returns `MeshArrays`, TYPE_CHECKING o3d import removed
- [x] ② Checklist fold: `check_mesh_health` renders from `MeshHealth.problems`/`.ok` (keeping the self-intersection SKIP semantics); `open_file`'s probe stays, reframed as advisory display of the same verdict
- [x] ③ Test relocation mirroring modules: `test_mesh_io.py` (load/save/budgets), `test_mesh_boolean.py` (`test_boolean_ops` + `test_mesh_cutting` merged), `test_mesh_repair.py` absorbs health/`is_watertight` cases from `test_mesh_ops_basic`, `test_primitives.py`; workflow/busy/scene tests get import fixes only; README module map, test list and example pytest command updated to the new names
- [x] ③ Tick this checklist + build notes

**Built 2026-12-05** (stages: ① `1611b3f`, ② `f5750bd`, ③ `11198dc` + `4c57a82`). Deviations from the settled design, both discovered while building:

- **`ensure_normals` was deleted, not privatized.** Array currency removed its reason to exist: arrays carry no normals, the viewer computes flat normals in `render_arrays`, and `save_mesh` derives writer normals internally. "Missing normals" stopped being a caller-visible state, so its two helper tests and the save-missing-normals test went with it (the invariant is now structural).
- **`MeshLike` was already in `mesh_like.py`** at stage ① — Candidate 3's vocabulary work had moved it there; stage ② only consumed it. The four modules import it from its named home as designed.

**Files:** `src/mesh_ops.py` (whole) · consumers `window.py:380–512, 714–760`, `primitive_dialog.py:20`, `scene.py:29, 715–733`

**Note.** Deletion test passes — it hides real backend weight (open3d/trimesh/earcut). Keep the depth; fix the coherence.

---

## Candidate 7 — Make run_busy's contract mechanical ✅ Built 2026-12-05

- [x] Workers return data only; scene mutation happens after `run_busy` returns, on the caller thread (today two lambdas mutate the shared scene from the worker: `window.py:701, 727`, while `loop.exec_()` still delivers paint events — latent torn-frame race, inferred not reproduced)
- [x] Replace module-global `_active` guard (`busy.py:20`) with an instance/parent-scoped one

**Build notes (2026-12-05):**

- Candidate 2's threading split had already deleted the two scene-mutating lambdas; what remained of item 1 was *reads* of shared state inside workers — health check and repair called `obj.local_mesh()` on the worker thread. Both now snapshot via `local_mesh()` on the GUI thread before `run_busy`, the same pattern cut/boolean already used with `world_mesh()`. All six call sites audited: every worker receives only plain arrays / paths captured on the calling thread.
- Guard scope: a Qt dynamic property (`_stlmeddler_busy_active`) set on `parent.window()` — it dies with the widget, every Python wrapper of the same C++ window sees it (no global registry to leak or alias), and child widgets normalize to their top-level. Two different windows may now run overlapping operations; nesting within one window still raises RuntimeError. Parentless calls share a single fallback scope, so headless nested-call refusal keeps working unchanged.
- The busy check runs *before* constructing `_BusyDialog`: a refused nested call can arrive from a worker thread, which must not build Qt widgets.
- Tests: `test_busy_dialog.py` gains the scope contract — cross-window overlap allowed (QTimer fires a second window's operation while the outer loop spins), child-widget parent normalizes to the busy window's scope, guard released after an exception. New `tests/test_busy_threading.py` drives the real handlers with the bare-QWidget-as-self pattern and thread-recording spies: snapshot on the GUI thread, `mesh_ops` off-thread over plain `MeshArrays`, repair applied via `set_object_geometry` (version bump proves it went through the model).
- The inferred torn-frame race is now structurally impossible rather than merely unreproduced: workers receive only values captured on the calling thread. `MeshArrays` snapshots *alias* live buffers — safe because geometry changes replace arrays via `set_geometry()` and never mutate in place (convention now documented on `SceneObject.local_mesh`).
- Accepted latent surface: cross-window overlap means an index captured before `run_busy` could go stale if a second window mutated the same scene mid-loop; moot while the app is single-window, noted for any future multi-window work.

**Files:** `src/gui/busy.py:19–36, 129–175` · call sites `window.py:387, 437` (health/repair snapshots)

---

## Candidate 8 — One error dialect instead of five ✅ Done — built 2026-12-05 (design settled same day)

**Already earned via #1/#2/#3 (recorded so this pass doesn't re-litigate them):** reconstruction-session result union `Completed | Cancelled | Failed(reason)`; silent hole-skipping killed — `BuildResult.holes_skipped` carries per-hole reasons into the summary; ambiguous facade codes deleted with the facades (#2) — `cut_mesh_at_z` returns explicit per-half `None`s and booleans raise reason-bearing errors at the Volume gate. #6 extended the reason-bearing-error rule to the reshaped mesh interfaces without inventing an exception taxonomy. The domain-outcome half of the old rule checkbox is therefore done; what remains is the GUI boundary, settled below by grilling (round 1, all accepted).

**Settled design:**

- **One module owns the dialect**: new `src/gui/errors.py` — a pure classifier (`exception → severity + body`, unit-testable with no Qt), thin show glue, and a slot decorator `@report_errors("Failed to open file")`. The decorator wraps the whole slot: on exception it classifies, shows the standard dialog against `self` (the decorated method's first arg is always the parent widget), and swallows — slots never propagate into Qt. The 12 hand-rolled `except Exception as e: critical(...)` blocks in `window.py` disappear rather than get renamed; `_boolean_op`'s dynamic title resolves by decorating its two callers (`boolean_difference`, `boolean_union`) with static contexts.
- **Severity is typed, not uniform**: `ValueError` (Volume gate rejections and other domain refusals) and `OSError` (file I/O) → **warning** showing the reason — recoverable problems read as advice. Everything else → **critical** titled "Unexpected error", still showing `str(e)` so users have something to report, plus stdlib `logging.exception` so the traceback reaches stderr with zero config (`run_busy` re-raises worker exceptions on the GUI thread, so this one boundary catches everything; its nested-busy `RuntimeError` lands in the critical class — correct, since the modal dialog makes nesting a bug).
- **Guards become named checks**: ~10 drifted precondition warnings ("Load an object first." vs "Select an object first.") consolidate into `require_active_object(scene, parent) -> int | None` and `require_objects(scene, parent) -> bool` in the same module — one message each; slots read `index = require_active(...)` / `if index is None: return`.
- **review_dialog joins the dialect**: its import/export warnings route through the same glue (parent-generic); severity stays warning under the typed rule, so its existing tests keep passing.
- **Not errors, stay alone**: success-info boxes ("Saved", "Cut Complete"), confirm questions (repair prompt, overwrite prompt), and the deliberate swallows — viewer GL-draw best-effort `except Exception: pass` ×3 and window's advisory watertight probe. They are suppression with a different job, not an error dialect in disguise.
- **Typing**: `errors.py` joins the strict-mypy tier; no new leniency.

**Build steps:**

- [x] ① `src/gui/errors.py`: classifier + decorator + show glue (strict tier); convert window's 12 except blocks and review_dialog's 3 error warnings; headless tests — pure classifier cases plus a decorated-slot test asserting one dialog shown, nothing re-raised (QMessageBox monkeypatch precedent: `test_review_dialog`, `test_busy_threading`)
- [x] ② Guard consolidation: `require_active_object`/`require_objects` replace the ~10 drifted warnings; README/review-doc tick + build notes

**Built 2026-12-05** (stages: ① `cfd547d`, ② this commit). Decisions taken while building, within the settled design:

- **Dialog composition**: warning = title is the slot's context ("Failed to open file"), body is the reason alone; critical = uniform title "Unexpected error", body `"{context}: {reason}"` so a report still says what was being attempted. A messageless exception reports its type name instead of an empty body (pinned by test).
- **Traceback path**: `logger.error(context, exc_info=exc)` on the critical branch — equivalent to `logging.exception` but valid outside an except block too; ERROR records reach stderr through logging's lastResort handler with zero app config. Warnings log nothing.
- **Contexts name the user action**, matching each slot's old message prefix: "Failed to open file", "Health check failed", "Automatic repair failed", "Boolean Difference/Union failed" (the two decorated callers of `_boolean_op`, whose dynamic title dies), … `reconstruct_active_cad` takes one decorator ("Failed to reconstruct CAD") covering the whole slot; its explicit `Failed(reason)` → critical mapping stays — a domain outcome, not an exception.
- **review_dialog**: all three warning sites route through `report_exception`; an optional `note` parameter keeps the "Keeping the previous list." copy byte-identical so the existing reviewer test still passes. `_import_snap`/`_export_snap` previously showed *any* exception as a warning — non-typed failures now correctly go critical under the dialect.
- **Guards**: canonical messages "Select an object first." / "Load an object first."; the drifted variants ("No mesh loaded to save/export/cut", "No objects to save", "No active object selected") fold into them. The boolean "Need at least two objects" check stays hand-rolled — a unique precondition, not drift. Slots that needed the index now read `index = require_active_object(...)` and pass it downstream (`_repair_active_object(index)`, `remove_object(index)`) instead of re-reading `active_index`.
- **Decorator shape**: `Callable[P, None]` in/out via `ParamSpec` — decorated slots are void by contract; the parent is `args[0]` (the bound widget), normalized to parentless when not a QWidget.

**Files:** new `src/gui/errors.py` · consumers `window.py` (every hand-rolled except→critical block gone — 12 methods decorated, the advisory watertight-probe swallow stays by design; 11 guards named), `review_dialog.py:256-272, 355` · tests `tests/test_gui_errors.py`

---

## Verified — no friction found

Recorded so future reviews don't re-scan these: `reconstruct.py` core (genuinely deep, headless-tested through its public interface), `picking.py` as a pure module (only the mirrored camera matrix → #2), `primitive_dialog`/`primitive_kwargs` split (correctly shaped seam), `SceneModel` depth itself, `step_ops.mesh_to_step` internals, `busy.run_busy` mechanics (usage convention only fails → #7), `main.py`.
