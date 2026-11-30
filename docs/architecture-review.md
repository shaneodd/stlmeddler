# Architecture Review — Deepening Opportunities

**Date:** 2026-11-29 · **Method:** fresh-context codebase walk + line-level verification against source.
**Vocabulary:** module / interface / depth / seam / adapter / leverage / locality (see `/codebase-design`).

This is a living checklist. Tick boxes as candidates are completed; record decisions inline so future reviews don't re-litigate them (or promote them to ADRs via `/domain-modeling`).

## Status overview

| # | Candidate | Strength | Status |
|---|-----------|----------|--------|
| 1 | Lift the reconstruct workflow out of the Qt slot | Strong | **Done — built 2026-11-29** |
| 2 | Reshape the MeshViewer facade | Strong | Open |
| 3 | Name the OCP kernel behind step_ops' privates | Strong | Open |
| 4 | Give SceneObject behaviour, not a dict | Strong | Open |
| 5 | Narrow the review dialog to a decision | Worth exploring | Folds into #1 |
| 6 | Split mesh_ops: three contracts, one name | Worth exploring | Open |
| 7 | Make run_busy's contract mechanical | Worth exploring | Open (race inferred, not reproduced) |
| 8 | One error dialect instead of five | Worth exploring | Bundle with #1/#3 |

**Suggested order:** 1 (+5) → 3 → 4 → 2 → 7 → 6, with 8 woven into 1 and 3 as each touched interface is reshaped.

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

## Candidate 2 — Reshape the MeshViewer facade

- [ ] Delete ~20 pure-delegation methods on `MeshViewer` (`viewer.py:114–206`; e.g. `save_project` at :405 is one line)
- [ ] Replace the mixed emit/manual contract with one SceneModel change-notification hook the viewer subscribes to (kills `refresh_after_model_change` and its docstring contract, `viewer.py:385–391`)
- [ ] Remove window's direct bypasses into `viewer.scene.X` (`window.py:701, 727`) or make them the only path — pick one discipline
- [ ] Extract one camera-matrix function shared by GL setup and picking (today `picking.py:30–41` re-implements it; drift = picks silently off from pixels)
- [ ] Move tests back inside the interface (`test_viewer_measure.py` drives `_measure_click`; `test_viewer_render_cache.py` touches `_render_cache`)

**Files:** `src/gui/viewer.py:114–206, 370–413, 385–391, 615–641` · `src/gui/window.py:701, 727` · `src/gui/picking.py:30–41`

**Problem.** Textbook shallow module: interface (25+ methods, inconsistent emit behaviour, invisible refresh-ordering constraint) nearly as complex as the implementation; callers bypass it inconsistently. Deletion test: removing pass-throughs moves complexity nowhere — they're noise.

**Solution.** SceneModel emits change → viewer repaints; one camera source; view-level interface only.

---

## Candidate 3 — Name the OCP kernel behind step_ops' privates

- [ ] Promote `_build_shape, _count_subshapes, _is_valid, _load_ocp, _read_step, _shape_volume, _write_step` (imported by `cad_build.py:32–40`) into a named kernel module
- [ ] Kernel interface sketch: *triangles → validated solid*; *write shape + verify by re-read → counts/volume*
- [ ] Collapse the duplicated "IsDone lies in this binding — validate by use" workaround (`cad_build.py:161, 219–221, ~283`) into one kernel call site
- [ ] Write→re-read→count-solids ritual written once (today twice: `features_to_step` tail vs `step_ops.py:437–452`)
- [ ] `mesh_to_step` and `features_to_step` become thin builders over the kernel; zero private cross-module imports

**Files:** `src/cad_build.py:32–40, 129, 161, 219–221, 264–300` · `src/step_ops.py:427–458`

**Problem.** cad_build's only dependency on step_ops is seven underscore-private functions — a module trying to exist with no name and no interface; two siblings reach around each other into shared privates.

**Wins:** IsDone workaround fixed once when cadquery-ocp changes · verification ritual written once · leverage for future builders.

---

## Candidate 4 — Give SceneObject behaviour, not a dict

- [ ] Move cache invalidation behind the object: version counter bumped by `set_geometry()`; delete window's `obj.pop("render_arrays", None)` (`window.py:427`) and distrust viewer's length heuristic (`viewer.py:625`)
- [ ] Add named accessors: `world_verts()`, `local_mesh()`, `set_geometry()` — names the world-verts-with-local-tris convention callers currently re-derive (`window.py:542`, `scene.py:~576–586`)
- [ ] One canonical MeshLike adapter module (today three inline `SimpleNamespace` fabrications: `window.py:359, 412`; `scene.py:~617`)
- [ ] Stop declaring the viewer's private cache key in scene's schema (`scene.py:50`)

**Files:** `src/gui/scene.py:28–51` · `src/gui/viewer.py:615–641` · `src/gui/window.py:349–437`

**Problem.** One plain dict read/written by three modules under an implicit contract; two invalidation mechanisms for one cache; dual pose representation (`matrix_override` vs euler) every reader must know. SceneModel itself is deep — the dict sharing is why its test surface is 967 lines wide.

---

## Candidate 5 — Narrow the review dialog to a decision (folds into #1)

Covered by Candidate 1's Review seam. Extra steps tracked there: drop `redetect_requested` flag protocol (`review_dialog.py:206, 238`), stop re-implementing policy inside the dialog (270° default :131, resnap :228, SnapList JSON schema knowledge :251–269), and get `test_review_dialog.py` off privates (`dialog._combos[0]`, `dialog._uses[1]`).

---

## Candidate 6 — Split mesh_ops: three contracts wearing one name

- [ ] Module (a) mesh I/O
- [ ] Module (b) volume-safe booleans: raw arrays in, owns the watertight precondition check + repair attempt in one place (today answered in three places: `_as_volume` raise `mesh_ops.py:68–90`, window's status-bar probe :457–465, health checklist :368–390); absorbs Candidate 4's adapters
- [ ] Module (c) repair/health on raw arrays; callers stop pre-building o3d meshes just to call `cut_mesh_at_z` (`scene.py:578–584`)

**Files:** `src/mesh_ops.py` (whole) · consumers `scene.py:571–640`, `window.py:347–468`

**Note.** Deletion test passes — it hides real backend weight (open3d/trimesh/earcut). Keep the depth; fix the coherence.

---

## Candidate 7 — Make run_busy's contract mechanical

- [ ] Workers return data only; scene mutation happens after `run_busy` returns, on the caller thread (today two lambdas mutate the shared scene from the worker: `window.py:701, 727`, while `loop.exec_()` still delivers paint events — latent torn-frame race, inferred not reproduced)
- [ ] Replace module-global `_active` guard (`busy.py:20`) with an instance/parent-scoped one

**Files:** `src/gui/busy.py:5–7, 20, 119–122, 142` · call sites `window.py:698–704, 724–729`

---

## Candidate 8 — One error dialect instead of five (bundle with #1/#3)

- [ ] Rule: programmer errors → typed exceptions; domain outcomes (not watertight, hole skipped, nothing left) → result fields **with reasons**
- [ ] Kill silent partial success (`cad_build.py:284–291` skips failed hole booleans, visible only via counts) and ambiguous codes (`cut_active_at_z` returns `[]` for both "no active object" and "nothing remains"; `boolean_active_with` mixes None-return with raise)
- [ ] GUI: one exception→dialog mapper at the callback boundary instead of ~15 bespoke try/except blocks (window.py has 42 QMessageBox calls, 13 except blocks)

---

## Verified — no friction found

Recorded so future reviews don't re-scan these: `reconstruct.py` core (genuinely deep, headless-tested through its public interface), `picking.py` as a pure module (only the mirrored camera matrix → #2), `primitive_dialog`/`primitive_kwargs` split (correctly shaped seam), `SceneModel` depth itself, `step_ops.mesh_to_step` internals, `busy.run_busy` mechanics (usage convention only fails → #7), `main.py`.
