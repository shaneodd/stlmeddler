# STL Meddler

![CI](https://github.com/shaneodd/stlmeddler/actions/workflows/ci.yml/badge.svg?branch=master)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A **cross-platform desktop GUI** for loading, visualising, and manipulating STL/OBJ meshes.
Built with **PyQt5** for the interface, **Open3D** for mesh I/O, **trimesh** for boolean
operations, and **PyOpenGL** for rendering.

## Screenshots

<!-- Add a screenshot at docs/screenshot.png and uncomment:
![Screenshot](docs/screenshot.png)
-->

## Features

- Load STL/OBJ meshes and generate primitives (cube, sphere, cylinder, cone)
- Multiple objects per scene, each with its own transform and colour
- Move, rotate and resize (target width/depth/height in mm, with optional proportion lock)
- 3-D click-to-select, face-pick alignment, and measure-between-two-points tools
- Boolean union/difference between any two objects in the scene
- Horizontal cut plane with build-plate alignment
- Scene persistence (`.stlproj` project bundles) and merged single-mesh export (STL/OBJ/3MF)
- STEP (B-rep) export for CAD applications (SolidWorks, Fusion 360, FreeCAD): closed
  meshes become real solids, open scans export as surface shells, with optional
  decimation for large scans
- Scan reverse-engineering: detects planar faces and cylindrical holes, snaps diameters
  to a nominal drill list (editable JSON), and rebuilds a clean CAD solid whose holes
  come back at exact nominal size and position

## Installation

Requires **Python 3.12** (for full Open3D compatibility).

```bash
python3 -m venv venv
source venv/bin/activate   # on Windows: venv\Scripts\activate.bat
pip install -e .
```

Or with Anaconda:

```bash
conda create -n stlmeddler python=3.12
conda activate stlmeddler
pip install -e .
```

For development (tests, linting, type checking):

```bash
pip install -e ".[dev]"   # or: pip install -r requirements.txt -r requirements-dev.txt
```

## Quick Start

```bash
python src/main.py
```

### Wayland note (COSMIC / KDE / other Wayland compositors)

On native Wayland, Qt 5.15 popup menus (File, Operations, context menus) can open
at the wrong screen position — notably on COSMIC after the Dec 2026 `cosmic-comp`
upgrade, which mishandles Qt's `xdg-positioner` requests. The workaround is to run
through XWayland:

```bash
QT_QPA_PLATFORM=xcb python src/main.py
```

Export `QT_QPA_PLATFORM=xcb` in your shell profile (or set it in your launcher) to
make it permanent. This is a compositor↔Qt5 negotiation issue, not an application bug.

## Building a Stand-alone Executable

To distribute the tool without requiring Python on the target machine, use **PyInstaller**:

```bash
pip install pyinstaller
pyinstaller --onefile src/main.py
```

The generated binary will be placed in `dist/` (e.g., `dist/main`).

## Running Tests

All tests are headless (no Qt/GL context required) and run on Python 3.12:

```bash
# Run all tests
pytest

# Run a specific test file
pytest tests/test_mesh_io.py

# With coverage report
pytest --cov=src --cov-report=term-missing
```

### Test Structure

- `tests/fixtures/` - Test data files (STL, OBJ meshes)
- `tests/test_mesh_io.py` - Tests for mesh loading (size budgets, failure paths) and STL/OBJ/3MF export
- `tests/test_primitives.py` - Tests for primitive shape generation
- `tests/test_mesh_boolean.py` - Tests for boolean operations and planar cutting
- `tests/test_mesh_repair.py` - Tests for health checks (mesh_health/is_watertight) and watertight repair
- `tests/test_picking.py` - Pure-maths tests for camera modelview, ray casting and triangle intersection
- `tests/test_scene.py` - Headless tests for the multi-object SceneModel (object management, transform isolation, face-to-plate alignment, cut integration, export consistency)
- `tests/test_step_export.py` - Headless tests for mesh -> STEP export (solid construction, open-shell handling, decimation, STEP re-import; skips without cadquery-ocp)
- `tests/test_reconstruct.py` - Headless tests for scan reverse-engineering (plane/cylindrical-hole detection, nominal-diameter snapping, snap-list JSON round-trips, noise tolerance)
- `tests/test_cad_build.py` - Headless tests for feature -> solid rebuild (nominal volumes for holed blocks, counterbores, washers, round bars, noise, fallbacks)
- `tests/test_review_dialog.py` - Offscreen Qt tests for the feature-review dialog (override/drop, snap-list editor + JSON import/export, tuning and re-detect loop)
- `tests/test_gui_errors.py` - Headless tests for the GUI error dialect (severity classifier, one-dialog decorator boundary, named precondition guards)
- `tests/test_workflow.py` - End-to-end operation workflows

## Project Structure

```
stlmeddler/
├─ pyproject.toml            # Packaging, ruff/mypy/pytest configuration
├─ requirements.txt          # pip package list
├─ README.md                 # This file
├─ src/                      # Source code
│   ├─ __init__.py           # Package init
│   ├─ main.py               # Entry point / GUI launch
│   ├─ mesh_io.py            # Mesh file I/O (load/save within size budgets)
│   ├─ mesh_boolean.py       # Volume booleans and planar cut (trimesh/manifold3d)
│   ├─ mesh_repair.py        # Health checks and watertight repair (mesh_health, repair_mesh)
│   ├─ primitives.py         # Parametric primitive shapes (cube/sphere/cylinder/cone)
│   ├─ step_ops.py           # STEP (B-rep) export via cadquery-ocp (lazy-loaded)
│   ├─ reconstruct.py        # Scan reverse-engineering: detect planes/holes, snap to nominals
│   ├─ cad_build.py          # Detected features -> clean parametric-ish solid -> STEP
│   └─ gui/                  # GUI package
│       ├─ __init__.py       # Init for GUI subpackage
│       ├─ errors.py         # One error dialect: severity classifier, @report_errors slots, named guards
│       ├─ picking.py        # Pure-maths camera/ray-picking helpers (no Qt/GL)
│       ├─ scene.py          # Pure-Python multi-object SceneModel (transforms, alignment, export)
│       ├─ viewer.py         # OpenGL mesh viewer widget (Qt facade over SceneModel)
│       ├─ primitive_dialog.py # Primitive creation dialog (shape + dimensions)
│       ├─ review_dialog.py  # Feature-review dialog (detected vs snapped, override/skip)
│       └─ window.py         # MainWindow UI definition / controller
└─ tests/                    # Unit / integration tests
```

The viewer supports **independent manipulation of multiple objects**: each loaded or
generated mesh is a separate selectable object with its own transform (rotation +
translation) and colour; the active object is highlighted, and the camera
automatically frames it when objects are opened, selected or modified. Shapes are
shaded with per-face normals so geometry reads as 3-D from any angle. Operations
such as cut replace an object with new parts, and export merges every object's
transform into a single saved mesh.

## Architecture

The code is organised in thin, testable layers:

```
mesh_io.py         Mesh file I/O: load STL/OBJ within size budgets, save
                   STL/OBJ/3MF. Open3D/trimesh stay private; the interface is
                   paths in, (vertices, triangles) arrays out.
mesh_boolean.py    Volume booleans (difference/union) and planar cut through one
                   watertightness gate onto the trimesh/manifold3d engine.
mesh_repair.py     Health checks (mesh_health/is_watertight) and repair to a
                   watertight volume: weld, drop degenerate/duplicate faces,
                   cap holes, normalise winding.
primitives.py      Parametric solids (cube/sphere/cylinder/cone) from plain
                   dimensions, returned as arrays.
                   No Qt/GL dependency - the foundation everything builds on.
step_ops.py        STEP (B-rep) export: sews triangles into shells, closed shells
                   into solids (mm units), re-reads the file to verify. Wraps
                   cadquery-ocp, imported lazily; no Qt/GL dependency.
reconstruct.py     Scan reverse-engineering: grows RANSAC planes and fits cylindrical
                   holes (area-weighted least squares, tolerant of scan noise), snaps
                   measured diameters to a nominal drill list. Pure numpy/scipy.
cad_build.py       Feature -> clean solid: convex hull trimmed by hull-bound planes,
                   drilled holes re-cut at nominal diameters, full round outer walls
                   re-intersected as true cylinders; exports STEP via step_ops.
        |
gui/scene.py       SceneModel: owns the ordered object list (base geometry + a
                   per-object transform and colour) plus transforms, build-plate
                   alignment (including face-to-plate), cut and merged-export logic.
                   Pure Python/numpy; tested headlessly.
       |
gui/picking.py     Camera modelview + ray-cast maths shared by rendering and
                   selection, so clicks always match what is drawn. Pure numpy.
       |
gui/viewer.py      MeshViewer: QOpenGLWidget facade that draws every object lit and
                   shaded (per-face normals), frames the active object by orbit
                   pivot, highlights it with a glow, and handles click-to-select,
                   face-pick mode, camera orbit/zoom. Delegates all state to SceneModel.
       |
gui/errors.py      One error dialect at the GUI boundary: typed severity classifier
                   (ValueError/OSError -> warning, else critical), @report_errors
                   slot decorator, and named precondition guards - one message each.
       |
gui/window.py      MainWindow: Qt controller - menus, object list, transform spin boxes
                   and operation handlers. Drives the viewer; holds no geometry itself.
```

**Data flow.** Opening a file or creating a primitive calls `viewer.add_object`, which
adds to the `SceneModel` and emits `active_changed`; the window mirrors that into the
"Loaded Objects" list. Selecting a row or clicking an object in the 3-D view calls
`viewer.set_active`, which reframes the camera on that object and repopulates the
transform spin boxes; editing a spin box writes back to the active object's transform.
The same panel resizes objects: the Width/Depth/Height boxes take target sizes in mm
(intrinsic bounding-box dimensions, so they are unaffected by rotation), and a
"Lock proportions" checkbox scales all three axes together when one is edited.
Scaling is applied about the object's local origin, so re-use Move or
**Center on Build Plate** afterwards to reposition.
**Align Face to Build Plate** (Operations menu) arms face-pick mode: the next face
clicked in the viewer is rotated flat onto the plate. Cut replaces an object with new
parts, and export merges every object's transform into one mesh via `save_mesh`.
**Export STEP...** (File menu) hands the merged scene - or just the selected object via
**Export Active Object as STEP...** - to `step_ops.mesh_to_step`, which rebuilds it as a
B-rep solid (or surface shell for open scans) and writes a millimetre STEP file.
**Reconstruct CAD from Active Object...** (File menu) runs the reverse-engineering
pipeline: `reconstruct.detect_features` finds the planes and cylindrical holes and snaps
diameters to the nominal drill list, a review dialog lets you override any diameter
(pick or type) or untick detections, and `cad_build.features_to_step` then rebuilds a
clean kernel solid - hull trimmed to the detected outline, holes re-cut at nominal size -
and writes it as STEP. The dialog also carries the scan-tuning knobs: plane/cylinder
inlier distances with a **Re-detect** button, and an editable snap list (one diameter
per line, snap tolerance, JSON import/export/reset) - re-detecting re-runs the pipeline
with the edited settings.

## Additional Notes

**Note:** The project requires Python 3.12 for full Open3D compatibility. Use `conda create -n stlmeddler python=3.12` to create a compatible environment.

### OpenGL Requirements

The GUI relies on **PyQt5** and **PyOpenGL**; ensure your system has the appropriate OpenGL drivers. On Linux, you may need:
- `mesa-libGL` (or equivalent for your distribution)
- Proper GPU drivers (NVIDIA/AMD)

## Security

Project files (`.stlproj`) and mesh files are treated as untrusted input:
loaders bound decompression and memory use up front (zip-bomb budgets, file
size and vertex/triangle caps) and reject malformed bundles with a clear error
instead of crashing.

Dependencies are pinned in [requirements.lock.txt](requirements.lock.txt)
(universal resolution + SHA-256 hashes). Use it for reproducible installs and
for building distributables:

```bash
pip install -r requirements.lock.txt   # exact, hash-checked versions
```

Regenerate the lock after changing `requirements.txt` (requires
[uv](https://docs.astral.sh/uv/)):

```bash
uv pip compile requirements.txt --python-version 3.12 --universal \
    --generate-hashes -o requirements.lock.txt
```

Audits run automatically in CI (`.github/workflows/ci.yml`, `security` job).
Locally:

```bash
pip install bandit pip-audit
bandit -c pyproject.toml -r src/            # static analysis
pip-audit --strict --no-deps -r requirements.lock.txt   # dependency CVEs
```

## License

Distributed under the MIT License. See [LICENSE](LICENSE) for details.
