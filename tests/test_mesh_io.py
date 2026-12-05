"""Mesh file I/O: load budgets, failure paths, save round-trips (src.mesh_io)."""

from pathlib import Path

import pytest

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def test_load_mesh_valid_stl():
    """Test loading a valid STL file."""
    from src.mesh_io import load_mesh

    stl_path = FIXTURES_DIR / "test_cube.stl"

    mesh = load_mesh(str(stl_path))

    assert len(mesh.vertices) > 0
    assert len(mesh.vertices) > 0
    assert len(mesh.triangles) > 0


def test_load_mesh_invalid_file():
    """Test loading a nonexistent file raises error."""
    from src.mesh_io import load_mesh

    with pytest.raises(ValueError, match="Failed to load mesh"):
        load_mesh("/nonexistent/path/file.stl")


def test_load_mesh_valid_obj():
    """Test loading a valid OBJ file."""
    from src.mesh_io import load_mesh

    obj_path = FIXTURES_DIR / "test_cube.obj"

    mesh = load_mesh(str(obj_path))

    assert len(mesh.vertices) > 0
    assert len(mesh.vertices) > 0
    assert len(mesh.triangles) > 0


def test_load_mesh_broken_still_loads():
    """The loader stays lenient: an invalid cube loads, health checks flag it."""
    from src.mesh_io import load_mesh
    from src.mesh_repair import mesh_health

    mesh = load_mesh(str(FIXTURES_DIR / "test_cube_broken.stl"))
    assert len(mesh.triangles) == 6
    assert not mesh_health(mesh).ok


def test_load_mesh_cube_fixture_is_valid():
    from src.mesh_io import load_mesh
    from src.mesh_repair import mesh_health

    mesh = load_mesh(str(FIXTURES_DIR / "test_cube.stl"))
    assert mesh_health(mesh).ok


def test_load_mesh_rejects_oversized_file(tmp_path, monkeypatch):
    """Files beyond the on-disk budget are refused before parsing."""
    from src import mesh_io

    big = tmp_path / "big.stl"
    big.write_bytes(b"\0" * 2048)
    monkeypatch.setattr(mesh_io, "_MAX_MESH_FILE_BYTES", 1024)
    with pytest.raises(ValueError, match="too large"):
        mesh_io.load_mesh(str(big))


def test_load_mesh_rejects_too_many_vertices(tmp_path, monkeypatch):
    """Parsed meshes beyond the vertex budget are refused."""
    from src import mesh_io

    monkeypatch.setattr(mesh_io, "_MAX_MESH_VERTICES", 2)
    with pytest.raises(ValueError, match="too large"):
        mesh_io.load_mesh(str(FIXTURES_DIR / "test_cube.stl"))


# --------------------------------------------------------------------- #
# Saving (relocated from test_save.py)
# --------------------------------------------------------------------- #

def test_save_mesh_stl():
    """Test saving a mesh to STL format."""
    from src.mesh_io import save_mesh
    from src.primitives import create_primitive

    cube = create_primitive("cube", size=1.0)

    output_path = Path("/tmp/test_cube_output.stl")

    save_mesh(cube, str(output_path))

    assert output_path.exists()

    output_path.unlink()


def test_save_mesh_obj():
    """Test saving a mesh to OBJ format."""
    from src.mesh_io import save_mesh
    from src.primitives import create_primitive

    sphere = create_primitive("sphere", radius=1.0)

    output_path = Path("/tmp/test_sphere_output.obj")

    save_mesh(sphere, str(output_path))

    assert output_path.exists()

    output_path.unlink()


def test_save_mesh_3mf():
    """Test saving a mesh to 3MF format."""
    from src.mesh_io import save_mesh
    from src.primitives import create_primitive

    cylinder = create_primitive("cylinder", radius=0.5, height=2.0)

    output_path = Path("/tmp/test_cylinder_output.3mf")

    save_mesh(cylinder, str(output_path))

    assert output_path.exists()

    output_path.unlink()
