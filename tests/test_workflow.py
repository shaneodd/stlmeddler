"""Test GUI workflows."""



def test_primitive_creation_workflow():
    """Test creating a primitive through the workflow."""
    from src.primitives import create_primitive

    # Create all primitive types
    cube = create_primitive("cube", size=1.0)
    sphere = create_primitive("sphere", radius=1.0)
    cylinder = create_primitive("cylinder", radius=0.5, height=2.0)
    cone = create_primitive("cone", radius=1.0, height=2.0)

    assert len(cube.vertices) > 0
    assert len(sphere.vertices) > 0
    assert len(cylinder.vertices) > 0
    assert len(cone.vertices) > 0


def test_boolean_workflow():
    """Test boolean operations workflow."""
    from src.mesh_boolean import boolean_difference, boolean_union
    from src.primitives import create_primitive

    # Create meshes
    cube1 = create_primitive("cube", size=2.0)
    cube2 = create_primitive("cube", size=1.0)

    # Test difference
    result_diff = boolean_difference(cube1, cube2)
    assert len(result_diff.vertices) > 0

    # Test union
    result_union = boolean_union(cube1, cube2)
    assert len(result_union.vertices) > 0


def test_file_operations_workflow():
    """Test file save/load workflow."""
    import tempfile

    from src.mesh_io import load_mesh, save_mesh
    from src.primitives import create_primitive

    # Create a mesh and save it
    cube = create_primitive("cube", size=1.0)

    with tempfile.NamedTemporaryFile(suffix='.stl', delete=False) as f:
        temp_path = f.name

    try:
        save_mesh(cube, temp_path)

        # Load it back
        loaded = load_mesh(temp_path)
        assert len(loaded.vertices) > 0
    finally:
        import os
        if os.path.exists(temp_path):
            os.unlink(temp_path)
