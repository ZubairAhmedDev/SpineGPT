from dataclasses import replace

import numpy as np
import pytest

from spinepipe.simulation.ansys.mesh_reader import TetraMesh
from spinepipe.simulation.ansys.mesh_writer import (
    write_mapdl_tetra_mesh,
)


@pytest.fixture
def valid_tetra_mesh() -> TetraMesh:
    """Create a reusable valid tetrahedral test mesh."""

    return TetraMesh(
        node_ids=np.array(
            [1, 2, 3, 4],
            dtype=np.int64,
        ),
        coordinates_mm=np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        ),
        element_ids=np.array(
            [100],
            dtype=np.int64,
        ),
        connectivity=np.array(
            [[1, 2, 3, 4]],
            dtype=np.int64,
        ),
    )
@pytest.mark.parametrize(
    "invalid_value",
    [np.nan, np.inf, -np.inf],
)
def test_rejects_nonfinite_coordinates(
    tmp_path,
    valid_tetra_mesh,
    invalid_value,
):
    """Reject coordinates containing NaN or infinity."""

    coordinates = valid_tetra_mesh.coordinates_mm.copy()

    coordinates[0, 0] = invalid_value

    mesh = replace(
        valid_tetra_mesh,
        coordinates_mm=coordinates,
    )

    output_path = tmp_path / "invalid_coordinates.inp"

    with pytest.raises(
        ValueError,
        match="non-finite coordinates",
    ):
        write_mapdl_tetra_mesh(
            mesh,
            output_path,
            "invalid_coordinates",
        )

    assert not output_path.exists()
@pytest.mark.parametrize(
    "invalid_id",
    [0, -1],
)
def test_rejects_nonpositive_node_ids(
    tmp_path,
    valid_tetra_mesh,
    invalid_id,
):
    """Reject zero and negative node identifiers."""

    mesh = replace(
        valid_tetra_mesh,
        node_ids=np.array(
            [invalid_id, 2, 3, 4],
            dtype=np.int64,
        ),
        connectivity=np.array(
            [[invalid_id, 2, 3, 4]],
            dtype=np.int64,
        ),
    )

    output_path = tmp_path / "invalid_node_ids.inp"

    with pytest.raises(
        ValueError,
        match="node IDs must be positive integers",
    ):
        write_mapdl_tetra_mesh(
            mesh,
            output_path,
            "invalid_node_ids",
        )

    assert not output_path.exists()
def test_write_single_tetrahedron(tmp_path):
    """Verify that a single tetrahedron is exported correctly."""

    # Arrange: Create a simple, known tetrahedral mesh.
    mesh = TetraMesh(
        node_ids=np.array([1, 2, 3, 4], dtype=np.int64),

        coordinates_mm=np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        ),

        element_ids=np.array([100], dtype=np.int64),

        connectivity=np.array(
            [[1, 2, 3, 4]],
            dtype=np.int64,
        ),
    )

    output_path = tmp_path / "test_tetrahedron.inp"

    # Act: Execute the exporter.
    result = write_mapdl_tetra_mesh(
        mesh=mesh,
        output_path=output_path,
        job_name="test_tetrahedron",
    )

    # Assert: Verify the generated output.
    assert result == output_path
    assert output_path.is_file()

    lines = output_path.read_text(
        encoding="utf-8"
    ).splitlines()

    assert "ET,1,SOLID285" in lines

    assert "N,1,0,0,0" in lines
    assert "N,2,1,0,0" in lines
    assert "N,3,0,1,0" in lines
    assert "N,4,0,0,1" in lines

    assert "EN,100,1,2,3,4" in lines

    node_lines = [
        line for line in lines
        if line.startswith("N,")
    ]

    element_lines = [
        line for line in lines
        if line.startswith("EN,")
    ]

    assert len(node_lines) == 4
    assert len(element_lines) == 1
def test_rejects_missing_node_reference(tmp_path):
    """Reject elements that reference nonexistent nodes."""

    # Arrange
    mesh = TetraMesh(
        node_ids=np.array(
            [1, 2, 3, 4],
            dtype=np.int64,
        ),

        coordinates_mm=np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        ),

        element_ids=np.array(
            [100],
            dtype=np.int64,
        ),

        connectivity=np.array(
            [[1, 2, 3, 99]],
            dtype=np.int64,
        ),
    )

    output_path = tmp_path / "invalid_mesh.inp"

    # Act and Assert
    with pytest.raises(
        ValueError,
        match="undefined node IDs",
    ):
        write_mapdl_tetra_mesh(
            mesh=mesh,
            output_path=output_path,
            job_name="invalid_mesh",
        )

    assert not output_path.exists()
def test_rejects_duplicate_node_ids(
    tmp_path,
    valid_tetra_mesh,
):
    """Reject a mesh containing duplicate node IDs."""

    mesh = replace(
        valid_tetra_mesh,
        node_ids=np.array(
            [1, 2, 2, 4],
            dtype=np.int64,
        ),
        connectivity=np.array(
            [[1, 2, 2, 4]],
            dtype=np.int64,
        ),
    )

    output_path = tmp_path / "duplicate_nodes.inp"

    with pytest.raises(
        ValueError,
        match="duplicate node IDs",
    ):
        write_mapdl_tetra_mesh(
            mesh,
            output_path,
            "duplicate_nodes",
        )

    assert not output_path.exists()

def test_rejects_duplicate_element_ids(
    tmp_path,
    valid_tetra_mesh,
):
    """Reject a mesh containing duplicate element IDs."""

    mesh = replace(
        valid_tetra_mesh,

        element_ids=np.array(
            [100, 100],
            dtype=np.int64,
        ),

        connectivity=np.array(
            [
                [1, 2, 3, 4],
                [1, 2, 3, 4],
            ],
            dtype=np.int64,
        ),
    )

    output_path = tmp_path / "duplicate_elements.inp"

    with pytest.raises(
        ValueError,
        match="duplicate element IDs",
    ):
        write_mapdl_tetra_mesh(
            mesh,
            output_path,
            "duplicate_elements",
        )

    assert not output_path.exists()

def test_rejects_invalid_coordinate_shape(
    tmp_path,
    valid_tetra_mesh,
):
    """Reject coordinates that do not contain X, Y and Z."""

    mesh = replace(
        valid_tetra_mesh,
        coordinates_mm=np.array(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
                [0.0, 0.0],
            ],
            dtype=np.float64,
        ),
    )

    output_path = tmp_path / "invalid_coordinates.inp"

    with pytest.raises(
        ValueError,
        match="coordinate array shape",
    ):
        write_mapdl_tetra_mesh(
            mesh,
            output_path,
            "invalid_coordinates",
        )

    assert not output_path.exists()
    
def test_rejects_zero_volume_tetrahedron(
    tmp_path,
    valid_tetra_mesh,
):
    """Reject a geometrically degenerate tetrahedron."""

    coordinates = valid_tetra_mesh.coordinates_mm.copy()

    coordinates[3] = [1.0, 1.0, 0.0]

    mesh = replace(
        valid_tetra_mesh,
        coordinates_mm=coordinates,
    )

    output_path = tmp_path / "zero_volume.inp"

    with pytest.raises(
        ValueError,
        match="non-positive signed volumes",
    ):
        write_mapdl_tetra_mesh(
            mesh,
            output_path,
            "zero_volume",
        )

    assert not output_path.exists()

def test_rejects_negative_signed_volume(
    tmp_path,
    valid_tetra_mesh,
):
    """Reject reversed orientation in the input mesh."""

    mesh = replace(
        valid_tetra_mesh,
        connectivity=valid_tetra_mesh.connectivity[
            :, [0, 2, 1, 3]
        ],
    )

    output_path = tmp_path / "negative_volume.inp"

    with pytest.raises(
        ValueError,
        match="non-positive signed volumes",
    ):
        write_mapdl_tetra_mesh(
            mesh,
            output_path,
            "negative_volume",
        )

    assert not output_path.exists()