import numpy as np
import pytest
from spinepipe.simulation.ansys.mesh_reader import TetraMesh
from spinepipe.simulation.ansys.mesh_geometry import (
    calculate_tetrahedron_volume,
    calculate_signed_tetrahedron_volume,
    calculate_signed_tetrahedron_volumes,
    get_tetrahedron_coordinates,
)


@pytest.mark.parametrize(
    "node_order, expected_volume",
    [
        ([0, 1, 2, 3], 1.0 / 6.0),
        ([0, 2, 1, 3], -1.0 / 6.0),
    ],
)
def test_signed_tetrahedron_volume(
    node_order,
    expected_volume,
):
    """Verify that signed volume preserves node orientation."""

    coordinates = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    ordered_coordinates = coordinates[node_order]

    volume = calculate_signed_tetrahedron_volume(
        ordered_coordinates
    )

    assert volume == pytest.approx(expected_volume)


def test_unit_tetrahedron_volume():
    """Verify the volume of a known tetrahedron."""

    coordinates = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    volume = calculate_tetrahedron_volume(coordinates)

    assert volume == pytest.approx(1.0 / 6.0)
def test_tetrahedron_translation_invariance():
    """Moving a tetrahedron must not change its volume."""

    coordinates = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    translation = np.array(
        [100.0, 50.0, -25.0]
    )

    translated_coordinates = coordinates + translation

    original_volume = calculate_tetrahedron_volume(
        coordinates
    )

    translated_volume = calculate_tetrahedron_volume(
        translated_coordinates
    )

    assert translated_volume == pytest.approx(
        original_volume
    )
def test_reversed_order_preserves_absolute_volume():
    """Reversing node order must preserve physical volume."""

    coordinates = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    reversed_coordinates = coordinates[
        [0, 2, 1, 3]
    ]

    original_volume = calculate_tetrahedron_volume(
        coordinates
    )

    reversed_volume = calculate_tetrahedron_volume(
        reversed_coordinates
    )

    assert reversed_volume == pytest.approx(
        original_volume
    )
def test_degenerate_tetrahedron_volume():
    """A coplanar tetrahedron must have zero volume."""

    coordinates = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )

    volume = calculate_tetrahedron_volume(
        coordinates
    )

    assert volume == pytest.approx(0.0)
def test_vectorized_signed_tetrahedron_volumes():
    """Calculate signed volumes for multiple tetrahedra."""

    # Arrange
    normal = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    reversed_order = normal[[0, 2, 1, 3]]

    degenerate = normal.copy()
    degenerate[3] = [1.0, 1.0, 0.0]

    tetrahedra = np.stack(
        [
            normal,
            reversed_order,
            degenerate,
        ]
    )

    # Act
    volumes = calculate_signed_tetrahedron_volumes(
        tetrahedra
    )

    # Assert
    assert volumes.shape == (3,)

    np.testing.assert_allclose(
        volumes,
        [1.0 / 6.0, -1.0 / 6.0, 0.0],
        rtol=1e-12,
        atol=1e-12,
    )
def test_get_tetrahedron_coordinates():
    """Map unsorted node IDs to the correct coordinates."""

    # Arrange: Create a mesh with nonconsecutive node IDs.
    mesh = TetraMesh(
        node_ids=np.array(
            [40, 10, 90, 20, 70],
            dtype=np.int64,
        ),

        coordinates_mm=np.array(
            [
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 2.0],
            ],
            dtype=np.float64,
        ),

        element_ids=np.array(
            [100, 200],
            dtype=np.int64,
        ),

        connectivity=np.array(
            [
                [10, 20, 40, 90],
                [10, 40, 20, 70],
            ],
            dtype=np.int64,
        ),
    )

    # Act
    coordinates = get_tetrahedron_coordinates(mesh)

    
    assert coordinates.shape == (2, 4, 3)

    expected_coordinates = np.array(
        [
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            [
                [0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 2.0],
            ],
        ],
        dtype=np.float64,
    )

    np.testing.assert_array_equal(
        coordinates,
        expected_coordinates,
    )