import numpy as np
from spinepipe.simulation.ansys.mesh_reader import TetraMesh

def calculate_signed_tetrahedron_volume(
    coordinates: np.ndarray,
) -> float:
    """Calculate signed tetrahedral volume in mm³."""

    if coordinates.shape != (4, 3):
        raise ValueError(
            "Tetrahedron coordinates must have shape (4, 3)."
        )

    # Extract the four node positions.
    a, b, c, d = coordinates

    # Construct edge vectors.
    ab = b - a
    ac = c - a
    ad = d - a

    # Calculate the scalar triple product.
    cross_product = np.cross(ac, ad)
    triple_product = np.dot(ab, cross_product)

    return float(triple_product / 6.0)


def calculate_tetrahedron_volume(
    coordinates: np.ndarray,
) -> float:
    """Calculate absolute tetrahedral volume in mm³."""

    return abs(
        calculate_signed_tetrahedron_volume(coordinates)
    )


def calculate_signed_tetrahedron_volumes(
    coordinates: np.ndarray,
) -> np.ndarray:
    """Calculate signed volumes for multiple tetrahedra in mm³."""

    # Validate input dimensions.
    if coordinates.ndim != 3 or coordinates.shape[1:] != (4, 3):
        raise ValueError(
            "Tetrahedral coordinates must have shape (N, 4, 3)."
        )

    # Validate coordinate data type.
    if coordinates.dtype.kind not in "iuf":
        raise ValueError(
            "Coordinates must contain real numbers."
        )

    coordinates = coordinates.astype(
        np.float64,
        copy=False,
    )

    # Extract corresponding nodes from every tetrahedron.
    a = coordinates[:, 0, :]
    b = coordinates[:, 1, :]
    c = coordinates[:, 2, :]
    d = coordinates[:, 3, :]

    # Calculate edge vectors.
    ab = b - a
    ac = c - a
    ad = d - a

    # Calculate cross products.
    cross_products = np.cross(ac, ad)

    # Calculate row-wise scalar triple products.
    triple_products = np.sum(
        ab * cross_products,
        axis=1,
    )

    # Calculate signed volumes.
    signed_volumes = triple_products / 6.0

    return signed_volumes
def get_tetrahedron_coordinates(mesh: TetraMesh) -> np.ndarray:
    """Retrieve physical coordinates for each tetrahedral element."""
    row_by_node_id = {
        int(node_id): row_index
        for row_index, node_id in enumerate(mesh.node_ids)
    }

    node_rows = np.empty(mesh.connectivity.shape, dtype=np.intp)
    for position, node_id in np.ndenumerate(mesh.connectivity):
        node_rows[position] = row_by_node_id[int(node_id)]

    return mesh.coordinates_mm[node_rows]