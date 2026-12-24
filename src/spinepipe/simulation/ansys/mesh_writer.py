from pathlib import Path

import numpy as np

from spinepipe.simulation.ansys.mesh_reader import TetraMesh

from spinepipe.simulation.ansys.mesh_geometry import (
    get_tetrahedron_coordinates,
    calculate_signed_tetrahedron_volumes,
)
def _validate_mesh_for_export(mesh: TetraMesh) -> None:
    """Validate mesh data before exporting to ANSYS MAPDL."""

    # Validate ID array dimensions.
    if mesh.node_ids.ndim != 1:
        raise ValueError("Node IDs must be a one-dimensional array.")

    if mesh.element_ids.ndim != 1:
        raise ValueError("Element IDs must be a one-dimensional array.")

    node_count = len(mesh.node_ids)
    element_count = len(mesh.element_ids)

    # Reject empty meshes.
    if node_count == 0 or element_count == 0:
        raise ValueError("Mesh must contain nodes and elements.")

    # Validate coordinate array shape.
    expected_coordinate_shape = (node_count, 3)

    if mesh.coordinates_mm.shape != expected_coordinate_shape:
        raise ValueError(
            "Invalid coordinate array shape: "
            f"expected {expected_coordinate_shape}, "
            f"received {mesh.coordinates_mm.shape}."
        )

    # Validate tetrahedral connectivity shape.
    expected_connectivity_shape = (element_count, 4)

    if mesh.connectivity.shape != expected_connectivity_shape:
        raise ValueError(
            "Invalid connectivity array shape: "
            f"expected {expected_connectivity_shape}, "
            f"received {mesh.connectivity.shape}."
        )

    # Reject non-real coordinate data.
    if mesh.coordinates_mm.dtype.kind not in "iuf":
        raise ValueError("Coordinates must contain real numbers.")

    # Reject NaN and infinite coordinates.
    if not np.all(np.isfinite(mesh.coordinates_mm)):
        raise ValueError(
            "Mesh contains non-finite coordinates."
        )

    # Node IDs must be positive integers.
    if (
        not np.issubdtype(mesh.node_ids.dtype, np.integer)
        or np.any(mesh.node_ids <= 0)
    ):
        raise ValueError(
            "Mesh node IDs must be positive integers."
        )

    # Element IDs must be positive integers.
    if (
        not np.issubdtype(mesh.element_ids.dtype, np.integer)
        or np.any(mesh.element_ids <= 0)
    ):
        raise ValueError(
            "Mesh element IDs must be positive integers."
        )

    # Connectivity must contain integer node identifiers.
    if not np.issubdtype(mesh.connectivity.dtype, np.integer):
        raise ValueError(
            "Mesh connectivity must contain integer node IDs."
        )

    # Reject duplicate node IDs.
    if len(np.unique(mesh.node_ids)) != node_count:
        raise ValueError(
            "Mesh contains duplicate node IDs."
        )

    # Reject duplicate element IDs.
    if len(np.unique(mesh.element_ids)) != element_count:
        raise ValueError(
            "Mesh contains duplicate element IDs."
        )

    # Check whether all referenced nodes exist.
    referenced_nodes = np.unique(mesh.connectivity)

    missing_nodes = np.setdiff1d(
        referenced_nodes,
        mesh.node_ids,
    )

    if missing_nodes.size > 0:
        raise ValueError(
            "Element connectivity references undefined node IDs: "
            f"{missing_nodes[:10].tolist()}"
        )
def _validate_tetrahedron_geometry(mesh: TetraMesh) -> None:
    """Validate tetrahedral geometry before MAPDL export."""

    coordinates = get_tetrahedron_coordinates(mesh)

    signed_volumes = calculate_signed_tetrahedron_volumes(
        coordinates
    )

    if not np.all(np.isfinite(signed_volumes)):
        raise ValueError(
            "Mesh contains non-finite signed volumes."
        )

    invalid_mask = signed_volumes <= 0.0

    if np.any(invalid_mask):
        invalid_element_ids = mesh.element_ids[invalid_mask]

        raise ValueError(
            "Mesh contains non-positive signed volumes. "
            f"Invalid element count: {len(invalid_element_ids)}. "
            f"Example element IDs: "
            f"{invalid_element_ids[:10].tolist()}"
        )
def write_mapdl_tetra_mesh(
    mesh: TetraMesh,
    output_path: Path,
    job_name: str,
) -> Path:
    """Export a tetrahedral mesh to an ANSYS MAPDL input file."""

    _validate_mesh_for_export(mesh)
    _validate_tetrahedron_geometry(mesh)

    output_path = Path(output_path)

    with output_path.open(
        "w",
        encoding="utf-8",
        newline="\n",
    ) as file:

        # Initialize the MAPDL model.
        file.write("/CLEAR,START\n")
        file.write(f"/FILNAME,{job_name}\n")
        file.write("/PREP7\n")

        # Define the tetrahedral element type.
        file.write("ET,1,SOLID285\n")
        file.write("KEYOPT,1,1,1\n")
        file.write("TYPE,1\n")
        file.write("MAT,1\n")

        # Write node IDs and physical coordinates.
        for node_id, coordinates in zip(
            mesh.node_ids,
            mesh.coordinates_mm,
            strict=True,
        ):
            x, y, z = coordinates

            file.write(
                f"N,{int(node_id)},"
                f"{x:.12g},{y:.12g},{z:.12g}\n"
            )

        # Write tetrahedral element connectivity.
        for element_id, connectivity in zip(
            mesh.element_ids,
            mesh.connectivity,
            strict=True,
        ):
            n1, n2, n3, n4 = connectivity

            file.write(
                f"EN,{int(element_id)},"
                f"{int(n1)},{int(n2)},"
                f"{int(n3)},{int(n4)}\n"
            )

        file.write("FINISH\n")

    return output_path
