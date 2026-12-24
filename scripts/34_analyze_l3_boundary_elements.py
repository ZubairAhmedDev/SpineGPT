from pathlib import Path
import sys

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from spinepipe.simulation.ansys.mesh_reader import (
    read_gmsh_tetra_mesh,
)
from spinepipe.simulation.ansys.mesh_topology import (
    get_boundary_faces,
)


def main() -> None:
    case_id = "verse820_CT-iso"

    mesh_path = (
        PROJECT_ROOT
        / "outputs"
        / "fea_mesh"
        / case_id
        / "L3.msh"
    )

    warning_path = (
        PROJECT_ROOT
        / "outputs"
        / "ansys_preparation"
        / case_id
        / "L3_ansys_warning_element_ids.txt"
    )

    # Read the tetrahedral mesh.
    mesh = read_gmsh_tetra_mesh(mesh_path)

    # Extract boundary faces and their owning elements.
    boundary_faces, owner_rows = get_boundary_faces(
        mesh.connectivity
    )

    # Remove duplicate element references.
    boundary_rows = np.unique(owner_rows)

    boundary_ids = mesh.element_ids[boundary_rows]

    # Load elements flagged by ANSYS.
    warning_ids = np.unique(
        np.loadtxt(
            warning_path,
            dtype=np.int64,
            ndmin=1,
        )
    )

    # Verify all warning IDs exist in the mesh.
    missing_ids = np.setdiff1d(
        warning_ids,
        mesh.element_ids,
    )

    if missing_ids.size > 0:
        raise ValueError(
            f"Unknown warning element IDs: {missing_ids}"
        )

    # Classify flagged elements.
    flagged_boundary = np.intersect1d(
        warning_ids,
        boundary_ids,
    )

    flagged_interior = np.setdiff1d(
        warning_ids,
        boundary_ids,
    )

    # Display results.
    print("\nStage 34 - L3 Boundary Element Analysis")
    print("-" * 50)

    print(f"Total tetrahedra: {len(mesh.element_ids):,}")
    print(f"Boundary faces: {len(boundary_faces):,}")
    print(f"Boundary elements: {len(boundary_ids):,}")

    print(
        f"Interior elements: "
        f"{len(mesh.element_ids) - len(boundary_ids):,}"
    )

    print(f"\nFlagged elements: {len(warning_ids):,}")
    print(f"Flagged boundary: {len(flagged_boundary):,}")
    print(f"Flagged interior: {len(flagged_interior):,}")


if __name__ == "__main__":
    main()