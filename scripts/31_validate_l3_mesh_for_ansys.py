import json
import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


from spinepipe.simulation.ansys.mesh_reader import read_gmsh_tetra_mesh


CASE_ID = "verse820_CT-iso"
LEVEL = "L3"

EXPECTED_NODE_COUNT = 68695
EXPECTED_TETRA_COUNT = 306154


def main() -> None:
    """Validate the L3 tetrahedral mesh before ANSYS export."""

    mesh_path = (
        PROJECT_ROOT
        / "outputs"
        / "fea_mesh"
        / CASE_ID
        / f"{LEVEL}.msh"
    )

    output_dir = (
        PROJECT_ROOT
        / "outputs"
        / "ansys_preparation"
        / CASE_ID
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    mesh = read_gmsh_tetra_mesh(mesh_path)

    node_count = len(mesh.node_ids)
    tetra_count = len(mesh.element_ids)

    unique_node_count = len(np.unique(mesh.node_ids))
    unique_element_count = len(np.unique(mesh.element_ids))

    connectivity_nodes = np.unique(mesh.connectivity)

    missing_node_ids = np.setdiff1d(
        connectivity_nodes,
        mesh.node_ids,
    )

    validation = {
        "case_id": CASE_ID,
        "level": LEVEL,
        "source_mesh": str(mesh_path.relative_to(PROJECT_ROOT)),
        "node_count": node_count,
        "expected_node_count": EXPECTED_NODE_COUNT,
        "node_count_matches": node_count == EXPECTED_NODE_COUNT,
        "unique_node_ids": unique_node_count == node_count,
        "tetra_count": tetra_count,
        "expected_tetra_count": EXPECTED_TETRA_COUNT,
        "tetra_count_matches": tetra_count == EXPECTED_TETRA_COUNT,
        "unique_element_ids": unique_element_count == tetra_count,
        "connectivity_shape": list(mesh.connectivity.shape),
        "all_connectivity_nodes_exist": len(missing_node_ids) == 0,
        "coordinate_shape": list(mesh.coordinates_mm.shape),
        "coordinates_are_finite": bool(
            np.isfinite(mesh.coordinates_mm).all()
        ),
    }

    validation["passed"] = all(
        [
            validation["node_count_matches"],
            validation["unique_node_ids"],
            validation["tetra_count_matches"],
            validation["unique_element_ids"],
            validation["connectivity_shape"]
            == [EXPECTED_TETRA_COUNT, 4],
            validation["all_connectivity_nodes_exist"],
            validation["coordinate_shape"]
            == [EXPECTED_NODE_COUNT, 3],
            validation["coordinates_are_finite"],
        ]
    )

    output_path = (
        output_dir
        / f"{LEVEL}_mesh_validation.json"
    )

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(validation, file, indent=2)

    print(f"Case: {CASE_ID}")
    print(f"Level: {LEVEL}")
    print(f"Nodes: {node_count:,}")
    print(f"Tetrahedra: {tetra_count:,}")
    print(f"Connectivity shape: {mesh.connectivity.shape}")
    print(f"Coordinate shape: {mesh.coordinates_mm.shape}")
    print(f"Validation passed: {validation['passed']}")
    print(f"Saved: {output_path}")

    if not validation["passed"]:
        raise RuntimeError("L3 mesh validation failed.")


if __name__ == "__main__":
    main()