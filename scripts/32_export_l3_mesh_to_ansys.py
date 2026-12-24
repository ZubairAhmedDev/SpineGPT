import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


from spinepipe.simulation.ansys.mesh_reader import (
    read_gmsh_tetra_mesh,
)
from spinepipe.simulation.ansys.mesh_writer import (
    write_mapdl_tetra_mesh,
)


CASE_ID = "verse820_CT-iso"
LEVEL = "L3"

EXPECTED_NODE_COUNT = 68_695
EXPECTED_TETRA_COUNT = 306_154


def main() -> None:
    """Export the L3 tetrahedral mesh to ANSYS MAPDL."""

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

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = output_dir / f"{LEVEL}_mesh.inp"

    # Read the original Gmsh mesh.
    mesh = read_gmsh_tetra_mesh(mesh_path)

    node_count = len(mesh.node_ids)
    tetra_count = len(mesh.element_ids)

    # Confirm that we are exporting the expected mesh.
    if node_count != EXPECTED_NODE_COUNT:
        raise ValueError(
            f"Unexpected node count: {node_count}"
        )

    if tetra_count != EXPECTED_TETRA_COUNT:
        raise ValueError(
            f"Unexpected tetrahedron count: {tetra_count}"
        )

    # Validate and export using our existing writer.
    exported_path = write_mapdl_tetra_mesh(
        mesh=mesh,
        output_path=output_path,
        job_name=f"{LEVEL}_mesh",
    )

    # Report the generated file size in MiB.
    file_size_mib = exported_path.stat().st_size / (1024 ** 2)

    print("Stage 32 - L3 ANSYS mesh export")
    print("-" * 40)
    print(f"Case: {CASE_ID}")
    print(f"Level: {LEVEL}")
    print(f"Nodes: {node_count:,}")
    print(f"Tetrahedra: {tetra_count:,}")
    print("Element type: SOLID285")
    print(f"File size: {file_size_mib:.2f} MiB")
    print(f"Exported: {exported_path}")


if __name__ == "__main__":
    main()