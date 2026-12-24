import csv
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


from spinepipe.fea_mesh_qc import (
    save_poor_element_locations,
)
from spinepipe.simulation.ansys.mesh_reader import (
    read_gmsh_tetra_mesh,
)
from spinepipe.simulation.ansys.mesh_geometry import (
    get_tetrahedron_coordinates,
)


CASE_ID = "verse820_CT-iso"
LEVEL = "L3"


def main() -> None:
    """Visualize tetrahedra flagged by Gmsh and ANSYS."""

    mesh_path = (
        PROJECT_ROOT
        / "outputs"
        / "fea_mesh"
        / CASE_ID
        / f"{LEVEL}.msh"
    )

    stl_path = (
        PROJECT_ROOT
        / "outputs"
        / "surfaces"
        / CASE_ID
        / f"{LEVEL}.stl"
    )

    gmsh_path = (
        PROJECT_ROOT
        / "outputs"
        / "fea_mesh_qc"
        / CASE_ID
        / f"{LEVEL}_poor_tetrahedra.csv"
    )

    output_dir = (
        PROJECT_ROOT
        / "outputs"
        / "ansys_preparation"
        / CASE_ID
    )

    ansys_path = (
        output_dir
        / f"{LEVEL}_ansys_warning_element_ids.txt"
    )

    # Read Gmsh-flagged element IDs.
    with gmsh_path.open(
        newline="",
        encoding="utf-8-sig",
    ) as file:
        gmsh_ids = {
            int(row["element_tag"])
            for row in csv.DictReader(file)
        }

    # Read ANSYS-flagged element IDs.
    ansys_ids = {
        int(line)
        for line in ansys_path.read_text().splitlines()
        if line.strip()
    }

    # Combine both sets of flagged elements.
    flagged_ids = gmsh_ids | ansys_ids

    if not flagged_ids:
        raise ValueError("No flagged elements found.")

    # Read the original tetrahedral mesh.
    mesh = read_gmsh_tetra_mesh(mesh_path)

    # Identify flagged elements in the mesh.
    mask = np.isin(
        mesh.element_ids,
        np.asarray(
            sorted(flagged_ids),
            dtype=np.int64,
        ),
    )

    found_ids = set(
        mesh.element_ids[mask].tolist()
    )

    missing_ids = flagged_ids - found_ids

    if missing_ids:
        raise ValueError(
            f"Missing element IDs: {sorted(missing_ids)}"
        )

    # Create a subset while preserving the node table.
    flagged_mesh = replace(
        mesh,
        element_ids=mesh.element_ids[mask],
        connectivity=mesh.connectivity[mask],
    )

    # Retrieve the four coordinates of each element.
    coordinates = get_tetrahedron_coordinates(
        flagged_mesh
    )

    # Calculate element centroids.
    centroids = coordinates.mean(axis=1)

    if not np.isfinite(centroids).all():
        raise ValueError(
            "Non-finite element centroids detected."
        )

    records = []

    # Assign each element to its quality group.
    for element_id, centroid in zip(
        flagged_mesh.element_ids,
        centroids,
        strict=True,
    ):
        element_id = int(element_id)

        if element_id in gmsh_ids and element_id in ansys_ids:
            group = "Gmsh and ANSYS"

        elif element_id in ansys_ids:
            group = "ANSYS only"

        else:
            group = "Gmsh only"

        records.append(
            {
                "element_tag": element_id,
                "quality_group": group,
                "centroid_x_mm": float(centroid[0]),
                "centroid_y_mm": float(centroid[1]),
                "centroid_z_mm": float(centroid[2]),
            }
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Save centroid records for further analysis.
    csv_path = (
        output_dir
        / f"{LEVEL}_quality_warning_centroids.csv"
    )

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "element_tag",
                "quality_group",
                "centroid_x_mm",
                "centroid_y_mm",
                "centroid_z_mm",
            ],
        )

        writer.writeheader()
        writer.writerows(records)

    # Generate the grouped spatial visualization.
    image_path = save_poor_element_locations(
        stl_path=stl_path,
        poor_elements=records,
        output_path=(
            output_dir
            / f"{LEVEL}_quality_warning_locations.png"
        ),
        render_stride=5,
        group_by="quality_group",
    )

    # Report the results.
    counts = Counter(
        record["quality_group"]
        for record in records
    )

    print("Stage 33 - L3 Spatial Mesh Quality Analysis")
    print("-" * 50)
    print(f"Total flagged elements: {len(records)}")
    print(f"Coordinate shape: {coordinates.shape}")
    print(f"Centroid shape: {centroids.shape}")

    for group, count in sorted(counts.items()):
        print(f"{group}: {count}")

    print(f"CSV: {csv_path}")
    print(f"Visualization: {image_path}")


if __name__ == "__main__":
    main()