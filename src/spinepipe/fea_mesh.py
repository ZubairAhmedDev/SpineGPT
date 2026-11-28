from __future__ import annotations

from pathlib import Path
from typing import Any

import gmsh
import numpy as np


def tetrahedralize_stl(
    stl_path: Path | str,
    output_mesh_path: Path | str,
    *,
    model_name: str,
) -> dict[str, Any]:
    """
    Tetrahedralize a closed STL vertebral surface.

    Workflow:
        STL surface mesh
        -> create mesh topology
        -> create closed surface loop
        -> create volume
        -> generate first-order tetrahedra

    The original STL file is not modified.
    """

    stl_path = Path(stl_path)
    output_mesh_path = Path(output_mesh_path)

    if not stl_path.exists():
        raise FileNotFoundError(
            f"Missing STL: {stl_path}"
        )

    output_mesh_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    gmsh.initialize()

    try:
        gmsh.option.setNumber(
            "General.Terminal",
            1,
        )

        gmsh.model.add(
            model_name
        )

        print(
            f"  Importing STL: {stl_path.name}"
        )

        gmsh.merge(
            str(stl_path)
        )

        #
        # The STL contains mesh data but no true
        # boundary representation.
        #
        print(
            "  Creating topology from STL..."
        )

        gmsh.model.mesh.createTopology(
            True,
            True,
        )

        surfaces = gmsh.model.getEntities(
            dim=2
        )

        if not surfaces:
            raise RuntimeError(
                "No topological surfaces found."
            )

        surface_tags = [
            tag
            for _, tag in surfaces
        ]

        print(
            f"  Topological surfaces: "
            f"{len(surface_tags)}"
        )

        #
        # Define one closed volume using those surfaces.
        #
        surface_loop = (
            gmsh.model.geo.addSurfaceLoop(
                surface_tags
            )
        )

        volume_tag = (
            gmsh.model.geo.addVolume(
                [surface_loop]
            )
        )

        gmsh.model.geo.synchronize()

        print(
            f"  Created volume tag: {volume_tag}"
        )

        print(
            "  Volumes before meshing: "
            f"{gmsh.model.getEntities(3)}"
        )

        #
        # First-order tetrahedra.
        #
        gmsh.option.setNumber(
            "Mesh.ElementOrder",
            1,
        )

        print(
            "  Generating tetrahedral mesh..."
        )

        gmsh.model.mesh.generate(
            3
        )

        #
        # Query ALL 3-D elements.
        #
        # This avoids making assumptions about how
        # Gmsh classified the generated tetrahedra.
        #
        element_types, element_tags, _ = (
            gmsh.model.mesh.getElements(
                3,
                -1,
            )
        )

        tetra_element_tags: list[int] = []
        element_type_summary = {}

        for element_type, tags in zip(
            element_types,
            element_tags,
        ):
            (
                element_name,
                dimension,
                order,
                number_of_nodes,
                _,
                number_of_primary_nodes,
            ) = gmsh.model.mesh.getElementProperties(
                int(element_type)
            )

            count = int(
                len(tags)
            )

            element_type_summary[
                element_name
            ] = {
                "count": count,
                "dimension": int(
                    dimension
                ),
                "order": int(
                    order
                ),
                "nodes_per_element": int(
                    number_of_nodes
                ),
                "primary_nodes": int(
                    number_of_primary_nodes
                ),
            }

            if "tetrahedron" in element_name.lower():
                tetra_element_tags.extend(
                    int(tag)
                    for tag in tags
                )

        if not tetra_element_tags:
            raise RuntimeError(
                "No tetrahedral elements were found "
                "after 3-D mesh generation."
            )

        tetra_count = len(
            tetra_element_tags
        )

        #
        # Count mesh nodes.
        #
        node_tags, _, _ = (
            gmsh.model.mesh.getNodes()
        )

        node_count = int(
            len(node_tags)
        )

        tetra_tags_array = np.asarray(
            tetra_element_tags,
            dtype=np.uint64,
        )

        #
        # Gmsh minSICN:
        # signed inverted condition-number quality.
        #
        quality = np.asarray(
            gmsh.model.mesh.getElementQualities(
                tetra_tags_array,
                "minSICN",
            ),
            dtype=np.float64,
        )

        #
        # Physical volume of every tetrahedron.
        #
        tetra_volumes = np.asarray(
            gmsh.model.mesh.getElementQualities(
                tetra_tags_array,
                "volume",
            ),
            dtype=np.float64,
        )

        total_volume_mm3 = float(
            np.sum(tetra_volumes)
        )

        nonpositive_count = int(
            np.count_nonzero(
                quality <= 0.0
            )
        )

        quality_summary = {
            "minimum": float(
                np.min(quality)
            ),
            "percentile_01": float(
                np.percentile(
                    quality,
                    1,
                )
            ),
            "percentile_05": float(
                np.percentile(
                    quality,
                    5,
                )
            ),
            "median": float(
                np.median(quality)
            ),
            "mean": float(
                np.mean(quality)
            ),
            "maximum": float(
                np.max(quality)
            ),
            "nonpositive_count": (
                nonpositive_count
            ),
            "nonpositive_fraction": float(
                nonpositive_count
                / tetra_count
            ),
        }

        gmsh.write(
            str(output_mesh_path)
        )

        return {
            "model_name": model_name,
            "meshing_route": (
                "stl_topology_to_volume"
            ),
            "source_stl": str(
                stl_path.resolve()
            ),
            "mesh_file": str(
                output_mesh_path.resolve()
            ),
            "topological_surface_count": int(
                len(surface_tags)
            ),
            "created_volume_tag": int(
                volume_tag
            ),
            "model_volumes": [
                [int(dim), int(tag)]
                for dim, tag
                in gmsh.model.getEntities(3)
            ],
            "node_count": node_count,
            "tetrahedron_count": (
                tetra_count
            ),
            "element_types": (
                element_type_summary
            ),
            "tetrahedral_volume_mm3": (
                total_volume_mm3
            ),
            "tetrahedral_volume_ml": (
                total_volume_mm3 / 1000.0
            ),
            "quality_minSICN": (
                quality_summary
            ),
        }

    finally:
        gmsh.finalize()