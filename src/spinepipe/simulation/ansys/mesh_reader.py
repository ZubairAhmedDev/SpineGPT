from dataclasses import dataclass
from pathlib import Path

import gmsh
import numpy as np


@dataclass(frozen=True)
class TetraMesh:
    """A first-order tetrahedral finite-element mesh."""

    node_ids: np.ndarray
    coordinates_mm: np.ndarray
    element_ids: np.ndarray
    connectivity: np.ndarray


def read_gmsh_tetra_mesh(mesh_path: Path) -> TetraMesh:
    """
    Read a Gmsh mesh and extract its 3D linear tetrahedral elements.

    Parameters
    ----------
    mesh_path:
        Path to a Gmsh .msh file.

    Returns
    -------
    TetraMesh
        Node IDs, coordinates, tetrahedral element IDs, and connectivity.

    Raises
    ------
    FileNotFoundError
        If the mesh file does not exist.
    ValueError
        If an unsupported 3D element type is found.
    """
    mesh_path = Path(mesh_path)

    if not mesh_path.is_file():
        raise FileNotFoundError(f"Mesh file not found: {mesh_path}")

    gmsh.initialize()

    try:
        gmsh.open(str(mesh_path))

        node_ids, node_coordinates, _ = gmsh.model.mesh.getNodes()

        node_ids = np.asarray(node_ids, dtype=np.int64)

        coordinates = np.asarray(
            node_coordinates,
            dtype=np.float64,
        ).reshape(-1, 3)

        element_types, element_tags, element_nodes = (
            gmsh.model.mesh.getElements(dim=3)
        )

        tetra_element_ids = []
        tetra_connectivity = []

        for element_type, tags, nodes in zip(
            element_types,
            element_tags,
            element_nodes,
        ):
            (
                element_name,
                dimension,
                order,
                nodes_per_element,
                _,
                primary_nodes,
            ) = gmsh.model.mesh.getElementProperties(element_type)

            if (
                dimension != 3
                or order != 1
                or nodes_per_element != 4
                or primary_nodes != 4
            ):
                raise ValueError(
                    "Unsupported 3D element type: "
                    f"{element_name} "
                    f"(type={element_type}, "
                    f"order={order}, "
                    f"nodes={nodes_per_element})"
                )

            tetra_element_ids.append(
                np.asarray(tags, dtype=np.int64)
            )

            tetra_connectivity.append(
                np.asarray(nodes, dtype=np.int64).reshape(-1, 4)
            )

        if not tetra_element_ids:
            raise ValueError("No 3D tetrahedral elements were found.")

        element_ids = np.concatenate(tetra_element_ids)
        connectivity = np.vstack(tetra_connectivity)

        return TetraMesh(
            node_ids=node_ids,
            coordinates_mm=coordinates,
            element_ids=element_ids,
            connectivity=connectivity,
        )

    finally:
        gmsh.finalize()