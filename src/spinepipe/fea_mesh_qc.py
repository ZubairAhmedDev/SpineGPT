from __future__ import annotations

from pathlib import Path
from typing import Any

import csv
import json

import gmsh
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import trimesh


def _set_axes_equal(
    ax,
    bounds: np.ndarray,
) -> None:
    """
    Give X, Y, Z equal physical scale.
    """

    minimum = bounds[0]
    maximum = bounds[1]

    center = (
        minimum + maximum
    ) / 2.0

    radius = float(
        np.max(
            maximum - minimum
        )
        / 2.0
    )

    ax.set_xlim(
        center[0] - radius,
        center[0] + radius,
    )

    ax.set_ylim(
        center[1] - radius,
        center[1] + radius,
    )

    ax.set_zlim(
        center[2] - radius,
        center[2] + radius,
    )


def analyze_tetra_mesh(
    mesh_path: Path | str,
    *,
    poor_quality_threshold: float = 0.10,
) -> dict[str, Any]:
    """
    Analyze tetrahedral minSICN quality and locate
    low-quality tetrahedra.
    """

    mesh_path = Path(
        mesh_path
    )

    if not mesh_path.exists():
        raise FileNotFoundError(
            f"Missing mesh: {mesh_path}"
        )

    gmsh.initialize()

    try:
        gmsh.option.setNumber(
            "General.Terminal",
            0,
        )

        gmsh.open(
            str(mesh_path)
        )

        #
        # Node coordinates
        #
        node_tags, node_coords, _ = (
            gmsh.model.mesh.getNodes()
        )

        node_tags = np.asarray(
            node_tags,
            dtype=np.int64,
        )

        node_coords = np.asarray(
            node_coords,
            dtype=np.float64,
        ).reshape(-1, 3)

        node_index = {
            int(tag): index
            for index, tag
            in enumerate(node_tags)
        }

        #
        # All 3-D elements
        #
        element_types, element_tags, node_tags_by_type = (
            gmsh.model.mesh.getElements(
                3,
                -1,
            )
        )

        all_qualities = []
        poor_elements = []
        tetra_count = 0

        for (
            element_type,
            tags,
            connectivity,
        ) in zip(
            element_types,
            element_tags,
            node_tags_by_type,
        ):
            (
                element_name,
                dimension,
                order,
                nodes_per_element,
                _,
                primary_nodes,
            ) = gmsh.model.mesh.getElementProperties(
                int(element_type)
            )

            if "tetrahedron" not in element_name.lower():
                continue

            tags = np.asarray(
                tags,
                dtype=np.int64,
            )

            connectivity = np.asarray(
                connectivity,
                dtype=np.int64,
            ).reshape(
                -1,
                int(nodes_per_element),
            )

            qualities = np.asarray(
                gmsh.model.mesh.getElementQualities(
                    tags.astype(
                        np.uint64
                    ),
                    "minSICN",
                ),
                dtype=np.float64,
            )

            tetra_count += int(
                len(tags)
            )

            all_qualities.append(
                qualities
            )

            poor_mask = (
                qualities
                < poor_quality_threshold
            )

            poor_indices = np.where(
                poor_mask
            )[0]

            for index in poor_indices:
                #
                # For first-order tetrahedra this is
                # exactly four nodes. For higher-order
                # elements, use only the primary nodes.
                #
                primary_connectivity = connectivity[
                    index,
                    :int(primary_nodes),
                ]

                coordinates = np.asarray(
                    [
                        node_coords[
                            node_index[
                                int(node_tag)
                            ]
                        ]
                        for node_tag
                        in primary_connectivity
                    ],
                    dtype=np.float64,
                )

                centroid = np.mean(
                    coordinates,
                    axis=0,
                )

                poor_elements.append(
                    {
                        "element_tag": int(
                            tags[index]
                        ),
                        "quality_minSICN": float(
                            qualities[index]
                        ),
                        "centroid_x_mm": float(
                            centroid[0]
                        ),
                        "centroid_y_mm": float(
                            centroid[1]
                        ),
                        "centroid_z_mm": float(
                            centroid[2]
                        ),
                    }
                )

        if not all_qualities:
            raise RuntimeError(
                "No tetrahedral elements found."
            )

        quality = np.concatenate(
            all_qualities
        )

        poor_elements.sort(
            key=lambda item: (
                item[
                    "quality_minSICN"
                ]
            )
        )

        poor_count = len(
            poor_elements
        )

        return {
            "mesh_path": str(
                mesh_path.resolve()
            ),
            "tetrahedron_count": (
                tetra_count
            ),
            "poor_quality_threshold": (
                poor_quality_threshold
            ),
            "poor_element_count": (
                poor_count
            ),
            "poor_element_fraction": float(
                poor_count / tetra_count
            ),
            "quality_summary": {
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
                "nonpositive_count": int(
                    np.count_nonzero(
                        quality <= 0.0
                    )
                ),
            },
            "poor_elements": (
                poor_elements
            ),
            "_quality_array": (
                quality
            ),
        }

    finally:
        gmsh.finalize()


def save_quality_histogram(
    quality: np.ndarray,
    output_path: Path | str,
    *,
    poor_quality_threshold: float,
) -> Path:
    """
    Save tetrahedral minSICN distribution.
    """

    output_path = Path(
        output_path
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig = plt.figure(
        figsize=(10, 6)
    )

    ax = fig.add_subplot(111)

    ax.hist(
        quality,
        bins=50,
        range=(0.0, 1.0),
    )

    ax.axvline(
        poor_quality_threshold,
        linestyle="--",
        linewidth=1.5,
        label=(
            f"Diagnostic threshold "
            f"{poor_quality_threshold:.2f}"
        ),
    )

    ax.set_xlabel(
        "Tetrahedral minSICN quality"
    )

    ax.set_ylabel(
        "Element count"
    )

    ax.set_title(
        "L3 Tetrahedral Mesh Quality Distribution"
    )

    ax.grid(
        alpha=0.2
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=170,
        bbox_inches="tight",
    )

    plt.close(fig)

    return output_path.resolve()


def save_poor_element_locations(
    stl_path: Path | str,
    poor_elements: list[dict[str, Any]],
    output_path: Path | str,
    *,
    render_stride: int = 20,
    group_by: str | None = None,
) -> Path:
    """
    Visualize low-quality tetrahedron centroids on the original
    vertebral surface, optionally grouping by a record field.
    """

    stl_path = Path(stl_path)
    output_path = Path(output_path)

    mesh = trimesh.load_mesh(
        stl_path,
        process=False,
    )

    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError("Expected an STL triangle mesh.")

    if render_stride < 1:
        raise ValueError("render_stride must be at least 1.")

    # Organize records before creating the figure.
    groups: dict[str, list[dict[str, Any]]] = {}

    if poor_elements:
        if group_by is None:
            groups["minSICN below threshold"] = poor_elements
        else:
            for item in poor_elements:
                if group_by not in item:
                    raise ValueError(
                        f"Missing grouping field: {group_by}"
                    )

                label = str(item[group_by])
                groups.setdefault(label, []).append(item)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig = plt.figure(figsize=(10, 10))

    try:
        ax = fig.add_subplot(
            111,
            projection="3d",
        )

        faces = mesh.faces[::render_stride]
        triangles = mesh.vertices[faces]

        collection = Poly3DCollection(
            triangles,
            alpha=0.15,
            linewidths=0.05,
        )

        ax.add_collection3d(collection)

        # Plot each group using its own legend entry.
        for label, elements in groups.items():
            points = np.asarray(
                [
                    [
                        item["centroid_x_mm"],
                        item["centroid_y_mm"],
                        item["centroid_z_mm"],
                    ]
                    for item in elements
                ],
                dtype=np.float64,
            )

            ax.scatter(
                points[:, 0],
                points[:, 1],
                points[:, 2],
                s=12,
                depthshade=False,
                label=label,
            )

        if groups:
            ax.legend()

        _set_axes_equal(
            ax,
            mesh.bounds,
        )

        ax.set_xlabel("Physical X (mm)")
        ax.set_ylabel("Physical Y (mm)")
        ax.set_zlabel("Physical Z (mm)")
        ax.set_title("L3 Low-Quality Tetrahedra Locations")

        ax.view_init(
            elev=15,
            azim=-70,
        )

        fig.tight_layout()
        fig.savefig(
            output_path,
            dpi=180,
            bbox_inches="tight",
        )

    finally:
        plt.close(fig)

    return output_path.resolve()


def save_qc_report(
    report: dict[str, Any],
    output_dir: Path | str,
) -> tuple[Path, Path]:
    """
    Save JSON summary and CSV of poor tetrahedra.
    """

    output_dir = Path(
        output_dir
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    json_path = (
        output_dir
        / "L3_tetra_qc.json"
    )

    csv_path = (
        output_dir
        / "L3_poor_tetrahedra.csv"
    )

    serializable = {
        key: value
        for key, value
        in report.items()
        if not key.startswith("_")
    }

    with json_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            serializable,
            file,
            indent=2,
        )

    fieldnames = [
        "element_tag",
        "quality_minSICN",
        "centroid_x_mm",
        "centroid_y_mm",
        "centroid_z_mm",
    ]

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        writer.writerows(
            report[
                "poor_elements"
            ]
        )

    return (
        json_path.resolve(),
        csv_path.resolve(),
    )