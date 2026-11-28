from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import trimesh


def set_axes_equal(ax, bounds: np.ndarray) -> None:
    """
    Give x, y, and z the same physical scale.

    This prevents the spine from looking artificially
    stretched or compressed in the 3D plot.
    """

    minimum = bounds[0]
    maximum = bounds[1]

    center = (minimum + maximum) / 2.0

    ranges = maximum - minimum
    radius = np.max(ranges) / 2.0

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


def save_lumbar_surface_qc(
    mesh_paths: dict[str, Path],
    output_path: Path,
    *,
    render_stride: int = 8,
) -> Path:
    """
    Render L1-L5 together for spatial QC.

    render_stride affects visualization only.
    Original meshes are not changed.
    """

    if not mesh_paths:
        raise ValueError(
            "No mesh paths were supplied."
        )

    meshes: dict[str, trimesh.Trimesh] = {}

    for level, path in mesh_paths.items():
        if not path.exists():
            raise FileNotFoundError(
                f"Missing mesh for {level}: {path}"
            )

        mesh = trimesh.load_mesh(
            path,
            process=False,
        )

        if not isinstance(
            mesh,
            trimesh.Trimesh,
        ):
            raise ValueError(
                f"{level}: expected a triangle mesh."
            )

        meshes[level] = mesh

    all_vertices = np.vstack(
        [
            mesh.vertices
            for mesh in meshes.values()
        ]
    )

    global_bounds = np.array(
        [
            all_vertices.min(axis=0),
            all_vertices.max(axis=0),
        ]
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig = plt.figure(
        figsize=(10, 10)
    )

    ax = fig.add_subplot(
        111,
        projection="3d",
    )

    for level, mesh in meshes.items():
        faces = mesh.faces[
            ::render_stride
        ]

        triangles = (
            mesh.vertices[faces]
        )

        collection = Poly3DCollection(
            triangles,
            alpha=0.65,
            linewidths=0.05,
        )

        ax.add_collection3d(
            collection
        )

        center = mesh.centroid

        ax.text(
            center[0],
            center[1],
            center[2],
            level,
            fontsize=10,
        )

    set_axes_equal(
        ax,
        global_bounds,
    )

    ax.set_xlabel(
        "Physical X (mm)"
    )

    ax.set_ylabel(
        "Physical Y (mm)"
    )

    ax.set_zlabel(
        "Physical Z (mm)"
    )

    ax.set_title(
        "Lumbar Spine Surface QC — L1 to L5"
    )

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

    plt.close(fig)

    return output_path.resolve()