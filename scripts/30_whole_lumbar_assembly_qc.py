from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import trimesh

from mpl_toolkits.mplot3d.art3d import Poly3DCollection


PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT / "src"),
)


CASE_NAME = "verse820_CT-iso"

VERTEBRA_LEVELS = [
    "L1",
    "L2",
    "L3",
    "L4",
    "L5",
]

DISC_LEVELS = [
    "L1-L2",
    "L2-L3",
    "L3-L4",
    "L4-L5",
]


VERTEBRA_SURFACE_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "surfaces"
    / CASE_NAME
)

DISC_SURFACE_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "disc_surfaces"
    / CASE_NAME
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "whole_assembly_qc"
    / CASE_NAME
)


#
# We only reduce triangles for DISPLAY.
# Original STL files are never modified.
#
MAX_DISPLAY_FACES = 12000


def load_mesh(
    path: Path,
) -> trimesh.Trimesh:

    if not path.exists():
        raise FileNotFoundError(
            f"Missing surface: {path}"
        )

    mesh = trimesh.load(
        path,
        process=False,
    )

    if not isinstance(
        mesh,
        trimesh.Trimesh,
    ):
        raise TypeError(
            f"Expected Trimesh: {path}"
        )

    return mesh


def display_triangles(
    mesh: trimesh.Trimesh,
) -> np.ndarray:
    """
    Return triangles for plotting.

    If the mesh has many faces, use a deterministic
    subset only for visualization. The actual mesh
    remains unchanged.
    """

    faces = mesh.faces

    if len(faces) > MAX_DISPLAY_FACES:

        step = int(
            np.ceil(
                len(faces)
                / MAX_DISPLAY_FACES
            )
        )

        faces = faces[
            ::step
        ]

    return mesh.vertices[
        faces
    ]


def set_equal_3d_axes(
    ax,
    all_vertices: np.ndarray,
) -> None:

    minimum = np.min(
        all_vertices,
        axis=0,
    )

    maximum = np.max(
        all_vertices,
        axis=0,
    )

    center = (
        minimum
        + maximum
    ) / 2.0

    span = (
        maximum
        - minimum
    )

    radius = (
        np.max(span)
        / 2.0
    )

    #
    # Give a small amount of padding.
    #
    radius *= 1.08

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

    try:
        ax.set_box_aspect(
            (1, 1, 1)
        )
    except AttributeError:
        pass


def add_mesh(
    ax,
    mesh: trimesh.Trimesh,
    *,
    face_color: str,
    alpha: float,
) -> None:

    triangles = display_triangles(
        mesh
    )

    collection = Poly3DCollection(
        triangles,
        alpha=alpha,
        linewidths=0.05,
    )

    collection.set_facecolor(
        face_color
    )

    collection.set_edgecolor(
        face_color
    )

    ax.add_collection3d(
        collection
    )


def main() -> None:

    print()
    print(
        "Stage 30 - Whole lumbar assembly QC"
    )
    print(
        "----------------------------------------"
    )

    vertebra_meshes = {}
    disc_meshes = {}

    all_vertices = []

    print()
    print(
        "Loading vertebral surfaces..."
    )

    for level in VERTEBRA_LEVELS:

        path = (
            VERTEBRA_SURFACE_DIR
            / f"{level}.stl"
        )

        mesh = load_mesh(
            path
        )

        vertebra_meshes[
            level
        ] = mesh

        all_vertices.append(
            mesh.vertices
        )

        print(
            f"  {level}: "
            f"{len(mesh.vertices)} vertices, "
            f"{len(mesh.faces)} faces"
        )

    print()
    print(
        "Loading disc surfaces..."
    )

    for level in DISC_LEVELS:

        path = (
            DISC_SURFACE_DIR
            / f"{level}_disc.stl"
        )

        mesh = load_mesh(
            path
        )

        disc_meshes[
            level
        ] = mesh

        all_vertices.append(
            mesh.vertices
        )

        print(
            f"  {level}: "
            f"{len(mesh.vertices)} vertices, "
            f"{len(mesh.faces)} faces"
        )

    all_vertices_array = np.vstack(
        all_vertices
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig = plt.figure(
        figsize=(16, 7)
    )

    views = [
        (
            "Coronal-like view",
            0,
            -90,
        ),
        (
            "Sagittal-like view",
            0,
            0,
        ),
        (
            "Oblique 3D view",
            18,
            -55,
        ),
    ]

    for index, (
        title,
        elevation,
        azimuth,
    ) in enumerate(
        views,
        start=1,
    ):

        ax = fig.add_subplot(
            1,
            3,
            index,
            projection="3d",
        )

        #
        # Vertebrae
        #
        for level in VERTEBRA_LEVELS:

            add_mesh(
                ax,
                vertebra_meshes[
                    level
                ],
                face_color="lightgray",
                alpha=0.88,
            )

        #
        # Discs
        #
        for level in DISC_LEVELS:

            add_mesh(
                ax,
                disc_meshes[
                    level
                ],
                face_color="crimson",
                alpha=0.88,
            )

        set_equal_3d_axes(
            ax,
            all_vertices_array,
        )

        ax.view_init(
            elev=elevation,
            azim=azimuth,
        )

        ax.set_title(
            title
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

    fig.suptitle(
        "L1-L5 Lumbar Spine Assembly QC\n"
        "Gray = vertebrae | Red = intervertebral discs",
        fontsize=14,
    )

    fig.tight_layout()

    output_path = (
        OUTPUT_DIR
        / "L1_L5_whole_assembly_qc.png"
    )

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(
        fig
    )

    print()
    print(
        "========================================"
    )

    print(
        "Whole assembly QC image created"
    )

    print(
        "========================================"
    )

    print(
        "Components: 9"
    )

    print(
        "  Vertebrae: 5"
    )

    print(
        "  Discs: 4"
    )

    print()

    print(
        f"Saved: {output_path}"
    )


if __name__ == "__main__":
    main()