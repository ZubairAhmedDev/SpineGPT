from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import SimpleITK as sitk
import trimesh
from skimage.measure import marching_cubes


def extract_surface_mesh(
    mask_image: sitk.Image,
    *,
    level: float = 0.5,
) -> trimesh.Trimesh:
    """
    Extract a triangle surface from a binary segmentation mask.

    The resulting vertex coordinates are converted from NumPy
    voxel coordinates into the physical coordinate system stored
    in the NIfTI image.

    Units are millimeters when the source CT spacing is in mm.
    """

    if mask_image.GetDimension() != 3:
        raise ValueError("Expected a 3D segmentation mask.")

    mask_array = sitk.GetArrayFromImage(mask_image)

    if np.count_nonzero(mask_array) == 0:
        raise ValueError("Segmentation mask is empty.")

    #
    # marching_cubes works in NumPy array order:
    #
    #   z, y, x
    #
    vertices_zyx, faces, _, _ = marching_cubes(
        mask_array.astype(np.float32),
        level=level,
    )

    #
    # Convert z,y,x → x,y,z continuous voxel indices.
    #
    vertices_xyz_index = vertices_zyx[:, ::-1]

    spacing_xyz = np.asarray(
        mask_image.GetSpacing(),
        dtype=np.float64,
    )

    origin_xyz = np.asarray(
        mask_image.GetOrigin(),
        dtype=np.float64,
    )

    direction = np.asarray(
        mask_image.GetDirection(),
        dtype=np.float64,
    ).reshape(3, 3)

    #
    # Convert continuous index coordinates into
    # the image physical coordinate system:
    #
    # physical = origin + direction @ (index * spacing)
    #
    scaled_xyz = (
        vertices_xyz_index
        * spacing_xyz
    )

    vertices_physical_xyz = (
        scaled_xyz @ direction.T
        + origin_xyz
    )

    mesh = trimesh.Trimesh(
        vertices=vertices_physical_xyz,
        faces=faces,
        process=False,
    )

    return mesh


def mesh_statistics(
    mesh: trimesh.Trimesh,
) -> dict[str, Any]:
    """Return basic QC information for a surface mesh."""

    return {
        "vertex_count": int(
            len(mesh.vertices)
        ),
        "face_count": int(
            len(mesh.faces)
        ),
        "is_watertight": bool(
            mesh.is_watertight
        ),
        "euler_number": int(
            mesh.euler_number
        ),
        "surface_area_mm2": float(
            mesh.area
        ),
        "mesh_volume_mm3": float(
            abs(mesh.volume)
        ),
        "mesh_volume_ml": float(
            abs(mesh.volume) / 1000.0
        ),
        "bounds_xyz": (
            mesh.bounds.tolist()
        ),
    }


def save_stl(
    mesh: trimesh.Trimesh,
    output_path: Path | str,
) -> Path:
    """Save mesh to STL without smoothing or decimation."""

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    mesh.export(
        output_path,
        file_type="stl",
    )

    return output_path.resolve()