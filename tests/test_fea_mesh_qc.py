from pathlib import Path

import trimesh
from mpl_toolkits.mplot3d.axes3d import Axes3D

from spinepipe.fea_mesh_qc import (
    save_poor_element_locations,
)


def test_save_poor_element_locations_supports_groups(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Verify that element groups are plotted separately."""

    # Arrange: Create a simple synthetic surface.
    surface = trimesh.creation.box()

    stl_path = tmp_path / "surface.stl"
    surface.export(stl_path)

    poor_elements = [
        {
            "element_tag": 1,
            "centroid_x_mm": 0.1,
            "centroid_y_mm": 0.1,
            "centroid_z_mm": 0.1,
            "quality_group": "Gmsh and ANSYS",
        },
        {
            "element_tag": 2,
            "centroid_x_mm": -0.1,
            "centroid_y_mm": -0.1,
            "centroid_z_mm": -0.1,
            "quality_group": "ANSYS only",
        },
    ]

    output_path = tmp_path / "grouped_locations.png"

    labels = []
    original_scatter = Axes3D.scatter

    def tracked_scatter(self, *args, **kwargs):
        labels.append(kwargs.get("label"))
        return original_scatter(self, *args, **kwargs)

    monkeypatch.setattr(
        Axes3D,
        "scatter",
        tracked_scatter,
    )

    # Act
    result = save_poor_element_locations(
        stl_path=stl_path,
        poor_elements=poor_elements,
        output_path=output_path,
        render_stride=1,
        group_by="quality_group",
    )

    # Assert
    assert result.is_file()
    assert set(labels) == {
        "Gmsh and ANSYS",
        "ANSYS only",
    }