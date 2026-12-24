import numpy as np
import pytest

from spinepipe.simulation.ansys.mesh_topology import (
    get_boundary_faces,
)


def test_single_tetrahedron_has_four_boundary_faces():
    """All faces of an isolated tetrahedron are external."""

    connectivity = np.array(
        [[1, 2, 3, 4]],
        dtype=np.int64,
    )

    faces, owners = get_boundary_faces(connectivity)

    assert faces.shape == (4, 3)

    expected = {
        (1, 2, 3),
        (1, 2, 4),
        (1, 3, 4),
        (2, 3, 4),
    }

    assert set(map(tuple, faces)) == expected

    assert np.array_equal(
        owners,
        np.zeros(4, dtype=np.intp),
    )


def test_shared_face_is_excluded_from_boundary():
    """Two tetrahedra sharing one face have six external faces."""

    connectivity = np.array(
        [
            [1, 2, 3, 4],
            [4, 2, 3, 5],
        ],
        dtype=np.int64,
    )

    faces, owners = get_boundary_faces(connectivity)

    assert faces.shape == (6, 3)

    expected = {
        (1, 2, 3): 0,
        (1, 2, 4): 0,
        (1, 3, 4): 0,
        (2, 3, 5): 1,
        (2, 4, 5): 1,
        (3, 4, 5): 1,
    }

    actual = {
        tuple(face): int(owner)
        for face, owner in zip(
            faces,
            owners,
            strict=True,
        )
    }

    assert actual == expected


def test_rejects_nonmanifold_face():
    """Reject a face shared by more than two tetrahedra."""

    connectivity = np.array(
        [
            [1, 2, 3, 4],
            [1, 2, 3, 5],
            [1, 2, 3, 6],
        ],
        dtype=np.int64,
    )

    with pytest.raises(
        ValueError,
        match="non-manifold",
    ):
        get_boundary_faces(connectivity)