import numpy as np


def get_boundary_faces(
    connectivity: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Identify boundary triangular faces of a tetrahedral mesh.

    Returns
    -------
    boundary_faces:
        Sorted node IDs with shape (B, 3).

    owner_rows:
        Row indices of the tetrahedra owning those faces,
        with shape (B,).
    """

    connectivity = np.asarray(connectivity)

    # Validate connectivity dimensions.
    if connectivity.ndim != 2 or connectivity.shape[1] != 4:
        raise ValueError(
            "Tetrahedral connectivity must have shape (N, 4)."
        )

    # Validate node identifiers.
    if not np.issubdtype(connectivity.dtype, np.integer):
        raise ValueError(
            "Connectivity must contain integer node IDs."
        )

    if np.any(connectivity <= 0):
        raise ValueError(
            "Node IDs must be positive."
        )

    if len(connectivity) == 0:
        raise ValueError(
            "Connectivity must contain tetrahedra."
        )

    # Sort node IDs within each tetrahedron.
    sorted_tetrahedra = np.sort(
        connectivity,
        axis=1,
    )

    # Reject repeated nodes within an element.
    if np.any(np.diff(sorted_tetrahedra, axis=1) == 0):
        raise ValueError(
            "Tetrahedra contain repeated node IDs."
        )

    # Reject duplicate tetrahedra.
    if len(np.unique(sorted_tetrahedra, axis=0)) != len(connectivity):
        raise ValueError(
            "Mesh contains duplicate tetrahedra."
        )

    # Define the four triangular faces of a tetrahedron.
    face_pattern = np.array(
        [
            [0, 1, 2],
            [0, 1, 3],
            [0, 2, 3],
            [1, 2, 3],
        ],
        dtype=np.intp,
    )

    # Extract all triangular faces.
    faces = sorted_tetrahedra[:, face_pattern]

    # Convert from (N, 4, 3) to (N * 4, 3).
    faces = faces.reshape(-1, 3)

    # Identify unique faces and count their occurrences.
    unique_faces, first_indices, counts = np.unique(
        faces,
        axis=0,
        return_index=True,
        return_counts=True,
    )

    # Reject faces shared by more than two tetrahedra.
    if np.any(counts > 2):
        raise ValueError(
            "Mesh contains non-manifold faces."
        )

    # Boundary faces occur exactly once.
    boundary_mask = counts == 1

    boundary_faces = unique_faces[boundary_mask]

    # Recover the owning tetrahedron row indices.
    owner_rows = first_indices[boundary_mask] // 4

    return boundary_faces, owner_rows