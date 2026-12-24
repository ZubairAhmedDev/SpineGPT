## Project Overview

A Python-based computational research pipeline for spinal CT
image processing, density estimation, three-dimensional
reconstruction, finite-element modeling, and biomechanical analysis.

The project integrates medical image processing, computational
geometry, finite-element analysis, and high-performance computing.

## System Architecture

```mermaid
flowchart TD
    A[CT NIfTI Images] --> B[Image Preprocessing]
    B --> C[Vertebral Segmentation]
    B --> D[HU and Density Estimation]
    C --> E[3D Surface Reconstruction]
    E --> F[Tetrahedral Mesh Generation]
    F --> G[Mesh Geometry and Quality Validation]
    G --> H[ANSYS MAPDL Export]
    H --> I[HPC Mesh Import and Verification]
    I --> J[Mechanical Simulation - Planned]
    D --> K[Material Assignment - Planned]
    K --> J
    J --> L[CT and LMG Comparison - Planned]
```

## Implemented Features

### Medical Image Processing
- NIfTI image loading and inspection
- Voxel spacing and orientation analysis
- Image intensity statistics
- Hounsfield Unit to bone mineral density conversion

### Computational Geometry
- Vertebral segmentation
- STL surface reconstruction
- Tetrahedral mesh generation using Gmsh
- Vectorized signed-volume calculations
- Node ID and coordinate mapping
- Boundary face extraction
- Mesh connectivity and topology validation

### Finite-Element Integration
- Custom Python-to-ANSYS MAPDL exporter
- SOLID285 tetrahedral element representation
- Automated mesh validation before export
- SHA-256 file transfer integrity verification
- ANSYS MAPDL import using Slurm on HPC
- Cross-platform mesh quality comparison

## Verified L3 Mesh Results

| Metric | Result |
|---|---:|
| Nodes | 68,695 |
| Tetrahedral elements | 306,154 |
| Total mesh volume | 65.0504 mL |
| Positive-volume elements | 306,154 |
| Negative-volume elements | 0 |
| Zero-volume elements | 0 |
| Boundary faces | 75,400 |
| Boundary elements | 69,001 |
| Elements without boundary faces | 237,153 |
| ANSYS import errors | 0 |
| ANSYS warning messages | 203 |
| Unique elements flagged by ANSYS | 136 |
| Elements flagged by Gmsh | 30 |
| Elements flagged by both | 30 |
| Automated tests passed | 40 |

The complete L3 tetrahedral mesh was successfully imported into
ANSYS MAPDL 2025 R2 on FAU's HPC infrastructure.

All imported node and element counts matched the original mesh.
Representative element connectivity and node coordinates were
also independently verified.

Mesh import verification does not constitute mechanical or
clinical validation.

## Technology Stack

- Python
- NumPy
- SciPy
- SimpleITK
- scikit-image
- Trimesh
- Gmsh
- Matplotlib
- ANSYS MAPDL
- Linux and Slurm
- pytest
- uv

### Experimental AI Environment

- PyTorch
- MONAI
- CUDA
- Google Colab

MONAI GPU compatibility and synthetic 3D U-Net inference have
been verified. Real CT segmentation is under development.

## Installation

```bash
uv sync
```

## Testing

```bash
uv run python -m pytest -q
```

Latest verified result:

```text
40 passed, 7 warnings
```

The existing warnings relate to dependency deprecation.

## ANSYS Mesh Preparation

Run the following stages from the project root after generating
the required L3 mesh and associated input artifacts.

```bash
uv run python scripts/31_validate_l3_mesh_for_ansys.py
uv run python scripts/32_export_l3_mesh_to_ansys.py
uv run python scripts/33_visualize_l3_mesh_quality.py
uv run python scripts/34_analyze_l3_boundary_elements.py
```

Stages 33 and 34 require mesh quality information obtained
during the Gmsh and ANSYS verification workflows.

## Research Roadmap

- [x] CT image processing
- [x] HU and density conversion
- [x] Vertebral segmentation
- [x] Three-dimensional reconstruction
- [x] Tetrahedral mesh generation
- [x] Mesh geometry validation
- [x] ANSYS MAPDL mesh exporter
- [x] HPC mesh import verification
- [x] Cross-platform mesh quality analysis
- [x] Boundary and interior element analysis
- [x] MONAI GPU verification
- [ ] MONAI-based vertebral segmentation
- [ ] Segmentation accuracy evaluation
- [ ] Mesh optimization and convergence analysis
- [ ] Element-level material property assignment
- [ ] Mechanical loading and boundary conditions
- [ ] Finite-element mechanical simulation
- [ ] CT versus LMG quantitative comparison

## Research Status

Active research and development.

The current implementation establishes a verified computational
workflow from CT image processing to ANSYS finite-element mesh
import. Mechanical simulation and quantitative comparison remain
under development.