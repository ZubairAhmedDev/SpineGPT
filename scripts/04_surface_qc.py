from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT / "src"),
)


from spinepipe.surface_qc import (
    save_lumbar_surface_qc,
)


CASE_NAME = "verse820_CT-iso"

SURFACE_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "surfaces"
    / CASE_NAME
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "surface_qc"
    / CASE_NAME
)


def main() -> None:
    mesh_paths = {
        level: (
            SURFACE_DIR
            / f"{level}.stl"
        )
        for level in [
            "L1",
            "L2",
            "L3",
            "L4",
            "L5",
        ]
    }

    print(
        "Loading L1-L5 surfaces..."
    )

    result = save_lumbar_surface_qc(
        mesh_paths,
        OUTPUT_DIR
        / "lumbar_surface_qc.png",
    )

    print()
    print(
        "3D surface QC complete."
    )

    print(
        f"Output: {result}"
    )


if __name__ == "__main__":
    main()