from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT / "src"),
)


from spinepipe.disc_visual_qc import (
    create_disc_qc_figure,
)


CASE_NAME = "verse820_CT-iso"


BODY_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "vertebral_bodies"
    / CASE_NAME
)

DISC_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "lumbar_discs"
    / CASE_NAME
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "lumbar_disc_qc"
    / CASE_NAME
)


DISC_PAIRS = [
    ("L1", "L2"),
    ("L2", "L3"),
    ("L3", "L4"),
    ("L4", "L5"),
]


def main() -> None:
    print()
    print(
        "Stage 22 — Lumbar disc visual QC"
    )
    print(
        "----------------------------------------"
    )

    for upper, lower in DISC_PAIRS:
        level = (
            f"{upper}-{lower}"
        )

        print()
        print(
            f"Creating QC for {level}..."
        )

        output_path = (
            OUTPUT_DIR
            / f"{level}_disc_qc.png"
        )

        result = create_disc_qc_figure(
            upper_body_path=(
                BODY_DIR
                / f"{upper}_body.nii.gz"
            ),
            lower_body_path=(
                BODY_DIR
                / f"{lower}_body.nii.gz"
            ),
            disc_path=(
                DISC_DIR
                / f"{level}_disc.nii.gz"
            ),
            level_name=level,
            output_path=output_path,
        )

        print(
            f"  Saved: {result}"
        )

    print()
    print(
        "Disc visual QC complete."
    )


if __name__ == "__main__":
    main()