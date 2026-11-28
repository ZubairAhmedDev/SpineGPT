from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def save_json_report(
    report: dict[str, Any],
    output_path: Path | str,
) -> Path:
    """Save a CT inspection report as readable JSON."""

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=2,
        )

    return output_path.resolve()