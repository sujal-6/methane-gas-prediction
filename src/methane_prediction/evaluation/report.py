"""JSON report writer."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


def generate_report(
    metrics: dict[str, float],
    model_name: str,
    output_dir: str | Path = "reports",
) -> Path:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "model": model_name,
        "metrics": metrics,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    path = out_dir / f"{model_name}_report.json"
    path.write_text(json.dumps(report, indent=4), encoding="utf-8")
    return path
