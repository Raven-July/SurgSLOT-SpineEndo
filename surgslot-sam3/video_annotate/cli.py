from __future__ import annotations

import json

from .config import parse_args
from .pipeline import run_pipeline


def main(argv: list[str] | None = None) -> None:
    config = parse_args(argv)
    print(f"Output: {config.version_root}", flush=True)
    report = run_pipeline(config)
    print(
        json.dumps(
            {
                "status": report["status"],
                "frames": report["frames"],
                "elapsed_seconds": report["elapsed_seconds"],
                "output": str(config.version_root),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
