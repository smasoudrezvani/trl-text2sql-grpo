"""Smoke-test data for GPU step 1: GRPO rows from 3 small train databases, and those databases.

The smoke test then needs no 8.9 GB train.zip download on the paid machine.
Writes data/datasets/smoke_grpo.jsonl and extracts the 3 databases to data/dbs/train/.

Usage:
    uv run python scripts/make_smoke_data.py
    uv run python scripts/hf_sync.py push-smoke
"""

from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path

from text2sql_grpo.datasets import DATASETS, read_rows, write_rows

ROOT = Path(__file__).resolve().parents[1]
SMOKE_DBS = ("music_tracker", "mental_health_survey", "restaurant")  # 34 MB, 71 GRPO questions

logger = logging.getLogger("make_smoke_data")


def main() -> None:
    """Write the smoke dataset and extract its databases."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    rows = [r for r in read_rows(DATASETS / "grpo.jsonl") if r["db_id"] in SMOKE_DBS]
    n = write_rows(DATASETS / "smoke_grpo.jsonl", rows)
    logger.info("smoke_grpo.jsonl: %d rows from %s", n, ", ".join(SMOKE_DBS))
    subprocess.run(
        [sys.executable, "scripts/extract_dbs.py", "--dbs", *SMOKE_DBS], cwd=ROOT, check=True
    )


if __name__ == "__main__":
    main()
