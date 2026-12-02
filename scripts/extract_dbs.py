"""Copy the train databases a run needs out of data/raw/train_databases.zip into data/dbs/train/.

Usage:
    uv run python scripts/extract_dbs.py --splits grpo val      # all databases of these splits
    uv run python scripts/extract_dbs.py --dbs books craftbeer  # just these
Existing files of the right size are skipped.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path

from text2sql_grpo.bird import BirdTrainZip, extract_inner_zip
from text2sql_grpo.datasets import TRAIN_DBS

ROOT = Path(__file__).resolve().parents[1]
TRAIN_ZIP = ROOT / "data/raw/train.zip"
INNER_ZIP = ROOT / "data/raw/train_databases.zip"
SPLITS = ROOT / "splits"

logger = logging.getLogger("extract_dbs")


def main() -> None:
    """Extract the requested databases."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", nargs="*", default=[], help="split names (sft, grpo, val)")
    parser.add_argument("--dbs", nargs="*", default=[], help="database ids")
    args = parser.parse_args()

    wanted = set(args.dbs)
    for name in args.splits:
        doc = json.loads((SPLITS / f"{name}.json").read_text(encoding="utf-8"))
        wanted |= set(doc["questions_per_db"])
    TRAIN_DBS.mkdir(parents=True, exist_ok=True)
    if not INNER_ZIP.exists():
        logger.info("copying the inner databases zip out of train.zip (once)")
        extract_inner_zip(TRAIN_ZIP, INNER_ZIP)
    with BirdTrainZip(INNER_ZIP) as z:
        for db_id in sorted(wanted):
            info = z.sqlite_member(db_id)
            target = TRAIN_DBS / f"{db_id}.sqlite"
            if target.exists() and target.stat().st_size == info.file_size:
                continue
            with z.extracted_db(db_id, TRAIN_DBS / "_tmp") as tmp:
                shutil.move(tmp, target)
            logger.info("%s: %.0f MB", db_id, info.file_size / 1e6)
    logger.info("%d databases in %s", len(wanted), TRAIN_DBS)
    # marker for scripts/gpu/session2.sh, which waits for the databases before its val stages
    (TRAIN_DBS / ".complete").write_text("\n".join(sorted(wanted)) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
