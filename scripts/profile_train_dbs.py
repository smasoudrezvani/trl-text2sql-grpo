"""Profile BIRD train: database sizes and every gold query's result and run time.

Works ONE database at a time: copy its .sqlite out of train.zip, run all its gold queries,
delete it, go to the next. Disk never holds more than train.zip + one database.
Also copies each database's description CSVs (small; needed later for column notes).

Resumable: databases already in the output file are skipped.

Usage:
    uv run python scripts/profile_train_dbs.py
    uv run python scripts/profile_train_dbs.py --only books craftbeer
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections import defaultdict
from pathlib import Path

from text2sql_grpo.bird import BirdTrainZip, extract_inner_zip, load_questions
from text2sql_grpo.scorer import execute_sql

ROOT = Path(__file__).resolve().parents[1]
TRAIN_ZIP = ROOT / "data/raw/train.zip"
INNER_ZIP = ROOT / "data/raw/train_databases.zip"  # copied out once: fast random access
QUESTIONS = ROOT / "data/raw/bird23_train_filtered/train.jsonl"
OUT_DIR = ROOT / "data/interim"
DESC_ROOT = ROOT / "data/raw/train_databases"
WORK = ROOT / "data/work"

PROFILE_TIMEOUT_S = 30.0  # measure up to the eval limit; the 5 s training filter is applied later
MAX_ROWS = 200_000

logger = logging.getLogger("profile_train_dbs")


def main() -> None:
    """Profile all (or some) train databases."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", help="database ids to profile (default: all)")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    profile_path = OUT_DIR / "train_gold_profile.jsonl"
    sizes_path = OUT_DIR / "train_db_sizes.json"

    questions = load_questions(QUESTIONS)
    by_db: dict[str, list] = defaultdict(list)
    for q in questions:
        by_db[q.db_id].append(q)

    done: set[str] = set()
    if profile_path.exists():
        for line in profile_path.read_text(encoding="utf-8").splitlines():
            done.add(json.loads(line)["db_id"])
    sizes: dict[str, int] = (
        json.loads(sizes_path.read_text(encoding="utf-8")) if sizes_path.exists() else {}
    )

    logger.info("Copying the inner databases zip out of train.zip (once)...")
    extract_inner_zip(TRAIN_ZIP, INNER_ZIP)
    with BirdTrainZip(INNER_ZIP) as z:
        in_zip = set(z.db_ids())
        missing = sorted(set(by_db) - in_zip)
        if missing:
            logger.warning("Questions reference databases not in the zip: %s", missing)
        wanted = set(args.only) if args.only else set(by_db)
        todo = sorted((wanted & in_zip) - done)
        logger.info("%d databases to profile (%d already done)", len(todo), len(done))

        for n, db_id in enumerate(todo, 1):
            t0 = time.monotonic()
            sizes[db_id] = z.sqlite_member(db_id).file_size
            z.extract_descriptions(db_id, DESC_ROOT)
            rows_out = []
            with z.extracted_db(db_id, WORK) as db:
                for q in by_db[db_id]:
                    res = execute_sql(db, q.sql, timeout_s=PROFILE_TIMEOUT_S, max_rows=MAX_ROWS)
                    rows_out.append(
                        {
                            "qid": q.qid,
                            "db_id": db_id,
                            "ok": res.ok,
                            "error": res.error,
                            "timed_out": res.timed_out,
                            "seconds": round(res.seconds, 4),
                            "n_rows": len(res.rows) if res.rows is not None else None,
                        }
                    )
            # write per database, so a crash loses at most one database of work
            with profile_path.open("a", encoding="utf-8") as f:
                for r in rows_out:
                    f.write(json.dumps(r) + "\n")
            sizes_path.write_text(json.dumps(sizes, indent=1, sort_keys=True), encoding="utf-8")
            n_bad = sum(1 for r in rows_out if not r["ok"])
            n_empty = sum(1 for r in rows_out if r["n_rows"] == 0)
            n_slow = sum(1 for r in rows_out if r["seconds"] > 5)
            logger.info(
                "[%d/%d] %s: %.2f GB, %d q, failed %d, empty %d, >5 s %d (%.0f s)",
                n,
                len(todo),
                db_id,
                sizes[db_id] / 1e9,
                len(rows_out),
                n_bad,
                n_empty,
                n_slow,
                time.monotonic() - t0,
            )


if __name__ == "__main__":
    main()
