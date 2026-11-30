"""Find kept gold queries whose single-row answer a wrong query could match by accident.

For every kept question (splits/val.json, sft.json, grpo.json) whose gold returned exactly one
row in the profile, re-run the gold and record its value and ``trivial_kind`` (null / zero /
one / empty_string). One database at a time, from data/raw/train_databases.zip.

Output: data/interim/train_single_values.jsonl and a summary on screen.

Usage:
    uv run python scripts/check_single_values.py
"""

from __future__ import annotations

import json
import logging
from collections import Counter, defaultdict
from pathlib import Path

from text2sql_grpo.bird import BirdTrainZip, load_questions
from text2sql_grpo.scorer import execute_sql
from text2sql_grpo.splits import trivial_kind

ROOT = Path(__file__).resolve().parents[1]
INNER_ZIP = ROOT / "data/raw/train_databases.zip"
QUESTIONS = ROOT / "data/raw/bird23_train_filtered/train.jsonl"
PROFILE = ROOT / "data/interim/train_gold_profile.jsonl"
SPLITS = ROOT / "splits"
OUT = ROOT / "data/interim/train_single_values.jsonl"
WORK = ROOT / "data/work"

logger = logging.getLogger("check_single_values")


def main() -> None:
    """Re-run one-row golds and classify their values."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    split_of: dict[int, str] = {}
    for name in ("val", "sft", "grpo"):
        for q in json.loads((SPLITS / f"{name}.json").read_text(encoding="utf-8"))["qids"]:
            split_of[q] = name
    one_row = {
        r["qid"]
        for r in map(json.loads, PROFILE.read_text(encoding="utf-8").splitlines())
        if r["n_rows"] == 1
    }
    by_db: dict[str, list] = defaultdict(list)
    for q in load_questions(QUESTIONS):
        if q.qid in split_of and q.qid in one_row:
            by_db[q.db_id].append(q)
    logger.info("%d one-row golds in %d databases", sum(map(len, by_db.values())), len(by_db))

    records = []
    with BirdTrainZip(INNER_ZIP) as z:
        for n, db_id in enumerate(sorted(by_db), 1):
            with z.extracted_db(db_id, WORK) as db:
                for q in by_db[db_id]:
                    res = execute_sql(db, q.sql, timeout_s=30.0, max_rows=10)
                    value = repr(res.rows[0])[:200] if res.rows else None
                    records.append(
                        {
                            "qid": q.qid,
                            "db_id": db_id,
                            "split": split_of[q.qid],
                            "value": value,
                            "trivial": trivial_kind(res.rows),
                            "error": res.error,
                        }
                    )
            if n % 10 == 0:
                logger.info("[%d/%d] databases done", n, len(by_db))

    OUT.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    kinds = Counter(r["trivial"] for r in records if r["trivial"])
    errors = sum(1 for r in records if r["error"])
    logger.info("checked %d one-row golds; errors on re-run: %d", len(records), errors)
    logger.info("trivial values: %s (total %d)", dict(kinds), sum(kinds.values()))
    per_split = Counter((r["split"], r["trivial"]) for r in records if r["trivial"])
    logger.info("by split: %s", dict(sorted(per_split.items())))


if __name__ == "__main__":
    main()
