"""Build the SFT / GRPO / validation / test datasets (TRL conversational JSONL).

Reads splits/*.json, the questions, and the schema cache (data/cache/schemas/, made by
scripts/count_prompt_tokens.py; the ``dev__<db>`` entries are built here from dev.zip's own
databases in data/raw/bird_dev/dev_databases). Writes
data/datasets/{sft,grpo,val,val200,test,dev}.jsonl.
val200 = fixed 200-question validation subset (seed 0) for choosing GRPO checkpoints.

Usage:
    uv run python scripts/build_datasets.py
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from text2sql_grpo.bird import load_questions
from text2sql_grpo.datasets import (
    DATASETS,
    DEV_DBS,
    SCHEMA_CACHE,
    fixed_subset,
    make_row,
    schema_text,
    write_rows,
)
from text2sql_grpo.notes import build_notes
from text2sql_grpo.prompt import render_schema

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "splits"
TRAIN_Q = ROOT / "data/raw/bird23_train_filtered/train.jsonl"
TEST_Q = ROOT / "data/raw/minidev/mini_dev_sqlite.jsonl"
DEV_Q = ROOT / "data/raw/bird_dev/dev.json"  # 0.7 MB, fetched from dev.zip with remotezip
VAL_SUBSET = 200

logger = logging.getLogger("build_datasets")


def build_dev_schemas(dev_dbs: Path = DEV_DBS, cache: Path = SCHEMA_CACHE) -> int:
    """Write the ``dev__<db>`` schema-cache entries from dev.zip's databases (skips existing).

    Args:
        dev_dbs: Folder with one sub-folder per database (``.sqlite`` + database_description).
        cache: Schema cache folder.

    Returns:
        Number of entries written.
    """
    n = 0
    for folder in sorted(p for p in dev_dbs.iterdir() if p.is_dir()):
        out = cache / f"dev__{folder.name}.json"
        if out.exists():
            continue
        db = folder / f"{folder.name}.sqlite"
        notes = build_notes(db, folder / "database_description")
        doc = {"plain": render_schema(db), "notes": render_schema(db, notes=notes)}
        cache.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
        n += 1
    return n


def main() -> None:
    """Write all dataset files."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    train = {q.qid: q for q in load_questions(TRAIN_Q)}
    ids = {
        name: json.loads((SPLITS / f"{name}.json").read_text(encoding="utf-8"))["qids"]
        for name in ("sft", "grpo", "val")
    }
    ids["val200"] = fixed_subset(ids["val"], VAL_SUBSET, seed=0)
    for name, qids in ids.items():
        split = "val" if name == "val200" else name
        rows = (
            make_row(train[q], split, schema_text(train[q].db_id, split), name == "sft")
            for q in qids
        )
        n = write_rows(DATASETS / f"{name}.jsonl", rows)
        logger.info("%s: %d rows", name, n)
    test = load_questions(TEST_Q)
    n = write_rows(
        DATASETS / "test.jsonl",
        (make_row(q, "test", schema_text(q.db_id, "test"), False) for q in test),
    )
    logger.info("test: %d rows", n)
    logger.info("dev schema cache: %d new entries", build_dev_schemas())
    dev = load_questions(DEV_Q)
    n = write_rows(
        DATASETS / "dev.jsonl",
        (make_row(q, "dev", schema_text(q.db_id, "dev"), False) for q in dev),
    )
    logger.info("dev: %d rows (official BIRD dev, on dev.zip's own databases)", n)


if __name__ == "__main__":
    main()
