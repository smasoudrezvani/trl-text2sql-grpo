"""Count real prompt tokens (Ministral tokenizer, regex fix on) with and without column notes.

For every question in splits/ (val, sft, grpo) and in the mini-dev test set: build the exact
chat prompt of PHASE 1 DESIGN item 4 and count its tokens. Train databases are taken out of
data/raw/train_databases.zip one at a time and deleted again.

Also caches each database's schema text (plain and with notes) in data/cache/schemas/<db>.json,
so later steps do not rebuild it.

Output: data/interim/prompt_tokens.jsonl and data/interim/prompt_tokens_summary.json.

Usage:
    uv run python scripts/count_prompt_tokens.py
"""

from __future__ import annotations

import json
import logging
import statistics
from collections import defaultdict
from pathlib import Path

from text2sql_grpo.bird import BirdTrainZip, Question, load_questions
from text2sql_grpo.notes import build_notes
from text2sql_grpo.prompt import build_messages, count_prompt_tokens, load_tokenizer, render_schema

ROOT = Path(__file__).resolve().parents[1]
INNER_ZIP = ROOT / "data/raw/train_databases.zip"
TRAIN_Q = ROOT / "data/raw/bird23_train_filtered/train.jsonl"
TRAIN_DESC = ROOT / "data/raw/train_databases"
MINIDEV_Q = ROOT / "data/raw/minidev/mini_dev_sqlite.jsonl"
MINIDEV_DBS = ROOT / "data/raw/minidev/MINIDEV/dev_databases"
SPLITS = ROOT / "splits"
CACHE = ROOT / "data/cache/schemas"
OUT = ROOT / "data/interim/prompt_tokens.jsonl"
SUMMARY = ROOT / "data/interim/prompt_tokens_summary.json"
WORK = ROOT / "data/work"
GATE_MEDIAN_TOKENS = 4000  # decision 4: above this median (train, with notes) -> short notes

logger = logging.getLogger("count_prompt_tokens")


def schemas_for(db_id: str, db_path: Path, desc_dir: Path) -> dict[str, str]:
    """Build (or read from cache) the plain and the with-notes schema text of one database.

    Args:
        db_id: Database id.
        db_path: Path to its ``.sqlite`` file.
        desc_dir: Its ``database_description`` folder.

    Returns:
        ``{"plain": ..., "notes": ...}``.
    """
    path = CACHE / f"{db_id}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    notes = build_notes(db_path, desc_dir)
    out = {"plain": render_schema(db_path), "notes": render_schema(db_path, notes=notes)}
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out


def count_db(
    tok: object, split: str, schemas: dict[str, str], questions: list[Question]
) -> list[dict]:
    """Token counts of one database's questions, with and without notes."""
    rows = []
    for q in questions:
        n_plain = count_prompt_tokens(tok, build_messages(schemas["plain"], q.question, q.evidence))
        n_notes = count_prompt_tokens(tok, build_messages(schemas["notes"], q.question, q.evidence))
        rows.append(
            {"qid": q.qid, "db_id": q.db_id, "split": split, "plain": n_plain, "notes": n_notes}
        )
    return rows


def _stats(values: list[int]) -> dict[str, int]:
    s = sorted(values)
    return {
        "n": len(s),
        "median": int(statistics.median(s)),
        "p90": s[int(0.9 * (len(s) - 1))],
        "max": s[-1],
    }


def main() -> None:
    """Count tokens for all splits and the test set, then report the notes gate."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    tok = load_tokenizer()
    split_of = {
        q: name
        for name in ("val", "sft", "grpo")
        for q in json.loads((SPLITS / f"{name}.json").read_text(encoding="utf-8"))["qids"]
    }
    by_db: dict[str, list[Question]] = defaultdict(list)
    for q in load_questions(TRAIN_Q):
        if q.qid in split_of:
            by_db[q.db_id].append(q)

    rows: list[dict] = []
    with BirdTrainZip(INNER_ZIP) as z:
        for n, db_id in enumerate(sorted(by_db), 1):
            cached = (CACHE / f"{db_id}.json").exists()
            if cached:
                schemas = schemas_for(db_id, Path(), Path())
            else:
                with z.extracted_db(db_id, WORK) as db:
                    schemas = schemas_for(db_id, db, TRAIN_DESC / db_id / "database_description")
            for q in by_db[db_id]:
                rows += count_db(tok, split_of[q.qid], schemas, [q])
            if n % 10 == 0:
                logger.info("[%d/%d] train databases done", n, len(by_db))

    test_by_db: dict[str, list[Question]] = defaultdict(list)
    for q in load_questions(MINIDEV_Q):
        test_by_db[q.db_id].append(q)
    for db_id, qs in sorted(test_by_db.items()):
        folder = MINIDEV_DBS / db_id
        schemas = schemas_for(
            f"test__{db_id}", folder / f"{db_id}.sqlite", folder / "database_description"
        )
        rows += count_db(tok, "test", schemas, qs)

    OUT.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    summary: dict = {"gate_median_tokens": GATE_MEDIAN_TOKENS, "splits": {}}
    for split in ("sft", "grpo", "val", "test"):
        sel = [r for r in rows if r["split"] == split]
        summary["splits"][split] = {
            "plain": _stats([r["plain"] for r in sel]),
            "notes": _stats([r["notes"] for r in sel]),
        }
    train = [r for r in rows if r["split"] in ("sft", "grpo")]
    median_notes = statistics.median(r["notes"] for r in train)
    summary["gate"] = {
        "train_median_with_notes": int(median_notes),
        "use_full_notes": median_notes <= GATE_MEDIAN_TOKENS,
    }
    db_max = defaultdict(int)
    for r in rows:
        db_max[(r["split"] == "test", r["db_id"])] = max(
            db_max[(r["split"] == "test", r["db_id"])], r["notes"]
        )
    summary["longest_dbs_with_notes"] = [
        {"db_id": db, "test": is_test, "max_tokens": n}
        for (is_test, db), n in sorted(db_max.items(), key=lambda kv: -kv[1])[:12]
    ]
    SUMMARY.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    logger.info("summary: %s", json.dumps(summary["splits"]))
    logger.info("gate: %s", summary["gate"])


if __name__ == "__main__":
    main()
