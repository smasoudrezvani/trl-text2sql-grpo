"""Write the validation / SFT / GRPO split of BIRD train to splits/ (small, committed).

Reads data/interim/train_gold_profile.jsonl (from scripts/profile_train_dbs.py) and the
mini-dev questions (only to check that no test database leaks in).

Usage:
    uv run python scripts/make_splits.py
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path

from text2sql_grpo.bird import load_questions
from text2sql_grpo.splits import (
    DROPPED_DBS,
    MAX_GOLD_SECONDS,
    N_VAL_DBS,
    SEED,
    check_splits,
    drop_trivial,
    filter_questions,
    make_splits,
)

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "data/interim/train_gold_profile.jsonl"
# from scripts/check_single_values.py (trivial one-row golds: 0 or 1)
SINGLE_VALUES = ROOT / "data/interim/train_single_values.jsonl"
TRAIN_QUESTIONS = ROOT / "data/raw/bird23_train_filtered/train.jsonl"
MINIDEV = ROOT / "data/raw/minidev/mini_dev_sqlite.jsonl"
OUT = ROOT / "splits"

logger = logging.getLogger("make_splits")


def _write(name: str, ids: list[int], qid_to_db: dict[int, str], header: dict) -> None:
    per_db = Counter(qid_to_db[q] for q in ids)
    doc = {
        **header,
        "split": name,
        "n_questions": len(ids),
        "n_databases": len(per_db),
        "questions_per_db": dict(sorted(per_db.items())),
        "qids": ids,
    }
    (OUT / f"{name}.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")


def main() -> None:
    """Build, check and save the splits."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    profile = [json.loads(line) for line in PROFILE.read_text(encoding="utf-8").splitlines()]
    all_qid_to_db = {q.qid: q.db_id for q in load_questions(TRAIN_QUESTIONS)}
    test_dbs = sorted({q.db_id for q in load_questions(MINIDEV)})

    filtered = filter_questions(profile)
    before = make_splits(filtered.kept)
    trivial = {
        r["qid"]: r["trivial"]
        for r in map(json.loads, SINGLE_VALUES.read_text(encoding="utf-8").splitlines())
        if r["trivial"]
    }
    splits = drop_trivial(before, trivial)
    check_splits(splits, all_qid_to_db, test_dbs)

    header = {
        "source": "birdsql/bird23-train-filtered (qid = line index of train.jsonl)",
        "seed": SEED,
        "filters": {
            "dropped_dbs": sorted(DROPPED_DBS),
            "max_gold_seconds": MAX_GOLD_SECONDS,
            "gold_must_run_and_be_non_empty": True,
            "trivial_gold_dropped_from": ["grpo", "val"],
            "trivial_kinds": ["zero", "one", "null", "empty_string"],
        },
        "n_val_dbs": N_VAL_DBS,
        "val_dbs": splits.val_dbs,
    }
    OUT.mkdir(exist_ok=True)
    for name, ids in (("val", splits.val), ("sft", splits.sft), ("grpo", splits.grpo)):
        _write(name, ids, all_qid_to_db, header)
    summary = {
        **header,
        "n_profiled": len(profile),
        "n_kept": len(filtered.kept),
        "dropped": dict(filtered.dropped),
        "dropped_trivial": {
            "val": len(before.val) - len(splits.val),
            "grpo": len(before.grpo) - len(splits.grpo),
            "kept_in_sft": len(set(before.sft) & set(trivial)),
        },
        "sizes": {"val": len(splits.val), "sft": len(splits.sft), "grpo": len(splits.grpo)},
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")

    logger.info(
        "profiled %d, kept %d, dropped %s", len(profile), len(filtered.kept), dict(filtered.dropped)
    )
    val_counts = Counter(all_qid_to_db[q] for q in splits.val)
    logger.info(
        "validation dbs (%d questions): %s", len(splits.val), dict(sorted(val_counts.items()))
    )
    logger.info(
        "sft %d, grpo %d (%d databases each)",
        len(splits.sft),
        len(splits.grpo),
        len({all_qid_to_db[q] for q in splits.sft}),
    )


if __name__ == "__main__":
    main()
