"""Sort a run's "runs, wrong" answers into types by comparing the predicted and gold results.

Runs the predicted and gold SQL again on the local databases (read-only, 30 s limit, at most
200,000 rows). Checks in this order, first match wins:

1. ``too large``: either result has more than 200,000 rows, or a query fails or times out here.
2. ``empty result``: the prediction returns no rows.
3. ``different columns``: a different number of columns.
4. ``wrong number of rows``: a different number of distinct rows.
5. ``same shape, wrong values``: everything else.

Usage:
    uv run python scripts/classify_wrong.py --run grpo_sft_dev
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from text2sql_grpo.datasets import db_path  # noqa: E402
from text2sql_grpo.scorer import execute_sql  # noqa: E402

MAX_ROWS = 200_000
TIMEOUT_S = 30.0
ORDER = (
    "same shape, wrong values",
    "wrong number of rows",
    "empty result",
    "different columns",
    "too large",
)


def classify(db: Path, pred_sql: str, gold_sql: str) -> str:
    """Type of one wrong-but-running answer.

    Args:
        db: The question's database.
        pred_sql: The graded SQL of the model.
        gold_sql: The gold SQL.

    Returns:
        One of ``ORDER``.
    """
    pred = execute_sql(db, pred_sql, timeout_s=TIMEOUT_S, max_rows=MAX_ROWS)
    gold = execute_sql(db, gold_sql, timeout_s=TIMEOUT_S, max_rows=MAX_ROWS)
    if not pred.ok or not gold.ok or pred.rows is None or gold.rows is None:
        return "too large"
    if not pred.rows:
        return "empty result"
    if gold.rows and len(pred.rows[0]) != len(gold.rows[0]):
        return "different columns"
    if len(set(pred.rows)) != len(set(gold.rows)):
        return "wrong number of rows"
    return "same shape, wrong values"


def main() -> None:
    """Classify every runs_wrong record of one run and print the counts."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True, help="results/raw/<run>.jsonl, e.g. grpo_sft_dev")
    args = parser.parse_args()
    with (ROOT / "results/raw" / f"{args.run}.jsonl").open(encoding="utf-8") as f:
        records = [r for r in map(json.loads, f) if r["status"] == "runs_wrong"]
    split = records[0]["split"]
    with (ROOT / "data/datasets" / f"{split}.jsonl").open(encoding="utf-8") as f:
        gold = {r["qid"]: r["gold_sql"] for r in map(json.loads, f)}
    counts = Counter(
        classify(db_path(r["db_id"], split), r["pred_sql"], gold[r["qid"]]) for r in records
    )
    print(f"{args.run}: {len(records)} runs_wrong answers")
    for kind in ORDER:
        print(f"  {kind:26s} {counts[kind]}")


if __name__ == "__main__":
    main()
