"""Show one question in full: hint, gold SQL and a run's answer, both run on the real database.

Reads saved files only (results/raw/<run>.jsonl); no GPU, no API.

Usage:
    uv run python scripts/show_case.py 390 --run base_minidev
    uv run python scripts/show_case.py 390 --run base_minidev --vs grpo_minidev --rows 10
    uv run python scripts/show_case.py val:6318 --run grpo_val_step200

Question ids: a plain number is a mini-dev (test) id; "split:qid" is a train-split id.
"""

from __future__ import annotations

import argparse

from text2sql_grpo.inspection import load_question, open_db, render_case
from text2sql_grpo.records import RESULTS_RAW, read_eval_run
from text2sql_grpo.scorer import compare, execute_sql


def parse_id(text: str) -> tuple[str, int]:
    """Parse "390" (test) or "val:6318" into (split, qid).

    Args:
        text: Id as typed on the command line.

    Returns:
        (split, qid).
    """
    if ":" in text:
        split, qid = text.split(":", 1)
        return split, int(qid)
    return "test", int(text)


def main() -> None:
    """Print the case."""
    parser = argparse.ArgumentParser()
    parser.add_argument("qid", help='question id: "390" (test) or "val:6318" (train split)')
    parser.add_argument("--run", required=True, help="results/raw/<run>.jsonl")
    parser.add_argument("--vs", help="a second run to show next to the first")
    parser.add_argument("--rows", type=int, default=5, help="rows to show per result")
    args = parser.parse_args()

    key = parse_id(args.qid)
    q = load_question(*key)
    runs = []
    with open_db(q.db_id, key[0]) as db:
        gold = execute_sql(db, q.sql, timeout_s=300, max_rows=None)
        for name in [args.run] + ([args.vs] if args.vs else []):
            rec = read_eval_run(RESULTS_RAW / f"{name}.jsonl").get(key)
            if rec is None:
                print(f"(no record for {args.qid} in {name})")
                continue
            res = execute_sql(db, rec.pred_sql, timeout_s=300, max_rows=None)
            if not gold.ok:
                bird = strict = None
            elif not rec.pred_sql:
                bird = strict = False
            else:
                score = compare(res, gold, q.sql)
                bird, strict = score.bird, score.strict
            runs.append((name, rec.raw_output, rec.pred_sql, res, bird, strict))
    print(render_case(q, gold, runs, rows=args.rows))


if __name__ == "__main__":
    main()
