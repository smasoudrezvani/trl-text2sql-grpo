"""Compare two evaluation runs question by question: what changed, and is it more than noise?

Reads results/raw/<a>.jsonl and results/raw/<b>.jsonl; prints paired counts, the exact McNemar
p-value, and the ids that flipped (grouped by database), ready to paste into show_case.py.

Usage:
    uv run python scripts/show_flips.py --a base_minidev --b grpo_minidev
    uv run python scripts/show_flips.py --a sft_minidev --b grpo_minidev --rule strict
"""

from __future__ import annotations

import argparse

from text2sql_grpo.inspection import flip_report
from text2sql_grpo.records import RESULTS_RAW, read_eval_run


def main() -> None:
    """Print the flip report."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", required=True, help="run A (before)")
    parser.add_argument("--b", required=True, help="run B (after)")
    parser.add_argument("--rule", choices=("bird", "strict"), default="bird")
    parser.add_argument("--limit", type=int, default=20, help="ids listed per database")
    args = parser.parse_args()

    ra = read_eval_run(RESULTS_RAW / f"{args.a}.jsonl")
    rb = read_eval_run(RESULTS_RAW / f"{args.b}.jsonl")
    a = {k: getattr(r, args.rule) for k, r in ra.items()}
    b = {k: getattr(r, args.rule) for k, r in rb.items()}
    db_of = {k: r.db_id for k, r in {**ra, **rb}.items()}
    print(flip_report(args.a, args.b, a, b, db_of, limit=args.limit))


if __name__ == "__main__":
    main()
