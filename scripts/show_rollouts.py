"""Check the REWARD during training: every sample of one GRPO group, its SQL, result and reward.

Reads experiments/<run>/rollouts.jsonl (written during training) and re-runs each sample's SQL
on the real database, so you can judge by eye whether reward 1 really is correct and 0 really
is wrong. Advantages are computed exactly as TRL does (sample std, + 1e-4).

Usage:
    uv run python scripts/show_rollouts.py --run grpo_main                   # list steps
    uv run python scripts/show_rollouts.py --run grpo_main --step 200        # list groups
    uv run python scripts/show_rollouts.py --run grpo_main --step 200 --prompt 3 --rows 5
"""

from __future__ import annotations

import argparse
from collections import Counter

from text2sql_grpo.inspection import format_rows, indent_block, load_question, open_db
from text2sql_grpo.records import EXPERIMENTS, RolloutGroup, group_advantages, read_rollouts
from text2sql_grpo.scorer import execute_sql


def list_groups(step: int, groups: list[RolloutGroup]) -> str:
    """One line per group at a step; * marks groups with no learning signal (all equal).

    Args:
        step: Training step.
        groups: Groups logged at that step.

    Returns:
        Printable text.
    """
    lines = [f"step {step}: {len(groups)} groups (rewards; * = no signal, all rewards equal)"]
    for g in groups:
        rs = [r for r in g.rewards if r is not None]
        flat = "*" if len(set(rs)) <= 1 else " "
        shown = " ".join("-" if r is None else f"{r:g}" for r in g.rewards)
        lines.append(
            f" {flat} prompt {g.prompt_index:>3}  {g.split}:{g.qid:<5} {g.db_id:<24} [{shown}]"
        )
    return "\n".join(lines)


def main() -> None:
    """Print steps, groups, or one group in full."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="experiments/<run>/rollouts.jsonl")
    parser.add_argument("--step", type=int, help="training step to show")
    parser.add_argument("--prompt", type=int, help="prompt index within the step")
    parser.add_argument("--rows", type=int, default=3, help="rows to show per result")
    args = parser.parse_args()

    groups = list(read_rollouts(EXPERIMENTS / args.run / "rollouts.jsonl"))
    if args.step is None:
        steps = Counter(g.step for g in groups)
        print(f"{len(groups)} groups logged at {len(steps)} steps:")
        for step, n in sorted(steps.items()):
            print(f"  step {step}: {n} groups")
        return

    at_step = [g for g in groups if g.step == args.step]
    if args.prompt is None:
        print(list_groups(args.step, at_step))
        return

    (g,) = [x for x in at_step if x.prompt_index == args.prompt]
    q = load_question(g.split, g.qid)
    adv = group_advantages(g.rewards)
    with open_db(g.db_id, g.split) as db:
        gold = execute_sql(db, q.sql, timeout_s=300, max_rows=None)
        print(f"=== {args.run}  step {g.step}  prompt {g.prompt_index}  {g.split}:{g.qid}")
        print(
            f"database: {g.db_id}\n\nQUESTION:\n  {q.question}\nHINT:\n  {q.evidence or '(none)'}"
        )
        print(f"\nGOLD SQL:\n{indent_block(q.sql)}\nGOLD RESULT:\n{format_rows(gold, args.rows)}")
        for i, (s, a) in enumerate(zip(g.samples, adv, strict=True)):
            reward = "None (unscorable)" if s.reward is None else f"{s.reward:g}"
            print(f"\n--- sample {i}: reward {reward}, advantage {a:+.2f}, status {s.status} ---")
            print(indent_block(s.pred_sql) if s.pred_sql else "  (no sql code block)")
            if s.pred_sql:
                print(format_rows(execute_sql(db, s.pred_sql, timeout_s=30), args.rows, "    -> "))
            if s.error:
                print(f"  error: {s.error}")


if __name__ == "__main__":
    main()
