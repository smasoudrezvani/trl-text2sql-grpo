"""Score model answers for evaluation runs and summarise a run.

Uses exactly the reward's extraction and safety rules (last ```sql block, single SELECT/WITH,
read-only authorizer), with BIRD's 30 s limit, and reports both the BIRD and the strict rule.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from text2sql_grpo.records import EvalRecord
from text2sql_grpo.reward import GOLD_TIMEOUT_S, extract_sql, is_single_select
from text2sql_grpo.scorer import compare, execute_sql
from text2sql_grpo.stats import bootstrap_accuracy_ci

logger = logging.getLogger(__name__)


def score_answer(
    run: str,
    qid: int,
    db_id: str,
    split: str,
    raw_output: str,
    gold_sql: str,
    db: Path,
    timeout_s: float = GOLD_TIMEOUT_S,
) -> EvalRecord:
    """Score one answer against the gold.

    Args:
        run: Run name.
        qid: Question id.
        db_id: Database id.
        split: Split name.
        raw_output: The model's full reply.
        gold_sql: Gold SQL.
        db: Path of the database.
        timeout_s: Time limit for predicted and gold SQL.

    Returns:
        The evaluation record. If the gold SQL itself fails (e.g. BIRD dev question 701, whose
        gold query does not finish in 10 minutes), the record has status ``unscorable`` and
        counts as wrong but stays in the denominator, like BIRD's own evaluation script.
    """
    gold = execute_sql(db, gold_sql, timeout_s=timeout_s, max_rows=None)
    sql = extract_sql(raw_output) or ""

    def rec(
        status: str,
        error: str | None = None,
        bird: bool = False,
        strict: bool = False,
        seconds: float = 0.0,
    ) -> EvalRecord:
        return EvalRecord(
            run, qid, db_id, split, raw_output, sql, status, error, bird, strict, round(seconds, 4)
        )

    if not gold.ok:
        logger.warning(
            "gold failed for %s:%s (%s): %s -> unscorable", split, qid, db_id, gold.error
        )
        return rec("unscorable", f"gold: {gold.error}")
    if not sql:
        return rec("no_sql")
    if not is_single_select(sql):
        return rec("not_select")
    pred = execute_sql(db, sql, timeout_s=timeout_s, max_rows=None)
    if pred.timed_out:
        return rec("timeout", pred.error, seconds=pred.seconds)
    if not pred.ok:
        return rec("error", pred.error, seconds=pred.seconds)
    score = compare(pred, gold, gold_sql)
    status = "correct" if score.bird else "runs_wrong"
    return rec(status, None, score.bird, score.strict, pred.seconds)


def summarize(records: Sequence[EvalRecord], **extra: Any) -> dict[str, Any]:  # noqa: ANN401
    """Summary of an evaluation run (the numbers that go in the results table).

    Args:
        records: All records of the run.
        **extra: Extra fields (model, adapter, tokens, seconds, ...).

    Returns:
        A JSON-ready dict.
    """
    n = len(records)
    bird = [r.bird for r in records]
    strict = [r.strict for r in records]
    lo, hi = bootstrap_accuracy_ci(bird) if n else (0.0, 0.0)
    return {
        "n": n,
        "ex_bird": round(sum(bird) / n, 4) if n else 0.0,
        "ex_bird_ci95": [round(lo, 4), round(hi, 4)],
        "ex_strict": round(sum(strict) / n, 4) if n else 0.0,
        "status_counts": dict(Counter(r.status for r in records)),
        **extra,
    }
