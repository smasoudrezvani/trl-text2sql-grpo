"""Execution reward for GRPO on text-to-SQL (design: PROGRESS.md, decision 3).

Reward per completion:

* 1.0  the SQL runs and its rows match the gold rows under BIRD's set rule
* 0.1  the SQL runs but the rows are wrong
* 0.0  no ```sql block, not a single SELECT/WITH statement, an error, or a timeout
* None the gold could not be run or the database is missing (our setup failed, not the model);
  TRL leaves such completions out of the group mean and gives them advantage 0.

The reward is a callable object so TRL can call it as
``reward(prompts=..., completions=..., gold_sql=[...], db_id=[...], **kwargs)``.
"""

from __future__ import annotations

import logging
import re
import threading
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import sqlglot
from sqlglot import exp

from text2sql_grpo.rollout_log import RolloutLogger
from text2sql_grpo.scorer import ExecResult, execute_sql, results_match

logger = logging.getLogger(__name__)

REWARD_CORRECT = 1.0
REWARD_RUNS_WRONG = 0.1
REWARD_FAIL = 0.0

TRAIN_TIMEOUT_S = 5.0
GOLD_TIMEOUT_S = 30.0

# A fenced block tagged sql/sqlite, or untagged. The tag must be followed by a newline or
# space, so "```sqlx" is not read as a SQL block.
_FENCED = re.compile(r"```(?:sql|sqlite)?[ \t]*\n(.*?)```", re.IGNORECASE | re.DOTALL)

STATUSES = ("correct", "runs_wrong", "no_sql", "not_select", "error", "timeout", "unscorable")


@dataclass(frozen=True)
class RewardDetail:
    """Reward of one completion plus what happened, for logging and show_rollouts.py.

    Attributes:
        reward: 1.0, 0.1, 0.0, or None (unscorable).
        status: One of ``STATUSES``.
        pred_sql: The SQL that was graded ("" if none was found).
        error: Error message, if any.
        seconds: Time spent running the predicted SQL.
    """

    reward: float | None
    status: str
    pred_sql: str
    error: str | None = None
    seconds: float = 0.0


def completion_text(completion: object) -> str:
    """Get the model's answer text from a TRL completion.

    Args:
        completion: A string (standard format) or a list of chat messages (conversational
            format), in which case the content of the last assistant message is used.

    Returns:
        The answer text ("" if there is none).
    """
    if isinstance(completion, str):
        return completion
    if isinstance(completion, Sequence):
        for message in reversed(completion):
            if isinstance(message, Mapping) and message.get("role") == "assistant":
                content = message.get("content")
                return content if isinstance(content, str) else ""
    return ""


def extract_sql(text: str) -> str | None:
    """Take the SQL from the LAST fenced code block of a reply.

    Unlike the cookbook's evaluation rule, there is no fallback to the whole reply: an answer
    without a code block gets reward 0.

    Args:
        text: Model reply.

    Returns:
        The SQL without a trailing semicolon, or None if the reply has no code block.
    """
    blocks = _FENCED.findall(text or "")
    if not blocks:
        return None
    return blocks[-1].strip().rstrip(";").strip()


def is_single_select(sql: str) -> bool:
    """Check that the SQL is exactly one read query (SELECT, WITH ... SELECT, or a UNION etc.).

    This is a cheap first filter; the SQLite authorizer in the scorer is the real guard.

    Args:
        sql: SQL text.

    Returns:
        True if sqlglot parses it as exactly one query statement.
    """
    try:
        statements = [s for s in sqlglot.parse(sql, read="sqlite") if s is not None]
    except sqlglot.errors.SqlglotError:
        # sqlglot cannot parse everything SQLite accepts; let SQLite decide.
        return sql.lstrip().upper().startswith(("SELECT", "WITH"))
    return len(statements) == 1 and isinstance(statements[0], exp.Query)


def score_completion(
    completion: object, gold: ExecResult, db_path: Path, timeout_s: float = TRAIN_TIMEOUT_S
) -> RewardDetail:
    """Reward one completion against an already-executed gold query.

    Args:
        completion: TRL completion (string or chat messages).
        gold: Result of the gold query (must have succeeded; otherwise unscorable).
        db_path: The question's SQLite database.
        timeout_s: Time limit for the predicted SQL.

    Returns:
        The reward and what happened.
    """
    if not gold.ok or gold.rows is None:
        return RewardDetail(None, "unscorable", "", error=f"gold failed: {gold.error}")
    if not db_path.is_file():
        return RewardDetail(None, "unscorable", "", error=f"missing database: {db_path}")
    sql = extract_sql(completion_text(completion))
    if not sql:
        return RewardDetail(REWARD_FAIL, "no_sql", "")
    if not is_single_select(sql):
        return RewardDetail(REWARD_FAIL, "not_select", sql)
    pred = execute_sql(db_path, sql, timeout_s=timeout_s)
    if pred.timed_out:
        return RewardDetail(REWARD_FAIL, "timeout", sql, pred.error, pred.seconds)
    if not pred.ok or pred.rows is None:
        return RewardDetail(REWARD_FAIL, "error", sql, pred.error, pred.seconds)
    if results_match(pred.rows, gold.rows, mode="bird"):
        return RewardDetail(REWARD_CORRECT, "correct", sql, seconds=pred.seconds)
    return RewardDetail(REWARD_RUNS_WRONG, "runs_wrong", sql, seconds=pred.seconds)


class GoldCache:
    """Runs each gold query once and keeps the result (thread-safe).

    Within one GRPO step the same gold SQL arrives G times (once per completion).
    """

    def __init__(self, timeout_s: float = GOLD_TIMEOUT_S) -> None:
        """Create an empty cache.

        Args:
            timeout_s: Time limit for gold queries.
        """
        self._timeout_s = timeout_s
        self._results: dict[tuple[Path, str], ExecResult] = {}
        self._lock = threading.Lock()

    def get(self, db_path: Path, gold_sql: str) -> ExecResult:
        """Return the gold result, running the query the first time.

        Args:
            db_path: The question's SQLite database.
            gold_sql: The gold SQL.

        Returns:
            The cached ExecResult.
        """
        key = (db_path, gold_sql)
        with self._lock:
            if key in self._results:
                return self._results[key]
        result = execute_sql(db_path, gold_sql, timeout_s=self._timeout_s, max_rows=None)
        if not result.ok:
            logger.warning("Gold query failed on %s: %s", db_path.name, result.error)
        with self._lock:
            self._results.setdefault(key, result)
            return self._results[key]

    def __len__(self) -> int:
        """Number of cached gold results."""
        return len(self._results)


class ExecutionReward:
    """TRL reward function: run each completion's SQL and compare rows with the gold.

    Example:
        reward = ExecutionReward({"superhero": Path(".../superhero.sqlite")})
        trainer = GRPOTrainer(..., reward_funcs=[reward])
    """

    __name__ = "execution_reward"  # TRL names reward columns after __name__

    def __init__(
        self,
        db_paths: Mapping[str, Path],
        timeout_s: float = TRAIN_TIMEOUT_S,
        workers: int = 8,
        gold_cache: GoldCache | None = None,
        rollout_logger: RolloutLogger | None = None,
    ) -> None:
        """Set up the reward.

        Args:
            db_paths: Database id -> path of its ``.sqlite`` file.
            timeout_s: Time limit for each predicted SQL.
            workers: Threads running SQL in parallel (sqlite3 releases the GIL while a query runs).
            gold_cache: Shared gold cache (a new one is made if None).
            rollout_logger: Optional logger writing groups for show_rollouts.py.
        """
        self.db_paths = {k: Path(v) for k, v in db_paths.items()}
        self.timeout_s = timeout_s
        self.workers = workers
        self.rollout_logger = rollout_logger
        # "is not None", not "or": an empty GoldCache has len 0 and would count as False.
        self.gold_cache = gold_cache if gold_cache is not None else GoldCache()

    def details(
        self, completions: Sequence[object], gold_sql: Sequence[str], db_id: Sequence[str]
    ) -> list[RewardDetail]:
        """Score a batch and return the full details (same order as the inputs).

        Args:
            completions: One completion per row.
            gold_sql: Gold SQL per row (TRL repeats it for every completion of a prompt).
            db_id: Database id per row.

        Returns:
            One RewardDetail per completion.

        Raises:
            ValueError: If the three lists differ in length.
        """
        if not (len(completions) == len(gold_sql) == len(db_id)):
            raise ValueError(
                f"length mismatch: {len(completions)} completions, {len(gold_sql)} gold_sql, "
                f"{len(db_id)} db_id"
            )

        def _one(i: int) -> RewardDetail:
            path = self.db_paths.get(db_id[i])
            if path is None:
                return RewardDetail(None, "unscorable", "", error=f"unknown db_id: {db_id[i]}")
            gold = self.gold_cache.get(path, gold_sql[i])
            return score_completion(completions[i], gold, path, self.timeout_s)

        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            return list(pool.map(_one, range(len(completions))))

    def __call__(
        self,
        completions: Sequence[object],
        gold_sql: Sequence[str],
        db_id: Sequence[str],
        log_extra: Callable[[str, list], None] | None = None,
        log_metric: Callable[[str, float], None] | None = None,
        **kwargs: object,
    ) -> list[float | None]:
        """Score a batch the way TRL's GRPOTrainer calls a reward function.

        Args:
            completions: One completion per row (B x G rows, groups contiguous).
            gold_sql: Gold SQL per row.
            db_id: Database id per row.
            log_extra: TRL hook to add columns to the completions table.
            log_metric: TRL hook to log scalar metrics.
            **kwargs: Other columns and TRL arguments (prompts, completion_ids, trainer_state).

        Returns:
            One reward per completion (None = unscorable).
        """
        details = self.details(completions, gold_sql, db_id)
        if log_extra is not None:
            log_extra("pred_sql", [d.pred_sql for d in details])
            log_extra("reward_status", [d.status for d in details])
        if log_metric is not None and details:
            counts = Counter(d.status for d in details)
            for status in STATUSES:
                log_metric(f"reward/share_{status}", counts[status] / len(details))
        if self.rollout_logger is not None:
            state = kwargs.get("trainer_state")
            step = int(getattr(state, "global_step", 0) or 0)
            n = len(details)
            self.rollout_logger.log(
                step,
                [completion_text(c) for c in completions],
                details,
                list(kwargs.get("qid") or [-1] * n),
                list(db_id),
                list(kwargs.get("split") or ["?"] * n),
            )
        return [d.reward for d in details]
