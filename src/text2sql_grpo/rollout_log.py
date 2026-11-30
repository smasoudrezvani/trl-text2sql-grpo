"""Write GRPO rollouts to experiments/<run>/rollouts.jsonl for scripts/show_rollouts.py.

Called from the reward function (it sees every completion, its reward and the question).
Logs every step for the first ``first_steps`` steps, then every ``every`` steps.

Step label = ``trainer_state.global_step`` when the group was sampled (number of optimizer
steps already done). On resume from checkpoint-K, groups labelled >= K were sampled after the
checkpoint and are dropped with :meth:`RolloutLogger.truncate_from`, so nothing is duplicated.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from text2sql_grpo.records import RolloutGroup, RolloutSample, write_jsonl

if TYPE_CHECKING:
    from text2sql_grpo.reward import RewardDetail


class RolloutLogger:
    """Appends RolloutGroup records during GRPO training."""

    def __init__(
        self, path: Path, run: str, num_generations: int, first_steps: int = 20, every: int = 10
    ) -> None:
        """Set up the logger.

        Args:
            path: ``experiments/<run>/rollouts.jsonl``.
            run: Run name stored in each record.
            num_generations: Group size G (rows arrive in groups of G, contiguous).
            first_steps: Log every step below this.
            every: After that, log every ``every`` steps.
        """
        self.path = Path(path)
        self.run = run
        self.g = num_generations
        self.first_steps = first_steps
        self.every = every

    def should_log(self, step: int) -> bool:
        """Whether to log the groups sampled at this step."""
        return step < self.first_steps or step % self.every == 0

    def log(
        self,
        step: int,
        texts: Sequence[str],
        details: Sequence[RewardDetail],
        qids: Sequence[int],
        db_ids: Sequence[str],
        splits: Sequence[str],
    ) -> int:
        """Write one record per group of G rows.

        Args:
            step: Step label.
            texts: Completion text per row.
            details: Reward details per row.
            qids: Question id per row.
            db_ids: Database id per row.
            splits: Split per row.

        Returns:
            Number of groups written (0 if this step is not logged).

        Raises:
            ValueError: If the row count is not a multiple of G.
        """
        if not self.should_log(step):
            return 0
        if len(texts) % self.g:
            raise ValueError(f"{len(texts)} rows is not a multiple of G={self.g}")
        groups = []
        for p, start in enumerate(range(0, len(texts), self.g)):
            rows = range(start, start + self.g)
            samples = [
                RolloutSample(
                    texts[i],
                    details[i].pred_sql,
                    details[i].status,
                    details[i].error,
                    details[i].reward,
                )
                for i in rows
            ]
            groups.append(
                RolloutGroup(
                    self.run, step, p, int(qids[start]), db_ids[start], splits[start], samples
                )
            )
        write_jsonl(self.path, groups)
        return len(groups)

    def truncate_from(self, step: int) -> int:
        """Drop groups labelled >= ``step`` (used when resuming from checkpoint-``step``).

        Args:
            step: Checkpoint step.

        Returns:
            Number of groups removed.
        """
        if not self.path.exists():
            return 0
        lines = self.path.read_text(encoding="utf-8").splitlines()
        keep = [ln for ln in lines if ln.strip() and json.loads(ln)["step"] < step]
        self.path.write_text("".join(ln + "\n" for ln in keep), encoding="utf-8", newline="\n")
        return len(lines) - len(keep)
