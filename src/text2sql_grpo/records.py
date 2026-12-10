"""Saved-record formats that the inspection scripts read (REUSE.md, "Record formats").

* Evaluation run: ``results/raw/<run>.jsonl``, one :class:`EvalRecord` per question.
* Training rollouts: ``experiments/<run>/rollouts.jsonl``, one :class:`RolloutGroup` per prompt
  (all G samples of that prompt at one training step).

Question ids are only unique within a source: ``split == "test"`` means a BIRD mini-dev
``question_id``, ``split == "dev"`` an official BIRD dev ``question_id``; any other split means
the line index in bird23-train-filtered.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS_RAW = ROOT / "results/raw"
EXPERIMENTS = ROOT / "experiments"
TRL_STD_EPS = 1e-4  # GRPOTrainer: advantages / (std + 1e-4)


@dataclass(frozen=True)
class EvalRecord:
    """One question of one evaluation run.

    Attributes:
        run: Run name (file stem).
        qid: Question id (see module docstring).
        db_id: Database id.
        split: "test", "val", "sft" or "grpo".
        raw_output: The model's full reply.
        pred_sql: Extracted SQL ("" if none).
        status: Reward status (correct, runs_wrong, no_sql, not_select, error, timeout).
        error: Error message, if any.
        bird: Correct under BIRD's set rule.
        strict: Correct under the strict rule.
        seconds: Time spent running the predicted SQL.
    """

    run: str
    qid: int
    db_id: str
    split: str
    raw_output: str
    pred_sql: str
    status: str
    error: str | None
    bird: bool
    strict: bool
    seconds: float = 0.0


@dataclass(frozen=True)
class RolloutSample:
    """One sampled completion inside a GRPO group.

    Attributes:
        raw_output: The model's reply.
        pred_sql: Extracted SQL ("" if none).
        status: Reward status.
        error: Error message, if any.
        reward: Reward (None = unscorable).
    """

    raw_output: str
    pred_sql: str
    status: str
    error: str | None
    reward: float | None


@dataclass(frozen=True)
class RolloutGroup:
    """All samples for one prompt at one training step.

    Attributes:
        run: Training run name.
        step: Trainer global step.
        prompt_index: Position of the prompt within the step's batch.
        qid: Question id.
        db_id: Database id.
        split: Split of the question (normally "grpo").
        samples: The G samples, in TRL's order.
    """

    run: str
    step: int
    prompt_index: int
    qid: int
    db_id: str
    split: str
    samples: list[RolloutSample] = field(default_factory=list)

    @property
    def rewards(self) -> list[float | None]:
        """Rewards of the samples, in order."""
        return [s.reward for s in self.samples]


def group_advantages(rewards: Sequence[float | None]) -> list[float]:
    """Advantages exactly as TRL's GRPOTrainer computes them for one group.

    ``(r - mean) / (std + 1e-4)`` with the SAMPLE standard deviation (n - 1 correction, TRL's
    ``nanstd``); unscorable rewards (None) are left out of mean and std and get advantage 0.

    Args:
        rewards: Rewards of one group.

    Returns:
        One advantage per sample.
    """
    vals = [r for r in rewards if r is not None]
    if not vals:
        return [0.0] * len(rewards)
    mean = sum(vals) / len(vals)
    if len(vals) > 1:
        std = math.sqrt(sum((v - mean) ** 2 for v in vals) / (len(vals) - 1))
    else:
        std = 0.0
    return [0.0 if r is None else (r - mean) / (std + TRL_STD_EPS) for r in rewards]


def write_jsonl(path: Path, records: Iterable[EvalRecord | RolloutGroup]) -> None:
    """Append records to a JSONL file (creates folders).

    Args:
        path: Target file.
        records: Records to append.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")


def read_eval_run(path: Path) -> dict[tuple[str, int], EvalRecord]:
    """Read an evaluation run, keyed by ``(split, qid)``.

    Args:
        path: ``results/raw/<run>.jsonl``.

    Returns:
        Records by (split, qid). A later line for the same question replaces an earlier one
        (resumed runs).
    """
    out: dict[tuple[str, int], EvalRecord] = {}
    for row in _lines(path):
        rec = EvalRecord(**row)
        out[(rec.split, rec.qid)] = rec
    return out


def read_rollouts(path: Path) -> Iterator[RolloutGroup]:
    """Stream rollout groups from ``experiments/<run>/rollouts.jsonl``.

    Args:
        path: Rollout file.

    Yields:
        RolloutGroup objects in file order.
    """
    for row in _lines(path):
        samples = [RolloutSample(**s) for s in row.pop("samples")]
        yield RolloutGroup(**row, samples=samples)


def _lines(path: Path) -> Iterator[dict]:
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)
