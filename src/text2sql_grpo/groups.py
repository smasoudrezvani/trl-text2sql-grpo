"""Statistics of sampled groups: how much learning signal GRPO would get (decision 9-3).

A group = G sampled answers to one question. It is *useful* when its rewards are not all equal
(otherwise every advantage is 0: LEARNING_LOG topic 3).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from statistics import mean
from typing import Any

from text2sql_grpo.records import RolloutGroup


def group_stats(groups: Sequence[RolloutGroup], cut_off: int = 0) -> dict[str, Any]:
    """Summarise sampled groups.

    Args:
        groups: The groups (one per question).
        cut_off: Number of samples cut off at the token limit (reported as a share).

    Returns:
        useful-group share, mean reward, share of all-correct / all-zero groups, status
        shares of all samples, and the cut-off share.
    """
    n_groups = len(groups)
    samples = [s for g in groups for s in g.samples]
    n_samples = len(samples)
    rewards = [s.reward for s in samples if s.reward is not None]

    def equal(g: RolloutGroup) -> bool:
        return len({r for r in g.rewards if r is not None}) <= 1

    statuses = Counter(s.status for s in samples)
    return {
        "groups": n_groups,
        "samples": n_samples,
        "useful_group_share": round(sum(not equal(g) for g in groups) / n_groups, 4)
        if n_groups
        else 0.0,
        "all_correct_group_share": round(
            sum(equal(g) and g.rewards[0] == 1.0 for g in groups) / n_groups, 4
        )
        if n_groups
        else 0.0,
        "no_correct_group_share": round(
            sum(all((r or 0.0) < 1.0 for r in g.rewards) for g in groups) / n_groups, 4
        )
        if n_groups
        else 0.0,
        "mean_reward": round(mean(rewards), 4) if rewards else 0.0,
        "status_shares": {k: round(v / n_samples, 4) for k, v in sorted(statuses.items())}
        if n_samples
        else {},
        "cut_off_share": round(cut_off / n_samples, 4) if n_samples else 0.0,
    }
