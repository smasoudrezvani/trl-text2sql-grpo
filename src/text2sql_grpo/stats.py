"""Paired comparison of two runs on the same questions, and uncertainty of an accuracy.

* :func:`paired_counts`: both right / only A / only B / both wrong.
* :func:`mcnemar_exact`: exact two-sided McNemar test on the discordant pairs (binomial with
  p = 0.5), the test used for "is run B better than run A on the same questions?".
* :func:`bootstrap_accuracy_ci`: percentile bootstrap interval for one run's accuracy.
* :func:`paired_bootstrap_diff_ci`: percentile bootstrap interval for accuracy(B) - accuracy(A),
  resampling questions (paired, so question difficulty cancels out).
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from math import comb

import numpy as np

N_BOOT = 10_000
CI_LEVEL = 0.95


@dataclass(frozen=True)
class PairedCounts:
    """Outcome counts of two runs on the questions both answered.

    Attributes:
        both: Right in A and B.
        only_a: Right in A, wrong in B (B "broke" it).
        only_b: Wrong in A, right in B (B "fixed" it).
        neither: Wrong in both.
    """

    both: int
    only_a: int
    only_b: int
    neither: int

    @property
    def n(self) -> int:
        """Number of paired questions."""
        return self.both + self.only_a + self.only_b + self.neither


def paired_counts(a: Mapping[Hashable, bool], b: Mapping[Hashable, bool]) -> PairedCounts:
    """Count paired outcomes on the questions present in both runs.

    Args:
        a: Question key -> correct, for run A.
        b: Question key -> correct, for run B.

    Returns:
        The four counts.
    """
    keys = a.keys() & b.keys()
    both = sum(1 for k in keys if a[k] and b[k])
    only_a = sum(1 for k in keys if a[k] and not b[k])
    only_b = sum(1 for k in keys if not a[k] and b[k])
    return PairedCounts(both, only_a, only_b, len(keys) - both - only_a - only_b)


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Exact two-sided McNemar p-value.

    Under "no difference", each discordant question is equally likely to favour A or B, so
    ``min(only_a, only_b)`` follows Binomial(only_a + only_b, 0.5).

    Args:
        only_a: Questions right only in A.
        only_b: Questions right only in B.

    Returns:
        Two-sided p-value (1.0 when there are no discordant pairs).
    """
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    tail = sum(comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def _percentile_ci(samples: np.ndarray, level: float) -> tuple[float, float]:
    lo, hi = np.quantile(samples, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def bootstrap_accuracy_ci(
    correct: Sequence[bool], n_boot: int = N_BOOT, level: float = CI_LEVEL, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for an accuracy.

    Args:
        correct: One boolean per question.
        n_boot: Bootstrap resamples.
        level: Confidence level (0.95 = 95%).
        seed: Random seed (same seed, same interval).

    Returns:
        (low, high) as fractions.

    Raises:
        ValueError: If ``correct`` is empty.
    """
    x = np.asarray(correct, dtype=float)
    if x.size == 0:
        raise ValueError("no questions")
    idx = np.random.default_rng(seed).integers(0, x.size, size=(n_boot, x.size))
    return _percentile_ci(x[idx].mean(axis=1), level)


def paired_bootstrap_diff_ci(
    a: Mapping[Hashable, bool],
    b: Mapping[Hashable, bool],
    n_boot: int = N_BOOT,
    level: float = CI_LEVEL,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Paired bootstrap interval for accuracy(B) - accuracy(A) on the shared questions.

    Args:
        a: Question key -> correct, for run A.
        b: Question key -> correct, for run B.
        n_boot: Bootstrap resamples.
        level: Confidence level.
        seed: Random seed.

    Returns:
        (difference, low, high) as fractions. An interval that excludes 0 means B differs from
        A beyond resampling noise.

    Raises:
        ValueError: If the runs share no questions.
    """
    keys = sorted(a.keys() & b.keys(), key=repr)
    if not keys:
        raise ValueError("no shared questions")
    d = np.array([float(b[k]) - float(a[k]) for k in keys])
    idx = np.random.default_rng(seed).integers(0, d.size, size=(n_boot, d.size))
    lo, hi = _percentile_ci(d[idx].mean(axis=1), level)
    return float(d.mean()), lo, hi
