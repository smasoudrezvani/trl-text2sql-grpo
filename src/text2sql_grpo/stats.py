"""Paired comparison of two runs on the same questions.

* :func:`paired_counts`: both right / only A / only B / both wrong.
* :func:`mcnemar_exact`: exact two-sided McNemar test on the discordant pairs (binomial with
  p = 0.5), the test used for "is run B better than run A on the same questions?".
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from dataclasses import dataclass
from math import comb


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
