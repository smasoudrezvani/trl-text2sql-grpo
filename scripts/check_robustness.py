"""Robustness checks for a paired comparison of two saved evaluation runs.

Reads results/raw/<run>.jsonl only (no GPU, no databases). Prints:

1. The paired test under the BIRD rule, the strict rule, and without unscorable questions.
2. Leave-one-database-out and per-database gains.
3. A cluster bootstrap over databases (questions of one database are not independent).
4. How questions moved between statuses (correct / error / runs_wrong / other).

Usage:
    uv run python scripts/check_robustness.py --a sft_dev --b grpo_sft_dev
    uv run python scripts/check_robustness.py --a base_dev --b grpo_sft_dev
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from text2sql_grpo.stats import mcnemar_exact  # noqa: E402

Record = dict[str, object]
GROUPS = ("correct", "error", "runs_wrong", "other")


def load(run: str) -> dict[int, Record]:
    """Read one run's per-question records, keyed by question id.

    Args:
        run: Run name (file stem in results/raw).

    Returns:
        Records by qid.
    """
    with (ROOT / "results/raw" / f"{run}.jsonl").open(encoding="utf-8") as f:
        return {int(r["qid"]): r for r in map(json.loads, f)}


def paired(
    a: dict[int, Record], b: dict[int, Record], qids: list[int], rule: str = "bird"
) -> tuple[float, int, int, float]:
    """Accuracy difference, lost/gained counts and exact McNemar p-value on a question subset.

    Args:
        a: Records of model A.
        b: Records of model B.
        qids: Questions to use.
        rule: ``bird`` or ``strict``.

    Returns:
        (difference in points, lost, gained, p).
    """
    xa = np.array([bool(a[q][rule]) for q in qids])
    xb = np.array([bool(b[q][rule]) for q in qids])
    lost, gained = int((xa & ~xb).sum()), int((~xa & xb).sum())
    return 100 * (xb.mean() - xa.mean()), lost, gained, mcnemar_exact(lost, gained)


def group(status: object) -> str:
    """Map a record status to correct / error / runs_wrong / other."""
    return str(status) if status in GROUPS[:3] else "other"


def main() -> None:
    """Parse arguments and print all checks."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--a", required=True, help="baseline run, e.g. sft_dev")
    parser.add_argument("--b", required=True, help="compared run, e.g. grpo_sft_dev")
    parser.add_argument("--n-boot", type=int, default=10_000)
    args = parser.parse_args()
    a, b = load(args.a), load(args.b)
    if set(a) != set(b):
        raise SystemExit("the two runs do not cover the same questions")
    qids = sorted(a)

    print(f"== {args.b} vs {args.a} ({len(qids)} questions)")
    unscorable = {q for q in qids if "unscorable" in (a[q]["status"], b[q]["status"])}
    rows = [
        ("BIRD rule (reported)", qids, "bird"),
        ("strict rule", qids, "strict"),
        (
            f"without unscorable {sorted(unscorable)}",
            [q for q in qids if q not in unscorable],
            "bird",
        ),
    ]
    for name, sub, rule in rows:
        d, lost, gained, p = paired(a, b, sub, rule)
        print(f"{name:45s} n={len(sub):4d} diff={d:+.2f} lost/gained={lost}/{gained} p={p:.4f}")

    dbs = sorted({str(a[q]["db_id"]) for q in qids})
    by_db = {d: [q for q in qids if a[q]["db_id"] == d] for d in dbs}
    print("\n-- leave one database out (BIRD rule) | that database alone")
    for d in dbs:
        diff, _, _, p = paired(a, b, [q for q in qids if a[q]["db_id"] != d])
        _, lost, gained, _ = paired(a, b, by_db[d])
        print(
            f"without {d:24s} diff={diff:+.2f} p={p:.4f} | n={len(by_db[d]):3d} "
            f"lost={lost:2d} gained={gained:2d} net={gained - lost:+d}"
        )

    rng = np.random.default_rng(0)
    acc = {
        d: (sum(bool(a[q]["bird"]) for q in by_db[d]), sum(bool(b[q]["bird"]) for q in by_db[d]))
        for d in dbs
    }
    diffs = np.empty(args.n_boot)
    for i in range(args.n_boot):
        pick = rng.choice(dbs, len(dbs), replace=True)
        n = sum(len(by_db[d]) for d in pick)
        diffs[i] = (sum(acc[d][1] for d in pick) - sum(acc[d][0] for d in pick)) / n
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    print(
        f"\n-- cluster bootstrap over {len(dbs)} databases ({args.n_boot} draws, seed 0): "
        f"95% CI [{100 * lo:+.2f}, {100 * hi:+.2f}], share <= 0: {np.mean(diffs <= 0):.3f}"
    )

    moves = Counter((group(a[q]["status"]), group(b[q]["status"])) for q in qids)
    print(f"\n-- status moves (rows: {args.a}, columns: {args.b})")
    print(" " * 12 + "".join(f"{g:>12s}" for g in GROUPS) + f"{'total':>12s}")
    for g in GROUPS:
        print(
            f"{g:12s}"
            + "".join(f"{moves[(g, h)]:12d}" for h in GROUPS)
            + f"{sum(moves[(g, h)] for h in GROUPS):12d}"
        )
    print(f"{'total':12s}" + "".join(f"{sum(moves[(h, g)] for h in GROUPS):12d}" for g in GROUPS))


if __name__ == "__main__":
    main()
