"""Leakage checks across all splits: databases, question ids, question texts and gold SQL.

Reads data/datasets/*.jsonl only (no GPU, no databases needed).

Usage:
    uv run python scripts/check_splits.py
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Hashable
from pathlib import Path

DATASETS = Path(__file__).resolve().parents[1] / "data/datasets"
SPLITS = ("sft", "grpo", "val", "val200", "dev", "test")
TEST_SETS = ("dev", "test")
Row = dict[str, object]


def load(name: str) -> list[Row]:
    """Read one dataset file.

    Args:
        name: Split name (file stem in data/datasets).

    Returns:
        The rows.
    """
    with (DATASETS / f"{name}.jsonl").open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def question(row: Row) -> str:
    """The question text (after the last 'Question:' in the user message)."""
    return str(row["prompt"][-1]["content"]).rsplit("Question:", 1)[1].strip()  # type: ignore[index]


def hint(row: Row) -> str:
    """BIRD's hint ('evidence') text, or '' if the prompt has none."""
    m = re.search(r"\nHint: (.*?)\n\nQuestion:", str(row["prompt"][-1]["content"]), re.S)  # type: ignore[index]
    return m.group(1).strip() if m else ""


def norm_text(s: str) -> str:
    """Lower case, punctuation and extra spaces removed."""
    return re.sub(r"\W+", " ", s.lower()).strip()


def norm_sql(s: str) -> str:
    """Lower case, whitespace collapsed, trailing semicolon removed."""
    return re.sub(r"\s+", " ", s.lower()).strip().rstrip(";")


KEYS: dict[str, Callable[[Row], Hashable]] = {
    "qid": lambda r: r["qid"],  # type: ignore[return-value]
    "db+sql": lambda r: (r["db_id"], norm_sql(str(r["gold_sql"]))),
    "db+q": lambda r: (r["db_id"], norm_text(question(r))),
    "q": lambda r: norm_text(question(r)),
    "q+hint": lambda r: (norm_text(question(r)), norm_text(hint(r))),
}


def main() -> None:
    """Print the overlap tables."""
    data = {n: load(n) for n in SPLITS}
    for n, rows in data.items():
        dbs = {r["db_id"] for r in rows}
        print(f"{n:7s} n={len(rows):5d} dbs={len(dbs):3d}")
    dbs = {n: {r["db_id"] for r in rows} for n, rows in data.items()}

    print("\n-- shared databases (expected: only sft & grpo share)")
    for a, b in [("sft", "grpo"), ("sft", "val"), ("grpo", "val")] + [
        (a, t) for a in ("sft", "grpo", "val") for t in TEST_SETS
    ]:
        print(f"{a:4s} & {b:4s}: {len(dbs[a] & dbs[b])} {sorted(dbs[a] & dbs[b])[:5]}")
    print("dev dbs == Mini-Dev (test) dbs:", dbs["dev"] == dbs["test"])
    val_ids = {r["qid"] for r in data["val"]}
    print("val200 is a subset of val:", {r["qid"] for r in data["val200"]} <= val_ids)

    print("\n-- shared items per key (qid only within BIRD train; 0 = no overlap)")
    pairs = [("sft", "grpo"), ("sft", "val"), ("grpo", "val")]
    pairs += [(a, t) for a in ("sft", "grpo") for t in TEST_SETS] + [("dev", "test")]
    for a, b in pairs:
        cells = []
        for name, key in KEYS.items():
            if name == "qid" and (a in TEST_SETS or b in TEST_SETS):
                cells.append("qid:n/a")
                continue
            shared = {key(r) for r in data[a]} & {key(r) for r in data[b]}
            cells.append(f"{name}:{len(shared)}")
        print(f"{a:5s} vs {b:5s}  " + "  ".join(cells))

    print("\n-- duplicate questions inside a split (same db + question)")
    for n, rows in data.items():
        c = Counter(KEYS["db+q"](r) for r in rows)
        print(f"{n:7s} {sum(v - 1 for v in c.values() if v > 1)}")

    print("\n-- sft/grpo paraphrase pairs: different question, IDENTICAL gold SQL (db+sql above)")
    groups: defaultdict[Hashable, list[tuple[str, object, str]]] = defaultdict(list)
    for n in ("sft", "grpo"):
        for r in data[n]:
            groups[KEYS["db+sql"](r)].append((n, r["qid"], question(r)))
    cross = [g for g in groups.values() if len({x[0] for x in g}) > 1]
    print(f"{len(cross)} groups; first 3:")
    for g in cross[:3]:
        for split, qid, text in g:
            print(f"  {split:4s} qid {qid}: {text[:100]}")


if __name__ == "__main__":
    main()
