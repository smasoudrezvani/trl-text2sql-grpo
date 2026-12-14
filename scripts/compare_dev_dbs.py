"""Compare BIRD dev.zip's databases with the mini-dev copies (laptop, free; prints a report).

Both sets use the same 11 database names. Checked 2026-12-14: 5 of them hold different rows
(newer data), and 85 of the 1,534 dev gold queries give a different result on the mini-dev
copies. That is why the "dev" split reads data/raw/bird_dev/dev_databases and "test" reads
the mini-dev folder.

Usage:
    uv run python scripts/compare_dev_dbs.py
"""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from pathlib import Path

from text2sql_grpo.datasets import DEV_DBS, TEST_DBS
from text2sql_grpo.scorer import execute_sql

ROOT = Path(__file__).resolve().parents[1]
DEV_Q = ROOT / "data/raw/bird_dev/dev.json"
FULL_COMPARE_MAX_ROWS = 300_000  # compare every row only for tables up to this size
QUERY_TIMEOUT_S = 30.0  # a few BIRD dev gold queries run for minutes without a limit


def columns(con: sqlite3.Connection) -> dict[str, list[str]]:
    """Table name -> column names."""
    names = [r[0] for r in con.execute("select name from sqlite_master where type='table'")]
    return {t: [c[1] for c in con.execute(f'pragma table_info("{t}")')] for t in names}


def result(db: Path, sql: str) -> Counter | str:
    """A query's result as a multiset of rows, or the error / timeout text."""
    res = execute_sql(db, sql, timeout_s=QUERY_TIMEOUT_S, max_rows=None)
    if res.timed_out:
        return "timeout"
    if res.rows is None:
        return f"error: {res.error}"
    return Counter(res.rows)


def compare_db(db_id: str, gold: list[dict]) -> list[str]:
    """Report lines for one database: table differences and gold queries that change result.

    Args:
        db_id: Database id.
        gold: The dev questions on this database (``SQL``, ``question_id``).

    Returns:
        Report lines (empty if the two copies behave the same).
    """
    mini_db, dev_db = TEST_DBS / db_id / f"{db_id}.sqlite", DEV_DBS / db_id / f"{db_id}.sqlite"
    mini = sqlite3.connect(f"file:{mini_db}?mode=ro", uri=True)
    dev = sqlite3.connect(f"file:{dev_db}?mode=ro", uri=True)
    cm, cd = columns(mini), columns(dev)
    lines = []
    if set(cm) != set(cd):
        lines.append(
            f"tables only in mini-dev {set(cm) - set(cd)}, only in dev {set(cd) - set(cm)}"
        )
    for t in sorted(set(cm) & set(cd)):
        nm = mini.execute(f'select count(*) from "{t}"').fetchone()[0]
        nd = dev.execute(f'select count(*) from "{t}"').fetchone()[0]
        if cm[t] != cd[t]:
            lines.append(f"{t}: columns differ")
        if nm != nd:
            lines.append(f"{t}: rows mini-dev {nm} / dev {nd}")
        elif nm <= FULL_COMPARE_MAX_ROWS:
            a = Counter(mini.execute(f'select * from "{t}"').fetchall())
            b = Counter(dev.execute(f'select * from "{t}"').fetchall())
            if a != b:
                lines.append(f"{t}: same row count {nm}, {sum((a - b).values())} rows differ")
    changed = [
        q["question_id"] for q in gold if result(mini_db, q["SQL"]) != result(dev_db, q["SQL"])
    ]
    if changed:
        lines.append(f"dev gold queries with a different result: {len(changed)} of {len(gold)}")
        lines.append(f"  e.g. ids {changed[:8]}")
    return lines


def main() -> None:
    """Print the report for all 11 databases."""
    questions = json.loads(DEV_Q.read_text(encoding="utf-8"))
    total = 0
    for folder in sorted(p for p in DEV_DBS.iterdir() if p.is_dir()):
        gold = [q for q in questions if q["db_id"] == folder.name]
        lines = compare_db(folder.name, gold)
        print(f"=== {folder.name}: {'same' if not lines else 'DIFFERENT'}", flush=True)
        for line in lines:
            print(f"  {line}")
        total += sum(
            int(line.split(":")[1].split(" of ")[0])
            for line in lines
            if line.startswith("dev gold")
        )
    print(f"\n{total} of {len(questions)} dev gold queries change result on the mini-dev copies")


if __name__ == "__main__":
    main()
