"""Training / evaluation datasets in TRL's conversational format, and where databases live.

One JSONL row per question::

    {"prompt": [system, user], "completion": [assistant],   # completion only for SFT
     "gold_sql": ..., "db_id": ..., "qid": ..., "split": ...}

TRL passes ``gold_sql``, ``db_id``, ``qid`` and ``split`` on to the reward function. SFT rows
have a prompt + completion, so SFT computes the loss on the answer only.

These files contain BIRD example rows: private Hugging Face repo only, never GitHub.
"""

from __future__ import annotations

import json
import random
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from text2sql_grpo.bird import Question
from text2sql_grpo.prompt import build_messages
from text2sql_grpo.records import ROOT

SCHEMA_CACHE = ROOT / "data/cache/schemas"
DATASETS = ROOT / "data/datasets"
TRAIN_DBS = ROOT / "data/dbs/train"
TEST_DBS = ROOT / "data/raw/minidev/MINIDEV/dev_databases"
# The official BIRD dev set ("dev", 1,534 q) uses the same 11 database NAMES as mini-dev 2026
# ("test"), but 5 of dev.zip's databases hold different rows (checked 2026-12-14 with
# scripts/compare_dev_dbs.py: 85 dev gold queries change result on the mini-dev copies).
# So each split reads its own copies and its own schema-cache entries.
DEV_DBS = ROOT / "data/raw/bird_dev/dev_databases"
DB_SPLIT_PREFIX = {"test": "test__", "dev": "dev__"}


def answer_block(sql: str) -> str:
    """The SFT target: the gold SQL in a ```sql block (what the system prompt asks for).

    Args:
        sql: Gold SQL.

    Returns:
        The assistant reply text.
    """
    return f"```sql\n{sql.strip()}\n```"


def schema_text(db_id: str, split: str, with_notes: bool = True, cache: Path = SCHEMA_CACHE) -> str:
    """Read a database's cached schema text (made by scripts/count_prompt_tokens.py).

    Args:
        db_id: Database id.
        split: "test" reads ``test__<db>`` (mini-dev), "dev" reads ``dev__<db>`` (dev.zip);
            train splits read ``<db>``.
        with_notes: Include column notes.
        cache: Cache folder.

    Returns:
        Schema text.
    """
    name = DB_SPLIT_PREFIX.get(split, "") + db_id
    data = json.loads((cache / f"{name}.json").read_text(encoding="utf-8"))
    return data["notes" if with_notes else "plain"]


def make_row(q: Question, split: str, schema: str, with_completion: bool) -> dict:
    """One dataset row.

    Args:
        q: The question.
        split: Its split name.
        schema: Rendered schema text.
        with_completion: Add the gold answer (SFT).

    Returns:
        The row as a dict.
    """
    row = {
        "prompt": build_messages(schema, q.question, q.evidence),
        "gold_sql": q.sql,
        "db_id": q.db_id,
        "qid": q.qid,
        "split": split,
    }
    if with_completion:
        row["completion"] = [{"role": "assistant", "content": answer_block(q.sql)}]
    return row


def write_rows(path: Path, rows: Iterable[dict]) -> int:
    """Write rows as JSONL (overwrites).

    Args:
        path: Target file.
        rows: Rows.

    Returns:
        Number of rows written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_rows(path: Path) -> Iterator[dict]:
    """Stream rows from a JSONL dataset file."""
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def fixed_subset(ids: Iterable[int], n: int, seed: int = 0) -> list[int]:
    """A reproducible random subset (e.g. the 200-question validation subset, decision 9-2).

    Args:
        ids: Candidate ids.
        n: Subset size (all ids if fewer).
        seed: Random seed.

    Returns:
        Sorted subset.
    """
    pool = sorted(set(ids))
    if n >= len(pool):
        return pool
    return sorted(random.Random(seed).sample(pool, n))


def db_path(
    db_id: str,
    split: str,
    train_dbs: Path = TRAIN_DBS,
    test_dbs: Path = TEST_DBS,
    dev_dbs: Path = DEV_DBS,
) -> Path:
    """Where a question's database lives on this machine.

    Args:
        db_id: Database id.
        split: "test" (mini-dev folder), "dev" (dev.zip folder) or a train split
            (``data/dbs/train``).
        train_dbs: Train database folder.
        test_dbs: Mini-dev database folder.
        dev_dbs: BIRD dev database folder.

    Returns:
        Path of the ``.sqlite`` file.
    """
    if split == "test":
        return test_dbs / db_id / f"{db_id}.sqlite"
    if split == "dev":
        return dev_dbs / db_id / f"{db_id}.sqlite"
    return train_dbs / f"{db_id}.sqlite"


def filter_by_prompt_tokens(rows: list[dict], tok: Any, max_tokens: int) -> list[dict]:  # noqa: ANN401
    """Keep rows whose chat prompt is at most ``max_tokens`` tokens (GRPO training only).

    Decided 2026-12-13 (option B): full-length prompts made a GRPO step take ~4 minutes; training
    on prompts <= 4,000 tokens (~74% of the GRPO questions) roughly triples the number of steps
    per hour. Evaluation always uses every question with its full prompt.

    Args:
        rows: Dataset rows with a "prompt" (chat messages).
        tok: Tokenizer (load_tokenizer).
        max_tokens: Longest allowed prompt.

    Returns:
        The kept rows, in order.
    """
    from text2sql_grpo.prompt import count_prompt_tokens

    return [r for r in rows if count_prompt_tokens(tok, r["prompt"]) <= max_tokens]
