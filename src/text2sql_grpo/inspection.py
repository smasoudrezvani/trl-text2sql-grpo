"""Shared helpers for the inspection scripts (show_case, show_rollouts, show_flips).

Everything reads saved files only: no GPU and no API. Databases come from disk (test) or are
copied out of data/raw/train_databases.zip for a moment (train splits) and deleted again.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

from text2sql_grpo.bird import BirdTrainZip, Question, load_questions
from text2sql_grpo.datasets import db_path
from text2sql_grpo.records import ROOT
from text2sql_grpo.scorer import ExecResult
from text2sql_grpo.stats import (
    bootstrap_accuracy_ci,
    mcnemar_exact,
    paired_bootstrap_diff_ci,
    paired_counts,
)

TRAIN_QUESTIONS = ROOT / "data/raw/bird23_train_filtered/train.jsonl"
TEST_QUESTIONS = ROOT / "data/raw/minidev/mini_dev_sqlite.jsonl"
DEV_QUESTIONS = ROOT / "data/raw/bird_dev/dev.json"
TRAIN_ZIP = ROOT / "data/raw/train_databases.zip"
WORK = ROOT / "data/work/inspect"


def load_question(split: str, qid: int) -> Question:
    """Find one question by split and id.

    Args:
        split: "test" for mini-dev, anything else for BIRD train.
        qid: Question id.

    Returns:
        The question.

    Raises:
        KeyError: If it does not exist.
    """
    path = {"test": TEST_QUESTIONS, "dev": DEV_QUESTIONS}.get(split, TRAIN_QUESTIONS)
    for q in load_questions(path):
        if q.qid == qid:
            return q
    raise KeyError(f"no question {qid} in {path.name}")


@contextmanager
def open_db(db_id: str, split: str) -> Iterator[Path]:
    """Yield a path to a question's database.

    Args:
        db_id: Database id.
        split: "test" / "dev" (folders on disk) or a train split (``data/dbs/train`` if the
            database is there, else copied out of the zip and deleted afterwards).

    Yields:
        Path of the ``.sqlite`` file.

    Raises:
        FileNotFoundError: If a train database is neither on disk nor in the zip.
    """
    if split in ("test", "dev"):  # each has its own copies of BIRD's 11 dev databases
        yield db_path(db_id, split)
        return
    local = db_path(db_id, split)  # data/dbs/train/<db>.sqlite (validation dbs are kept here)
    if local.is_file():
        yield local
        return
    if not TRAIN_ZIP.is_file():
        raise FileNotFoundError(
            f"{db_id}.sqlite is not in data/dbs/train and {TRAIN_ZIP.name} is gone; download it "
            "from the private Hugging Face data repo (scripts/hf_sync.py) or BIRD's train.zip"
        )
    with BirdTrainZip(TRAIN_ZIP) as z, z.extracted_db(db_id, WORK) as path:
        yield path


def format_rows(res: ExecResult, limit: int = 5, indent: str = "  ") -> str:
    """Show a query result as text lines.

    Args:
        res: Result of running a query.
        limit: Rows to show.
        indent: Prefix for each line.

    Returns:
        The rows, or the error / timeout.
    """
    if res.timed_out:
        return f"{indent}(timed out after {res.seconds:.1f} s)"
    if res.rows is None:
        return f"{indent}(query failed: {res.error})"
    if not res.rows:
        return f"{indent}(0 rows)"
    lines = [
        indent + " | ".join("NULL" if v is None else str(v) for v in r) for r in res.rows[:limit]
    ]
    if len(res.rows) > limit:
        lines.append(f"{indent}... {len(res.rows)} rows in total")
    return "\n".join(lines)


def indent_block(text: str, indent: str = "  ") -> str:
    """Indent every line of a block of text."""
    return "\n".join(indent + line for line in (text or "").splitlines()) or f"{indent}(empty)"


def paste_ids(keys: Sequence[tuple[str, int]]) -> str:
    """Format (split, qid) keys compactly for pasting into show_case.py."""
    return " ".join(f"{qid}" if split == "test" else f"{split}:{qid}" for split, qid in keys)


def render_case(
    q: Question,
    gold: ExecResult,
    runs: Sequence[tuple[str, str, str, ExecResult, bool | None, bool | None]],
    rows: int = 5,
) -> str:
    """Text for show_case.py: one question, the gold, and one or more runs' answers.

    Args:
        q: The question.
        gold: Result of the gold SQL.
        runs: Per run: (run name, raw output, extracted SQL, its result, bird, strict).
        rows: Rows to show per result.

    Returns:
        The printable report.
    """
    out = [
        f"=== q{q.qid}  database: {q.db_id}",
        f"\nQUESTION:\n  {q.question}",
        f"\nHINT:\n  {q.evidence or '(none)'}",
        f"\nGOLD SQL:\n{indent_block(q.sql)}",
        f"\nGOLD RESULT:\n{format_rows(gold, rows)}",
    ]
    for name, raw, sql, res, bird, strict in runs:
        if bird is None:
            verdict = "not scored (gold failed)"
        else:
            verdict = (
                f"BIRD rule {'correct' if bird else 'wrong'}, "
                f"strict rule {'correct' if strict else 'wrong'}"
            )
        out += [
            f"\n--- {name} ---",
            f"MODEL OUTPUT:\n{indent_block(raw)}",
            f"EXTRACTED SQL:\n{indent_block(sql) if sql else '  (no sql code block)'}",
            f"MODEL RESULT:\n{format_rows(res, rows)}",
            f"SCORE: {verdict}",
        ]
    return "\n".join(out)


def flip_report(
    a_name: str,
    b_name: str,
    a: dict[tuple[str, int], bool],
    b: dict[tuple[str, int], bool],
    db_of: dict[tuple[str, int], str],
    limit: int = 20,
) -> str:
    """Text for show_flips.py: paired counts, McNemar p, and which questions changed.

    Args:
        a_name: Name of run A.
        b_name: Name of run B.
        a: (split, qid) -> correct in A.
        b: (split, qid) -> correct in B.
        db_of: (split, qid) -> database id.
        limit: Ids to list per database and direction.

    Returns:
        The printable report.
    """
    c = paired_counts(a, b)
    p = mcnemar_exact(c.only_a, c.only_b)
    keys = sorted(a.keys() & b.keys())
    acc_a = sum(a[k] for k in keys) / len(keys) if keys else 0.0
    acc_b = sum(b[k] for k in keys) / len(keys) if keys else 0.0
    out = [
        f"A = {a_name}   B = {b_name}   (paired questions: {c.n})",
        f"accuracy A {acc_a:.1%}  ->  B {acc_b:.1%}",
        f"both right {c.both} | wrong->right (B fixed) {c.only_b} | "
        f"right->wrong (B broke) {c.only_a} | both wrong {c.neither}",
        f"McNemar exact p = {p:.4g}",
    ]
    if keys:
        a_lo, a_hi = bootstrap_accuracy_ci([a[k] for k in keys])
        b_lo, b_hi = bootstrap_accuracy_ci([b[k] for k in keys])
        diff, d_lo, d_hi = paired_bootstrap_diff_ci(a, b)
        out += [
            f"95% bootstrap CI: A {a_lo:.1%}-{a_hi:.1%} | B {b_lo:.1%}-{b_hi:.1%}",
            f"B - A = {diff:+.1%} (paired 95% CI {d_lo:+.1%} to {d_hi:+.1%})",
        ]
    directions = (
        ("WRONG -> RIGHT (B fixed)", [k for k in keys if not a[k] and b[k]]),
        ("RIGHT -> WRONG (B broke)", [k for k in keys if a[k] and not b[k]]),
    )
    for title, flipped in directions:
        out.append(f"\n{title}: {len(flipped)}")
        by_db: dict[str, list[tuple[str, int]]] = {}
        for k in flipped:
            by_db.setdefault(db_of.get(k, "?"), []).append(k)
        for db, ks in sorted(by_db.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            more = f" (+{len(ks) - limit} more)" if len(ks) > limit else ""
            out.append(f"  {db} ({len(ks)}): {paste_ids(ks[:limit])}{more}")
    return "\n".join(out)
