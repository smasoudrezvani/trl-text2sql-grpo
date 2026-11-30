"""Train / validation split of BIRD train (design: PROGRESS.md "PHASE 1 DESIGN" item 2).

1. Filter (Arctic-style): keep a question only if its gold SQL ran, returned at least one
   row, finished within ``max_seconds``, and its database is not dropped.
2. Validation: ``n_val_dbs`` whole databases, chosen at random with a fixed seed.
3. The remaining questions are shuffled with the same seed and split 50/50 into SFT and GRPO
   (by question: both halves see the same databases, never the same question).

All functions are pure (no file access), so they are tested without any database.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

# The 6 train databases > 2 GB, dropped on 2026-11-29 (72% of the bytes, 6.6% of the questions).
DROPPED_DBS = frozenset(
    {
        "bike_share_1",
        "codebase_comments",
        "donor",
        "movie_platform",
        "world_development_indicators",
        "language_corpus",
    }
)
MAX_GOLD_SECONDS = 5.0
N_VAL_DBS = 7
SEED = 0


@dataclass
class FilterResult:
    """Questions that passed the filter, plus why the others were dropped.

    Attributes:
        kept: Question id -> database id, for kept questions.
        dropped: Reason -> number of questions dropped for it.
    """

    kept: dict[int, str] = field(default_factory=dict)
    dropped: Counter[str] = field(default_factory=Counter)


def filter_questions(
    profile: Iterable[Mapping[str, object]],
    drop_dbs: Iterable[str] = DROPPED_DBS,
    max_seconds: float = MAX_GOLD_SECONDS,
) -> FilterResult:
    """Apply the Arctic-style filters to the gold-query profile.

    Args:
        profile: Rows from ``data/interim/train_gold_profile.jsonl`` (qid, db_id, ok,
            timed_out, seconds, n_rows).
        drop_dbs: Databases to leave out entirely.
        max_seconds: Gold queries slower than this are dropped.

    Returns:
        Kept questions and drop counts. A question is counted under the FIRST reason that
        applies, in this order: dropped_db, timeout, failed, empty, slow.
    """
    drop = set(drop_dbs)
    out = FilterResult()
    for row in profile:
        qid, db_id = int(row["qid"]), str(row["db_id"])
        if db_id in drop:
            out.dropped["dropped_db"] += 1
        elif row.get("timed_out"):
            out.dropped["timeout"] += 1
        elif not row.get("ok"):
            out.dropped["failed"] += 1
        elif row.get("n_rows") == 0:
            out.dropped["empty"] += 1
        elif float(row.get("seconds") or 0.0) > max_seconds:
            out.dropped["slow"] += 1
        else:
            out.kept[qid] = db_id
    return out


def trivial_kind(rows: Sequence[Sequence[object]] | None) -> str | None:
    """Classify a gold result that a wrong query could match by accident.

    An aggregate over an empty selection returns 0 (COUNT) or NULL (SUM, AVG, MIN, MAX), so
    a query whose filter matches nothing still returns ``(0,)`` or ``(NULL,)``. A lazy
    ``SELECT 1`` returns ``(1,)``.

    Args:
        rows: Result rows of the gold query.

    Returns:
        "null" (one row, all NULL), "zero", "one" or "empty_string" (one row, one value), or
        None if the result is not trivial.
    """
    if rows is None or len(rows) != 1:
        return None
    (row,) = rows
    if len(row) >= 1 and all(v is None for v in row):
        return "null"
    if len(row) != 1:
        return None
    (v,) = row
    if isinstance(v, bool):
        v = int(v)
    if isinstance(v, int | float) and v == 0:
        return "zero"
    if isinstance(v, int | float) and v == 1:
        return "one"
    if isinstance(v, str) and v.strip() == "":
        return "empty_string"
    return None


def choose_val_dbs(db_ids: Iterable[str], n: int = N_VAL_DBS, seed: int = SEED) -> list[str]:
    """Pick ``n`` validation databases at random (same seed -> same choice).

    Args:
        db_ids: Candidate database ids (order does not matter; they are sorted first).
        n: How many to pick.
        seed: Random seed.

    Returns:
        The chosen ids, sorted.

    Raises:
        ValueError: If there are fewer than ``n`` + 1 candidates (training needs at least one).
    """
    candidates = sorted(set(db_ids))
    if len(candidates) <= n:
        raise ValueError(f"need more than {n} databases, got {len(candidates)}")
    return sorted(random.Random(seed).sample(candidates, n))


def split_half(qids: Iterable[int], seed: int = SEED) -> tuple[list[int], list[int]]:
    """Shuffle question ids with a fixed seed and cut them in half.

    Args:
        qids: Question ids (order does not matter; they are sorted first).
        seed: Random seed.

    Returns:
        (first half, second half), each sorted. With an odd count the first half is one larger.
    """
    ids = sorted(set(qids))
    random.Random(seed).shuffle(ids)
    cut = (len(ids) + 1) // 2
    return sorted(ids[:cut]), sorted(ids[cut:])


@dataclass(frozen=True)
class Splits:
    """The three id lists and how they were made.

    Attributes:
        seed: Random seed used.
        val_dbs: Validation database ids.
        val: Validation question ids.
        sft: SFT question ids.
        grpo: GRPO question ids.
    """

    seed: int
    val_dbs: list[str]
    val: list[int]
    sft: list[int]
    grpo: list[int]


def make_splits(kept: Mapping[int, str], n_val_dbs: int = N_VAL_DBS, seed: int = SEED) -> Splits:
    """Build the validation / SFT / GRPO split from the kept questions.

    Args:
        kept: Question id -> database id (output of :func:`filter_questions`).
        n_val_dbs: Number of whole databases for validation.
        seed: Random seed (used for both the database pick and the 50/50 shuffle).

    Returns:
        The splits.
    """
    val_dbs = choose_val_dbs(kept.values(), n_val_dbs, seed)
    val_set = set(val_dbs)
    val = sorted(q for q, db in kept.items() if db in val_set)
    sft, grpo = split_half((q for q, db in kept.items() if db not in val_set), seed)
    return Splits(seed=seed, val_dbs=val_dbs, val=val, sft=sft, grpo=grpo)


def drop_trivial(splits: Splits, trivial_qids: Iterable[int]) -> Splits:
    """Remove questions with a trivial gold answer from GRPO and validation (not SFT).

    Decided 2026-11-30 (option A): in GRPO and validation a wrong query could earn "correct"
    by accident (a filter matching nothing returns 0; a lazy ``SELECT 1`` returns 1). SFT only
    imitates the gold SQL, so those questions stay there.

    Args:
        splits: Splits from :func:`make_splits`.
        trivial_qids: Question ids whose gold result is trivial (see :func:`trivial_kind`).

    Returns:
        New splits with those ids removed from ``val`` and ``grpo``.
    """
    drop = set(trivial_qids)
    return Splits(
        seed=splits.seed,
        val_dbs=splits.val_dbs,
        val=[q for q in splits.val if q not in drop],
        sft=splits.sft,
        grpo=[q for q in splits.grpo if q not in drop],
    )


MAX_TRAIN_PROMPT_TOKENS = 10_000


def drop_long_prompts(
    splits: Splits, prompt_tokens: Mapping[int, int], max_tokens: int = MAX_TRAIN_PROMPT_TOKENS
) -> Splits:
    """Remove SFT and GRPO questions whose prompt is longer than ``max_tokens``.

    Decided 2026-11-30 (option A): the cap sits just above the longest test prompt (9,687
    tokens with notes), so no training prompt is longer than what the model sees at test time.
    It removes the two very wide schemas (works_cycles, hockey). Validation is not touched.

    Args:
        splits: Splits to filter.
        prompt_tokens: Question id -> prompt length in tokens (with column notes).
        max_tokens: Longest allowed training prompt.

    Returns:
        New splits with long SFT/GRPO questions removed.

    Raises:
        KeyError: If a SFT/GRPO question has no token count.
    """

    def keep(ids: list[int]) -> list[int]:
        return [q for q in ids if prompt_tokens[q] <= max_tokens]

    return Splits(splits.seed, splits.val_dbs, splits.val, keep(splits.sft), keep(splits.grpo))


def check_splits(splits: Splits, qid_to_db: Mapping[int, str], test_dbs: Sequence[str]) -> None:
    """Raise if the splits break any rule.

    Rules: no question in two splits; no validation database in SFT or GRPO; no test
    database anywhere; every id is known.

    Args:
        splits: The splits to check.
        qid_to_db: Question id -> database id for all known questions.
        test_dbs: Database ids of the test set (BIRD mini-dev).

    Raises:
        ValueError: On the first broken rule.
    """
    parts = {"val": splits.val, "sft": splits.sft, "grpo": splits.grpo}
    seen: dict[int, str] = {}
    for name, ids in parts.items():
        for q in ids:
            if q not in qid_to_db:
                raise ValueError(f"unknown question id {q} in {name}")
            if q in seen:
                raise ValueError(f"question {q} is in both {seen[q]} and {name}")
            seen[q] = name
    dbs = {name: {qid_to_db[q] for q in ids} for name, ids in parts.items()}
    leak = dbs["val"] & (dbs["sft"] | dbs["grpo"])
    if leak:
        raise ValueError(f"validation databases also in training: {sorted(leak)}")
    test_leak = set(test_dbs) & (dbs["val"] | dbs["sft"] | dbs["grpo"])
    if test_leak:
        raise ValueError(f"test databases in the splits: {sorted(test_leak)}")
