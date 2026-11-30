"""Prompt for every stage (base eval, SFT, GRPO, test): design decision 4 + system prompt A.

* System message: the cookbook's short SQLite rules (replaces Ministral's ~530-token default).
* User message: schema (CREATE TABLE + 3 example rows per table [+ column notes]), hint,
  question.
* The tokenizer is always loaded with ``fix_mistral_regex=True`` (without it the Ministral
  tokenizer splits text wrongly; transformers warns about this).

``render_schema`` is adapted from mistral-text2sql-cookbook (src/text2sql_eval/schema.py,
commit dd0585b): the distractor / retrieval options were removed.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

MODEL_ID = "mistralai/Ministral-3-3B-Instruct-2512-BF16"
MAX_VALUE_CHARS = 40

SYSTEM_PROMPT = (
    "You are an expert SQLite analyst. Given a database schema, an optional hint, and a "
    "question, write ONE SQLite query that answers the question.\n"
    "Rules:\n"
    "- Use only tables and columns that exist in the schema.\n"
    "- Quote identifiers that contain spaces or special characters with backticks.\n"
    "- Return exactly the columns the question asks for, in the order it asks for them.\n"
    "- Reply with the SQL inside a single ```sql code block and nothing else."
)


def _short(value: object) -> str:
    """Format one cell value for the prompt, cutting long text."""
    if value is None:
        return "NULL"
    text = str(value).replace("\n", " ")
    return text if len(text) <= MAX_VALUE_CHARS else text[: MAX_VALUE_CHARS - 3] + "..."


def render_schema(
    db_path: Path, n_rows: int = 3, notes: dict[str, dict[str, str]] | None = None
) -> str:
    """Describe all tables as CREATE TABLE statements, each followed by a few example rows.

    Args:
        db_path: Path to the ``.sqlite`` file.
        n_rows: Example rows per table (0 = none).
        notes: Optional column notes ``{table: {column: note}}`` added after each table.

    Returns:
        Schema text for the prompt.
    """
    con = sqlite3.connect(f"{Path(db_path).resolve().as_uri()}?mode=ro", uri=True)
    parts = []
    try:
        tables = con.execute(
            "SELECT name, sql FROM sqlite_master "
            "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' AND sql IS NOT NULL"
        ).fetchall()
        for name, ddl in tables:
            block = ddl.strip()
            if n_rows > 0:
                quoted = '"' + name.replace('"', '""') + '"'
                cur = con.execute(f"SELECT * FROM {quoted} LIMIT ?", (n_rows,))
                cols = [d[0] for d in cur.description]
                rows = cur.fetchall()
                lines = ["\t".join(cols)] + ["\t".join(_short(v) for v in r) for r in rows]
                block += f"\n/* {len(rows)} example rows from {name}:\n" + "\n".join(lines) + "\n*/"
            if notes and notes.get(name):
                lines = [f"- {c}: {n}" for c, n in notes[name].items()]
                block += f"\n/* Column notes for {name}:\n" + "\n".join(lines) + "\n*/"
            parts.append(block)
    finally:
        con.close()
    return "\n\n".join(parts)


def build_messages(schema: str, question: str, evidence: str) -> list[dict[str, str]]:
    """Build the chat messages for one question.

    Args:
        schema: Rendered schema text (with or without notes).
        question: Natural-language question.
        evidence: BIRD hint (may be empty).

    Returns:
        A system and a user message.
    """
    hint = evidence.strip() or "(none)"
    user = f"Schema:\n{schema}\n\nHint: {hint}\n\nQuestion: {question}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def load_tokenizer(model_id: str = MODEL_ID, **kwargs: Any) -> Any:  # noqa: ANN401
    """Load the Ministral tokenizer with the regex fix switched on.

    Args:
        model_id: Hugging Face model id or local path.
        **kwargs: Passed on to ``AutoTokenizer.from_pretrained``.

    Returns:
        The tokenizer.
    """
    from transformers import AutoTokenizer

    kwargs.setdefault("fix_mistral_regex", True)
    return AutoTokenizer.from_pretrained(model_id, **kwargs)


def count_prompt_tokens(tokenizer: Any, messages: list[dict[str, str]]) -> int:  # noqa: ANN401
    """Number of tokens the model sees for these messages (chat template + generation prompt).

    Args:
        tokenizer: Tokenizer from :func:`load_tokenizer`.
        messages: Chat messages.

    Returns:
        Token count.
    """
    enc = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_dict=True
    )
    return len(enc["input_ids"])
