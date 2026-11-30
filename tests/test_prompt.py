import sqlite3
from pathlib import Path

import pytest

from text2sql_grpo import prompt
from text2sql_grpo.prompt import SYSTEM_PROMPT, build_messages, render_schema


@pytest.fixture
def db(tmp_path: Path) -> Path:
    path = tmp_path / "toy.sqlite"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE users (name TEXT, age INTEGER)")
    con.executemany(
        "INSERT INTO users VALUES (?, ?)",
        [("Ana", 35), ("Bo", 41), ("Cas", None), ("Dee", 30)],
    )
    con.execute('CREATE TABLE "odd name" (x TEXT)')
    con.execute('INSERT INTO "odd name" VALUES (?)', ("y" * 100,))
    con.commit()
    con.close()
    return path


def test_schema_has_ddl_and_three_example_rows(db):
    text = render_schema(db)
    assert "CREATE TABLE users (name TEXT, age INTEGER)" in text
    assert "/* 3 example rows from users:" in text
    assert "Cas\tNULL" in text
    assert "Dee" not in text  # only 3 rows


def test_schema_cuts_long_values_and_handles_quoted_table(db):
    text = render_schema(db)
    assert "example rows from odd name" in text
    assert "y" * 37 + "..." in text and "y" * 41 not in text


def test_schema_with_notes(db):
    text = render_schema(db, notes={"users": {"age": "age in years"}})
    assert "/* Column notes for users:\n- age: age in years\n*/" in text


def test_schema_without_rows(db):
    assert "example rows" not in render_schema(db, n_rows=0)


def test_messages_use_our_short_system_prompt():
    msgs = build_messages("SCHEMA", "How many?", "")
    assert msgs[0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert msgs[1]["content"] == "Schema:\nSCHEMA\n\nHint: (none)\n\nQuestion: How many?"
    assert "```sql" in SYSTEM_PROMPT


def test_tokenizer_is_loaded_with_regex_fix(monkeypatch):
    calls = {}

    class FakeAuto:
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            calls.update(kwargs, model_id=model_id)
            return "tok"

    import transformers

    monkeypatch.setattr(transformers, "AutoTokenizer", FakeAuto)
    assert prompt.load_tokenizer() == "tok"
    assert calls["fix_mistral_regex"] is True
    assert calls["model_id"] == prompt.MODEL_ID
