import json
from pathlib import Path

from text2sql_grpo.bird import Question
from text2sql_grpo.datasets import (
    answer_block,
    db_path,
    fixed_subset,
    make_row,
    read_rows,
    schema_text,
    write_rows,
)
from text2sql_grpo.prompt import SYSTEM_PROMPT
from text2sql_grpo.reward import extract_sql

Q = Question(42, "books", "How many books?", "book = row in books", "SELECT count(*) FROM books;")


def test_sft_row_has_prompt_completion_and_reward_columns():
    row = make_row(Q, "sft", "SCHEMA", with_completion=True)
    assert row["prompt"][0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert row["prompt"][1]["role"] == "user" and "SCHEMA" in row["prompt"][1]["content"]
    assert row["completion"] == [{"role": "assistant", "content": answer_block(Q.sql)}]
    assert (row["gold_sql"], row["db_id"], row["qid"], row["split"]) == (Q.sql, "books", 42, "sft")


def test_grpo_row_has_no_completion():
    assert "completion" not in make_row(Q, "grpo", "S", with_completion=False)


def test_sft_target_is_graded_correctly_by_our_own_extractor():
    """The answer we teach in SFT must be exactly what the reward extracts."""
    assert extract_sql(answer_block(Q.sql)) == "SELECT count(*) FROM books"


def test_rows_round_trip(tmp_path):
    rows = [make_row(Q, "sft", "S", True), make_row(Q, "val", "S", False)]
    assert write_rows(tmp_path / "d.jsonl", rows) == 2
    assert list(read_rows(tmp_path / "d.jsonl")) == rows


def test_fixed_subset_is_reproducible():
    a = fixed_subset(range(645), 200, seed=0)
    assert a == fixed_subset(reversed(range(645)), 200, seed=0)
    assert len(a) == 200 and a == sorted(a)
    assert fixed_subset([1, 2], 200) == [1, 2]


def test_schema_text_reads_train_and_test_cache_entries(tmp_path: Path):
    (tmp_path / "books.json").write_text(json.dumps({"plain": "P", "notes": "N"}))
    (tmp_path / "test__books.json").write_text(json.dumps({"plain": "TP", "notes": "TN"}))
    assert schema_text("books", "grpo", cache=tmp_path) == "N"
    assert schema_text("books", "grpo", with_notes=False, cache=tmp_path) == "P"
    assert schema_text("books", "test", cache=tmp_path) == "TN"


def test_db_path_layout(tmp_path):
    assert db_path("books", "grpo", train_dbs=tmp_path) == tmp_path / "books.sqlite"
    assert db_path("x", "test", test_dbs=tmp_path) == tmp_path / "x" / "x.sqlite"


def test_dev_split_has_its_own_databases_and_cache(tmp_path):
    # 5 of dev.zip's databases differ from the mini-dev copies, so dev must not read test's
    (tmp_path / "test__books.json").write_text(json.dumps({"plain": "TP", "notes": "TN"}))
    (tmp_path / "dev__books.json").write_text(json.dumps({"plain": "DP", "notes": "DN"}))
    assert schema_text("books", "dev", cache=tmp_path) == "DN"
    assert schema_text("books", "test", cache=tmp_path) == "TN"
    test_dbs, dev_dbs = tmp_path / "t", tmp_path / "d"
    assert db_path("x", "dev", test_dbs=test_dbs, dev_dbs=dev_dbs) == dev_dbs / "x" / "x.sqlite"
    assert db_path("x", "test", test_dbs=test_dbs, dev_dbs=dev_dbs) == test_dbs / "x" / "x.sqlite"


def test_build_dev_schemas_writes_dev_entries(tmp_path):
    import importlib.util
    import sqlite3

    spec = importlib.util.spec_from_file_location(
        "build_datasets", Path(__file__).resolve().parents[1] / "scripts/build_datasets.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    folder = tmp_path / "dbs" / "books"
    folder.mkdir(parents=True)
    con = sqlite3.connect(folder / "books.sqlite")
    con.execute("create table book (id integer primary key, title text)")
    con.execute("insert into book values (1, 'Dune')")
    con.commit()
    con.close()
    cache = tmp_path / "cache"
    assert mod.build_dev_schemas(tmp_path / "dbs", cache) == 1
    assert "book" in json.loads((cache / "dev__books.json").read_text(encoding="utf-8"))["plain"]
    assert mod.build_dev_schemas(tmp_path / "dbs", cache) == 0  # existing entries are kept


def test_filter_by_prompt_tokens_keeps_short_prompts():
    from text2sql_grpo.datasets import filter_by_prompt_tokens

    class FakeTok:
        def apply_chat_template(self, messages, **kwargs):
            return {"input_ids": list(range(len(messages[1]["content"])))}

    rows = [make_row(Q, "grpo", "S" * n, False) for n in (10, 500, 50)]
    sizes = [len(r["prompt"][1]["content"]) for r in rows]
    kept = filter_by_prompt_tokens(rows, FakeTok(), max_tokens=sizes[2])
    assert kept == [rows[0], rows[2]]
