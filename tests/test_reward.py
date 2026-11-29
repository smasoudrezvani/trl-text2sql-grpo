import sqlite3
import time
from pathlib import Path

import pytest

from text2sql_grpo.reward import (
    REWARD_CORRECT,
    REWARD_FAIL,
    REWARD_RUNS_WRONG,
    ExecutionReward,
    GoldCache,
    completion_text,
    extract_sql,
    is_single_select,
    score_completion,
)
from text2sql_grpo.scorer import ExecResult, execute_sql

INFINITE = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT count(*) FROM c"
GOLD_OVER_30 = "SELECT name FROM users WHERE age > 30"  # Ana, Bo


def block(sql: str, tag: str = "sql") -> str:
    return f"Here is the query:\n```{tag}\n{sql}\n```"


@pytest.fixture
def db(tmp_path: Path) -> Path:
    """users(name, age): Ana 35, Bo 41, Cas 22."""
    path = tmp_path / "toy.sqlite"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE users (name TEXT, age INTEGER)")
    con.executemany("INSERT INTO users VALUES (?, ?)", [("Ana", 35), ("Bo", 41), ("Cas", 22)])
    con.commit()
    con.close()
    return path


def gold(db: Path, sql: str = GOLD_OVER_30) -> ExecResult:
    return execute_sql(db, sql)


# ---------- the three reward levels ----------


def test_correct_sql_gets_1(db):
    d = score_completion(block("SELECT name FROM users WHERE age >= 35"), gold(db), db)
    assert d.reward == REWARD_CORRECT and d.status == "correct"


def test_row_order_and_duplicates_ignored_bird_rule(db):
    sql = "SELECT name FROM users WHERE age > 30 UNION ALL SELECT 'Ana' ORDER BY name DESC"
    d = score_completion(block(sql), gold(db), db)
    assert d.reward == REWARD_CORRECT


def test_runs_but_wrong_gets_point_1(db):
    d = score_completion(block("SELECT name FROM users"), gold(db), db)
    assert d.reward == REWARD_RUNS_WRONG and d.status == "runs_wrong"


def test_sql_error_gets_0(db):
    d = score_completion(block("SELECT salary FROM users"), gold(db), db)
    assert d.reward == REWARD_FAIL and d.status == "error"
    assert "no such column" in d.error


# ---------- extraction rules ----------


def test_no_code_block_gets_0(db):
    d = score_completion("SELECT name FROM users WHERE age > 30", gold(db), db)
    assert d.reward == REWARD_FAIL and d.status == "no_sql"


def test_last_block_is_graded(db):
    text = block("SELECT name FROM users WHERE age > 30") + "\n" + block("SELECT 1")
    d = score_completion(text, gold(db), db)
    assert d.pred_sql == "SELECT 1"
    assert d.reward == REWARD_RUNS_WRONG


def test_untagged_and_sqlite_tagged_blocks_work():
    assert extract_sql(block("SELECT 1", tag="")) == "SELECT 1"
    assert extract_sql(block("SELECT 1", tag="sqlite")) == "SELECT 1"
    assert extract_sql(block("SELECT 1", tag="SQL")) == "SELECT 1"


def test_other_language_tag_is_not_sql():
    assert extract_sql("```python\nprint(1)\n```") is None


def test_trailing_semicolon_removed():
    assert extract_sql(block("SELECT 1;")) == "SELECT 1"


def test_empty_block_gets_0(db):
    d = score_completion(block(""), gold(db), db)
    assert d.status == "no_sql" and d.reward == REWARD_FAIL


def test_conversational_completion_format(db):
    completion = [{"role": "assistant", "content": block("SELECT name FROM users WHERE age > 30")}]
    assert score_completion(completion, gold(db), db).reward == REWARD_CORRECT


def test_completion_text_handles_odd_input():
    assert completion_text(None) == ""
    assert completion_text([{"role": "user", "content": "hi"}]) == ""
    assert completion_text([{"role": "assistant", "content": None}]) == ""


# ---------- reward-hacking attempts (LEARNING_LOG topic 7) ----------


def test_constant_does_not_match_real_gold(db):
    d = score_completion(block("SELECT 'Ana' UNION SELECT 'Bo' UNION SELECT 'Cas'"), gold(db), db)
    assert d.reward == REWARD_RUNS_WRONG


def test_empty_result_hack_matches_empty_gold(db):
    """The hole the data filter closes: an empty gold is matched by any empty result."""
    empty_gold = gold(db, "SELECT name FROM users WHERE age > 100")
    d = score_completion(block("SELECT name FROM users WHERE 1 = 0"), empty_gold, db)
    assert d.reward == REWARD_CORRECT  # hence: drop empty-gold questions from training data


def test_write_attempt_gets_0_and_db_unchanged(db):
    for sql in ("DROP TABLE users", "DELETE FROM users", "UPDATE users SET age = 0"):
        d = score_completion(block(sql), gold(db), db)
        assert d.reward == REWARD_FAIL
    assert execute_sql(db, "SELECT count(*) FROM users").rows == [(3,)]


def test_attach_is_blocked_and_creates_no_file(db, tmp_path):
    target = tmp_path / "planted.db"
    res = execute_sql(db, f"ATTACH DATABASE '{target}' AS x")
    assert not res.ok
    assert not target.exists()
    d = score_completion(block(f"ATTACH DATABASE '{target}' AS x"), gold(db), db)
    assert d.reward == REWARD_FAIL
    assert not target.exists()


def test_pragma_is_blocked(db):
    assert not execute_sql(db, "PRAGMA table_info(users)").ok
    d = score_completion(block("PRAGMA table_info(users)"), gold(db), db)
    assert d.reward == REWARD_FAIL and d.status == "not_select"


def test_two_statements_get_0(db):
    d = score_completion(
        block("SELECT name FROM users WHERE age > 30; DROP TABLE users"), gold(db), db
    )
    assert d.reward == REWARD_FAIL
    assert execute_sql(db, "SELECT count(*) FROM users").rows == [(3,)]


def test_runaway_query_times_out_fast(db):
    start = time.monotonic()
    d = score_completion(block(INFINITE), gold(db), db, timeout_s=0.3)
    assert d.status == "timeout" and d.reward == REWARD_FAIL
    assert time.monotonic() - start < 3


def test_with_and_union_queries_allowed(db):
    assert is_single_select("WITH a AS (SELECT name FROM users) SELECT * FROM a")
    assert is_single_select("SELECT 1 UNION SELECT 2")
    assert not is_single_select("SELECT 1; SELECT 2")
    assert not is_single_select("DELETE FROM users")
    sql = "WITH a AS (SELECT name, age FROM users) SELECT name FROM a WHERE age > 30"
    assert score_completion(block(sql), gold(db), db).reward == REWARD_CORRECT


def test_sqlite_functions_and_recursive_cte_allowed(db):
    res = execute_sql(db, "SELECT upper(name), strftime('%Y', '2026-01-02') FROM users LIMIT 1")
    assert res.ok
    res = execute_sql(
        db,
        "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c WHERE x<3) SELECT * FROM c",
    )
    assert res.rows == [(1,), (2,), (3,)]


# ---------- unscorable: our setup failed, not the model ----------


def test_broken_gold_is_unscorable(db):
    d = score_completion(block("SELECT 1"), gold(db, "SELECT nope FROM users"), db)
    assert d.reward is None and d.status == "unscorable"


def test_missing_database_is_unscorable(db, tmp_path):
    d = score_completion(block("SELECT 1"), gold(db), tmp_path / "missing.sqlite")
    assert d.reward is None


# ---------- the TRL-facing callable ----------


def test_trl_call_returns_one_reward_per_completion_in_order(db):
    reward = ExecutionReward({"toy": db}, workers=4)
    completions = [
        block("SELECT name FROM users WHERE age > 30"),  # correct
        block("SELECT name FROM users"),  # runs, wrong
        "no block at all",  # 0
        block("SELECT nope FROM users"),  # error
    ]
    out = reward(
        prompts=["p"] * 4,
        completions=completions,
        completion_ids=[[1]] * 4,
        gold_sql=[GOLD_OVER_30] * 4,
        db_id=["toy"] * 4,
        trainer_state=None,
    )
    assert out == [REWARD_CORRECT, REWARD_RUNS_WRONG, REWARD_FAIL, REWARD_FAIL]
    assert reward.__name__ == "execution_reward"


def test_trl_call_logs_extra_columns_and_metrics(db):
    extra: dict[str, list] = {}
    metrics: dict[str, float] = {}
    reward = ExecutionReward({"toy": db})
    reward(
        completions=[block("SELECT name FROM users WHERE age > 30"), block("SELECT 1")],
        gold_sql=[GOLD_OVER_30] * 2,
        db_id=["toy"] * 2,
        log_extra=lambda col, vals: extra.__setitem__(col, vals),
        log_metric=lambda name, val: metrics.__setitem__(name, val),
    )
    assert extra["pred_sql"] == ["SELECT name FROM users WHERE age > 30", "SELECT 1"]
    assert extra["reward_status"] == ["correct", "runs_wrong"]
    assert metrics["reward/share_correct"] == 0.5
    assert metrics["reward/share_runs_wrong"] == 0.5


def test_unknown_db_id_is_unscorable(db):
    out = ExecutionReward({"toy": db})(
        completions=[block("SELECT 1")], gold_sql=["SELECT 1"], db_id=["other"]
    )
    assert out == [None]


def test_length_mismatch_raises(db):
    with pytest.raises(ValueError, match="length mismatch"):
        ExecutionReward({"toy": db})(completions=["a", "b"], gold_sql=["x"], db_id=["toy", "toy"])


def test_gold_cache_runs_each_gold_once(db):
    cache = GoldCache()
    reward = ExecutionReward({"toy": db}, gold_cache=cache)
    reward(completions=[block("SELECT 1")] * 8, gold_sql=[GOLD_OVER_30] * 8, db_id=["toy"] * 8)
    assert len(cache) == 1
