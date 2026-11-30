import math
import sqlite3
from pathlib import Path

import pytest

from text2sql_grpo.bird import Question
from text2sql_grpo.inspection import flip_report, format_rows, paste_ids, render_case
from text2sql_grpo.records import (
    EvalRecord,
    RolloutGroup,
    RolloutSample,
    group_advantages,
    read_eval_run,
    read_rollouts,
    write_jsonl,
)
from text2sql_grpo.scorer import ExecResult, execute_sql
from text2sql_grpo.stats import mcnemar_exact, paired_counts

# ---------- TRL advantage formula ----------


def test_advantages_use_sample_std_like_trl():
    adv = group_advantages([1, 0, 0, 1])
    expected = 0.5 / (math.sqrt(1 / 3) + 1e-4)  # sample std of [1,0,0,1] = sqrt(1/3)
    assert adv == pytest.approx([expected, -expected, -expected, expected])
    assert expected == pytest.approx(0.866, abs=1e-3)


def test_advantages_all_equal_is_zero_signal():
    assert group_advantages([1, 1, 1, 1]) == [0, 0, 0, 0]
    assert group_advantages([0.1] * 8) == pytest.approx([0] * 8)


def test_advantages_skip_unscorable():
    adv = group_advantages([1, None, 0])
    assert adv[1] == 0.0
    assert adv[0] == pytest.approx(-adv[2])
    assert group_advantages([None, None]) == [0.0, 0.0]


# ---------- McNemar ----------


def test_mcnemar_exact_known_values():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 5) == 1.0
    assert mcnemar_exact(10, 0) == pytest.approx(2 / 1024)
    assert mcnemar_exact(3, 7) == pytest.approx(2 * 176 / 1024)
    assert mcnemar_exact(7, 3) == mcnemar_exact(3, 7)


def test_paired_counts_only_on_shared_questions():
    a = {1: True, 2: True, 3: False, 4: False, 5: True}
    b = {1: True, 2: False, 3: True, 4: False}  # 5 missing from B
    c = paired_counts(a, b)
    assert (c.both, c.only_a, c.only_b, c.neither, c.n) == (1, 1, 1, 1, 4)


# ---------- record files ----------


def rec(qid, bird, split="test", db="toy"):
    return EvalRecord("run", qid, db, split, "raw", "SELECT 1", "correct", None, bird, bird)


def test_eval_run_round_trip_and_later_line_wins(tmp_path):
    path = tmp_path / "r.jsonl"
    write_jsonl(path, [rec(1, False), rec(2, True), rec(1, True, split="val")])
    write_jsonl(path, [rec(1, True)])  # resumed run re-answers test q1
    run = read_eval_run(path)
    assert run[("test", 1)].bird is True
    assert run[("val", 1)].bird is True  # same qid, other source: separate key
    assert len(run) == 3


def test_rollouts_round_trip(tmp_path):
    path = tmp_path / "rollouts.jsonl"
    s = RolloutSample("```sql\nSELECT 1\n```", "SELECT 1", "runs_wrong", None, 0.1)
    write_jsonl(path, [RolloutGroup("g", 5, 0, 42, "books", "grpo", [s, s])])
    (g,) = read_rollouts(path)
    assert g.step == 5 and g.qid == 42 and g.rewards == [0.1, 0.1]


# ---------- text output ----------


def test_format_rows_variants():
    assert format_rows(ExecResult(rows=[(1, None)])) == "  1 | NULL"
    assert format_rows(ExecResult(rows=[])) == "  (0 rows)"
    assert "query failed: boom" in format_rows(ExecResult(rows=None, error="boom"))
    assert "timed out" in format_rows(ExecResult(rows=None, timed_out=True, seconds=5))
    many = format_rows(ExecResult(rows=[(i,) for i in range(9)]), limit=2)
    assert "... 9 rows in total" in many


def test_render_case_shows_gold_and_both_runs(tmp_path: Path):
    db = tmp_path / "t.sqlite"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE t (x INTEGER)")
    con.executemany("INSERT INTO t VALUES (?)", [(1,), (2,)])
    con.commit()
    con.close()
    q = Question(7, "t", "Largest x?", "", "SELECT max(x) FROM t")
    gold = execute_sql(db, q.sql)
    runs = [
        (
            "base",
            "```sql\nSELECT min(x) FROM t\n```",
            "SELECT min(x) FROM t",
            execute_sql(db, "SELECT min(x) FROM t"),
            False,
            False,
        ),
        ("grpo", "no block", "", ExecResult(rows=None, error="empty"), False, False),
    ]
    text = render_case(q, gold, runs)
    assert "=== q7" in text and "HINT:\n  (none)" in text
    assert "GOLD RESULT:\n  2" in text
    assert "--- base ---" in text and "BIRD rule wrong" in text
    assert "(no sql code block)" in text


def test_flip_report_counts_and_ids():
    a = {("test", 1): False, ("test", 2): True, ("test", 3): False, ("val", 9): True}
    b = {("test", 1): True, ("test", 2): False, ("test", 3): True, ("val", 9): True}
    db_of = {("test", 1): "x", ("test", 2): "x", ("test", 3): "y", ("val", 9): "z"}
    text = flip_report("A", "B", a, b, db_of)
    assert "paired questions: 4" in text
    assert "wrong->right (B fixed) 2" in text and "right->wrong (B broke) 1" in text
    assert "x (1): 1" in text and "y (1): 3" in text
    assert "McNemar exact p = 1" in text


def test_paste_ids_marks_train_splits():
    assert paste_ids([("test", 390), ("val", 6318)]) == "390 val:6318"
