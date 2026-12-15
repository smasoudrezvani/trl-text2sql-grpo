import json
import sqlite3
from pathlib import Path

import pytest

from text2sql_grpo.evaluation import score_answer, summarize
from text2sql_grpo.records import read_rollouts
from text2sql_grpo.reward import ExecutionReward, RewardDetail
from text2sql_grpo.rollout_log import RolloutLogger
from text2sql_grpo.training import (
    LM_LORA_TARGETS,
    last_checkpoint,
    load_config,
    write_manifest,
)

GOLD = "SELECT name FROM users WHERE age > 30"


@pytest.fixture
def db(tmp_path: Path) -> Path:
    path = tmp_path / "toy.sqlite"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE users (name TEXT, age INTEGER)")
    con.executemany("INSERT INTO users VALUES (?, ?)", [("Ana", 35), ("Bo", 41), ("Cas", 22)])
    con.commit()
    con.close()
    return path


def block(sql: str) -> str:
    return f"```sql\n{sql}\n```"


# ---------- rollout logger ----------


def detail(reward: float) -> RewardDetail:
    return RewardDetail(reward, "correct" if reward == 1 else "runs_wrong", "SELECT 1")


def test_rollout_logger_groups_rows_by_g(tmp_path):
    log = RolloutLogger(tmp_path / "r.jsonl", "run", num_generations=2)
    n = log.log(
        3,
        ["a", "b", "c", "d"],
        [detail(1), detail(0.1)] * 2,
        [7, 7, 9, 9],
        ["x", "x", "y", "y"],
        ["grpo"] * 4,
    )
    assert n == 2
    g0, g1 = read_rollouts(tmp_path / "r.jsonl")
    assert (g0.step, g0.prompt_index, g0.qid, g0.db_id) == (3, 0, 7, "x")
    assert (g1.prompt_index, g1.qid) == (1, 9)
    assert g1.rewards == [1, 0.1] and [s.raw_output for s in g1.samples] == ["c", "d"]


def test_rollout_logger_schedule():
    log = RolloutLogger(Path("unused"), "run", 2, first_steps=20, every=10)
    assert [s for s in range(45) if log.should_log(s)] == list(range(20)) + [20, 30, 40]


def test_rollout_logger_rejects_partial_groups(tmp_path):
    with pytest.raises(ValueError):
        RolloutLogger(tmp_path / "r.jsonl", "run", 4).log(
            0, ["a"] * 3, [detail(1)] * 3, [1] * 3, ["x"] * 3, ["grpo"] * 3
        )


def test_truncate_from_drops_groups_after_checkpoint(tmp_path):
    log = RolloutLogger(tmp_path / "r.jsonl", "run", 1)
    for step in range(5):
        log.log(step, ["a"], [detail(1)], [step], ["x"], ["grpo"])
    assert log.truncate_from(3) == 2
    assert [g.step for g in read_rollouts(tmp_path / "r.jsonl")] == [0, 1, 2]
    assert RolloutLogger(tmp_path / "none.jsonl", "run", 1).truncate_from(1) == 0


def test_reward_writes_rollouts_with_trl_kwargs(db, tmp_path):
    class State:
        global_step = 4

    log = RolloutLogger(tmp_path / "r.jsonl", "run", num_generations=2)
    reward = ExecutionReward({"toy": db}, rollout_logger=log)
    out = reward(
        completions=[block(GOLD), block("SELECT 1")],
        gold_sql=[GOLD] * 2,
        db_id=["toy"] * 2,
        qid=[11, 11],
        split=["grpo", "grpo"],
        trainer_state=State(),
    )
    assert out == [1.0, 0.1]
    (g,) = read_rollouts(tmp_path / "r.jsonl")
    assert (g.step, g.qid, g.split, g.rewards) == (4, 11, "grpo", [1.0, 0.1])


# ---------- evaluation scoring ----------


def test_score_answer_statuses(db):
    def s(raw):
        return score_answer("r", 1, "toy", "test", raw, GOLD, db)

    assert s(block("SELECT name FROM users WHERE age >= 35")).status == "correct"
    assert s(block("SELECT name FROM users")).status == "runs_wrong"
    assert s("no block").status == "no_sql"
    assert s(block("PRAGMA table_info(users)")).status == "not_select"
    assert s(block("SELECT nope FROM users")).status == "error"
    ok = s(block("SELECT name FROM users WHERE age > 30 ORDER BY name DESC"))
    assert ok.bird and ok.strict  # gold has no ORDER BY, so order does not matter


def test_score_answer_broken_gold_is_unscorable_and_counts_as_wrong(db):
    r = score_answer("r", 1, "toy", "test", block("SELECT 1"), "SELECT nope FROM users", db)
    assert r.status == "unscorable" and not r.bird and not r.strict
    assert r.error.startswith("gold:")
    s = summarize([r, score_answer("r", 2, "toy", "test", block(GOLD), GOLD, db)])
    assert s["n"] == 2 and s["ex_bird"] == 0.5  # stays in the denominator, like BIRD's script


def test_summarize(db):
    recs = [
        score_answer("r", i, "toy", "test", raw, GOLD, db)
        for i, raw in enumerate([block(GOLD), block("SELECT 1"), "x", block(GOLD)])
    ]
    s = summarize(recs, model="m")
    assert s["n"] == 4 and s["ex_bird"] == 0.5 and s["model"] == "m"
    assert s["status_counts"] == {"correct": 2, "runs_wrong": 1, "no_sql": 1}
    assert s["ex_bird_ci95"][0] <= 0.5 <= s["ex_bird_ci95"][1]


# ---------- training helpers ----------


def test_lora_targets_language_model_only():
    import re

    pat = re.compile(LM_LORA_TARGETS)
    assert pat.fullmatch("model.layers.0.self_attn.q_proj")  # text-only model (since GPU step 1)
    assert pat.fullmatch("model.layers.25.mlp.gate_proj")
    assert pat.fullmatch("model.language_model.layers.0.self_attn.q_proj")
    assert pat.fullmatch("model.language_model.layers.25.mlp.down_proj")
    assert not pat.fullmatch("model.vision_tower.transformer.layers.0.attention.q_proj")
    assert not pat.fullmatch("model.vision_tower.transformer.layers.0.feed_forward.gate_proj")
    assert not pat.fullmatch("model.multi_modal_projector.linear_1")
    assert not pat.fullmatch("lm_head")


def test_config_checkpoint_and_manifest(tmp_path):
    (tmp_path / "c.yaml").write_text("run: {name: x}\ntraining: {max_steps: 2}\n")
    assert load_config(tmp_path / "c.yaml")["training"]["max_steps"] == 2
    assert last_checkpoint(tmp_path) is None
    for n in (2, 10, 4):
        (tmp_path / f"checkpoint-{n}").mkdir()
    (tmp_path / "checkpoint-final").mkdir()
    assert last_checkpoint(tmp_path).name == "checkpoint-10"
    m = json.loads(write_manifest(tmp_path / "run", {"a": 1}, stage="sft").read_text())
    assert m["config"] == {"a": 1} and m["stage"] == "sft"
    assert "torch" in m["versions"] and "git_commit" in m


def test_time_limit_stops_and_saves_after_the_budget():
    from types import SimpleNamespace

    from text2sql_grpo.training import TimeLimit

    control = SimpleNamespace(should_save=False, should_training_stop=False)
    state = SimpleNamespace(global_step=7)
    assert not TimeLimit(1.0).on_step_end(None, state, control).should_training_stop
    out = TimeLimit(0.0).on_step_end(None, state, control)  # budget already used up
    assert out.should_training_stop and out.should_save
