import pytest

from text2sql_grpo.generation import generate
from text2sql_grpo.groups import group_stats
from text2sql_grpo.records import RolloutGroup, RolloutSample


def grp(*rewards, status="runs_wrong"):
    samples = [
        RolloutSample("t", "SELECT 1", "correct" if r == 1 else status, None, r) for r in rewards
    ]
    return RolloutGroup("r", 0, 0, 1, "db", "grpo", samples)


def test_group_stats_counts_useful_and_flat_groups():
    groups = [grp(1, 0, 0.1, 0), grp(1, 1, 1, 1), grp(0, 0, 0, 0), grp(0.1, 0.1, 0, 0)]
    s = group_stats(groups, cut_off=2)
    assert s["groups"] == 4 and s["samples"] == 16
    assert s["useful_group_share"] == 0.5  # first and last mix rewards
    assert s["all_correct_group_share"] == 0.25
    assert s["no_correct_group_share"] == 0.5  # third and fourth have no 1.0
    assert s["mean_reward"] == pytest.approx((1 + 0.1 + 4 + 0.2) / 16, abs=1e-4)
    assert s["cut_off_share"] == 0.125
    assert s["status_shares"]["correct"] == 5 / 16


def test_group_stats_ignores_unscorable_when_judging_flat():
    assert group_stats([grp(1, None, 1)])["useful_group_share"] == 0.0


def test_group_stats_empty():
    assert group_stats([])["useful_group_share"] == 0.0


def test_generate_rejects_greedy_with_several_samples():
    with pytest.raises(ValueError, match="greedy"):
        generate("hf", "m", None, [], tok_id="t", n=8, temperature=0.0)
