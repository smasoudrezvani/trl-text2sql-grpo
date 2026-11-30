import pytest

from text2sql_grpo.stats import bootstrap_accuracy_ci, paired_bootstrap_diff_ci


def test_accuracy_ci_brackets_the_accuracy_and_is_reproducible():
    correct = [True] * 82 + [False] * 418  # 16.4% of 500
    lo, hi = bootstrap_accuracy_ci(correct, seed=0)
    assert lo < 0.164 < hi
    # roughly +/- 1.96 * sqrt(p(1-p)/n) = +/- 3.2 points
    assert hi - lo == pytest.approx(2 * 1.96 * (0.164 * 0.836 / 500) ** 0.5, abs=0.01)
    assert bootstrap_accuracy_ci(correct, seed=0) == (lo, hi)


def test_accuracy_ci_all_right_or_all_wrong_has_no_width():
    assert bootstrap_accuracy_ci([True] * 50) == (1.0, 1.0)
    assert bootstrap_accuracy_ci([False] * 50) == (0.0, 0.0)


def test_accuracy_ci_rejects_empty():
    with pytest.raises(ValueError):
        bootstrap_accuracy_ci([])


def test_paired_diff_identical_runs_is_zero():
    a = {i: i % 3 == 0 for i in range(300)}
    assert paired_bootstrap_diff_ci(a, dict(a)) == (0.0, 0.0, 0.0)


def test_paired_diff_clear_improvement_excludes_zero():
    a = {i: False for i in range(200)}
    b = {i: i < 40 for i in range(200)}  # +20 points, never worse
    diff, lo, hi = paired_bootstrap_diff_ci(a, b)
    assert diff == pytest.approx(0.20)
    assert 0 < lo < 0.20 < hi


def test_paired_diff_uses_only_shared_questions_and_needs_some():
    a = {1: False, 2: False, 3: True}
    b = {1: True, 2: False, 99: True}
    diff, _, _ = paired_bootstrap_diff_ci(a, b)
    assert diff == pytest.approx(0.5)  # questions 1 and 2 only
    with pytest.raises(ValueError):
        paired_bootstrap_diff_ci({1: True}, {2: True})
