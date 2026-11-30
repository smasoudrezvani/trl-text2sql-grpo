import pytest

from text2sql_grpo.splits import (
    Splits,
    check_splits,
    choose_val_dbs,
    filter_questions,
    make_splits,
    split_half,
)


def row(qid, db="a", ok=True, timed_out=False, seconds=0.1, n_rows=1):
    return {
        "qid": qid,
        "db_id": db,
        "ok": ok,
        "timed_out": timed_out,
        "seconds": seconds,
        "n_rows": n_rows,
    }


# ---------- filter ----------


def test_filter_reasons_and_order():
    profile = [
        row(0),  # keep
        row(1, db="big"),  # dropped db (even though fine otherwise)
        row(2, ok=False, timed_out=True, n_rows=None),  # timeout
        row(3, ok=False, n_rows=None),  # failed (e.g. too many rows)
        row(4, n_rows=0),  # empty
        row(5, seconds=5.01),  # slow
        row(6, seconds=5.0),  # exactly 5 s is kept
        row(7, db="big", n_rows=0),  # dropped_db wins over empty
    ]
    res = filter_questions(profile, drop_dbs={"big"}, max_seconds=5.0)
    assert res.kept == {0: "a", 6: "a"}
    assert res.dropped == {"dropped_db": 2, "timeout": 1, "failed": 1, "empty": 1, "slow": 1}


# ---------- validation databases ----------


def test_choose_val_dbs_is_deterministic_and_order_free():
    dbs = [f"db{i}" for i in range(20)]
    a = choose_val_dbs(dbs, n=7, seed=0)
    b = choose_val_dbs(list(reversed(dbs)), n=7, seed=0)
    assert a == b and len(a) == 7 and a == sorted(a)
    assert choose_val_dbs(dbs, n=7, seed=1) != a


def test_choose_val_dbs_needs_enough_databases():
    with pytest.raises(ValueError):
        choose_val_dbs(["a", "b"], n=2)


# ---------- 50/50 split ----------


def test_split_half_covers_everything_once():
    first, second = split_half(range(11), seed=0)
    assert len(first) == 6 and len(second) == 5
    assert sorted(first + second) == list(range(11))
    assert not set(first) & set(second)


def test_split_half_is_deterministic_and_order_free():
    assert split_half([3, 1, 2, 0], seed=0) == split_half([0, 1, 2, 3], seed=0)


# ---------- full split + checks ----------


@pytest.fixture
def kept():
    # 10 databases x 10 questions; qid = db * 100 + i
    return {d * 100 + i: f"db{d}" for d in range(10) for i in range(10)}


def test_make_splits_rules(kept):
    s = make_splits(kept, n_val_dbs=3, seed=0)
    assert len(s.val_dbs) == 3
    assert len(s.val) == 30
    assert len(s.sft) + len(s.grpo) == 70
    assert abs(len(s.sft) - len(s.grpo)) <= 1
    check_splits(s, kept, test_dbs=["california_schools"])  # does not raise


def test_make_splits_same_seed_same_result(kept):
    assert make_splits(kept, 3, seed=0) == make_splits(dict(reversed(kept.items())), 3, seed=0)


def test_check_splits_catches_question_in_two_splits(kept):
    s = make_splits(kept, 3, seed=0)
    bad = Splits(s.seed, s.val_dbs, s.val, s.sft + [s.grpo[0]], s.grpo)
    with pytest.raises(ValueError, match="in both"):
        check_splits(bad, kept, [])


def test_check_splits_catches_validation_db_in_training(kept):
    s = make_splits(kept, 3, seed=0)
    val_q = s.val[0]
    bad = Splits(s.seed, s.val_dbs, s.val[1:], s.sft + [val_q], s.grpo)
    with pytest.raises(ValueError, match="validation databases also in training"):
        check_splits(bad, kept, [])


def test_check_splits_catches_test_database(kept):
    s = make_splits(kept, 3, seed=0)
    with pytest.raises(ValueError, match="test databases"):
        check_splits(s, kept, test_dbs=["db0", "db9"])


def test_check_splits_catches_unknown_id(kept):
    s = make_splits(kept, 3, seed=0)
    bad = Splits(s.seed, s.val_dbs, s.val, s.sft + [99999], s.grpo)
    with pytest.raises(ValueError, match="unknown question id"):
        check_splits(bad, kept, [])


# ---------- trivial single values ----------


@pytest.mark.parametrize(
    ("rows", "kind"),
    [
        ([(None,)], "null"),
        ([(None, None)], "null"),
        ([(0,)], "zero"),
        ([(0.0,)], "zero"),
        ([(1,)], "one"),
        ([(1.0,)], "one"),
        ([("",)], "empty_string"),
        ([("  ",)], "empty_string"),
        ([(2,)], None),
        ([("Paris",)], None),
        ([(0, 5)], None),  # two columns, not all NULL
        ([(None, 3)], None),
        ([(0,), (0,)], None),  # more than one row
        ([], None),
        (None, None),
    ],
)
def test_trivial_kind(rows, kind):
    from text2sql_grpo.splits import trivial_kind

    assert trivial_kind(rows) == kind


def test_drop_trivial_only_touches_grpo_and_val(kept):
    from text2sql_grpo.splits import drop_trivial

    s = make_splits(kept, 3, seed=0)
    trivial = [s.val[0], s.sft[0], s.grpo[0], s.grpo[1]]
    d = drop_trivial(s, trivial)
    assert d.sft == s.sft  # SFT keeps them
    assert d.val == s.val[1:]
    assert d.grpo == s.grpo[2:]
    assert d.val_dbs == s.val_dbs and d.seed == s.seed
    check_splits(d, kept, [])


def test_drop_long_prompts_only_touches_sft_and_grpo(kept):
    from text2sql_grpo.splits import drop_long_prompts

    s = make_splits(kept, 3, seed=0)
    tokens = dict.fromkeys(kept, 500)
    tokens[s.sft[0]] = 10_001
    tokens[s.grpo[0]] = 20_000
    tokens[s.grpo[1]] = 10_000  # exactly at the cap is kept
    tokens[s.val[0]] = 50_000  # validation is never cut
    d = drop_long_prompts(s, tokens, max_tokens=10_000)
    assert d.sft == s.sft[1:]
    assert d.grpo == s.grpo[1:]
    assert d.val == s.val


def test_drop_long_prompts_needs_every_count(kept):
    from text2sql_grpo.splits import drop_long_prompts

    s = make_splits(kept, 3, seed=0)
    with pytest.raises(KeyError):
        drop_long_prompts(s, {}, max_tokens=10_000)
