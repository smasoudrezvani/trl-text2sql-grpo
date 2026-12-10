import io
import json
import sqlite3
import zipfile
from pathlib import Path

import pytest

from text2sql_grpo.bird import BirdTrainZip, load_questions


def make_sqlite_bytes(tmp_path: Path, name: str) -> bytes:
    path = tmp_path / f"{name}.sqlite"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE t (x INTEGER)")
    con.execute("INSERT INTO t VALUES (1)")
    con.commit()
    con.close()
    data = path.read_bytes()
    path.unlink()
    return data


@pytest.fixture
def nested_zip(tmp_path: Path) -> Path:
    """A miniature of BIRD's layout: train.zip -> train/train_databases.zip -> db folders."""
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for db in ("books", "craftbeer"):
            z.writestr(f"train_databases/{db}/{db}.sqlite", make_sqlite_bytes(tmp_path, db))
            z.writestr(f"train_databases/{db}/database_description/t.csv", "col,desc\nx,a number\n")
        z.writestr("__MACOSX/train_databases/books/._books.sqlite", b"junk")
    outer = tmp_path / "train.zip"
    with zipfile.ZipFile(outer, "w", compression=zipfile.ZIP_STORED) as z:
        z.writestr("train/train_databases.zip", inner.getvalue())
        z.writestr("train/train.json", "[]")
    return outer


def test_db_ids_skip_macosx_junk(nested_zip):
    with BirdTrainZip(nested_zip) as z:
        assert z.db_ids() == ["books", "craftbeer"]


def test_extracted_db_is_usable_then_deleted(nested_zip, tmp_path):
    work = tmp_path / "work"
    with BirdTrainZip(nested_zip) as z:
        with z.extracted_db("books", work) as db:
            assert db.exists()
            con = sqlite3.connect(db)
            assert con.execute("SELECT x FROM t").fetchall() == [(1,)]
            con.close()
        assert not db.exists()


def test_extracted_db_deleted_even_on_error(nested_zip, tmp_path):
    work = tmp_path / "work"
    with BirdTrainZip(nested_zip) as z:
        with pytest.raises(RuntimeError):
            with z.extracted_db("books", work) as db:
                raise RuntimeError("boom")
        assert not db.exists()


def test_sqlite_member_size_and_missing_db(nested_zip):
    with BirdTrainZip(nested_zip) as z:
        assert z.sqlite_member("books").file_size > 0
        with pytest.raises(KeyError):
            z.sqlite_member("nope")


def test_extract_descriptions(nested_zip, tmp_path):
    with BirdTrainZip(nested_zip) as z:
        written = z.extract_descriptions("craftbeer", tmp_path / "desc")
    assert [p.name for p in written] == ["t.csv"]
    assert (tmp_path / "desc/craftbeer/database_description/t.csv").read_text().startswith("col")


def test_load_questions_train_and_minidev_formats(tmp_path):
    train = tmp_path / "train.jsonl"
    train.write_text(
        json.dumps({"db_id": "books", "question": "q?", "evidence": "", "SQL": "SELECT 1"}) + "\n"
    )
    minidev = tmp_path / "md.jsonl"
    row = {"question_id": 7, "db_id": "x", "question": "q", "evidence": None, "SQL": "SELECT 2"}
    minidev.write_text(json.dumps(row) + "\n\n")
    (t,) = load_questions(train)
    assert (t.qid, t.db_id, t.sql, t.evidence) == (0, "books", "SELECT 1", "")
    (m,) = load_questions(minidev)
    assert (m.qid, m.evidence) == (7, "")


def test_extract_inner_zip_then_open_directly(nested_zip, tmp_path):
    from text2sql_grpo.bird import extract_inner_zip

    inner = extract_inner_zip(nested_zip, tmp_path / "train_databases.zip")
    assert extract_inner_zip(nested_zip, inner) == inner  # second call is a no-op
    with BirdTrainZip(inner) as z:
        assert z.db_ids() == ["books", "craftbeer"]
        with z.extracted_db("craftbeer", tmp_path / "w") as db:
            assert db.stat().st_size > 0


def test_load_questions_from_official_dev_json_list(tmp_path):
    rows = [
        {"question_id": 0, "db_id": "a", "question": "q0", "evidence": "", "SQL": "SELECT 1"},
        {"question_id": 7, "db_id": "b", "question": "q7", "evidence": "h", "SQL": "SELECT 2"},
    ]
    path = tmp_path / "dev.json"
    path.write_text(json.dumps(rows))
    qs = load_questions(path)
    assert [(q.qid, q.db_id, q.evidence) for q in qs] == [(0, "a", ""), (7, "b", "h")]
