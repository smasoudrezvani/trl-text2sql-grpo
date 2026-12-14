import hashlib
import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "verify_dbs", Path(__file__).resolve().parents[1] / "scripts/verify_dbs.py"
)
verify_dbs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verify_dbs)


def _setup(tmp_path: Path) -> tuple[Path, Path, Path]:
    raw, train = tmp_path / "raw", tmp_path / "train"
    for rel in ("minidev/a/a.sqlite", "bird_dev/a/a.sqlite"):
        (raw / rel).parent.mkdir(parents=True)
        (raw / rel).write_bytes(rel.encode())
    train.mkdir()
    (train / "books.sqlite").write_bytes(b"x")
    (train / ".complete").write_text("books\n")
    doc = {
        "minidev_sqlite": {"minidev/a/a.sqlite": hashlib.sha256(b"minidev/a/a.sqlite").hexdigest()},
        "dev_sqlite": {"bird_dev/a/a.sqlite": hashlib.sha256(b"bird_dev/a/a.sqlite").hexdigest()},
    }
    checksums = tmp_path / "checksums.json"
    checksums.write_text(json.dumps(doc))
    return raw, train, checksums


def test_all_good(tmp_path):
    assert verify_dbs.problems(*_setup(tmp_path)) == []


def test_changed_dev_db_and_missing_train_db_are_reported(tmp_path):
    raw, train, checksums = _setup(tmp_path)
    (raw / "bird_dev/a/a.sqlite").write_bytes(b"other rows")
    (train / "books.sqlite").unlink()
    bad = verify_dbs.problems(raw, train, checksums)
    assert "checksum mismatch bird_dev/a/a.sqlite" in bad
    assert "missing or empty train database books" in bad


def test_old_checksum_file_without_dev_entries_fails(tmp_path):
    raw, train, checksums = _setup(tmp_path)
    doc = json.loads(checksums.read_text())
    del doc["dev_sqlite"]
    checksums.write_text(json.dumps(doc))
    assert any("dev_sqlite" in b for b in verify_dbs.problems(raw, train, checksums))
