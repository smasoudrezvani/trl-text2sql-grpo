"""BIRD data access: questions, and databases read straight out of the release zips.

BIRD's ``train.zip`` holds another zip (``train/train_databases.zip``) with the 69 databases.
Nothing has to be unpacked in full: :class:`BirdTrainZip` copies ONE database out at a time,
so the laptop never needs room for all of them at once.
"""

from __future__ import annotations

import json
import logging
import shutil
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

logger = logging.getLogger(__name__)

INNER_ZIP = "train/train_databases.zip"


@dataclass(frozen=True)
class Question:
    """One BIRD question.

    Attributes:
        qid: Row index in the source file (stable id within this project).
        db_id: Database name.
        question: Natural-language question.
        evidence: BIRD's hint ("" if none).
        sql: Gold SQL.
    """

    qid: int
    db_id: str
    question: str
    evidence: str
    sql: str


def load_questions(path: Path) -> list[Question]:
    """Load BIRD questions: JSONL (train-filtered, mini-dev) or a JSON list (official dev.json).

    Args:
        path: ``.jsonl`` with one object per line, or ``.json`` holding a list of objects; each
            object has db_id, question, evidence and SQL.

    Returns:
        Questions in file order; ``qid`` is the ``question_id`` if present, else the position.
    """
    text = Path(path).read_text(encoding="utf-8")
    if Path(path).suffix == ".json":
        rows = json.loads(text)
    else:
        rows = [json.loads(line) if line.strip() else None for line in text.splitlines()]
    out: list[Question] = []
    for i, row in enumerate(rows):
        if row is None:
            continue
        out.append(
            Question(
                qid=int(row.get("question_id", i)),
                db_id=row["db_id"],
                question=row["question"],
                evidence=row.get("evidence") or "",
                sql=row.get("SQL") or row["sql"],
            )
        )
    return out


def extract_inner_zip(outer_zip: Path, dest: Path, inner_name: str = INNER_ZIP) -> Path:
    """Copy the inner databases zip out of ``train.zip`` (one sequential pass).

    Args:
        outer_zip: BIRD's ``train.zip``.
        dest: Target path for ``train_databases.zip``.
        inner_name: Name of the inner zip member.

    Returns:
        ``dest``. Skipped if it already exists with the right size.
    """
    with zipfile.ZipFile(outer_zip) as outer:
        info = outer.getinfo(inner_name)
        if dest.exists() and dest.stat().st_size == info.file_size:
            logger.info("%s already extracted", dest.name)
            return dest
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".partial")
        with outer.open(info) as src, tmp.open("wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 22)
        tmp.replace(dest)
    return dest


class BirdTrainZip:
    """Read BIRD train databases out of ``train.zip`` without unpacking everything.

    Example:
        with BirdTrainZip(Path("data/raw/train.zip")) as z:
            with z.extracted_db("books", Path("data/work")) as db:
                ...  # db is a temporary .sqlite path, deleted after the block
    """

    def __init__(self, zip_path: Path, inner_name: str = INNER_ZIP) -> None:
        """Open the databases zip.

        Reading through the nested zip is slow (every seek decompresses the outer stream from
        the start), so prefer passing the inner ``train_databases.zip`` once it has been
        copied out with :func:`extract_inner_zip`.

        Args:
            zip_path: BIRD's ``train.zip``, or the inner ``train_databases.zip`` itself.
            inner_name: Name of the inner zip member (only used for ``train.zip``).
        """
        self._outer: zipfile.ZipFile | None = None
        self._inner_file = None
        if Path(zip_path).name == PurePosixPath(inner_name).name:
            self._inner = zipfile.ZipFile(zip_path)
        else:
            self._outer = zipfile.ZipFile(zip_path)
            self._inner_file = self._outer.open(inner_name)
            self._inner = zipfile.ZipFile(self._inner_file)
        self._names = self._inner.namelist()

    def close(self) -> None:
        """Close the zip(s)."""
        self._inner.close()
        if self._inner_file is not None:
            self._inner_file.close()
        if self._outer is not None:
            self._outer.close()

    def __enter__(self) -> BirdTrainZip:
        """Use as a context manager."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Close on exit."""
        self.close()

    def _members(self, db_id: str) -> list[str]:
        return [n for n in self._names if f"/{db_id}/" in f"/{n}" and not n.startswith("__MACOSX")]

    def db_ids(self) -> list[str]:
        """Database names that have a ``.sqlite`` file in the zip."""
        ids = {
            PurePosixPath(n).stem
            for n in self._names
            if n.endswith(".sqlite") and not n.startswith("__MACOSX")
        }
        return sorted(ids)

    def sqlite_member(self, db_id: str) -> zipfile.ZipInfo:
        """Zip entry of one database's ``.sqlite`` file.

        Args:
            db_id: Database name.

        Returns:
            The ZipInfo (``file_size`` = unpacked size in bytes).

        Raises:
            KeyError: If the database is not in the zip.
        """
        for n in self._members(db_id):
            if PurePosixPath(n).name == f"{db_id}.sqlite":
                return self._inner.getinfo(n)
        raise KeyError(f"no {db_id}.sqlite in {INNER_ZIP}")

    def extract_descriptions(self, db_id: str, dest_root: Path) -> list[Path]:
        """Copy a database's ``database_description/*.csv`` files (small) to disk.

        Args:
            db_id: Database name.
            dest_root: Files go to ``dest_root/<db_id>/database_description/``.

        Returns:
            Paths written.
        """
        written: list[Path] = []
        out_dir = dest_root / db_id / "database_description"
        for n in self._members(db_id):
            p = PurePosixPath(n)
            if p.parent.name == "database_description" and p.suffix.lower() == ".csv":
                out_dir.mkdir(parents=True, exist_ok=True)
                target = out_dir / p.name
                with self._inner.open(n) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst, 1 << 20)
                written.append(target)
        return written

    @contextmanager
    def extracted_db(self, db_id: str, work_dir: Path) -> Iterator[Path]:
        """Copy one ``.sqlite`` file out, yield its path, delete it afterwards.

        Args:
            db_id: Database name.
            work_dir: Where the temporary copy goes.

        Yields:
            Path of the temporary ``.sqlite`` file.
        """
        info = self.sqlite_member(db_id)
        work_dir.mkdir(parents=True, exist_ok=True)
        target = work_dir / f"{db_id}.sqlite"
        try:
            with self._inner.open(info) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            yield target
        finally:
            target.unlink(missing_ok=True)
