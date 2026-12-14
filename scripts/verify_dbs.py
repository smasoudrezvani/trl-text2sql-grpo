"""Check that every database a GPU session needs is on disk (run after ``hf_sync.py pull-data``).

* mini-dev (test) and BIRD dev databases: sha256 against data/checksums.json (made on the laptop).
* train databases: every name in data/dbs/train/.complete exists and is not empty (the Hub
  already verifies each file's hash on download; the laptop has no copy to hash).

Usage:
    uv run python scripts/verify_dbs.py
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
TRAIN_DBS = ROOT / "data/dbs/train"
CHECKSUMS = ROOT / "data/checksums.json"

logger = logging.getLogger("verify_dbs")


def sha256(path: Path) -> str:
    """sha256 of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def problems(
    raw: Path = RAW, train_dbs: Path = TRAIN_DBS, checksums: Path = CHECKSUMS
) -> list[str]:
    """Everything that is missing or wrong.

    Args:
        raw: data/raw folder.
        train_dbs: Train database folder (with ``.complete``).
        checksums: The laptop's checksum file.

    Returns:
        One line per problem; empty if all databases are fine.
    """
    doc = json.loads(checksums.read_text(encoding="utf-8"))
    out = []
    for key in ("minidev_sqlite", "dev_sqlite"):
        if not doc.get(key):
            out.append(f"{key}: no checksums (run hf_sync.py checksums on the laptop)")
        for rel, digest in doc.get(key, {}).items():
            path = raw / rel
            if not path.exists():
                out.append(f"missing {rel}")
            elif sha256(path) != digest:
                out.append(f"checksum mismatch {rel}")
    marker = train_dbs / ".complete"
    if not marker.exists():
        out.append(f"missing {marker.name} in {train_dbs}")
    else:
        for name in marker.read_text(encoding="utf-8").split():
            path = train_dbs / f"{name}.sqlite"
            if not path.exists() or path.stat().st_size == 0:
                out.append(f"missing or empty train database {name}")
    return out


def main() -> None:
    """Exit non-zero if any database is missing or wrong."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    bad = problems()
    if bad:
        raise SystemExit("database check FAILED:\n  " + "\n  ".join(bad))
    logger.info("all databases present and verified (mini-dev, dev, train)")


if __name__ == "__main__":
    main()
