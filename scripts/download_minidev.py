"""Download the BIRD mini-dev SQLite databases (test set) onto a new machine, and verify them.

Ported from mistral-text2sql-cookbook (scripts/download_data.py, commit dd0585b). Only the
.sqlite files and description CSVs are taken from the 800 MB archive (remote, partial
download). The QUESTIONS file is NOT downloaded here: it comes from our private data repo
(scripts/hf_sync.py pull-data), so every machine uses exactly the version we used.
Each database is checked against data/checksums.json (sha256, made on the laptop).

Usage:
    uv run python scripts/download_minidev.py
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

from remotezip import RemoteZip

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
CHECKSUMS = ROOT / "data/checksums.json"
DB_ZIP_URL = "https://bird-bench.oss-cn-beijing.aliyuncs.com/minidev.zip"
PREFIX = "minidev/MINIDEV/dev_databases/"

logger = logging.getLogger("download_minidev")


def sha256(path: Path) -> str:
    """sha256 of a file.

    Args:
        path: File.

    Returns:
        Hex digest.
    """
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    """Download and verify the mini-dev databases into data/raw/minidev/."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    expected = json.loads(CHECKSUMS.read_text(encoding="utf-8"))["minidev_sqlite"]
    with RemoteZip(DB_ZIP_URL) as z:
        names = [
            n
            for n in z.namelist()
            if n.startswith(PREFIX) and n.lower().endswith((".sqlite", ".csv"))
        ]
        for i, n in enumerate(names, start=1):
            z.extract(n, RAW)
            if i % 10 == 0 or i == len(names):
                logger.info("extracted %d / %d files", i, len(names))
    bad = []
    for rel, digest in expected.items():
        path = RAW / rel
        if not path.exists() or sha256(path) != digest:
            bad.append(rel)
    if bad:
        raise SystemExit(f"checksum mismatch / missing: {bad}")
    logger.info("all %d mini-dev databases match the laptop's checksums", len(expected))


if __name__ == "__main__":
    main()
