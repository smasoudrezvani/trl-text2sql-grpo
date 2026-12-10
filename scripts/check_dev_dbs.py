"""Check that BIRD's official dev.zip ships the SAME 11 databases as our mini-dev copies.

The "dev" split (1,534 questions) is evaluated on data/raw/minidev/.../dev_databases. This
downloads dev.zip's inner databases zip (346 MB) and compares the sha256 of every .sqlite with
data/checksums.json (made on the laptop from the mini-dev databases). Run on the GPU machine.

Usage:
    uv run python scripts/check_dev_dbs.py
"""

from __future__ import annotations

import hashlib
import json
import logging
import zipfile
from pathlib import Path, PurePosixPath

from remotezip import RemoteZip

ROOT = Path(__file__).resolve().parents[1]
DEV_ZIP_URL = "https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip"
INNER = "dev_20240627/dev_databases.zip"
WORK = ROOT / "data/work/dev_check"

logger = logging.getLogger("check_dev_dbs")


def main() -> None:
    """Download, hash and compare."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    expected = {
        PurePosixPath(rel).stem: digest
        for rel, digest in json.loads((ROOT / "data/checksums.json").read_text())[
            "minidev_sqlite"
        ].items()
    }
    WORK.mkdir(parents=True, exist_ok=True)
    with RemoteZip(DEV_ZIP_URL) as outer:
        outer.extract(INNER, WORK)
    found: dict[str, str] = {}
    with zipfile.ZipFile(WORK / INNER) as inner:
        for name in inner.namelist():
            if name.endswith(".sqlite") and "__MACOSX" not in name:
                h = hashlib.sha256()
                with inner.open(name) as f:
                    for chunk in iter(lambda: f.read(1 << 22), b""):
                        h.update(chunk)
                found[PurePosixPath(name).stem] = h.hexdigest()
    same = sorted(db for db in expected if found.get(db) == expected[db])
    differ = sorted(set(expected) - set(same))
    logger.info("identical: %d / %d (%s)", len(same), len(expected), ", ".join(same))
    if differ:
        raise SystemExit(f"DIFFERENT dev databases: {differ} -> do not use the dev split as is")
    (WORK / INNER).unlink()
    logger.info("dev split can use the mini-dev databases")


if __name__ == "__main__":
    main()
