"""Download the published per-question BIRD dev records into results/raw/.

The records are a public Hugging Face dataset (CC BY-SA 4.0, from BIRD). After this, the
inspection scripts work for the four BIRD dev runs: show_flips.py, check_robustness.py, and
show_case.py (which also needs BIRD dev's databases, see the README).

Usage:
    uv run python scripts/get_results.py
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
REPO_ID = "smasoudrezvani/trl-text2sql-grpo-bird-dev-results"
RUNS = ("base_dev", "sft_dev", "grpo_base_dev", "grpo_sft_dev")

logger = logging.getLogger(__name__)


def main() -> None:
    """Download each run's records to results/raw/<run>.jsonl."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    out = ROOT / "results/raw"
    out.mkdir(parents=True, exist_ok=True)
    for run in RUNS:
        cached = hf_hub_download(REPO_ID, f"records/{run}.jsonl", repo_type="dataset")
        shutil.copyfile(cached, out / f"{run}.jsonl")
        logger.info("results/raw/%s.jsonl", run)


if __name__ == "__main__":
    main()
