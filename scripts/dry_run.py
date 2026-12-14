"""CPU dry run of the whole pipeline with the tiny Ministral 3 test model (Phase 2, step 9).

1. Small datasets from 2 small train databases (music_tracker, citeseer) + 3 test questions.
2. Extract those databases.
3. SFT for 2 steps -> adapter.
4. GRPO for 2 steps from the SFT adapter, then RESUME to step 4 (resume test).
5. Evaluate the GRPO adapter on 3 test questions (transformers backend).
6. Check every file the later steps and the inspection scripts rely on.

The tiny model writes nonsense, so rewards are ~0: this checks the PLUMBING, not learning.
No GPU, no API, no cost.

Usage:
    uv run python scripts/dry_run.py
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import sys

from text2sql_grpo.datasets import DATASETS, read_rows, write_rows
from text2sql_grpo.records import RESULTS_RAW, ROOT, read_eval_run, read_rollouts

DBS = ("music_tracker", "citeseer")
N_SFT, N_GRPO, N_TEST = 4, 4, 3
logger = logging.getLogger("dry_run")


def run(*args: str) -> None:
    """Run a project script with the same Python, stop on failure."""
    cmd = [sys.executable, *args]
    logger.info("$ %s", " ".join(args))
    subprocess.run(cmd, cwd=ROOT, check=True)


def check(cond: bool, what: str) -> None:
    """Fail loudly if a check does not hold."""
    if not cond:
        raise SystemExit(f"DRY RUN FAILED: {what}")
    logger.info("OK  %s", what)


def main() -> None:
    """Run all stages and checks."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    for d in ("experiments/dryrun-sft", "experiments/dryrun-grpo"):
        shutil.rmtree(ROOT / d, ignore_errors=True)
    (RESULTS_RAW / "dryrun_eval.jsonl").unlink(missing_ok=True)

    sft = [r for r in read_rows(DATASETS / "sft.jsonl") if r["db_id"] in DBS][:N_SFT]
    grpo = [r for r in read_rows(DATASETS / "grpo.jsonl") if r["db_id"] in DBS][:N_GRPO]
    test = list(read_rows(DATASETS / "test.jsonl"))[:N_TEST]
    write_rows(DATASETS / "dryrun_sft.jsonl", sft)
    write_rows(DATASETS / "dryrun_grpo.jsonl", grpo)
    write_rows(DATASETS / "dryrun_test.jsonl", test)
    check(len(sft) == N_SFT and len(grpo) == N_GRPO, "dry-run datasets written")

    run("scripts/extract_dbs.py", "--dbs", *DBS)
    tiny = "trl-internal-testing/tiny-Mistral3ForConditionalGeneration"
    run(
        "scripts/make_text_model.py",
        "--source",
        tiny,
        "--tokenizer",
        tiny,
        "--out",
        "models/tiny-text",
    )
    check((ROOT / "models/tiny-text/config.json").exists(), "text-only tiny model extracted")
    run("scripts/train_sft.py", "--config", "configs/dryrun_sft.yaml")
    sft_dir = ROOT / "experiments/dryrun-sft"
    check((sft_dir / "final" / "adapter_config.json").exists(), "SFT adapter saved")
    check((sft_dir / "manifest.json").exists(), "SFT manifest written")
    adapter_cfg = json.loads((sft_dir / "final" / "adapter_config.json").read_text())
    check(
        "vision_tower" in str(adapter_cfg["target_modules"]), "LoRA rule excludes the vision tower"
    )

    run(
        "scripts/measure_groups.py",
        "--run",
        "dryrun",
        "--dataset",
        "data/datasets/dryrun_grpo.jsonl",
        "--model",
        "models/tiny-text",
        "--tokenizer",
        tiny,
        "--adapter",
        "experiments/dryrun-sft/final",
        "--backend",
        "hf",
        "--n-questions",
        "2",
        "--g",
        "2",
        "--temps",
        "0.8",
        "1.0",
        "--max-new-tokens",
        "16",
    )
    groups_summary = json.loads((ROOT / "results/summary/groups_dryrun.json").read_text())
    check(
        set(groups_summary["temperatures"]) == {"0.8", "1"},
        "group measurement at both temperatures",
    )
    check(
        len(list(read_rollouts(ROOT / "experiments/groups_dryrun_T0.8/rollouts.jsonl"))) == 2,
        "measured groups saved for show_rollouts",
    )
    grpo_dir = ROOT / "experiments/dryrun-grpo"
    run("scripts/train_grpo.py", "--config", "configs/dryrun_grpo.yaml")
    check((grpo_dir / "checkpoint-2").exists(), "GRPO checkpoint-2 saved")
    grpo_adapter = json.loads((grpo_dir / "checkpoint-2" / "adapter_config.json").read_text())
    check(
        grpo_adapter["lora_dropout"] == 0.0,
        f"GRPO from SFT uses LoRA dropout 0.0, not SFT's 0.05 (got {grpo_adapter['lora_dropout']})",
    )
    steps_before = [g.step for g in read_rollouts(grpo_dir / "rollouts.jsonl")]
    check(
        steps_before == sorted(steps_before) and set(steps_before) == {0, 1},
        "rollouts for steps 0-1",
    )

    run(
        "scripts/train_grpo.py",
        "--config",
        "configs/dryrun_grpo.yaml",
        "--resume",
        "--max-steps",
        "4",
    )
    check((grpo_dir / "checkpoint-4").exists(), "resumed run reached checkpoint-4")
    groups = list(read_rollouts(grpo_dir / "rollouts.jsonl"))
    steps = [g.step for g in groups]
    check(
        set(steps) == {0, 1, 2, 3},
        f"rollouts cover steps 0-3 after resume (got {sorted(set(steps))})",
    )
    per_step = {s: steps.count(s) for s in set(steps)}
    check(
        len(set(per_step.values())) == 1,
        f"same number of groups per step, no duplicates {per_step}",
    )
    trainer_state = json.loads((grpo_dir / "checkpoint-4" / "trainer_state.json").read_text())
    check(trainer_state["global_step"] == 4, "global_step continued to 4")
    manifest = json.loads((grpo_dir / "manifest.json").read_text())
    check("checkpoint-2" in str(manifest["resumed_from"]), "manifest records the resume point")

    run(
        "scripts/evaluate.py",
        "--run",
        "dryrun_eval",
        "--dataset",
        "data/datasets/dryrun_test.jsonl",
        "--model",
        "models/tiny-text",
        "--tokenizer",
        "trl-internal-testing/tiny-Mistral3ForConditionalGeneration",
        "--adapter",
        "experiments/dryrun-grpo/final",
        "--backend",
        "hf",
        "--dtype",
        "bfloat16",
        "--max-new-tokens",
        "16",
    )
    recs = read_eval_run(RESULTS_RAW / "dryrun_eval.jsonl")
    check(len(recs) == N_TEST, f"{N_TEST} evaluation records written")
    check((ROOT / "results/summary/dryrun_eval.json").exists(), "evaluation summary written")
    logger.info(
        "DRY RUN PASSED. Inspect with: uv run python scripts/show_rollouts.py --run %s",
        "dryrun-grpo  (experiments/dryrun-grpo/rollouts.jsonl)",
    )


if __name__ == "__main__":
    main()
