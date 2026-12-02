"""Evaluate a model (base, or base + LoRA adapter) on a dataset: one greedy answer per question.

Writes results/raw/<run>.jsonl (one EvalRecord per question; resumable) and
results/summary/<run>.json (accuracy with 95% CI, status counts, cut-off answers, settings).
Generation: src/text2sql_grpo/generation.py (vllm on the GPU machine, hf for the dry run).

Usage:
    uv run python scripts/evaluate.py --run base_test --dataset data/datasets/test.jsonl \
        --backend vllm
    uv run python scripts/evaluate.py --run sft_val200 --adapter experiments/sft/final \
        --dataset data/datasets/val200.jsonl --backend vllm
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from text2sql_grpo.datasets import db_path, read_rows
from text2sql_grpo.evaluation import score_answer, summarize
from text2sql_grpo.generation import generate
from text2sql_grpo.prompt import MODEL_ID
from text2sql_grpo.records import RESULTS_RAW, ROOT, read_eval_run, write_jsonl

SUMMARY = ROOT / "results/summary"
logger = logging.getLogger("evaluate")


def main() -> None:
    """Generate, score and save."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="run name -> results/raw/<run>.jsonl")
    p.add_argument("--dataset", required=True, type=Path)
    p.add_argument("--model", default="models/ministral3-3b-text", help="weights (text-only)")
    p.add_argument("--tokenizer", default=MODEL_ID, help="tokenizer source (regex fix on)")
    p.add_argument("--adapter", help="LoRA adapter folder (SFT or GRPO checkpoint)")
    p.add_argument("--backend", choices=("hf", "vllm"), default="vllm")
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--max-model-len", type=int, default=10_800)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--limit", type=int, help="only the first N rows (dry run)")
    args = p.parse_args()

    rows = list(read_rows(args.dataset))[: args.limit]
    raw_path = RESULTS_RAW / f"{args.run}.jsonl"
    done = read_eval_run(raw_path) if raw_path.exists() else {}
    todo = [r for r in rows if (r["split"], r["qid"]) not in done]
    logger.info("%d rows, %d already done, %d to do", len(rows), len(done), len(todo))

    t0 = time.monotonic()
    truncated = None
    if todo:
        answers = [
            a[0]
            for a in generate(
                args.backend,
                args.model,
                args.adapter,
                todo,
                tok_id=args.tokenizer,
                max_new=args.max_new_tokens,
                max_model_len=args.max_model_len,
                dtype=args.dtype,
            )
        ]
        records = [
            score_answer(
                args.run,
                r["qid"],
                r["db_id"],
                r["split"],
                text,
                r["gold_sql"],
                db_path(r["db_id"], r["split"]),
            )
            for r, (text, _) in zip(todo, answers, strict=True)
        ]
        write_jsonl(raw_path, records)
        truncated = sum(cut for _, cut in answers)
        logger.info(
            "answers cut off at %d tokens: %d of %d", args.max_new_tokens, truncated, len(answers)
        )
    all_recs = list(read_eval_run(raw_path).values())
    summary = summarize(
        all_recs,
        run=args.run,
        model=args.model,
        adapter=args.adapter,
        dataset=str(args.dataset),
        backend=args.backend,
        max_new_tokens=args.max_new_tokens,
        generation_seconds_this_call=round(time.monotonic() - t0, 1),
        truncated_this_call=truncated,
    )
    SUMMARY.mkdir(parents=True, exist_ok=True)
    (SUMMARY / f"{args.run}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    logger.info(
        "%s: EX bird %.3f %s, strict %.3f, %s",
        args.run,
        summary["ex_bird"],
        summary["ex_bird_ci95"],
        summary["ex_strict"],
        summary["status_counts"],
    )


if __name__ == "__main__":
    main()
