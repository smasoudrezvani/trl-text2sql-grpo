"""Evaluate a model (base, or base + LoRA adapter) on a dataset: one greedy answer per question.

Writes results/raw/<run>.jsonl (one EvalRecord per question; resumable) and
results/summary/<run>.json (accuracy with 95% CI, status counts, settings).

Backends:
* ``hf``   plain transformers generate (CPU dry run; slow but works anywhere)
* ``vllm`` vLLM on the GPU machine. An adapter is first merged into the weights in a temporary
           folder. NOT tested on the laptop (vLLM is Linux-only): GPU step 1 checks it.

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
from text2sql_grpo.prompt import MODEL_ID, load_tokenizer
from text2sql_grpo.records import RESULTS_RAW, ROOT, read_eval_run, write_jsonl
from text2sql_grpo.training import load_model

SUMMARY = ROOT / "results/summary"
logger = logging.getLogger("evaluate")


def prompt_ids(tok: object, messages: list[dict]) -> list[int]:
    """Token ids of a chat prompt (transformers 5 returns a dict by default, hence return_dict)."""
    enc = tok.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_dict=True
    )
    return list(enc["input_ids"])


def generate_hf(
    model_id: str, adapter: str | None, rows: list[dict], max_new: int, dtype: str, tok_id: str
) -> list[tuple[str, bool]]:
    """Greedy answers with plain transformers (one prompt at a time).

    Returns:
        (answer text, cut off at max_new) per row.
    """
    import torch

    tok = load_tokenizer(tok_id)
    model = load_model(model_id, dtype)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model.eval()
    out = []
    for i, row in enumerate(rows, 1):
        enc = tok.apply_chat_template(
            row["prompt"], add_generation_prompt=True, return_tensors="pt", return_dict=True
        )
        with torch.no_grad():
            ids = model.generate(**enc, max_new_tokens=max_new, do_sample=False)
        new = ids[0, enc["input_ids"].shape[1] :]
        out.append((tok.decode(new, skip_special_tokens=True), len(new) >= max_new))
        if i % 10 == 0:
            logger.info("generated %d/%d", i, len(rows))
    return out


def generate_vllm(
    model_id: str,
    adapter: str | None,
    rows: list[dict],
    max_new: int,
    max_model_len: int,
    tok_id: str,
) -> list[tuple[str, bool]]:
    """Greedy answers with vLLM (GPU machine only).

    Prompts are tokenized by OUR tokenizer (regex fix on) and given to vLLM as token ids,
    exactly as TRL does during GRPO; vLLM's own tokenizer copy is never used for prompts.

    Returns:
        (answer text, cut off at max_new) per row.
    """
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    tok = load_tokenizer(tok_id)
    path = model_id
    if adapter:
        from peft import PeftModel

        merged = Path(adapter).parent / f"{Path(adapter).name}_merged"
        if not merged.exists():
            model = PeftModel.from_pretrained(load_model(model_id), adapter).merge_and_unload()
            model.save_pretrained(merged)
            tok.save_pretrained(merged)
        path = str(merged)
    llm = LLM(model=path, max_model_len=max_model_len, seed=0)
    params = SamplingParams(temperature=0.0, max_tokens=max_new)
    prompts = [TokensPrompt(prompt_token_ids=prompt_ids(tok, r["prompt"])) for r in rows]
    outs = llm.generate(prompts, params)
    return [
        (
            tok.decode(o.outputs[0].token_ids, skip_special_tokens=True),
            o.outputs[0].finish_reason == "length",
        )
        for o in outs
    ]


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
        if args.backend == "hf":
            answers = generate_hf(
                args.model, args.adapter, todo, args.max_new_tokens, args.dtype, args.tokenizer
            )
        else:
            answers = generate_vllm(
                args.model,
                args.adapter,
                todo,
                args.max_new_tokens,
                args.max_model_len,
                args.tokenizer,
            )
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
