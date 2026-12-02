"""Generate answers with the model (base, or base + LoRA adapter): greedy or n samples.

Backends:
* ``vllm``: GPU machine. An adapter is first merged into the weights (``<adapter>_merged``,
  made once). Prompts are tokenized by OUR tokenizer (regex fix on) and passed to vLLM as
  token ids, exactly as TRL does during GRPO; vLLM's own tokenizer copy is never used for them.
* ``hf``: plain transformers, one prompt at a time (CPU dry run).

Used by scripts/evaluate.py (greedy, 1 answer) and scripts/measure_groups.py (n samples).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from text2sql_grpo.prompt import load_tokenizer
from text2sql_grpo.training import load_model

logger = logging.getLogger(__name__)

Answer = tuple[str, bool]  # (text, cut off at max_new_tokens)


def prompt_ids(tok: Any, messages: list[dict]) -> list[int]:  # noqa: ANN401
    """Token ids of a chat prompt (transformers 5 returns a dict by default, hence return_dict).

    Args:
        tok: Tokenizer.
        messages: Chat messages.

    Returns:
        Token ids including the generation prompt.
    """
    enc = tok.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_dict=True
    )
    return list(enc["input_ids"])


def merged_model_path(model_id: str, adapter: str | None, tok: Any) -> str:  # noqa: ANN401
    """Weights path for vLLM: the base model, or the adapter merged into it (cached on disk).

    Args:
        model_id: Base weights (text-only model).
        adapter: LoRA adapter folder, or None.
        tok: Tokenizer to save next to merged weights.

    Returns:
        Path or id that vLLM can load.
    """
    if not adapter:
        return model_id
    from peft import PeftModel

    merged = Path(adapter).parent / f"{Path(adapter).name}_merged"
    if not (merged / "config.json").exists():
        model = PeftModel.from_pretrained(load_model(model_id), adapter).merge_and_unload()
        model.save_pretrained(merged)
        tok.save_pretrained(merged)
    return str(merged)


def generate(
    backend: str,
    model_id: str,
    adapter: str | None,
    rows: list[dict],
    *,
    tok_id: str,
    n: int = 1,
    temperature: float = 0.0,
    max_new: int = 512,
    max_model_len: int = 10_800,
    dtype: str = "bfloat16",
    seed: int = 0,
) -> list[list[Answer]]:
    """Answers for each row: ``n`` samples (greedy when ``temperature`` is 0).

    Args:
        backend: "vllm" or "hf".
        model_id: Base weights.
        adapter: LoRA adapter folder, or None.
        rows: Dataset rows (need "prompt").
        tok_id: Tokenizer source.
        n: Samples per row.
        temperature: Sampling temperature (0 = greedy; then n must be 1).
        max_new: Answer token limit.
        max_model_len: vLLM context length.
        dtype: Torch dtype for the hf backend.
        seed: Sampling seed.

    Returns:
        Per row, a list of ``n`` (text, cut off) pairs.

    Raises:
        ValueError: For greedy decoding with n > 1, or an unknown backend.
    """
    if temperature == 0.0 and n != 1:
        raise ValueError("greedy decoding gives one answer; use temperature > 0 for n > 1")
    tok = load_tokenizer(tok_id)
    if backend == "vllm":
        return _vllm(model_id, adapter, rows, tok, n, temperature, max_new, max_model_len, seed)
    if backend == "hf":
        return _hf(model_id, adapter, rows, tok, n, temperature, max_new, dtype, seed)
    raise ValueError(f"unknown backend {backend!r}")


def _vllm(
    model_id: str,
    adapter: str | None,
    rows: list[dict],
    tok: Any,  # noqa: ANN401
    n: int,
    temperature: float,
    max_new: int,
    max_model_len: int,
    seed: int,
) -> list[list[Answer]]:
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    llm = LLM(
        model=merged_model_path(model_id, adapter, tok), max_model_len=max_model_len, seed=seed
    )
    params = SamplingParams(n=n, temperature=temperature, max_tokens=max_new, seed=seed)
    prompts = [TokensPrompt(prompt_token_ids=prompt_ids(tok, r["prompt"])) for r in rows]
    outs = llm.generate(prompts, params)
    return [
        [
            (tok.decode(c.token_ids, skip_special_tokens=True), c.finish_reason == "length")
            for c in o.outputs
        ]
        for o in outs
    ]


def _hf(
    model_id: str,
    adapter: str | None,
    rows: list[dict],
    tok: Any,  # noqa: ANN401
    n: int,
    temperature: float,
    max_new: int,
    dtype: str,
    seed: int,
) -> list[list[Answer]]:
    import torch

    torch.manual_seed(seed)
    model = load_model(model_id, dtype)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model.eval()
    sample = temperature > 0.0
    out = []
    for i, row in enumerate(rows, 1):
        enc = tok.apply_chat_template(
            row["prompt"], add_generation_prompt=True, return_tensors="pt", return_dict=True
        )
        kwargs: dict = {"max_new_tokens": max_new, "do_sample": sample, "num_return_sequences": n}
        if sample:
            kwargs["temperature"] = temperature
        with torch.no_grad():
            ids = model.generate(**enc, **kwargs)
        start = enc["input_ids"].shape[1]
        out.append(
            [
                (tok.decode(seq[start:], skip_special_tokens=True), len(seq[start:]) >= max_new)
                for seq in ids
            ]
        )
        if i % 10 == 0:
            logger.info("generated %d/%d", i, len(rows))
    return out
