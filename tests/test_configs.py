"""Every config in configs/ must be accepted by the TRL config class its script builds.

Added after GPU step 1: configs/sft.yaml used ``warmup_ratio``, which transformers 5 removed;
the laptop dry run never used that key, so the error only showed on the paid machine.
"""

from pathlib import Path

import pytest

from text2sql_grpo.training import load_config

CONFIGS = sorted((Path(__file__).resolve().parents[1] / "configs").glob("*.yaml"))


@pytest.mark.parametrize("path", CONFIGS, ids=[p.stem for p in CONFIGS])
def test_config_builds_its_trl_config(path, tmp_path, monkeypatch):
    from trl import GRPOConfig, SFTConfig

    cfg = load_config(path)
    training = dict(cfg["training"])
    # bf16 needs a GPU and push_to_hub a token at construction time, so force a CPU build;
    # every other key is still checked (an unknown key raises TypeError)
    training.pop("push_to_hub", None)
    training.update(bf16=False, use_cpu=True)
    cls = GRPOConfig if "grpo" in path.stem else SFTConfig
    args = cls(output_dir=str(tmp_path), **training)
    assert args.output_dir == str(tmp_path)


def test_every_config_has_the_sections_the_scripts_read():
    for path in CONFIGS:
        cfg = load_config(path)
        assert {"run", "model", "data", "training"} <= cfg.keys(), path.name
        assert cfg["run"]["output_dir"].startswith("experiments/"), path.name
