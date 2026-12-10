"""Shared training helpers: config files, model loading, LoRA placement, run manifest.

LoRA (decision 9-4, option A): r = 16, alpha = 32 on q, k, v, o, gate, up, down of the
LANGUAGE MODEL only. Ministral 3's vision tower has layers with the same names
(``model.vision_tower...q_proj``), so the target is a regex that requires ``language_model``.
"""

from __future__ import annotations

import json
import logging
import platform
import subprocess
import time
from importlib import metadata
from pathlib import Path
from typing import Any

import yaml
from transformers import TrainerCallback

from text2sql_grpo.records import ROOT

logger = logging.getLogger(__name__)

# Matches text-model names ("model.layers.N.self_attn.q_proj", used since GPU step 1) and the
# text+vision class ("model.language_model.layers..."); the vision tower and projector are
# always excluded (they have layers with the same names).
LM_LORA_TARGETS = (
    r"^(?!.*(vision_tower|multi_modal_projector))"
    r".*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
)
PACKAGES = ("torch", "transformers", "trl", "peft", "accelerate", "datasets", "vllm")


def load_config(path: Path) -> dict[str, Any]:
    """Read a YAML run config.

    Args:
        path: Config file.

    Returns:
        The config as a dict (sections: run, model, data, lora, training, ...).
    """
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def lora_config(cfg: dict[str, Any]) -> Any:  # noqa: ANN401
    """Build the PEFT LoRA config for the language model only.

    Args:
        cfg: The ``lora`` section (r, alpha, dropout).

    Returns:
        A ``peft.LoraConfig``.
    """
    from peft import LoraConfig

    return LoraConfig(
        r=int(cfg.get("r", 16)),
        lora_alpha=int(cfg.get("alpha", 32)),
        lora_dropout=float(cfg.get("dropout", 0.0)),
        target_modules=LM_LORA_TARGETS,
        task_type="CAUSAL_LM",
    )


def load_model(model_id: str, dtype: str = "bfloat16") -> Any:  # noqa: ANN401
    """Load the model with the class its config asks for.

    The text-only extraction (models/ministral3-3b-text, scripts/make_text_model.py) loads as
    a causal LM; the original text+vision checkpoint as image-text-to-text.

    Args:
        model_id: Hugging Face id or local path.
        dtype: Torch dtype name, e.g. "bfloat16".

    Returns:
        The model.
    """
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText

    archs = AutoConfig.from_pretrained(model_id).architectures or []
    text_only = any(a.endswith("ForCausalLM") for a in archs)
    cls = AutoModelForCausalLM if text_only else AutoModelForImageTextToText
    return cls.from_pretrained(model_id, dtype=getattr(torch, dtype))


def _git(*args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _versions() -> dict[str, str]:
    out = {}
    for pkg in PACKAGES:
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = "not installed"
    return out


def _hardware() -> dict[str, Any]:
    info: dict[str, Any] = {"platform": platform.platform(), "python": platform.python_version()}
    try:
        import torch

        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["gpu_memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
        else:
            info["gpu"] = None
    except ImportError:
        info["gpu"] = None
    return info


def write_manifest(out_dir: Path, cfg: dict[str, Any], **extra: Any) -> Path:  # noqa: ANN401
    """Write ``manifest.json`` for a run: config, git commit, versions, hardware, start time.

    Args:
        out_dir: Run folder.
        cfg: The run config.
        **extra: More fields (e.g. resumed_from).

    Returns:
        Path of the manifest.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "config": cfg,
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "versions": _versions(),
        "hardware": _hardware(),
        "started_unix": time.time(),
        **extra,
    }
    path = out_dir / "manifest.json"
    path.write_text(json.dumps(manifest, indent=1, default=str), encoding="utf-8")
    return path


def finish_manifest(out_dir: Path, **extra: Any) -> None:  # noqa: ANN401
    """Add end time, elapsed seconds and any extra fields to an existing manifest.

    Args:
        out_dir: Run folder.
        **extra: More fields (e.g. final metrics).
    """
    path = out_dir / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["finished_unix"] = time.time()
    manifest["elapsed_s"] = round(manifest["finished_unix"] - manifest["started_unix"], 1)
    manifest.update(extra)
    path.write_text(json.dumps(manifest, indent=1, default=str), encoding="utf-8")


def last_checkpoint(out_dir: Path) -> Path | None:
    """Newest ``checkpoint-N`` folder in a run folder, or None.

    Args:
        out_dir: Run folder.

    Returns:
        Path of the checkpoint with the highest N.
    """
    ckpts = [p for p in Path(out_dir).glob("checkpoint-*") if p.name.split("-")[-1].isdigit()]
    return max(ckpts, key=lambda p: int(p.name.split("-")[-1])) if ckpts else None


class TimeLimit(TrainerCallback):
    """Stop training (and save a checkpoint) once ``max_hours`` of wall time have passed.

    A cost guard for paid GPU time: the run ends cleanly at the next step after the limit.
    """

    def __init__(self, max_hours: float) -> None:
        """Set the limit.

        Args:
            max_hours: Wall-clock budget for this training call.
        """
        self.max_s = max_hours * 3600
        self.t0 = time.monotonic()

    def on_step_end(self, args, state, control, **kwargs):  # noqa: ANN001, ANN201, ANN003
        """Ask the trainer to save and stop once the time is up."""
        if time.monotonic() - self.t0 >= self.max_s:
            logger.info("time limit reached at step %d: saving and stopping", state.global_step)
            control.should_save = True
            control.should_training_stop = True
        return control
