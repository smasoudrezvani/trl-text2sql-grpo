"""Write .env.gpu with ONLY the Hugging Face token, for copying to a rented GPU machine.

The laptop's .env holds several other providers' API keys; none of them may leave the laptop.
The token value is never printed.

Usage:
    uv run python scripts/make_gpu_env.py
"""

from __future__ import annotations

from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Copy HF_TOKEN from .env into .env.gpu."""
    token = dotenv_values(ROOT / ".env").get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN missing in .env")
    out = ROOT / ".env.gpu"
    out.write_text(f"HF_TOKEN={token}\n", encoding="utf-8", newline="\n")
    print(f"wrote {out.name} (1 key: HF_TOKEN, value not shown)")


if __name__ == "__main__":
    main()
