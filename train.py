#!/usr/bin/env python3
"""
Wrapper for mlx_lm.lora training.
Validates environment and config, then launches training.
"""
import subprocess
import sys
from pathlib import Path


def check_requirements():
    required_files = [
        "config.yaml",
        "data/train.jsonl",
        "data/valid.jsonl",
    ]
    missing = [f for f in required_files if not Path(f).exists()]
    if missing:
        print("ERROR: Missing required files:")
        for f in missing:
            print(f"  {f}")
        print("\nRun: python data/prepare.py")
        sys.exit(1)
    print("Requirements check passed.")


def main():
    check_requirements()
    print("Starting LoRA fine-tuning with mlx-lm...")
    print("Config: config.yaml")
    print("Output: adapters/")
    print("-" * 60)

    cmd = [
        sys.executable, "-m", "mlx_lm", "lora",
        "--config", "config.yaml",
    ]
    result = subprocess.run(cmd)
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
