import json
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import datasets
import torch
import transformers


def get_git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except subprocess.CalledProcessError, FileNotFoundError:
        return None


def collect_environment() -> dict:
    return {
        "timestamp": datetime.now(UTC).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu": (torch.cuda.get_device_name(0) if torch.cuda.is_available() else None),
        "transformers_version": transformers.__version__,
        "datasets_version": datasets.__version__,
        "git_commit": get_git_commit(),
    }


def save_environment(output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    environment = collect_environment()

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(environment, f, ensure_ascii=False, indent=2)
