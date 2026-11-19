"""Hardware and software provenance for the Student-t mixture benchmark artifacts."""

from __future__ import annotations

import datetime
import os
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

import torch

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _git(repo: Path, *args: str) -> str | None:
    """``git -C repo args`` stdout (stripped), or ``None`` if git fails."""
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), *args],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip()


def git_state(repo: Path) -> dict[str, Any]:
    """Commit, branch and dirty flag (tracked files) of a git checkout; ``None`` if unavailable."""
    status = _git(repo, "status", "--porcelain", "--untracked-files=no")
    return {
        "path": str(repo),
        "commit": _git(repo, "rev-parse", "HEAD") or None,
        "branch": _git(repo, "rev-parse", "--abbrev-ref", "HEAD") or None,
        "dirty": None if status is None else bool(status),
    }


def _version(dist: str) -> str | None:
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return None


def cpu_model() -> str:
    """CPU model name from ``/proc/cpuinfo`` (falls back to ``platform.processor()``)."""
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def torchregress_repo() -> Path:
    """The torchregress checkout the harness is installed against (editable path dep)."""
    import torchregress

    return Path(torchregress.__file__).resolve().parents[2]


def collect(device: str = "cpu") -> dict[str, Any]:
    """Provenance block stored in every artifact of this benchmark."""
    info: dict[str, Any] = {
        "timestamp": datetime.datetime.now(datetime.UTC).isoformat(),
        "command": " ".join(sys.argv),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_model": cpu_model(),
        "cpu_count": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "device": device,
        "versions": {
            name: _version(name)
            for name in ("torch", "numpy", "scipy", "zuko", "torchregress", "scikit-learn")
        },
        "torchregress_git": git_state(torchregress_repo()),
        "harness_git": git_state(_REPO_ROOT),
        "cuda_available": torch.cuda.is_available(),
    }
    if device.startswith("cuda") and torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["cuda_version"] = torch.version.cuda
    return info
