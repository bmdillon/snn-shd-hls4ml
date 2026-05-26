from __future__ import annotations

import importlib.metadata
import os
import platform
import random
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _version(pkg: str) -> str | None:
    try:
        return importlib.metadata.version(pkg)
    except Exception:
        return None


def get_git_info(path: str | Path = ".") -> dict:
    cwd = Path(path)
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=cwd, text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=cwd, text=True, stderr=subprocess.DEVNULL).strip())
        return {"git_commit": commit, "git_dirty": dirty}
    except Exception:
        return {"git_commit": None, "git_dirty": None}


def collect_environment(device_used: str | None = None, project_root: str | Path = ".") -> dict:
    env = {
        "python_version": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
        "torch_version": str(torch.__version__),
        "snntorch_version": _version("snntorch"),
        "hls4ml_version": _version("hls4ml"),
        "neurobench_version": _version("neurobench"),
        "cuda_available": torch.cuda.is_available(),
        "device_used": device_used,
    }
    env.update(get_git_info(project_root))
    return env


def choose_device(requested: str = "auto") -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return requested
