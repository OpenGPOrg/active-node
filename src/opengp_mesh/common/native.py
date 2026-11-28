"""Dynamic loader for the optional C++ pybind11 module (opengp_native)."""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from typing import Any


def _candidate_dirs() -> list[Path]:
    dirs: list[Path] = []
    env_dir = os.environ.get("OPENGP_NATIVE_DIR", "").strip()
    if env_dir:
        dirs.append(Path(env_dir).expanduser().resolve())

    repo_root = Path(__file__).resolve().parents[3]
    dirs.extend(
        [
            repo_root / "build",
            repo_root.parent / "Inference-System" / "build",
            repo_root.parent / "Inference-System" / "build-python",
        ]
    )
    return dirs


def _has_native_binary(directory: Path) -> bool:
    if not directory.is_dir():
        return False
    for pattern in ("opengp_native*.so", "opengp_native*.dylib", "opengp_native*.pyd"):
        if any(directory.glob(pattern)):
            return True
    return False


def load_opengp_native() -> Any:
    """Import opengp_native, searching sibling Inference-System build directories if needed."""
    try:
        return importlib.import_module("opengp_native")
    except ImportError:
        pass

    searched: list[str] = []
    for candidate in _candidate_dirs():
        searched.append(str(candidate))
        if _has_native_binary(candidate):
            candidate_str = str(candidate)
            if candidate_str not in sys.path:
                sys.path.insert(0, candidate_str)
            return importlib.import_module("opengp_native")

    raise ImportError(
        "Could not locate the compiled 'opengp_native' C++ extension module.\n"
        f"Searched: {', '.join(searched)}\n"
        "Build it in Inference-System with:\n"
        "  cmake -S ../Inference-System -B ../Inference-System/build "
        "-DCMAKE_BUILD_TYPE=Release -DOPENGP_PYTHON=ON "
        "-DPython_EXECUTABLE=\"$(pwd)/.venv/bin/python\" && "
        "cmake --build ../Inference-System/build -j$(nproc)"
    )
