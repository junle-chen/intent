"""Resolve the shared experiment specification and local runtime defaults."""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPEC = ROOT / "configs/intent.json"


def _read_spec(path: Path, parents: tuple[Path, ...] = ()) -> tuple[dict, dict]:
    path = path.resolve()
    if path in parents:
        raise ValueError("configuration inheritance contains a cycle")
    raw = path.read_bytes()
    spec = json.loads(raw)
    hashes = {os.path.relpath(path, ROOT): hashlib.sha256(raw).hexdigest()}
    parent = spec.pop("extends", None)
    if parent:
        base, inherited = _read_spec(path.parent / parent, (*parents, path))
        spec = _merge(base, spec)
        hashes.update(inherited)
    return spec, hashes


def _merge(base: dict, overrides: dict) -> dict:
    result = copy.deepcopy(base)
    for key, value in overrides.items():
        result[key] = (
            _merge(result[key], value)
            if isinstance(value, dict) and isinstance(result.get(key), dict)
            else copy.deepcopy(value)
        )
    return result


def spec_hashes(path: str | Path = DEFAULT_SPEC) -> dict[str, str]:
    return _read_spec(ROOT / path)[1]


def serving_settings(spec: dict, role: str) -> dict:
    """Resolve shared vLLM defaults and a service-specific override."""
    settings = spec.get("serving", {})
    return {**settings.get("defaults", {}), **settings.get(role, {})}


def load_spec(path: str | Path = DEFAULT_SPEC) -> dict:
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    spec, _ = _read_spec(path)
    runtime = spec["runtimes"]
    python = runtime.get("python") or sys.executable
    home = Path(runtime.get("huggingface_home") or os.environ.get(
        "HF_HOME", str(Path.home() / ".cache/huggingface")
    )).expanduser()
    hub = Path(runtime.get("huggingface_hub_cache") or os.environ.get(
        "HF_HUB_CACHE", str(home / "hub")
    )).expanduser()
    runtime.update(
        training_python=runtime.get("training_python") or python,
        evaluation_python=runtime.get("evaluation_python") or python,
        serving_python=runtime.get("serving_python") or python,
        huggingface_home=str(home),
        huggingface_hub_cache=str(hub),
    )
    for role in ("training", "evaluation", "serving"):
        key = f"{role}_python"
        executable = os.environ.get(f"INTENT_{role.upper()}_PYTHON") or runtime[key]
        # Bare commands are resolved through PATH; relative environment paths
        # are resolved from the repository, even inside a frozen run directory.
        runtime[key] = str(ROOT / executable) if "/" in executable and not Path(executable).is_absolute() else executable
    defaults = spec.get("domain_defaults", {})
    spec["domains"] = {
        name: {**copy.deepcopy(defaults), **domain}
        for name, domain in spec["domains"].items()
    }
    return spec
