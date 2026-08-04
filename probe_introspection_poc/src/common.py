from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


PACKAGE_NAMES = [
    "numpy",
    "pandas",
    "PyYAML",
    "scikit-learn",
    "scipy",
    "matplotlib",
    "seaborn",
    "torch",
    "transformers",
    "safetensors",
]


def load_config(path: str | Path) -> tuple[dict[str, Any], Path]:
    config_path = Path(path).resolve()
    with config_path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    root = config_path.parent.parent
    config["_root"] = str(root)
    config["_config_path"] = str(config_path)
    return config, root


def resolve(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def canonical_config(config: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in config.items() if not key.startswith("_")}


def config_hash(config: dict[str, Any]) -> str:
    payload = json.dumps(canonical_config(config), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifact_identity(config: dict[str, Any]) -> dict[str, str]:
    model = config["model"]
    return {
        "config_hash": config_hash(config),
        "model_name": str(model["name"]),
        "model_revision": str(model["revision"]),
        "tokenizer_revision": str(model.get("tokenizer_revision", model["revision"])),
    }


def metadata_path(path: Path) -> Path:
    return path.with_name(path.name + ".meta.json")


def assert_compatible(path: Path, identity: dict[str, str]) -> bool:
    """Return True for a compatible existing artifact; reject stale output."""
    if not path.exists():
        return False
    sidecar = metadata_path(path)
    if not sidecar.exists():
        raise RuntimeError(f"Refusing to overwrite untracked artifact: {path}")
    previous = json.loads(sidecar.read_text())
    mismatches = {k: (previous.get(k), v) for k, v in identity.items() if previous.get(k) != v}
    if mismatches:
        raise RuntimeError(f"Refusing to overwrite {path}; identity mismatch: {mismatches}")
    return True


def write_json(path: Path, value: Any, identity: dict[str, str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and identity is not None:
        assert_compatible(path, identity)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)
    if identity is not None:
        metadata_path(path).write_text(json.dumps(identity, indent=2, sort_keys=True) + "\n")


def write_text(path: Path, value: str, identity: dict[str, str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and identity is not None:
        assert_compatible(path, identity)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    os.replace(temporary, path)
    if identity is not None:
        metadata_path(path).write_text(json.dumps(identity, indent=2, sort_keys=True) + "\n")


def require_disk_space(target: Path, required_bytes: int, reserve_gb: float) -> None:
    usage = shutil.disk_usage(target.parent if target.parent.exists() else target.parent.parent)
    reserve = int(reserve_gb * 1024**3)
    if usage.free - required_bytes < reserve:
        raise RuntimeError(
            "Insufficient disk space: "
            f"{usage.free / 1024**3:.2f} GiB free, "
            f"{required_bytes / 1024**3:.2f} GiB required, "
            f"{reserve_gb:.2f} GiB reserve requested."
        )


def detect_device() -> dict[str, Any]:
    details: dict[str, Any] = {"platform": platform.platform(), "python": platform.python_version()}
    try:
        import torch

        details["torch_cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            details["gpu"] = torch.cuda.get_device_name(0)
            details["gpu_memory_bytes"] = torch.cuda.get_device_properties(0).total_memory
        else:
            details["gpu"] = None
    except ImportError:
        details["torch_cuda_available"] = False
        details["gpu"] = None
    return details


def package_versions() -> dict[str, str]:
    versions = {}
    for name in PACKAGE_NAMES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not-installed"
    return versions


def git_commit(root: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def update_manifest(
    config: dict[str, Any],
    root: Path,
    updates: dict[str, Any] | None = None,
) -> Path:
    path = resolve(root, config["paths"]["manifest"])
    current: dict[str, Any] = {}
    if path.exists():
        current = json.loads(path.read_text())
        old_hash = current.get("config_hash")
        if old_hash and old_hash != config_hash(config):
            raise RuntimeError(f"Manifest belongs to config {old_hash}, not {config_hash(config)}")
    detected_hardware = detect_device()
    previous_hardware = current.get("hardware", {})
    if previous_hardware.get("gpu") and not detected_hardware.get("gpu"):
        # Analysis may run in a sandbox that hides a GPU used during extraction.
        detected_hardware = previous_hardware
    current.update(
        {
            "run_name": config["run_name"],
            "config_hash": config_hash(config),
            "config_path": str(Path(config["_config_path"]).relative_to(root)),
            "model_name": config["model"]["name"],
            "model_revision": config["model"]["revision"],
            "tokenizer_revision": config["model"].get(
                "tokenizer_revision", config["model"]["revision"]
            ),
            "seed": config["seed"],
            "timestamp_utc": current.get(
                "timestamp_utc", datetime.now(timezone.utc).isoformat()
            ),
            "packages": package_versions(),
            "hardware": detected_hardware,
            "git_commit": git_commit(root),
        }
    )
    if updates:
        current.update(updates)
    write_json(path, current)
    return path


def condition_order(prompts: dict[str, list[str]]) -> list[str]:
    preferred = ["neutral", "deliberate", "length_control", "introspect"]
    missing = set(prompts) - set(preferred)
    if missing:
        raise ValueError(f"Unexpected conditions: {sorted(missing)}")
    return preferred
