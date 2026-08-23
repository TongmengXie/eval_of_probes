#!/usr/bin/env python3
"""Write or verify SHA-256 checksums for local experiment artifacts.

The manifest intentionally excludes virtual environments and model caches. Run
with ``--write`` before transfer, copy the listed roots, then run without
``--write`` on the destination instance.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


REPOSITORY = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = REPOSITORY / "MIGRATION_FILES.sha256"
ARTIFACT_ROOTS = (
    Path("ift_reproduction/artifacts"),
    Path("probe_introspection_poc/data"),
    Path("probe_introspection_poc/outputs"),
    Path("SymposiumPoster_AHW_vPortrait.pdf"),
)
EXCLUDED_PARTS = {".venv", "__pycache__", ".pytest_cache"}


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def artifact_files() -> list[Path]:
    files: list[Path] = []
    for relative_root in ARTIFACT_ROOTS:
        root = REPOSITORY / relative_root
        if root.is_file():
            files.append(root)
        elif root.is_dir():
            files.extend(
                path
                for path in root.rglob("*")
                if path.is_file() and not EXCLUDED_PARTS.intersection(path.parts)
            )
    return sorted(set(files), key=lambda path: path.relative_to(REPOSITORY).as_posix())


def write_manifest(path: Path) -> int:
    files = artifact_files()
    lines = [f"{digest(item)}  {item.relative_to(REPOSITORY).as_posix()}" for item in files]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    size = sum(item.stat().st_size for item in files)
    print(f"Wrote {path}: {len(files)} files, {size / 1024**3:.2f} GiB")
    return 0


def verify_manifest(path: Path) -> int:
    failures: list[str] = []
    checked = 0
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            expected, relative = line.split("  ", 1)
        except ValueError:
            failures.append(f"line {line_number}: malformed")
            continue
        target = REPOSITORY / relative
        if not target.is_file():
            failures.append(f"missing: {relative}")
        elif digest(target) != expected:
            failures.append(f"checksum mismatch: {relative}")
        checked += 1
    if failures:
        print("Migration verification FAILED")
        for failure in failures:
            print(f"- {failure}")
        return 1
    print(f"Migration verification passed: {checked} files")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", help="replace the manifest with current checksums")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()
    return write_manifest(args.manifest) if args.write else verify_manifest(args.manifest)


if __name__ == "__main__":
    raise SystemExit(main())

