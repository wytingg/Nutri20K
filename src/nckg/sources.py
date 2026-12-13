from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SourceStatus:
    source_id: str
    required: bool
    access: str
    path: str
    exists: bool
    kind: str
    size_bytes: int
    sha256: str | None
    file_hashes: dict[str, str]
    issues: tuple[str, ...]


def registry_path(project_root: Path) -> Path:
    configured = os.environ.get("NCKG_SOURCES_FILE")
    if configured:
        path = Path(configured).expanduser()
        return path if path.is_absolute() else (project_root / path).resolve()
    local = project_root / "config" / "sources.local.json"
    return local if local.exists() else project_root / "config" / "sources.json"


def load_registry(project_root: Path) -> dict[str, Any]:
    path = registry_path(project_root)
    return json.loads(path.read_text(encoding="utf-8"))


def source_path(project_root: Path, source_id: str) -> Path:
    registry = load_registry(project_root)
    matches = [source for source in registry["sources"] if source["id"] == source_id]
    if not matches:
        raise KeyError(f"Source not found in registry: {source_id}")
    source = matches[0]
    env_var = source.get("env_var")
    raw_path = os.environ.get(env_var) if env_var else None
    configured_path = Path(raw_path or source["local_path"]).expanduser()
    return (
        configured_path
        if configured_path.is_absolute()
        else project_root / configured_path
    ).resolve()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def directory_size(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def inspect_sources(project_root: Path, with_hashes: bool = False) -> list[SourceStatus]:
    registry = load_registry(project_root)
    statuses: list[SourceStatus] = []
    for source in registry["sources"]:
        path = source_path(project_root, source["id"])
        kind = "missing"
        size_bytes = 0
        digest = None
        file_hashes = {}
        issues = []
        files = source.get("files", {})
        try:
            if path.is_dir():
                kind = "directory"
                size_bytes = directory_size(path)
                for label, filename in files.items():
                    required_file = path / filename
                    if not required_file.is_file():
                        issues.append(f"Missing file: {filename}")
                    elif with_hashes:
                        file_hashes[label] = sha256_file(required_file)
                        expected = source.get("file_sha256", {}).get(label)
                        if expected and file_hashes[label] != expected:
                            issues.append(f"SHA-256 mismatch: {filename}")
            elif path.is_file():
                kind = "file"
                size_bytes = path.stat().st_size
                if files:
                    issues.append("Expected a directory")
                if with_hashes:
                    digest = sha256_file(path)
        except PermissionError:
            issues.append("Access denied")
        statuses.append(
            SourceStatus(
                source_id=source["id"],
                required=bool(source.get("required", False)),
                access=source["access"],
                path=str(path),
                exists=kind != "missing" and not issues,
                kind=kind,
                size_bytes=size_bytes,
                sha256=digest,
                file_hashes=file_hashes,
                issues=tuple(issues),
            )
        )
    return statuses


def write_inventory(
    project_root: Path, output_path: Path, with_hashes: bool = True
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    registry = load_registry(project_root)
    statuses = inspect_sources(project_root, with_hashes=with_hashes)
    payload = {
        "registry_version": registry["registry_version"],
        "sources": [status.__dict__ for status in statuses],
    }
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
