from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path


BLOCKED_SUFFIXES = {
    ".7z",
    ".csv",
    ".db",
    ".jsonl",
    ".parquet",
    ".pickle",
    ".pkl",
    ".sqlite",
    ".tar",
    ".xls",
    ".xlsx",
    ".zip",
}
BLOCKED_NAMES = {".env", "sources.local.json"}
TEXT_SUFFIXES = {
    ".cff",
    ".ini",
    ".json",
    ".md",
    ".py",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}
TEXT_NAMES = {".env.example", ".gitignore"}
CONTENT_PATTERNS = {
    "Windows absolute path": re.compile(r"(?<![A-Za-z])[A-Za-z]:[\\/]"),
    "private key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "GitHub token": re.compile(r"gh[opsu]_[A-Za-z0-9]{30,}"),
    "AWS access key": re.compile(r"AKIA[0-9A-Z]{16}"),
}


def candidate_files(root: Path) -> list[Path]:
    try:
        result = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return [
            path
            for path in root.rglob("*")
            if path.is_file() and ".git" not in path.relative_to(root).parts
        ]
    return [root / line for line in result.stdout.splitlines() if line]


def main() -> int:
    parser = argparse.ArgumentParser(description="Check the public repository for release hazards.")
    parser.add_argument("--root", default=".")
    parser.add_argument("--max-file-mib", type=float, default=10.0)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    max_bytes = int(args.max_file_mib * 1024 * 1024)
    issues: list[str] = []

    for path in candidate_files(root):
        relative = path.relative_to(root)
        if path.name in BLOCKED_NAMES or path.suffix.lower() in BLOCKED_SUFFIXES:
            issues.append(f"blocked data/secret file: {relative}")
        if path.stat().st_size > max_bytes:
            issues.append(f"file exceeds {args.max_file_mib:g} MiB: {relative}")
        if path.suffix.lower() not in TEXT_SUFFIXES and path.name not in TEXT_NAMES:
            continue
        if relative.as_posix() in {
            "scripts/check_git_history.py",
            "scripts/check_release.py",
        }:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            issues.append(f"declared text file is not UTF-8: {relative}")
            continue
        for label, pattern in CONTENT_PATTERNS.items():
            if pattern.search(text):
                issues.append(f"{label} found in {relative}")

    if issues:
        print("Release check FAILED")
        for issue in sorted(set(issues)):
            print(f"- {issue}")
        return 2
    print(f"Release check passed: {len(candidate_files(root))} files inspected.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
