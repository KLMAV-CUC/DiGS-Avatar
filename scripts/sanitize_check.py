"""Scan a release folder for private paths and common secret patterns."""

import argparse
import re
from pathlib import Path


DEFAULT_PATTERNS = [
    r"/home/[^\s\"']+",
    r"/media/[^\s\"']+",
    r"/hdd/[^\s\"']+",
    r"/mnt/[^\s\"']+",
    r"/apdcephfs/[^\s\"']+",
    r"/workspace/[^\s\"']+",
    r"(?<!\.)/cache/[^\s\"']+",
    r"\b[A-Z]:\\[^\s\"']+",
    r"new_disk",
    r"api[_-]?key\s*[:=]",
    r"access[_-]?token\s*[:=]",
    r"secret\s*[:=]",
    r"password\s*[:=]",
]

SKIP_DIRS = {
    ".git",
    "__pycache__",
    "data",
    "processed_data",
    "GT_uv",
    "logs",
    "outputs",
    "pretrained",
    "checkpoints",
    "assets",
}

TEXT_SUFFIXES = {".py", ".yaml", ".yml", ".json", ".md", ".txt", ".sh", ".cu", ".cpp", ".h", ".hpp"}


def should_skip(path: Path) -> bool:
    if path.as_posix() == "scripts/sanitize_check.py":
        return True
    return any(part in SKIP_DIRS for part in path.parts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".", help="Release folder to scan.")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    regexes = [re.compile(pattern, re.IGNORECASE) for pattern in DEFAULT_PATTERNS]
    hits = []

    for path in root.rglob("*"):
        if not path.is_file() or should_skip(path.relative_to(root)) or path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for line_no, line in enumerate(text.splitlines(), start=1):
            if any(regex.search(line) for regex in regexes):
                hits.append((path.relative_to(root), line_no, line.strip()))

    if hits:
        print("Potential private information found:")
        for path, line_no, line in hits[:200]:
            print(f"{path}:{line_no}: {line}")
        raise SystemExit(1)

    print("Sanitize check passed.")


if __name__ == "__main__":
    main()
