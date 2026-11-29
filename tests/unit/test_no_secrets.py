"""T0-7: Repository-wide scan ensuring no API keys or secrets are committed or logged."""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".forgeai_cache",
}

SKIP_FILES = {
    ".env",
}

SECRET_PATTERNS = [
    re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"\bAQ\.[0-9A-Za-z_-]{15,}"),
    re.compile(r"(?<![A-Za-z0-9_-])" + r"sk-" + r"(?:proj-|svcacct-)?[0-9A-Za-z_-]{16,}"),
    re.compile(
        r"(?:GOOGLE_API_KEY|GEMINI_API_KEY|OPENAI_API_KEY|API_KEY|SECRET_KEY)\s*[:=]\s*['\"]?(?!your-(?:google|openai)-api-key-here\b)[A-Za-z0-9_.-]{20,}"
    ),
]


def test_no_secrets_in_repo_or_runs() -> None:
    findings: list[str] = []
    for path in REPO_ROOT.rglob("*"):
        if not path.is_file():
            continue
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.name in SKIP_FILES:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for idx, line in enumerate(text.splitlines(), start=1):
            for pattern in SECRET_PATTERNS:
                if pattern.search(line):
                    rel = path.relative_to(REPO_ROOT)
                    findings.append(f"{rel}:{idx} matched {pattern.pattern}")
    assert not findings, "Potential secret(s) detected:\n" + "\n".join(findings)
