"""T0-7: Scan stages/, prompts/ (excluding synthetic_docs), tools/, and rag.py for domain leakage."""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
FORGEAI_DIR = REPO_ROOT / "forgeai"

BANNED_DOMAIN_WORDS = [
    "hr",
    "payroll",
    "leave",
    "vessel",
    "ship",
    "spares",
    "supplier",
    "salary",
    "employee",
    "vacation",
    "maritime",
    "cargo",
    "crew",
    "pto",
    "invoice",
]

BANNED_REGEX = re.compile(
    r"\b(" + "|".join(re.escape(w) for w in BANNED_DOMAIN_WORDS) + r")\b",
    flags=re.IGNORECASE,
)


def _target_files() -> list[Path]:
    targets: list[Path] = []
    for folder_name in ("stages", "tools", "prompts"):
        folder = FORGEAI_DIR / folder_name
        if not folder.exists():
            continue
        for path in folder.rglob("*"):
            if not path.is_file():
                continue
            if "synthetic_docs" in path.parts or "__pycache__" in path.parts:
                continue
            if path.suffix in {".py", ".md", ".txt", ".yaml", ".yml"}:
                targets.append(path)
    rag_file = FORGEAI_DIR / "rag.py"
    if rag_file.is_file():
        targets.append(rag_file)
    return targets


def test_zero_domain_hardcoding() -> None:
    from forgeai.config import TOOL_INTENT_LEXICONS

    hits: list[str] = []
    for path in _target_files():
        text = path.read_text(encoding="utf-8")
        for idx, line in enumerate(text.splitlines(), start=1):
            match = BANNED_REGEX.search(line)
            if match:
                rel = path.relative_to(REPO_ROOT)
                hits.append(f"{rel}:{idx} matched '{match.group(0)}'")
    for tool_name, phrases in TOOL_INTENT_LEXICONS.items():
        for phrase in phrases:
            match = BANNED_REGEX.search(phrase)
            if match:
                hits.append(f"TOOL_INTENT_LEXICONS[{tool_name}]={phrase!r} matched '{match.group(0)}'")
    assert not hits, "Banned domain word(s) found:\n" + "\n".join(hits)
