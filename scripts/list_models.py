"""Verify currently available Gemini chat and embedding models via Google GenAI API."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from google import genai

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from forgeai.llm import redact_secrets


def main() -> int:
    load_dotenv(dotenv_path=Path(".env"))
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key or api_key == "your-google-api-key-here":
        print("ERROR: GOOGLE_API_KEY is missing or placeholder in .env.", file=sys.stderr)
        return 1

    client = genai.Client(api_key=api_key)
    chat_models: list[tuple[str, str, list[str]]] = []
    embed_models: list[tuple[str, str, list[str]]] = []

    try:
        models = list(client.models.list())
    except Exception as exc:
        safe_err = redact_secrets(f"{type(exc).__name__}: {exc}", [api_key])
        print(f"ERROR listing models: {safe_err}", file=sys.stderr)
        return 1

    for model in models:
        name = getattr(model, "name", "")
        display = getattr(model, "display_name", "") or ""
        actions = list(getattr(model, "supported_actions", None) or [])
        if any("embed" in a.lower() for a in actions) or "embed" in name.lower():
            embed_models.append((name, display, actions))
        elif any("generatecontent" in a.lower() for a in actions):
            chat_models.append((name, display, actions))

    print("=== Available Chat / Generation Models ===")
    for name, display, actions in sorted(chat_models):
        print(f"  {name}  ({display})  actions={actions}")

    print("\n=== Available Embedding Models ===")
    for name, display, actions in sorted(embed_models):
        print(f"  {name}  ({display})  actions={actions}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
