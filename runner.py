"""Root CLI wrapper for forgeai.runner (`python runner.py --agent ... --docs ...`)."""

from __future__ import annotations

from forgeai.runner import main

if __name__ == "__main__":
    raise SystemExit(main())
