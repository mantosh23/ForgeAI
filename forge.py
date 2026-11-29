"""Root CLI entrypoint for ForgeAI (`python forge.py ...`)."""

from __future__ import annotations

from forgeai.forge import main

if __name__ == "__main__":
    raise SystemExit(main())
