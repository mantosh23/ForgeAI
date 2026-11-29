"""Phase 12 stretch: portable self-contained agent bundle exporter."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from forgeai.llm import LLMClient, redact_secrets
from forgeai.rag import RAGIndex, SUPPORTED_EXTENSIONS, relative_to_docs, resolve_docs_dir
from forgeai.runner import load_agent_definition
from forgeai.schemas import AgentDefinition


class ExportedBundle(BaseModel):
    """Locations of artifacts inside an exported standalone ForgeAI agent bundle."""

    bundle_dir: Path
    agent_path: Path
    docs_dir: Path
    index_dir: Path | None = None
    card_path: Path
    cli_script_path: Path


def _render_agent_card(
    definition: AgentDefinition,
    *,
    run_meta: dict[str, Any] | None = None,
    has_index: bool = False,
) -> str:
    ret = definition.retrieval
    lines: list[str] = [
        f"# Agent Card: `{definition.name}` (`{definition.version}`)",
        "",
        "### Configuration",
        f"- **Tools**: `{definition.tools}`",
        f"- **Retrieval**: `chunk_size={ret.chunk_size}`, `chunk_overlap={ret.chunk_overlap}`, "
        f"`top_k={ret.top_k}`, `score_threshold={ret.score_threshold}`, `query_rewrite={ret.query_rewrite}`",
        f"- **Prebuilt FAISS Index Included**: `{has_index}`",
        f"- **Citation Format**: `{definition.output_contract.citation_format}`",
        f"- **Refusal Format**: `{definition.output_contract.refusal_format}`",
        "",
    ]
    if run_meta:
        score = run_meta.get("final_score", "n/a")
        stop = redact_secrets(str(run_meta.get("stop_reason", "n/a")))
        lines.extend(
            [
                "### Build Verification Summary",
                f"- **Source Run ID**: `{run_meta.get('run_id', 'n/a')}`",
                f"- **Final Synthetic Score**: `{score}`",
                f"- **Stop Reason**: {stop}",
                "",
            ]
        )
    lines.extend(
        [
            "### Quick Usage",
            "```bash",
            "python ask.py --question \"<your question>\"",
            "python ask.py --chat",
            "```",
            "",
            "### Caveats",
            "- Answers are constrained strictly to documents bundled under `docs/` and allowed tools.",
            "- Requires `GOOGLE_API_KEY` configured in `.env` or environment when invoking Gemini models.",
            "",
        ]
    )
    return "\n".join(lines)


def _render_ask_script(repo_root_hint: Path) -> str:
    return (
        '"""Standalone runner CLI for this exported ForgeAI agent bundle."""\n\n'
        "from __future__ import annotations\n\n"
        "import argparse\n"
        "import sys\n"
        "from pathlib import Path\n\n"
        f"_FALLBACK_REPO = Path({str(repo_root_hint)!r})\n"
        "_HERE = Path(__file__).resolve().parent\n"
        "try:\n"
        "    import forgeai  # noqa: F401\n"
        "except ImportError:\n"
        "    if _FALLBACK_REPO.is_dir():\n"
        "        sys.path.insert(0, str(_FALLBACK_REPO))\n\n"
        "from forgeai.runner import main as runner_main\n\n\n"
        "def main(argv: list[str] | None = None) -> int:\n"
        "    parser = argparse.ArgumentParser(description='Ask this exported ForgeAI agent.')\n"
        "    parser.add_argument('--question', default=None, help='Single question to ask.')\n"
        "    parser.add_argument('--chat', action='store_true', help='Start interactive multi-turn chat.')\n"
        "    parser.add_argument('--no-cache', action='store_true', help='Bypass local disk cache.')\n"
        "    args = parser.parse_args(argv)\n\n"
        "    forwarded = [\n"
        "        '--agent', str(_HERE / 'agent.yaml'),\n"
        "        '--docs', str(_HERE / 'docs'),\n"
        "    ]\n"
        "    if (_HERE / 'faiss_index' / 'chunks.json').is_file():\n"
        "        forwarded.extend(['--index-dir', str(_HERE / 'faiss_index')])\n"
        "    if args.question:\n"
        "        forwarded.extend(['--question', args.question])\n"
        "    if args.chat or not args.question:\n"
        "        forwarded.append('--chat')\n"
        "    if args.no_cache:\n"
        "        forwarded.append('--no-cache')\n"
        "    return runner_main(forwarded)\n\n\n"
        "if __name__ == '__main__':\n"
        "    raise SystemExit(main())\n"
    )


def export_agent_bundle(
    *,
    agent_path: Path | str | None = None,
    docs_dir: Path | str | None = None,
    run_dir: Path | str | None = None,
    out_dir: Path | str,
    include_index: bool = True,
    llm_client: LLMClient | None = None,
) -> ExportedBundle:
    """Export a self-contained runnable agent package to `out_dir`."""
    resolved_run = Path(run_dir) if run_dir is not None else None
    resolved_agent_path: Path | None = Path(agent_path) if agent_path is not None else None
    resolved_docs_dir: Path | None = Path(docs_dir) if docs_dir is not None else None
    run_meta: dict[str, Any] | None = None

    if resolved_run is not None:
        if not resolved_run.is_dir():
            raise FileNotFoundError(f"Run directory not found: '{resolved_run}'.")
        if resolved_agent_path is None:
            resolved_agent_path = resolved_run / "agent_final.yaml"
        if (resolved_run / "run_meta.json").is_file():
            run_meta = json.loads((resolved_run / "run_meta.json").read_text(encoding="utf-8"))
        if resolved_docs_dir is None:
            saved_dir = ""
            saved_root = ""
            for meta_cand in (resolved_run / "run_meta.json", resolved_run / "checkpoint.json"):
                if meta_cand.is_file():
                    meta_obj = json.loads(meta_cand.read_text(encoding="utf-8"))
                    if isinstance(meta_obj, dict):
                        if not saved_dir and meta_obj.get("docs_dir"):
                            saved_dir = str(meta_obj["docs_dir"])
                        inv_obj = meta_obj.get("inventory")
                        if not saved_root and isinstance(inv_obj, dict) and inv_obj.get("docs_root"):
                            saved_root = str(inv_obj["docs_root"])
            resolved_docs_dir = resolve_docs_dir(
                saved_dir, docs_root=saved_root or saved_dir, run_dir=resolved_run
            )

    if resolved_agent_path is None or not resolved_agent_path.is_file():
        raise FileNotFoundError("Valid agent YAML path or run directory with agent_final.yaml is required.")
    if resolved_docs_dir is None or not resolved_docs_dir.is_dir():
        raise FileNotFoundError(f"Valid documents directory not found: '{resolved_docs_dir}'.")

    definition = load_agent_definition(resolved_agent_path)
    bundle_dir = Path(out_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    out_agent_path = bundle_dir / "agent.yaml"
    out_agent_path.write_text(definition.to_yaml(), encoding="utf-8")

    out_docs_dir = bundle_dir / "docs"
    out_docs_dir.mkdir(parents=True, exist_ok=True)
    for src_file in sorted(resolved_docs_dir.rglob("*")):
        if not src_file.is_file() or src_file.name.startswith("."):
            continue
        if src_file.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        rel = src_file.relative_to(resolved_docs_dir)
        dest = out_docs_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_file, dest)

    out_index_dir: Path | None = None
    src_index = (resolved_run / "faiss_index") if resolved_run is not None else None
    if include_index and src_index is not None and (src_index / "chunks.json").is_file():
        out_index_dir = bundle_dir / "faiss_index"
        if out_index_dir.exists():
            shutil.rmtree(out_index_dir)
        shutil.copytree(src_index, out_index_dir)
        # Rebind csv_paths inside meta.json to bundled docs/ so bundle is standalone!
        meta_path = out_index_dir / "meta.json"
        if meta_path.is_file():
            meta_obj = json.loads(meta_path.read_text(encoding="utf-8"))
            rebound_csvs: list[str] = []
            for p_str in meta_obj.get("csv_paths", []):
                cand_sub = out_docs_dir / Path(p_str)
                cand_rel = cand_sub if cand_sub.is_file() else (out_docs_dir / Path(p_str).name)
                if cand_rel.is_file():
                    rebound_csvs.append(relative_to_docs(cand_rel, out_docs_dir))
            meta_obj["docs_root"] = "docs"
            meta_obj["csv_paths"] = rebound_csvs
            meta_path.write_text(json.dumps(meta_obj, indent=2, ensure_ascii=False), encoding="utf-8")
    elif include_index and llm_client is not None:
        out_index_dir = bundle_dir / "faiss_index"
        idx = RAGIndex.from_directory(
            out_docs_dir,
            embeddings=llm_client,
            chunk_size=definition.retrieval.chunk_size,
            chunk_overlap=definition.retrieval.chunk_overlap,
        )
        idx.save(out_index_dir)

    card_path = bundle_dir / "AGENT_CARD.md"
    card_path.write_text(
        _render_agent_card(definition, run_meta=run_meta, has_index=out_index_dir is not None),
        encoding="utf-8",
    )

    repo_root_hint = Path(__file__).resolve().parents[1]
    cli_script_path = bundle_dir / "ask.py"
    cli_script_path.write_text(_render_ask_script(repo_root_hint), encoding="utf-8")
    return ExportedBundle(
        bundle_dir=bundle_dir,
        agent_path=out_agent_path,
        docs_dir=out_docs_dir,
        index_dir=out_index_dir,
        card_path=card_path,
        cli_script_path=cli_script_path,
    )
