# ForgeAI

Autonomous agentic RAG builder: turns a natural-language brief and a local document folder (`.pdf`, `.txt`, `.md`, `.csv`) into a grounded LangGraph RAG agent, synthesizes stratified dev/holdout evaluations, grades with a bias-defended hybrid judge, applies targeted diagnostic optimization patches with automatic rollback, and outputs an honest quality report.

## Live App & Demo Video

- **Live Hosted App (Streamlit Community Cloud):** https://forgeai-7n5wvcgrjub8wwj7gbjrg7.streamlit.app/
- **End-to-End Walkthrough (`3m 35s`, `1080p`):**

https://github.com/user-attachments/assets/c7fbd87c-df5e-42b1-9b1a-9d847f01da1f

## Architecture

```text
intake ─▶ groundability ─▶ generate ─▶ evalgen (dev/holdout) ─▶ run_evals ─▶ judge
                                                                     ▲         │
                                              optimize (<=3 iters) ◄─┴─────────┼─► report + export
```

- **Intake & Groundability Guard (`forgeai/stages/intake.py`, `groundability.py`)**: Extracts requirements (with optional `--approve` human checkpoint), verifies brief asks against indexed chunks, promotes unsupported requests to `must_refuse`, and aborts via `AllTopicsUngroundedError` if all topics are ungrounded.
- **Quote-Gated Tooling (`forgeai/stages/generator.py`, `config.py`)**: Tunes retrieval (`chunk_size`, `chunk_overlap`, `top_k`, `score_threshold`) and attaches tools (`calculator`, `csv_lookup`, `weather`, `current_date`) only when verbatim brief quotes and frozen word-boundary intent lexicons match.
- **Stratified & Hard Evals (`forgeai/stages/evalgen.py`)**: Synthesizes `answerable` (`50%`), `out_of_scope` (`25%`), and `edge` (`25%`) cases (with opt-in `--hard-evals`), enforces compound substring deduplication, and isolates `holdout` from optimizer feedback (`assert_no_holdout_leakage`).
- **Bias-Defended Hybrid Judge (`forgeai/stages/judge.py`)**: Deterministic exact numeric/unit/regex and refusal graders execute before blind `JUDGE_MODEL` verification (`JUDGE_MODEL != AGENT_MODEL` strictly enforced).
- **Bounded Critic-Optimizer & Baselines (`forgeai/stages/optimizer.py`, `scripts/baseline_discrimination.py`)**: Routes failures by defect category, enforces prompt safety invariants, tracks rejected edits, rolls back regressions, stops early after 2 flat iterations, and measures discrimination gaps vs `no_retrieval`, `weak_top_k_1`, and `always_refuse` on dev and holdout.
- **Dual LLM Providers (`forgeai/config.py`, `forgeai/llm.py`)**: Supports **OpenAI** (`gpt-4o-mini` / `gpt-4.1-mini` / `text-embedding-3-small`) and **Gemini** (`gemini-2.5-flash` / `gemini-3.5-flash` / `gemini-embedding-001`) with automatic secret redaction.

## Quick Start

Requires Python `3.11+` (`3.13` recommended):

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env
# Set OPENAI_API_KEY or GOOGLE_API_KEY in gitignored .env
```

### Web UI (Streamlit)

```bash
.venv/bin/streamlit run app.py
```

Includes **Build an agent** (brief, document upload, auto/`--approve`, cache toggle, iteration/holdout sliders), **Results** (trajectories, scorecards, discrimination gaps, ZIP bundle export), and **Chat with agent** (grounded replies, citations, refusal indicators, chunk trace).

### CLI (`forge.py` & `runner.py`)

```bash
# Dry run (no LLM calls)
.venv/bin/python forge.py --brief @examples/demo_2_maritime_ops/brief.txt \
  --docs examples/demo_2_maritime_ops/docs --dry-run

# Full unattended build + evaluation + baselines
.venv/bin/python forge.py --brief @examples/demo_1_workplace_policy/brief.txt \
  --docs examples/demo_1_workplace_policy/docs --run-name demo_run_1 --auto --approve --baselines

# Query or chat with a built agent
.venv/bin/python runner.py --agent runs/demo_run_2/agent_final.yaml \
  --docs examples/demo_2_maritime_ops/docs --index-dir runs/demo_run_2/faiss_index --chat

# Export a self-contained runnable bundle
.venv/bin/python forge.py --export ./exported_agent --run-dir runs/demo_run_2
```

## Verified Runs & Testing

Full benchmark matrix across 6 committed `artifact_version >= 2` runs (`demo_run_1`, `demo_run_2`, `unseen_run_u1`, `unseen_run_u2`, `unseen_run_u3`, and OpenAI `weak_start_demo` with `--degrade-start --hard-evals`) is documented in [docs/EVIDENCE.md](docs/EVIDENCE.md).

```bash
.venv/bin/python scripts/verify_artifacts.py --repo-only
.venv/bin/python scripts/verify_artifacts.py --runs-root runs --require-all-five
.venv/bin/pytest -m "not live and not slow" -q
```
