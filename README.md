

https://github.com/user-attachments/assets/c7fbd87c-df5e-42b1-9b1a-9d847f01da1f

---
title: ForgeAI — Agent That Builds Agents
emoji: 🛠️
colorFrom: indigo
colorTo: cyan
sdk: docker
app_port: 7860
pinned: false
---

# ForgeAI

Autonomous RAG-agent factory: turns a natural-language brief and a local document folder (`.pdf`, `.txt`, `.md`, `.csv`) into a grounded LangGraph RAG agent, auto-generates validated multi-bucket evaluations, scores with a bias-defended hybrid judge, applies targeted diagnostic optimization patches with rollback safety guards, and writes an honest 10-section run report.

## Live Demo & Video Walkthrough

<video src="https://github.com/user-attachments/assets/c7fbd87c-df5e-42b1-9b1a-9d847f01da1f" controls width="100%"></video>

- **Live Deployed Web App (Streamlit Community Cloud)**: https://forgeai-7n5wvcgrjub8wwj7gbjrg7.streamlit.app/
- **End-to-End Walkthrough Video (`3m 35s`, `1080p`)**: [ForgeAI_Demo.mp4](ForgeAI_Demo.mp4) — covers architecture, intake & groundability guard, quote-gated tool selection, eval generation & anti-leakage, critic-optimizer & baselines, live Streamlit Cloud **Build / Results / Chat / Refusal**, `runner.py` & `--export` CLI, 6 verified runs (`artifact_version >= 2`), and honest engineering limitations.

## Architecture Overview

ForgeAI executes a stateful LangGraph `StateGraph` with per-node `checkpoint.json` and FAISS index persistence (`runs/<run_id>/`):

```text
intake -> groundability -> generate -> evalgen -> run_evals -> judge --(failing & under cap)--> optimize --+
                                                                 |                                        |
                                                                 +-----(0 failures / max_iter / early)----+-> report
```

- **Intake & Groundability Guard (`forgeai/stages/intake.py`, `groundability.py`)**: Extracts requirements, reconciles short-preview assumptions against full indexed chunks, flags ungrounded topics into `must_refuse`, and aborts loudly (`AllTopicsUngroundedError`) if every topic is unsupported.
- **Generator (`forgeai/stages/generator.py`)**: Tunes chunking, overlap, `top_k`, and score threshold from corpus metadata; enforces deterministic tool selection guardrails (`calculator`, `csv_lookup`, `weather`, `current_date`) over LLM proposals.
- **Eval Generator (`forgeai/stages/evalgen.py`)**: Stratified sampling across `answerable`, `out_of_scope`, and `edge` (including cross-document) buckets with `fact_in_chunk`, numeric consistency, similarity threshold, dedup, regeneration rounds, and transparent `evalgen_drop_log.json`.
- **Hybrid Judge (`forgeai/stages/judge.py`)**: Deterministic matchers (normalized units, numbers, number-words, tool numeric verification, lexical support, refusal patterns) execute first before blind `JUDGE_MODEL` verification (`JUDGE_MODEL != AGENT_MODEL` strictly enforced).
- **Critic-Optimizer (`forgeai/stages/optimizer.py`)**: Classifies failures (`retrieval_miss`, `prompt_defect`, `hallucination`, `wrong_refusal`, `contract_violation`, `tool_error`), applies targeted patches, enforces safety invariants pre-eval, rolls back regressions, and stops early after 2 non-improving iterations (hard cap `max_iter <= 3`).
- **Reporting & Diagnostics (`forgeai/stages/report.py`)**: Outputs machine-readable `scorecard.md`, 10-section `report.md` (with strict fail-only Section 6 and mandatory caveats in Section 10 even at `1.0`), and redacted `run_meta.json`.
- **Comparator & Exporter (`forgeai/compare.py`, `forgeai/export.py`)**: Order-swap-invariant blind A/B version comparison (`comparison.md`) and standalone runnable agent export (`ask.py`, `AGENT_CARD.md`, `agent.yaml`, `faiss_index/`, `docs/`).

## Setup

Requires Python `3.11+` (`3.13` recommended; `.venv` already configured locally):

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env
# Edit gitignored .env and set GOOGLE_API_KEY
```

Discover/verify available Gemini models anytime:

```bash
.venv/bin/python scripts/list_models.py
```

Default verified model roles (`forgeai/config.py`):
- `FORGEAI_GENERATOR_MODEL`: `models/gemini-2.5-flash`
- `FORGEAI_AGENT_MODEL`: `models/gemini-3.5-flash-lite`
- `FORGEAI_JUDGE_MODEL`: `models/gemini-3.5-flash` (enforced distinct from `AGENT_MODEL`)
- `FORGEAI_EMBEDDING_MODEL`: `models/gemini-embedding-001`

## CLI Usage

### Build & Optimize an Agent (`forge.py`)

```bash
# Inspect plan and document inventory without LLM calls
.venv/bin/python forge.py --brief @examples/demo_1_workplace_policy/brief.txt \
  --docs examples/demo_1_workplace_policy/docs --dry-run

# Unattended full build, evaluation, optimization, and report
.venv/bin/python forge.py --brief @examples/demo_2_maritime_ops/brief.txt \
  --docs examples/demo_2_maritime_ops/docs --run-name my_run --auto --max-iter 3

# Interactive clarifications + requirements approval checkpoint (`approval` recorded in requirements.json + events.jsonl)
.venv/bin/python forge.py --brief "Build a grounded assistant..." --docs ./docs --approve

# Include weak-baseline discrimination scoring (dev & holdout), opt-in hard evals, or weak-start demo
.venv/bin/python forge.py --brief @examples/demo_1_workplace_policy/brief.txt \
  --docs examples/demo_1_workplace_policy/docs --run-name demo_run_1 --auto --approve --baselines --no-cache
.venv/bin/python forge.py --baselines --run-dir runs/demo_run_2
.venv/bin/python forge.py --brief @examples/demo_1_workplace_policy/brief.txt \
  --docs examples/demo_1_workplace_policy/docs --run-name weak_start_demo --auto --degrade-start --hard-evals --baselines

# Resume an interrupted run without duplicate LLM calls
.venv/bin/python forge.py --run-name my_run --resume
```

Budget caps can be overridden per run with `--max-calls`, `--max-tokens`, and `--max-seconds` (and disk caching disabled with `--no-cache`), while `--baselines-threshold` configures the minimum discrimination gap warning (default `0.20`).

### Run a Built Agent (`runner.py`)

```bash
# Single question (JSON output + trace)
.venv/bin/python runner.py --agent runs/demo_run_2/agent_final.yaml \
  --docs examples/demo_2_maritime_ops/docs --question "Which parts are below reorder threshold?"

# Interactive multi-turn chat
.venv/bin/python runner.py --agent runs/demo_run_2/agent_final.yaml \
  --docs examples/demo_2_maritime_ops/docs --index-dir runs/demo_run_2/faiss_index --chat
```

### Blind A/B Version Comparison & Portable Bundle Export

```bash
# Compare v0 vs agent_final inside a completed run using blind position-swapped JUDGE_MODEL
.venv/bin/python forge.py --compare --run-dir runs/demo_run_1 --max-cases 10

# Export a self-contained runnable bundle
.venv/bin/python forge.py --export ./exported_agent --run-dir runs/demo_run_2
.venv/bin/python ./exported_agent/ask.py --chat
```

## Evaluation Scoring Formula

- **Per-case score** (`[0.0, 1.0]`):
  - `0.0` if `refusal_ok == False` or `contract_violation == True`.
  - Refusal cases (`should_refuse=True`): `1.0` iff `refusal_ok and grounded`, else `0.0`.
  - Answerable & edge cases (`should_refuse=False`): `0.60 * correct + 0.40 * grounded` (or `0.0` if both are `False`).
- **Aggregate score** (`overall_score`):
  - Weighted mean across buckets: `0.50 * answerable + 0.25 * out_of_scope + 0.25 * edge` (renormalized across non-empty buckets), reported alongside overall `pass_rate`, `grounded_rate`, `refusal_accuracy`, per-bucket breakdown, and `deterministic_share` (`judged_by` ratio).

## Verified Demonstration Runs

See [docs/EVIDENCE.md](docs/EVIDENCE.md) for the auto-generated artifact matrix across the 5 regenerated `artifact_version >= 2` uncached runs (`demo_run_1`, `demo_run_2`, `unseen_run_u1`, `unseen_run_u2`, `unseen_run_u3`):
- **Quote-evidence tool attachment**: `demo_run_1`, `unseen_run_u1`, and `unseen_run_u2` attach `[]` (`none`), while `demo_run_2` and `unseen_run_u3` attach `['calculator', 'csv_lookup']` backed by verbatim brief quotes.
- **Human checkpoint proof**: `demo_run_1` records `requirements.json["approval"]` (`mode="cli"`, `edited=False`) and `requirements_approved` in `events.jsonl`.
- **Weak-baseline discrimination (`baselines.json` + Section 11)**: Measures final agent vs `no_retrieval`, `weak_top_k_1`, and `always_refuse` independently on `dev` and `holdout`.

## Testing

```bash
# Full fast deterministic offline unit + adversarial + security + domain-agnostic suite
.venv/bin/pytest -m "not live" -q

# Live Gemini API integration tests (requires valid GOOGLE_API_KEY in .env)
.venv/bin/pytest -m live -q
```

## Web UI (Streamlit)

Run the lightweight Streamlit wrapper (`app.py`, powered by `forgeai/ui_helpers.py` and the same `graph.py` / `runner.py` / `export.py` backend):

```bash
.venv/bin/streamlit run app.py
```

The UI provides three sidebar pages:
1. **Build an agent**: Paste a brief, upload `.pdf` / `.txt` / `.md` / `.csv` files (validated and saved under `runs/<run_id>/uploads/`), toggle auto vs interactive clarifications, human requirements approval, iterations (`1–3`), and holdout fraction, watch real-time stage/budget/iteration progress, or cancel cleanly between stages.
2. **Results**: Inspect any run under `runs/`, compare `Dev` vs `Holdout` score trajectories, audit tool decisions, ungrounded topics, and failing cases, and download `agent_final.yaml`, `report.md`, `evals.json`, or a portable `.zip` bundle.
3. **Chat with agent**: Query any built agent interactively using its saved `agent_final.yaml` and FAISS index with source citations, refusal badges, tool call traces, and retrieved chunks.

Ensure `GOOGLE_API_KEY` is configured in `.env` (never committed or displayed in the UI) before starting builds or live chat; existing run artifacts can still be browsed under **Results** without an active key.
