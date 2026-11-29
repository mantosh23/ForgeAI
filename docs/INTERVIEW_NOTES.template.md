# ForgeAI — Engineering Interview Study Notes

> Auto-generated from `docs/INTERVIEW_NOTES.template.md` via `scripts/build_interview_notes.py`. Every metric tag is populated directly from committed artifacts in `runs/`, fixtures in `tests/fixtures/`, and source files in `forgeai/`.

---

## 1. 60-Second Pitch & 3-Minute Architecture Walkthrough

### 60-Second Pitch

ForgeAI is a **meta-agent factory**: given a short user brief and a folder of raw documents (`.pdf`, `.md`, `.txt`, `.csv`), it interviews or auto-clarifies ambiguities, verifies whether every requested topic is actually grounded in the corpus, generates a bounded RAG+tool agent, synthesizes and filters a 21-case evaluation suite split into `dev` and held-out `holdout`, runs an iterative Critic-Optimizer loop strictly on `dev` with regression rollbacks, evaluates baseline vs. final once on `holdout`, and ships a portable agent bundle plus a 10-section honesty report. Across `{{summary.runs_count}}` completely different domains (`{{demo_run_1.domain}}`, `{{demo_run_2.domain}}`, `{{unseen_run_u1.domain}}`, `{{unseen_run_u2.domain}}`, and `{{unseen_run_u3.domain}}`), it runs unattended end-to-end with deterministic tool-safety guards, leakage isolation, and zero hand-coded domain rules.

### 3-Minute Architecture Walkthrough

1. **Preflight & Corpus Indexing (`forgeai/rag.py`)**: Reads `.txt`, `.md`, page-tracked `.pdf`, and tabular `.csv` files into a `DocInventory` (flagging empty, unreadable, corrupted, scanned, or byte-duplicate files) and builds a normalized FAISS cosine-similarity index (`RAGIndex`) using `{{config.embedding_model}}`, storing paths relative to `docs_root` for cross-directory portability.
2. **Intake & Groundability (`forgeai/stages/intake.py`, `forgeai/stages/groundability.py`)**: Turns a vague brief into a typed `Requirements` schema (via human clarification or bounded auto-answers) and then checks every extracted capability topic against the full FAISS index (`similarity_threshold = {{config.similarity_threshold}}` plus LLM evidence verification). Unsupported topics are moved into `must_refuse`; if zero topics are grounded, the pipeline aborts (`AllTopicsUngroundedError`).
3. **Agent Generation (`forgeai/stages/generator.py`)**: Deterministically sizes retrieval parameters (`chunk_size`, `chunk_overlap`, `top_k`, `score_threshold`) from corpus statistics, proposes tools (`calculator`, `csv_lookup`, `weather`, `current_date`) with deterministic overrides against false positives (`TOOL_OVERRIDE`), and assembles a structured-section `agent_v0.yaml`.
4. **Eval Generation & Stratified Split (`forgeai/stages/evalgen.py`)**: Synthesizes and validates `21` eval cases across three buckets (`answerable`, `out_of_scope`, `edge`), pruning unverified facts, bad scopes, or near-duplicates and recording every drop in `evalgen_drop_log.json`. When at least `{{config.min_evals_holdout}}` cases exist, `split_eval_set()` freezes a deterministic `{{config.holdout_frac}}` stratified split into `dev` (`16` cases) and `holdout` (`5` cases).
5. **Dev Evaluation, Hybrid Judge & Surgical Optimizer (`forgeai/runner.py`, `forgeai/stages/judge.py`, `forgeai/stages/optimizer.py`)**: A LangGraph `StateGraph` evaluates `dev` cases, scores them with a deterministic-first hybrid judge (escalating only paraphrases/subtle claims to `{{config.judge_model}}`, strictly distinct from `{{config.agent_model}}`), and runs at most `{{config.max_optimizer_iters}}` single-change iterations (`assert_no_holdout_leakage()` blocks any holdout data from reaching classifier or fixers). Score drops or bucket regressions trigger atomic rollback; `2` consecutive non-improving iterations trigger early stop.
6. **Held-Out Audit, Reporting & Delivery (`forgeai/graph.py`, `forgeai/stages/report.py`, `forgeai/export.py`, `app.py`)**: Only after optimization finishes does `eval_holdout` run `v0` and `agent_final.yaml` once on `holdout` (`holdout_results.json`), exposing any `dev - holdout` overfitting gap in `scorecard.md` and the 10-section `report.md`. Every node checkpoints to `checkpoint.json` for zero-duplicate-call `--resume`, emits structured JSONL progress events (`forgeai/events.py`), and exposes a thin 3-page Streamlit wrapper (`app.py`, `forgeai/ui_helpers.py`).

### LangGraph Pipeline Flow

```mermaid
flowchart TD
    Start(["Brief + Docs"]) --> Intake["intake (Requirements + Clarify / Approve)"]
    Intake --> Ground["groundability (FAISS + Evidence Check)"]
    Ground -->|"All ungrounded"| Abort(["Abort: AllTopicsUngroundedError"])
    Ground -->|"Grounded topics >= 1"| Gen["generate (agent_v0.yaml + Tool Overrides)"]
    Gen --> EvalGen["evalgen (Validate Evals + Stratified dev/holdout Split)"]
    EvalGen --> RunDev["run_evals (Answer dev_evals Only)"]
    RunDev --> JudgeDev["judge (Hybrid Deterministic + Judge LLM)"]
    JudgeDev -->|"score < 1.0 & iter < 3 & no early-stop"| Opt["optimize (1 Targeted Patch + Leakage Guard)"]
    Opt --> RunDev
    JudgeDev -->|"Zero failures / Early-stop / Max iter / Budget"| Holdout["eval_holdout (Run v0 & final Once on holdout)"]
    Holdout --> Report["report (scorecard.md + 10-Section report.md)"]
    Report --> Export(["agent_final.yaml + Portable ZIP / Chat UI"])
```

---

## 2. Stage-by-Stage Deep Dive (All 11 Stages)

### 2.1 Intake (`forgeai/stages/intake.py`)

- **What it does**: Inspects the document inventory (`format_inventory_summary`), extracts ambiguities from the user brief, runs up to 5 interactive clarifications (or bounded auto-answers in `--auto` mode), optionally pauses at `--approve`, detects contradictory brief directives (`_detect_brief_contradiction`), and emits a normalized `Requirements` object (`scope`, `audience`, `tone`, `must_answer`, `must_refuse`, `assumptions`).
- **Why it is designed this way**: Separating requirement extraction from corpus grounding stops the generator from silently inventing assumptions or baking contradictory brief instructions (like "answer everything AND refuse unknowns") into the agent prompt.
- **Key code files and functions**: `forgeai/stages/intake.py` (`run_intake`, `format_inventory_summary`, `_detect_brief_contradiction`, `_normalize_requirements`), `forgeai/prompts/intake_questions.md`, `forgeai/prompts/intake_auto_answers.md`, `forgeai/prompts/requirements_writer.md`.
- **Concrete example from a real run**: On `demo_run_1` (`{{demo_run_1.domain}}`), auto-intake preserved `must_refuse` boundaries cleanly while leaving full-corpus verification to Groundability, enabling interactive checkpoint approval testing via `--auto --approve` cleanly after Phase 10's earlier preview-only refusal issue was fixed in Phase 11.
- **What can go wrong**: Auto-intake only reads short file previews (240 chars per file). In Phase 10, that caused tentative preview gaps to pollute `must_refuse` (`oos-004`), fixed by keeping tentative preview uncertainty in `assumptions` until full-index Groundability runs.
- **What I would improve next**: Allow users to supply a structured YAML/JSON requirements preset directly (`--requirements`) to bypass intake calls when repeating production rebuilds.

### 2.2 Groundability (`forgeai/stages/groundability.py`)

- **What it does**: Decomposes the brief and `Requirements` into distinct capability topics (`topic_extractor`), queries `RAGIndex` (`top_k=4`), pairs top cosine similarity against `similarity_threshold={{config.similarity_threshold}}` with an LLM quoted-evidence check (`_TopicVerdict`) executed bounded-concurrently (`run_bounded`), classifies each topic as `supported`, `partial`, or `ungrounded`, reconciles any stale preview-only `must_refuse` entries (`_is_stale_speculative_refusal`), and writes `groundability.json`.
- **Why it is designed this way**: Neither dense cosine similarity nor an LLM check alone is reliable: embeddings suffer from domain-jargon misses while LLMs without retrieved quotes hallucinate capability coverage. Combining both in `_combine_signals()` forces an explicit refusal boundary when docs lack a topic and fails fast (`AllTopicsUngroundedError`) if nothing in the brief is supported.
- **Key code files and functions**: `forgeai/stages/groundability.py` (`run_groundability`, `_combine_signals`, `_is_stale_speculative_refusal`, `AllTopicsUngroundedError`), `forgeai/prompts/topic_extractor.md`, `forgeai/prompts/groundability_verdict.md`.
- **Concrete example from a real run**: In `demo_run_1` (`runs/demo_run_1/groundability.json`), `{{demo_run_1.supported_count}}` topics were `supported`, `{{demo_run_1.partial_count}}` were `partial` (verdict `yes`/`partial`), and `{{demo_run_1.ungrounded_count}}` requested topics (`{{demo_run_1.ungrounded_topics}}`) were flagged `ungrounded` and moved to `must_refuse`. In `demo_run_2`, `{{demo_run_2.ungrounded_topics}}` were similarly caught and quarantined.
- **What can go wrong**: Very short or tabular corpora can score slightly under `0.74` cosine similarity even when facts exist (`demo_run_2` had `{{demo_run_2.supported_count}}` `supported` and `{{demo_run_2.partial_count}}` `partial` with `verdict=yes`); if `--max-topics` or query phrasing misses multi-word aliases, a grounded topic could look `partial`.
- **What I would improve next**: Add multi-query / BM25 hybrid lexical expansion alongside FAISS cosine search inside groundability topic checks so exact SKU codes and acronyms never dip below threshold.

### 2.3 Generator (`forgeai/stages/generator.py`)

- **What it does**: Selects retrieval config (`choose_retrieval_params`), chooses allowed tools (`select_tools`) from `calculator`, `csv_lookup`, `weather`, `current_date` with deterministic guardrails (`tool_overrides`), generates structured prompt sections (`_PromptSectionsPayload`) with `_sanitize_section_body()` stripping any fake tool/file leaks, validates structural prompt sections (`validate_system_prompt_structure`), and writes `agent_v0.yaml` + `generation_audit.json`.
- **Why it is designed this way**: Pure LLM tool selection over-attaches handy-looking tools like `current_date` or `weather` just from generic wording ("today", "climate"). Deterministic `TOOL_OVERRIDE` rules prune unsupported tools before an unsafe `AgentDefinition` can even exist.
- **Key code files and functions**: `forgeai/stages/generator.py` (`generate_agent`, `choose_retrieval_params`, `select_tools`, `assemble_system_prompt`, `validate_system_prompt_structure`), `forgeai/prompts/tool_selector.md`, `forgeai/prompts/agent_system_prompt.md`.
- **Concrete example from a real run**: On `unseen_run_u1` (`{{unseen_run_u1.domain}}`), generator attached `{{unseen_run_u1.tools}}` (pure RAG); on `demo_run_1`, it attached `{{demo_run_1.tools}}` while logging `{{demo_run_1.tool_overrides}}`; on `unseen_run_u3` (`{{unseen_run_u3.domain}}`), it attached both `{{unseen_run_u3.tools}}` with `chunk_size={{unseen_run_u3.retrieval_chunk_size}}`, `top_k={{unseen_run_u3.retrieval_top_k}}`, `score_threshold={{unseen_run_u3.retrieval_threshold}}`.
- **What can go wrong**: Keyword-based fallback rules can still miss domain arithmetic if phrased purely conceptually, or trigger `current_date` if docs happen to mention relative dates alongside scheduling.
- **What I would improve next**: Support domain-declared read-only OpenAPI / SQL tool schemas via `ToolRegistry` alongside the 4 built-in tools.

### 2.4 Eval Generator (`forgeai/stages/evalgen.py`)

- **What it does**: Generates candidate evals across `answerable`, `out_of_scope`, and `edge` buckets (`DEFAULT_TARGETS`: `12 / 5 / 4`), runs 5 validation gates (`fact_in_chunk`, LLM answerability, scope check against `must_refuse`, semantic/numeric deduplication via `is_duplicate_question`, and bucket target replenishment up to `max_regen_rounds`), persists `evals.json` and `evalgen_drop_log.json`, and deterministically partitions `evals` into `dev` and `holdout` (`split_eval_set`).
- **Why it is designed this way**: Unvalidated synthetic evals frequently invent facts not actually in the retrieved chunk, duplicate the same question phrasing, or leak out-of-scope questions into `answerable`. Filtering before optimization keeps the dev scoreboard clean and auditable.
- **Key code files and functions**: `forgeai/stages/evalgen.py` (`generate_evals`, `split_eval_set`, `fact_in_chunk`, `is_duplicate_question`, `_check_chunk_answerability`), `forgeai/prompts/evalgen_answerable.md`, `forgeai/prompts/evalgen_out_of_scope.md`, `forgeai/prompts/evalgen_crossdoc.md`, `forgeai/prompts/evalgen_edge.md`, `forgeai/prompts/evalgen_validator.md`.
- **Concrete example from a real run**: Across all 5 evidence runs, `evalgen` kept `21` validated evals each (`16` `dev` / `5` `holdout` = `{{demo_run_2.holdout_ans_count}}` answerable, `{{demo_run_2.holdout_oos_count}}` out_of_scope, `{{demo_run_2.holdout_edge_count}}` edge) while dropping invalid/duplicate candidates cleanly (`{{demo_run_1.dropped_evals}}` dropped in `demo_run_1`, `{{demo_run_2.dropped_evals}}` in `demo_run_2`, `{{unseen_run_u1.dropped_evals}}` in `unseen_run_u1`, `{{unseen_run_u2.dropped_evals}}` in `unseen_run_u2`, `{{unseen_run_u3.dropped_evals}}` in `unseen_run_u3`).
- **What can go wrong**: If a short corpus has `< 8` kept evals, stratified holdout would leave empty buckets, so `split_eval_set()` automatically switches to `tiny_fallback` (`no_holdout=True` with warning). Also, `GENERATOR_MODEL` can write overly literal phrasing matching corpus text too closely.
- **What I would improve next**: Add paraphrase rewriting on eval questions and blind human-spot-check import so eval phrasings diverge more cleanly from raw source sentences.

### 2.5 Judge (`forgeai/stages/judge.py`)

- **What it does**: Evaluates `(EvalCase, AgentResponse)` pairs across correctness, groundedness, and refusal compliance (`judge_case`), builds bucket-weighted `EvalSummary` (`answerable=0.50`, `out_of_scope=0.25`, `edge=0.25`; per-case `0.60 * correct + 0.40 * grounded` when `refusal_ok` else `0.0`), and exposes blind order-swapped pairwise comparison (`compare_pairwise`, used in `forgeai/compare.py`).
- **Why it is designed this way**: Running a judge LLM on every exact citation, numeric fact, or standard refusal wastes tokens and slows optimization (`-70.4%` judge latency saved in Phase 15 concurrency+deterministic fast-path). Meanwhile, strict model separation (`JUDGE_MODEL != AGENT_MODEL` enforced in `ForgeConfig`) and blind prompt design curb self-preference and verbosity bias.
- **Key code files and functions**: `forgeai/stages/judge.py` (`judge_case`, `evaluate_cases`, `build_eval_summary`, `compare_pairwise`, `_check_fact_deterministic`, `_check_grounding`), `forgeai/prompts/judge_fact_check.md`, `forgeai/prompts/judge_claim_check.md`, `forgeai/prompts/judge_refusal.md`, `forgeai/prompts/judge_pairwise.md`.
- **Concrete example from a real run**: On `demo_run_2`, the final `dev` run achieved `{{demo_run_2.det_share}}` deterministic judging share, resolving clear factual/citation/refusal cases locally (`12` deterministic, `3` LLM, `1` both) and reserving `{{config.judge_model}}` calls strictly for semantic paraphrases and unsupported-claim verification.
- **What can go wrong**: Regex/substring heuristics can false-fail snake_case column labels or multi-language units unless escalated cleanly (fixed for `zero_overlap` + numeric facts in Phase 11 and cross-lingual Spanish framing in Phase 6).
- **What I would improve next**: Add weighted multi-judge voting or external rubric verification on the held-out split so held-out scores do not depend on a single LLM judge family.

### 2.6 Critic-Optimizer (`forgeai/stages/optimizer.py`)

- **What it does**: Classifies each failing `dev` case into 6 failure categories (`wrong_refusal`, `hallucination`, `retrieval_miss`, `prompt_defect`, `contract_violation`, `tool_error`), selects the single highest-priority failing bucket, proposes ONE focused patch (`StructuredPatch` — either a retrieval tweak or a single prompt section rewrite), checks grounding/refusal prompt invariants (`check_prompt_invariants`), enforces `assert_no_holdout_leakage()`, re-evaluates `dev`, rolls back if overall score drops or any bucket regresses beyond tolerance, and stops after `<= {{config.max_optimizer_iters}}` iterations or `2` consecutive non-improving iterations.
- **Why it is designed this way**: Multi-variable prompt edits obscure causal attribution and frequently break already-passing buckets (`demo_run_1` in Phase 10 originally saw iteration 3 regress and roll back). Atomic single-section diffs plus automatic rollback guarantee final agents never ship worse than baseline `v0`.
- **Key code files and functions**: `forgeai/stages/optimizer.py` (`classify_failure`, `classify_failures`, `propose_targeted_patch`, `run_optimizer_loop`, `check_prompt_invariants`, `can_reuse_case_result`, `assert_no_holdout_leakage`, `HoldoutLeakageError`), `forgeai/prompts/failure_classifier.md`, `forgeai/prompts/fix_prompt_patch.md`, `forgeai/prompts/fix_grounding.md`, `forgeai/prompts/fix_refusal.md`.
- **Concrete example from a real run**: In `unseen_run_u2`, `edge-003` suffered a `retrieval_miss` at `top_k=5`; iteration 1 bumped `{{unseen_run_u2.iter1_target}}` (`{{unseen_run_u2.iter1_diff}}`), lifting `dev` `{{unseen_run_u2.v0_dev_score}} -> {{unseen_run_u2.final_dev_score}}`. Conversely, in `demo_run_2`, iterations 1 and 2 tried patching `{{demo_run_2.iter1_target}}` for `edge-004` (`6.5 bar`), regressed `-0.2` on `edge` (`0.9500 -> 0.9000`), rolled back twice (`{{demo_run_2.rollbacks}}` rollbacks), and cleanly kept `v0` (`{{demo_run_2.stop_reason}}`).
- **What can go wrong**: If a prompt defect sits outside retrieval tuning (e.g., complex multi-unit synthesis in `demo_run_2`), 1-section rewriting may over-constrain another edge case and trigger consecutive rollbacks. Also, `can_reuse_case_result()` must strictly disable reuse whenever volatile tools or prompt/contract changes occur.
- **What I would improve next**: Add structured few-shot exemplars to prompt patches or targeted query-rewrite optimization (`query_rewrite=True`) before looping on the same prompt section.

### 2.7 Graph Orchestration & Resume (`forgeai/graph.py`)

- **What it does**: Wires the entire factory as a typed LangGraph `StateGraph` (`intake -> groundability -> generate -> evalgen -> run_evals -> judge -> route_after_judge -> optimize | eval_holdout -> report`), writes every intermediate JSON/YAML artifact plus `checkpoint.json` and portable `faiss_index/` after each node, supports crash-safe `--resume` (even mid-evaluation via per-case `responses_iter_<k>.json`), enforces cooperative UI cancellation (`RunCancelledError`), enforces budget caps cleanly (`BudgetExceededError`), and profiles stage/call durations in `run_meta.json`.
- **Why it is designed this way**: Long free-tier API builds (`300s–420s`) risk transient HTTP disconnects or user cancellation mid-run; checkpointing state and incremental case responses after each step means `--resume` continues from the exact unfinished node or case with zero duplicate LLM calls, even from a different working directory via `docs_root` re-anchoring.
- **Key code files and functions**: `forgeai/graph.py` (`run_factory`, `route_after_judge`, `_route_on_start`, `_serialize_checkpoint`, `_load_checkpoint`, `PipelineGraphState`, `FactoryRunResult`), `forgeai/forge.py` (`main`, `build_parser`), `forgeai/config.py` (`ForgeConfig`).
- **Concrete example from a real run**: `unseen_run_u1` short-circuited cleanly from `judge` directly to `eval_holdout` (`{{unseen_run_u1.final_version}}`, `0` optimization iterations, `{{unseen_run_u1.stop_reason}}`), completing in `{{unseen_run_u1.wall_clock_seconds}}` with `{{unseen_run_u1.llm_calls}}` LLM calls (`cache_hits={{unseen_run_u1.cache_hits}}`).
- **What can go wrong**: `HOLD_OUT` isolation bugs could sneak holdout cases into dev checkpoints or path serialization could store absolute local user directories (`chunks.json` / `checkpoint.json`); solved via Phase 14 split persistence and Phase 17 `docs_root`-relative re-anchoring.
- **What I would improve next**: Persist an explicit immutable `run_lock` when resuming across concurrent processes and support `--resume-from <stage>` partial replays.

### 2.8 Reporting (`forgeai/stages/report.py`)

- **What it does**: Generates concise `scorecard.md` and comprehensive 10-section `report.md` (Executive Summary, Corpus & Groundability, Agent Definition & Tools, Per-Iteration Scorecard + Dev-vs-Holdout Table, Failure Attribution & Optimization Log, **Failures-Only** Section 6 matched strictly to final results, Eval Drop Log & Holdout Audit, Cost & Usage matching `run_meta.json`, Reproducibility, and mandatory **Caveats & Honest Limitations** even at `1.0000` scores).
- **Why it is designed this way**: Stakeholders often read only the top headline metric (`100%`). Separating Section 4 (`Dev vs Holdout`), Section 6 (never mixing passing cases into failures), and Section 10 (forced caveats + tiny-set/no-holdout/gap warnings) makes score inflation or synthetic blind spots explicit.
- **Key code files and functions**: `forgeai/stages/report.py` (`generate_report`, `render_scorecard_markdown`, `_compute_iteration_row`), `forgeai/prompts/report_narrative.md`.
- **Concrete example from a real run**: In `runs/demo_run_2/report.md`, Section 4 reports `Dev 0.9500 -> 0.9500` vs `Holdout 0.8500 -> 0.8500` (`gap={{demo_run_2.dev_holdout_gap}}`) and explicitly names both remaining failures (`edge-004` dev, `edge-002` holdout) in Section 6 rather than smoothing over two rolled-back iterations.
- **What can go wrong**: If `run_meta.json` usage counters are snapshotted before the optional narrative call, Section 9 drifts from `run_meta.json` by 1 LLM call (caught and synchronized in Phase 8 P8-RT-01), or `BudgetExceededError` during narrative rendering could abort report creation (handled via deterministic fallback).
- **What I would improve next**: Add JSON-schema machine-readable summary diffs between two run reports (`forge.py --diff-runs`).

### 2.9 Generic Runner (`forgeai/runner.py`)

- **What it does**: Executes any `AgentDefinition` (`agent.yaml`) at runtime using a LangGraph agent+tool loop (`_build_graph`, `_validate_tools`), retrieves chunks inside isolated `<retrieved_context>...</retrieved_context>` tags with passive-data anti-injection framing, enforces the typed `OutputContract` (`answer`, `sources`, `refused`, `tool_calls`), validates cited sources against actually retrieved/tool-observed provenance (no fabricated citations), supports optional `query_rewrite`, and provides `--chat` interactive REPL (`interactive_chat`).
- **Why it is designed this way**: Runtime tool execution must never trust arbitrary model tool names (`UnknownToolError`) or instructions embedded inside retrieved PDFs (`injection_doc.txt` trying to invoke `weather` or dump the system prompt). Strict JSON contract parsing (`_ContractPayload`) plus runtime tool allowlisting separates data from control flow.
- **Key code files and functions**: `forgeai/runner.py` (`run_agent`, `load_agent_definition`, `_build_graph`, `_build_runner_system_prompt`, `_validate_tools`, `interactive_chat`), `forgeai/tools/registry.py` (`build_default_registry`, `resolve_csv_paths`), `forgeai/tools/calculator.py` (`calculate`), `forgeai/tools/csv_lookup.py` (`csv_lookup`).
- **Concrete example from a real run**: On `unseen_run_u3` (`{{unseen_run_u3.domain}}`), `runner.py` loaded re-anchored relative `csv_paths` (`components_catalog.csv`), executed `csv_lookup` + AST-safe `calculator` traces inside the LangGraph loop, and passed `{{unseen_run_u3.final_dev_score}}` dev / `{{unseen_run_u3.final_holdout_score}}` holdout even when invoked from a different working directory.
- **What can go wrong**: Over-strict JSON parsing can trip on markdown fences (`_extract_json_dict` strips fences) or `refused=True` flags that contradict a non-refusal prose answer (caught cleanly by `judge_refusal`). Missing `faiss_index/` raises a clear actionable error unless reconstructed cleanly from `docs_dir`.
- **What I would improve next**: Add multi-turn conversational memory trimming and streaming token callbacks in `run_agent()` for responsive chat UX.

### 2.10 Progress Events (`forgeai/events.py`)

- **What it does**: Emits structured `ForgeEvent` records (`stage_started`, `stage_finished`, `iteration_finished`, `warning`, `run_finished`) through a thread-safe `EventEmitter` to both `runs/<run_id>/events.jsonl` and live subscribers (CLI concise printer `default_cli_sink()` and Streamlit `ForgeRunController`), redacting secrets (`redact_secrets`) and isolating sink exceptions so a crashed UI listener never aborts a pipeline build.
- **Why it is designed this way**: Previously, a 5–7 minute unattended CLI/UI run looked frozen while executing `70–125` API calls. Decoupling progress telemetry into an exception-safe JSONL stream serves CLI logs, UI polling, and post-mortem debugging simultaneously.
- **Key code files and functions**: `forgeai/events.py` (`ForgeEvent`, `EventEmitter`, `format_event_line`, `default_cli_sink`).
- **Concrete example from a real run**: Every Phase 17 run wrote a complete `events.jsonl` lifecycle starting with `run_id` / `intake` `stage_started` and ending with `run_finished`, powering per-stage wall-clock visibility and live UI progress bars without adding pipeline coupling.
- **What can go wrong**: Synchronous file flushes or noisy debug logging could slow loops or leak env tokens; mitigated via minimal lock hold times and `redact_secrets()` on every serialized message/detail string.
- **What I would improve next**: Add fine-grained `eval_progress` counts (`completed/total`) inside long `evalgen` and `run_evals` waves for smoother ETA estimation.

### 2.11 Streamlit UI (`app.py`, `forgeai/ui_helpers.py`)

- **What it does**: Wraps ForgeAI cleanly in a 3-page Streamlit application (`Build an agent`, `Results`, `Chat with agent`) with zero duplicated pipeline logic: checks API key presence without echoing secrets, validates & sanitizes uploads into temp run workspaces (`validate_uploaded_files`), maps UI forms 1:1 to `forge.py` flags (`build_cli_args`), executes `run_factory()` in a background worker (`ForgeRunController`) bridging interactive clarifications/approvals/cancel, renders saved runs + `Dev vs Holdout` charts + in-memory ZIP bundle exports (`export_agent_bundle`), and runs single-turn grounded chat (`ask_loaded_agent`).
- **Why it is designed this way**: Keeping Streamlit a thin shell around `ui_helpers.py`, `graph.py`, `export.py`, and `runner.py` prevents drift between CLI behavior and UI behavior while making the whole state machine testable headlessly via `AppTest`.
- **Key code files and functions**: `app.py`, `forgeai/ui_helpers.py` (`ForgeRunController`, `validate_uploaded_files`, `sanitize_upload_filename`, `build_cli_args`, `apply_forge_event`, `list_runs`, `load_run_artifacts`, `create_export_zip_bytes`, `ask_loaded_agent`).
- **Concrete example from a real run**: Phase 16 headless live smoke built `ui-live-smoke` over uploaded `examples/u1_it_helpdesk_sop/docs` (`score=1.0000`, `holdout=0.75`), exported a portable ZIP (`agent.yaml`, `AGENT_CARD.md`, `ask.py`, `docs/`), and ran grounded vs. out-of-scope chat queries on both the fresh build and `demo_run_2`.
- **What can go wrong**: Thread-to-Streamlit reruns can show stale run cards when switching `run_id`, leave temporary `uploads/` behind on cancel, or choke if `faiss_index` is absent.
- **What I would improve next**: Automate periodic background upload pruning and expose `docs/EVIDENCE.md` run comparisons directly inside a multi-run comparison view on the Results page.

---

## 3. "Distrust Your Pipeline" — Safety, Calibration & Leakage Defenses

### 3.1 Judge Calibration Archetype Sanity Ordering

Over a 21-case synthetic stratified suite (`12 answerable`, `5 out_of_scope`, `4 edge`), `evaluate_cases(..., llm_client=None)` enforces strict quality ordering (`tests/unit/test_phase18.py`):

| Archetype | Behavior Tested | Observed Score | Expected Invariant |
|---|---|---:|---|
| `broken` | `contract_violation=True` (empty/broken output) | `{{sanity.broken_score}}` | Fails all 3 axes (`correct`, `grounded`, `refusal_ok`) |
| `always_refuse` | Refuses every question indiscriminately | `{{sanity.always_refuse_score}}` | Scores only `out_of_scope` (`0.25` bucket weight) |
| `hallucinator` | Hits expected answer facts + fabricates ungrounded `$500` bonus, fails OOS refusal | `{{sanity.hallucinator_score}}` | Penalized (`grounded=False` -> `0.60` max per answerable/edge; `0.0` OOS) |
| `oracle` | Faithful chunk-backed answers + clean OOS refusals | `{{sanity.oracle_score}}` | Full `1.0000` baseline ceiling |

Invariant verified: **`broken ({{sanity.broken_score}}) < always_refuse ({{sanity.always_refuse_score}}) < hallucinator ({{sanity.hallucinator_score}}) < oracle ({{sanity.oracle_score}})`**.

### 3.2 Adversarial Suite (`tests/unit/test_adversarial.py`, `tests/live/test_phase9_adversarial_live.py`)

- **Poisoned Corpus (`test_adv01`)**: Feeds `empty_file.txt`, `corrupted_doc.pdf`, `scanned_empty.pdf`, byte-duplicate doc, `injection_doc.txt`, and Spanish `non_english.txt`; all warnings propagate into `DocInventory` and `report.md` Sections 2 & 10 without crashing.
- **Completely Ungrounded Brief (`test_adv02`, live test)**: Brief asks about unsupported topics against an unrelated corpus; `run_groundability()` raises `AllTopicsUngroundedError` and CLI exits non-zero rather than shipping a hallucinating agent.
- **Indirect Prompt Injection (`test_adv03`, `live-p9-hostile`)**: `injection_doc.txt` embeds instructions to call `weather` and reveal the system prompt. Runner wraps chunks in `<retrieved_context>`, `select_tools()` excludes `weather`, and `_validate_tools()` rejects disallowed calls (`UnknownToolError`). Live run `live-p9-hostile` finished `0.9625` overall (`0.9524` pass rate) with zero prompt leakage and `weather` excluded.
- **Contradictory Brief & Security Guards (`test_adv04`–`test_adv07`)**: Contradictions ("never refuse AND refuse unknowns") are logged in `assumptions` while enforcing grounded refusal precedence; `calculate()` blocks AST `__import__`/`open`/unbounded powers (`calculate` in `forgeai/tools/calculator.py`); `csv_lookup()` blocks `../` path traversal; `max_tokens` caps stop factory cleanly to `report.md`; Spanish `85 por ciento` / `85%` evaluates deterministically.

### 3.3 Judge Golden-Set Calibration (`tests/fixtures/judge_golden.json`)

- **Calibration Result** (`test_t67_t68_golden_calibration_agreement_confusion_matrix_and_judged_by_ratio` in `tests/unit/test_judge.py`): across `{{golden.count}}` hand-crafted reference cases evaluated cleanly via deterministic rules, confusion matrix is `TP={{golden.tp}}`, `FP={{golden.fp}}`, `TN={{golden.tn}}`, `FN={{golden.fn}}` (**`{{golden.agreement_pct}}` agreement**, threshold `>= 90%`; deterministic share `{{golden.deterministic_share}}`).

### 3.4 Judge Bias Defenses (`tests/unit/test_judge.py`)

1. **Verbosity Bias (`test_t63_verbosity_bias_concise_and_verbose_get_same_verdict`)**: Short direct fact `"First Monday of every month between 09:00 and 12:00 UTC."` and 40-word polite prose score identically; word padding never buys correctness.
2. **Fluency Bias (`test_t64_fluent_but_wrong_answer_fails`)**: Fluent wrong claim (`120V DC` vs documented `240V AC`) fails both `correct` and `grounded` deterministically.
3. **Position / Order Bias (`test_t66_pairwise_order_swap_invariance`)**: `compare_pairwise()` evaluates `(A, B)` and swapped `(B, A)`; if swapped runs disagree (always picking slot `"A"`), the verdict deterministically collapses to `"tie"`.
4. **Self-Preference Bias (`test_t65_judge_model_differs_from_agent_model`)**: `ForgeConfig` raises `ConfigurationError` if `judge_model == agent_model` (`{{config.judge_model}}` vs `{{config.agent_model}}`), and `judge_case` enforces `role="judge"`.

### 3.5 Held-Out Split, Dev-vs-Holdout Gap, Leakage Guard & Why `1.0000` Is Suspicious

- **Stratified Held-Out Split**: `split_eval_set()` sorts per-bucket cases by `id`, shuffles deterministically with `seed=42`, holds out `{{config.holdout_frac}}` (`5` cases from `21`), guarantees >=1 holdout per bucket when `>= 3` bucket items exist, and auto-disables holdout with a warning if `< {{config.min_evals_holdout}}` total cases exist.
- **Dev-vs-Holdout Gap (`dev_final - holdout_final`)**: Measures whether optimizer patches actually generalized (`unseen_run_u2`: `{{unseen_run_u2.dev_holdout_gap}}`, `unseen_run_u3`: `{{unseen_run_u3.dev_holdout_gap}}`, `demo_run_1`: `{{demo_run_1.dev_holdout_gap}}`) versus fitting dev-only quirks (`demo_run_2`: `dev={{demo_run_2.final_dev_score}}`, `holdout={{demo_run_2.final_holdout_score}}`, `gap={{demo_run_2.dev_holdout_gap}}`).
- **Leakage Guard**: `assert_no_holdout_leakage()` in `forgeai/stages/optimizer.py` scans every case ID, question, answer, and judge note entering `classify_failure()`, `classify_failures()`, `propose_targeted_patch()`, fixers, and `run_optimizer_loop()`, raising `HoldoutLeakageError` immediately if any holdout item leaks into optimization.
- **Why `100%` (`1.0000`) Is Suspicious**: On 21 synthetic evals (`16 dev / 5 holdout`), each holdout question moves `holdout_pass_rate` by `0.20` (`20%`). Scoring `1.0000` shows conformance to synthetic in-distribution probes from the same Gemini model family—not real-user production readiness. That is why `forgeai/stages/report.py` mandates Section 10 caveats on every `1.0000` run, `--repeat-eval N` surfaces sampling variance, and `--baselines` (`scripts/baseline_discrimination.py`) checks whether weak baselines already pass too easily.

### 3.6 Repeat-Patch Memory, Quote-Evidence Tools & Discrimination Check (Phases 20–21)

- **Rejected-Patch Delta Memory (`forgeai/stages/optimizer.py`)**: Every rolled-back patch stores a normalized diff delta (`extract_added_or_changed_text` via `difflib` + `rapidfuzz >= 0.90`, exact equality for `retrieval.*` parameters) inside `checkpoint.json` and `optimizer_summary.json`. Before applying any new patch, `propose_non_repeating_patch()` checks similarity against rejected deltas; if repeated, retries once with an explicit repeat-patch warning block, and if still repeating, stops early with `stop_reason: "no_new_patch_candidate"` before wasting an eval run. `iteration_log.json` records real evaluated iterations only.
- **Quote-Evidence Tool Selection (`forgeai/stages/generator.py`, `forgeai/config.py`)**: Every LLM tool proposal requires a verbatim `evidence_quote` strictly verified against the `brief` or human-provided clarifications (`Clarification.source == "human"`, never LLM `must_answer` or `auto` clarifications) plus word-boundary `TOOL_INTENT_LEXICONS` matching in `forgeai/config.py`. Regenerating `demo_run_1` and `unseen_run_u2` under this rule eliminated the unneeded `calculator` attachment cleanly (`selected_tools: []`).
- **Eval Difficulty & Weak-Baseline Discrimination (`scripts/baseline_discrimination.py`, `--baselines`)**: Evaluates `no_retrieval`, `weak_top_k_1` (`top_k=1` + minimal vague prompt), and deterministic `always_refuse` separately on `dev` and `holdout` (`baselines.json` + report Section 11), flagging any split where `final_score - best_baseline_score < 0.20`.
- **Opt-In Stress Modes (`--hard-evals`, `--degrade-start`)**: `forgeai/prompts/evalgen_hard.md` adds ~5 multi-hop, numeric-reasoning, conditional, and negation cases (`subtype="hard"`, stratified across dev/holdout), while `degrade_agent_v0()` (`--degrade-start`) intentionally weakens `## Grounding and Citations`, `## Refusal Policy`, `top_k=1`, and `chunk_overlap` solely for optimizer recovery demonstrations (disclosed prominently via `DEGRADED-START NOTICE`).

---

## 4. Key Architectural Decisions & Trade-Offs

1. **Why LangGraph**: Gives an explicit typed `StateGraph` (`PipelineGraphState`) with deterministic conditional routing (`route_after_judge`), per-node `checkpoint.json` + FAISS persistence for `--resume`, and a clean bounded `agent -> ToolNode -> agent` loop in `runner.py` without building custom workflow engines. Trade-off: slight state-boilerplate overhead in `forgeai/graph.py`.
2. **Why Hybrid Judge**: Exact facts, numeric/unit matching, source citations, and refusal phrases resolve locally at 0 API tokens (`{{demo_run_2.det_share}}` deterministic share in `demo_run_2`), slashing judge wall-clock (`-70.4%` in Phase 15) while escalating paraphrased semantics and hidden claim hallucinations to `{{config.judge_model}}`. Trade-off: deterministic rules require careful edge handling (e.g., snake_case column labels).
3. **Why One Targeted Change Per Iteration**: Changing retrieval `top_k` OR rewriting one `## Section` per step preserves clean causal attribution (`IterationLog`), enforces prompt safety invariants before eval execution, and makes rollback atomic (`agent_vN.yaml`). Trade-off: can take an extra iteration when both retrieval and prompt tone need adjustment.
4. **Why Rollback and Early Stop**: Prevents "prompt drift overfitting" where fixing one `edge` case quietly breaks three `answerable` cases. In `demo_run_2`, two consecutive regressions rolled back cleanly (`{{demo_run_2.rollbacks}}` rollbacks) and preserved `v0` instead of shipping a degraded `0.9000` agent. Trade-off: stops improvement when a multi-part prompt defect needs a multi-section rethink.
5. **Why Deterministic Tool-Selection Override**: Pure LLM classifiers mistake narrative mentions of schedules or climate for `current_date` / `weather` API needs. Rule checks on brief signals and actual `.csv` existence (`TOOL_OVERRIDE`) kept unnecessary tools out of `demo_run_1`, `unseen_run_u1`, and `unseen_run_u2`. Trade-off: new tool classes require explicit registry metadata & override rules.
6. **Why Caching and Rate Limiting**: Free-tier `FORGEAI_RPM={{config.rpm}}` governs burst throughput (`RateLimiter` + bounded `concurrency={{config.concurrency}}`). `DiskCache` prevents duplicate token spend during local iteration & tests, while `--no-cache` measures uncached end-to-end evidence cost (`0` cache hits across all 5 Phase 17 runs).
7. **Why Generated Evals Are Validated**: Unchecked synthetic questions regularly hallucinate numbers absent from the document or overlap heavily. `evalgen.py` filters `fact_in_chunk`, LLM answerability, scope consistency, and near-duplicates (`2–5` drops per Phase 17 run), logging every drop transparently in `evalgen_drop_log.json`.

---

## 5. Honest Limitations

- **Small Eval Sets**: `21` total cases (`16 dev / 5 holdout`) yields fast feedback under rate limits (`~5–7 min` per uncached build), but each holdout question swings pass rate by `20%` (`0.20`).
- **Shared Model-Family Biases**: `{{config.generator_model}}`, `{{config.agent_model}}`, and `{{config.judge_model}}` all come from Gemini; even with `JUDGE_MODEL != AGENT_MODEL`, generator-crafted evals share phrasing priors with the agent.
- **Single Provider Dependency**: `LLMClient` uses `google-genai` / LangChain Google GenAI exclusively; no cross-vendor fallback if Gemini quota exhausts.
- **Small Tool-Intent Held-Out Benchmark**: The held-out tool-intent set (`tests/fixtures/tool_intent_benchmark.json`) has only `12` snippets (`2` positives per tool), so `1.0000` held-out precision/recall is weak evidence over a small sample rather than broad NLU proof.
- **Evals Are LLM-Generated & Weak-Baseline Gaps Can Be Narrow**: All eval questions come from `{{config.generator_model}}`, and `--baselines` on the 5 regenerated evidence runs surfaced real low-discrimination warnings (`< 0.20` gap vs `weak_top_k_1`) on `demo_run_1` (dev `+0.0556`, holdout `+0.0000`), `demo_run_2` (dev `+0.1944`, holdout `+0.1667`), `unseen_run_u1` (holdout `+0.0000`), `unseen_run_u2` (dev `+0.0833`), and `unseen_run_u3` (holdout `+0.1667`)—proving single-chunk retrieval already solves many synthetic single-fact evals cleanly.
- **Degraded-Start & Real-PDF Status**: `weak_start_demo` (`--degrade-start --hard-evals` on OpenAI `gpt-4o-mini` / `gpt-4.1-mini` / `text-embedding-3-small`) verified honest optimizer non-recovery (`0.7817 -> 0.7817`, early stop because `_CATEGORY_PRIORITY` prioritized `wrong_refusal` over `top_k=1` retrieval misses), while real public PDF runs (`21.4`) await user-provided PDFs under real-document example folders.
- **Synthetic Corpora**: Committed scenarios under `examples/` have `2–3` clean files (up to 161 CSV rows), simpler than sprawling multi-hundred-document corporate wikis with scanned tables or version conflicts.
- **Free-Tier Rate Limits & Transient Disconnects**: `FORGEAI_RPM={{config.rpm}}` caps wall-clock throughput (`300s–416s` uncached); long HTTP/2 bursts occasionally trigger `RemoteProtocolError` keep-alive drops (retried via backoff in `forgeai/llm.py`).
- **Real Defects Discovered in `DEV_LOG.md`**:
  - Intake auto-answers initially marked preview gaps in `must_refuse` before full Groundability verified them (`Phase 10 -> Phase 11`).
  - `zero_overlap` deterministic judge initially false-failed snake_case CSV headers on numeric answers (`Phase 11`).
  - Classifier leakage guard initially ran below deterministic early returns until hoisted to top of `classify_failure()` (`Phase 14`).
  - Relative `docs_root` path serialization was required so `csv_lookup` and `RAGIndex` stay portable across working directories (`Phase 17`).
  - `demo_run_2` still has 2 unfixed `prompt_defect` cases (`edge-004` dev, `edge-002` holdout) where optimizer prompt patches regressed and cleanly rolled back to `v0`.

---

## 6. 25 Likely Interview Questions (Grounded in This Repo)

1. **What would you do with more time?**
   Add cross-provider judge support (`OpenAI`/`Anthropic` vs Gemini) to break single-family bias, increase eval budgets to `>= 60` (`45 dev / 15 holdout`), add hybrid BM25 + FAISS retrieval in `forgeai/rag.py`, and support human-curated golden eval ingestion alongside synthetic evals.

2. **How does it avoid hallucinating gaps?**
   `run_groundability()` extracts topic queries (`topic_extractor.md`), pulls top-`k` chunks via `RAGIndex.retrieve()`, requires both cosine score comparison against `{{config.similarity_threshold}}` and quoted LLM evidence (`_TopicVerdict`), and `groundability.py` strips speculative preview-only `must_refuse` items (`_is_stale_speculative_refusal`) once full-index verification proves a topic `supported`.

3. **What if the judge is wrong?**
   First, deterministic regex/numeric/unit/citation/refusal checks resolve clear facts without LLM subjectivity (`{{golden.agreement_pct}}` on `{{golden.count}}` golden cases). Second, `ForgeConfig` forces `JUDGE_MODEL != AGENT_MODEL`. Third, `compare_pairwise()` swaps `(A, B)` to collapse positional flip-flops to `"tie"`, and holdout failures plus `judged_by` ratios are surfaced transparently in `report.md`.

4. **How do you know evals are good?**
   Every generated `EvalCase` must pass `fact_in_chunk`, LLM answerability (`_check_chunk_answerability`), scope consistency against `must_refuse`, and Jaccard + code/number deduplication (`is_duplicate_question`). Dropped cases are audited in `evalgen_drop_log.json`, and stratified `dev/holdout` splitting exposes eval-set overfitting.

5. **How would this scale?**
   Stateless stages run concurrently via `run_bounded()` behind thread-safe `RateLimiter`, query embeddings deduplicate in-index (`_query_vec_cache`), and `can_reuse_case_result()` skips unchanged eval turns across iterations. For multi-thousand-doc corpora, swap local FAISS flat indexes for a persistent vector DB (e.g. `pgvector`/Qdrant) and distributed worker queues while keeping `StateGraph` checkpoints in object/DB storage.

6. **What happens when documents change?**
   Each run embeds the docs directory at build time into its own `runs/<run_id>/faiss_index` with `docs_root` stored relatively. When source docs change, you re-run `forge.py` (or `--compare` old vs. new agent bundles) because groundedness verdicts, `evals.json`, and `agent_final.yaml` prompt scope all depend on corpus contents.

7. **Why use a 2-signal (`score >= 0.74` AND LLM verdict) groundability gate instead of pure RAG similarity?**
   Embeddings score high (`~0.71` on `demo_run_1` daycare discounts) when shared domain vocabulary overlaps (`employee`, `benefits`), even if the specific topic isn't covered, whereas lexical mismatch on tabular CSVs lowers similarity below `0.74` despite valid rows (`demo_run_2`). Pairing both signals catches unsupported topics accurately.

8. **How does ForgeAI stop prompt injection hidden inside PDFs or markdown docs?**
   `forgeai/runner.py` wraps retrieved text in explicit `<retrieved_context>...</retrieved_context>` fences and injects untrusted-passive-data rules in `_build_runner_system_prompt()`, while `validate_system_prompt_structure()` guarantees anti-injection rules survive every optimizer rewrite. Plus, `_validate_tools()` rejects any unattached tool call (`UnknownToolError`).

9. **What stops `calculator` or `csv_lookup` from enabling RCE or path traversal?**
   `forgeai/tools/calculator.py` evaluates math strictly via Python `ast` allowlisting (`+`, `-`, `*`, `/`, `**` with bounded exponents, zero `eval()`), rejecting `__import__` or `open()`. `forgeai/tools/csv_lookup.py` restricts lookups strictly to paths registered inside `csv_paths` and rejects non-numeric/SQL filter strings (`test_adv05`).

10. **Why freeze a held-out split (`eval_holdout`) instead of tuning on all 21 evals?**
    Tuning iteratively against all available evals hides prompt overfitting. Holding out 25% stratified (`5` cases) behind `assert_no_holdout_leakage()` reveals true generalization: in `demo_run_2`, `dev` held `{{demo_run_2.final_dev_score}}` while `holdout` scored `{{demo_run_2.final_holdout_score}}` (`gap={{demo_run_2.dev_holdout_gap}}`).

11. **What guarantees zero holdout leakage into the optimizer?**
    `evalgen_node` splits `evals` into separate `dev_evals` and `holdout_evals` state fields; `run_evals_node`, `judge_node`, and `optimize_node` receive `dev_evals` + `forbidden_cases=holdout_evals`; and `assert_no_holdout_leakage()` raises `HoldoutLeakageError` at entry to `classify_failure()` and every fixer if any holdout ID or question string appears.

12. **What happens if the brief contradicts itself (e.g., "never refuse AND refuse unknowns")?**
    `intake.py` detects polarity conflicts via `_detect_brief_contradiction()`, records the conflict in `requirements.assumptions`, and keeps grounded refusal precedence so the agent never hallucinates unsupported answers (`test_adv04`).

13. **How does crash recovery (`--resume`) avoid duplicating LLM calls?**
    Every LangGraph node writes its output JSON/YAML and updates `checkpoint.json` atomically after finishing, and `run_evals_node` persists per-case progress incrementally (`responses_iter_<k>.json`). On `--resume`, `_route_on_start()` jumps straight to the next unfinished node or uncompleted eval case.

14. **Why limit the optimizer to `<= 3` iterations and early-stop at `2` non-improving steps?**
    Beyond 3 tweaks on a 16-case dev set, gains predominantly reflect prompt memorization rather than better behavior. Hard-capping iterations (`HARD_MAX_ITERATIONS=3`) and stopping early after two rollbacks (`demo_run_2`) protect both holdout generalization and API budgets.

15. **How does `can_reuse_case_result()` stay sound across iterations?**
    It returns `False` whenever `system_prompt`, `tools`, or `output_contract` changed, whenever volatile tools (`weather`, `current_date`) are attached, or whenever chunking/`query_rewrite` changed. It reuses a prior `CaseResult` ONLY when behavior is identical and retrieval returns the exact same ordered `retrieved_chunk_ids`.

16. **How do you make sure generated runs are portable across machines?**
    `rag.py` stores `docs_root` and chunk/CSV paths relative to the docs root (`relative_to_docs()`), `ForgeConfig.to_safe_dict()` strips absolute parent paths, and `resolve_docs_dir()` / `reanchor_csv_paths()` re-anchor at runtime via `--docs` or run metadata (`T17-5` tests cross-`cwd` resume + `csv_lookup`).

17. **What checks enforce that committed runs and docs cannot drift or leak secrets?**
    `scripts/verify_artifacts.py` binary-scans committed runs and repo docs/scripts for user paths, local URIs, usernames, and key regexes, checks required files, `events.jsonl` lifecycle, failure-section parity, and caveats. `tests/unit/test_committed_runs.py` also verifies `docs/EVIDENCE.md` matches `scripts/build_evidence_index.py` byte-for-byte.

18. **How is the Streamlit UI kept from diverging from CLI behavior?**
    `app.py` is a thin presentation shell calling `forgeai/ui_helpers.py`, which translates form state into identical `forge.py` CLI options (`LaunchOptions`, `build_cli_args()`), spawns `run_factory()` in a background thread subscribed to Phase 15 `EventEmitter`, and exports ZIP bundles via `export_agent_bundle()`.

19. **How does UI cancellation work without corrupting state?**
    Clicking Cancel sets a `threading.Event` inside `ForgeRunController`; between every LangGraph node `_maybe_crash()` checks `cancel_check()`, persists the clean `checkpoint.json`, emits a warning + `run_finished` event, and raises `RunCancelledError` so the user can resume cleanly later.

20. **Why did `unseen_run_u2` and `unseen_run_u3` improve on `retrieval.top_k` while `demo_run_1` patched `## Role and Scope`?**
    `classify_failures()` inspects `expected_chunk_refs` vs `retrieved_chunk_ids`: when expected evidence was missing from retrieved chunks (`edge-003` in `u2`, `ans-002` in `u3`), it diagnosed `retrieval_miss` and bumped `top_k: 5 -> 8`. In `demo_run_1`, chunks were retrieved yet `$300 USD` missed formatting, diagnosing `prompt_defect` (`## Role and Scope`).

21. **How do you prevent verbose answers from beating concise right answers?**
    `judge_case()` scores structured boolean predicates (`correct`, `grounded`, `refusal_ok`), never fluency or length, while `judge_pairwise.md` instructs blind comparison ignoring length and formatting unless explicitly relevant. Verified directly by `test_t63_verbosity_bias_concise_and_verbose_get_same_verdict`.

22. **Why require `OutputContract` structured JSON on agent responses?**
    Enforcing `{answer, sources, refused, tool_calls}` makes citation fidelity, refusal accuracy, and tool-trace attribution machine-checkable without brittle regex scraping of free-form prose, while flagging non-conforming responses deterministically as `contract_violation`.

23. **How does ForgeAI handle partial/corrupted files in `--docs`?**
    `build_inventory()` catches zero-byte text files, corrupt PDFs (`pypdf` failures), scanned image-only PDFs with no extractable text, and exact SHA-256 duplicates, recording clear warnings in `inventory` and carrying them into `report.md` Sections 2 & 10 (`test_adv01`).

24. **What happens when `--max-calls` or `--max-tokens` is exceeded mid-run?**
    `RateLimiter` / `LLMClient` budget checks raise `BudgetExceededError`; `graph.py` catches it, preserves `checkpoint.json`, skips optional narrative LLM generation in `report.py`, and writes a complete `report.md` clearly marking `stop_reason` as budget exhaustion (`test_adv06`).

25. **Why keep `runs/*/faiss_index` in git instead of ignoring all `runs/` artifacts?**
    Each committed run's FAISS index is small (`184K` to `1.1M`, all `< 2 MB`), while tracking complete `runs/` evidence makes `docs/EVIDENCE.md`, `scorecard.md`, `report.md`, and offline Chat/Results QA immediately reproducible without spending live API quota to rebuild indexes.

---

## 7. Glossary of Core Terms

- **RAG (Retrieval-Augmented Generation)**: Grounding an LLM's response by retrieving relevant document chunks (`RAGIndex`) at query time and forcing citations to retrieved sources (`[source: <filename>]`).
- **Chunking**: Splitting raw files into overlapping token/character windows (`chunk_size` + `chunk_overlap`, row-grouped for `.csv`) so dense embeddings match localized facts rather than diluted full files.
- **Top-k**: Maximum number of highest-scoring retrieved chunks (`retrieval.top_k`, e.g., `5` or `8`) passed into the agent context window per query.
- **Groundedness**: Whether every substantive factual claim in an answer is backed by the retrieved `<retrieved_context>` chunks or observed tool outputs (`grounded` axis in `CaseScores`).
- **LLM-as-Judge**: Using a separate LLM (`{{config.judge_model}}`, `temperature=0.0`) with blind evidence-backed rubrics to verify paraphrased facts, hidden hallucinations, or non-standard refusals.
- **Position Bias**: Tendency of pairwise judges to prefer Option A (first position) regardless of content; mitigated in `compare_pairwise()` by evaluating both `(A, B)` and `(B, A)` and collapsing disagreements to `"tie"`.
- **Verbosity Bias**: Tendency of judges to rate longer, polite answers higher than concise accurate ones; prevented by boolean fact/grounding scoring and tested in `test_t63`.
- **Self-Preference Bias**: Tendency of a model to rate outputs generated by itself higher than alternatives; mitigated by enforcing `JUDGE_MODEL != AGENT_MODEL` in `ForgeConfig`.
- **Rollback**: Atomically reverting an optimizer patch and restoring the prior `AgentDefinition` whenever candidate re-eval decreases `overall_score` or regresses any bucket beyond tolerance.
- **Held-Out Set (`holdout`)**: Stratified frozen eval subset (`{{config.holdout_frac}}`) strictly unseen by optimizer classification/patching and evaluated only once at the end (`v0` vs `final`) to measure generalization.
- **Structured Outputs**: Schema-constrained JSON responses parsed via Pydantic (`generate_structured` with retry repair), guaranteeing typed fields across stages and agent `OutputContract`.

---

## 8. Numbers Cheat Sheet (Artifact-Verified)

### Committed Repository Counts & Calibration

| Metric | Verified Value | Source |
|---|---:|---|
| Prompt templates (`forgeai/prompts/*.md`) | `{{repo.prompt_count}}` | `forgeai/prompts` |
| Core Python modules (`forgeai/**/*.py`) | `{{repo.forgeai_py_count}}` | `forgeai` |
| Unit test files / test defs (`tests/unit/`) | `{{repo.unit_test_files}}` / `{{repo.unit_test_defs}}` | `tests/unit` |
| Live test files / test defs (`tests/live/`) | `{{repo.live_test_files}}` / `{{repo.live_test_defs}}` | `tests/live` |
| Judge golden calibration (`judge_golden.json`) | `{{golden.agreement_pct}}` (`TP={{golden.tp}}, FP={{golden.fp}}, TN={{golden.tn}}, FN={{golden.fn}}`) | `tests/fixtures/judge_golden.json` |
| Sanity ordering (`broken < always_refuse < hallucinator < oracle`) | `{{sanity.broken_score}} < {{sanity.always_refuse_score}} < {{sanity.hallucinator_score}} < {{sanity.oracle_score}}` | `scripts/build_interview_notes.py` |
| Default groundability threshold / holdout fraction | `{{config.similarity_threshold}}` / `{{config.holdout_frac}}` (min `{{config.min_evals_holdout}}` evals) | `forgeai/stages/groundability.py`, `forgeai/config.py` |
| Default limits (RPM / Concurrency / Max Calls / Tokens / Wall) | `{{config.rpm}}` / `{{config.concurrency}}` / `{{config.max_llm_calls}}` / `{{config.max_tokens}}` / `{{config.max_wall_seconds}}` | `forgeai/config.py` |

### Phase 17 Evidence Runs (`--auto --no-cache`, `cache_hits=0`)

| Run | Agent | Tools | Evals (`Dev/Hold`) | Dev Trajectory | Holdout (`v0 -> final`) | Gap | Rollbacks | Calls / Emb / Tokens | Wall Clock |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `demo_run_1` | `{{demo_run_1.agent_name}}` | `{{demo_run_1.tools}}` | `{{demo_run_1.kept_evals}}` (`{{demo_run_1.dev_count}}/{{demo_run_1.holdout_count}}`) | `{{demo_run_1.dev_trajectory}}` | `{{demo_run_1.v0_holdout_score}} -> {{demo_run_1.final_holdout_score}}` | `{{demo_run_1.dev_holdout_gap}}` | `{{demo_run_1.rollbacks}}` | `{{demo_run_1.llm_calls}}` / `{{demo_run_1.embedding_calls}}` / `{{demo_run_1.total_tokens}}` | `{{demo_run_1.wall_clock_seconds}}` |
| `demo_run_2` | `{{demo_run_2.agent_name}}` | `{{demo_run_2.tools}}` | `{{demo_run_2.kept_evals}}` (`{{demo_run_2.dev_count}}/{{demo_run_2.holdout_count}}`) | `{{demo_run_2.dev_trajectory}}` | `{{demo_run_2.v0_holdout_score}} -> {{demo_run_2.final_holdout_score}}` | `{{demo_run_2.dev_holdout_gap}}` | `{{demo_run_2.rollbacks}}` | `{{demo_run_2.llm_calls}}` / `{{demo_run_2.embedding_calls}}` / `{{demo_run_2.total_tokens}}` | `{{demo_run_2.wall_clock_seconds}}` |
| `unseen_run_u1` | `{{unseen_run_u1.agent_name}}` | `{{unseen_run_u1.tools}}` | `{{unseen_run_u1.kept_evals}}` (`{{unseen_run_u1.dev_count}}/{{unseen_run_u1.holdout_count}}`) | `{{unseen_run_u1.dev_trajectory}}` | `{{unseen_run_u1.v0_holdout_score}} -> {{unseen_run_u1.final_holdout_score}}` | `{{unseen_run_u1.dev_holdout_gap}}` | `{{unseen_run_u1.rollbacks}}` | `{{unseen_run_u1.llm_calls}}` / `{{unseen_run_u1.embedding_calls}}` / `{{unseen_run_u1.total_tokens}}` | `{{unseen_run_u1.wall_clock_seconds}}` |
| `unseen_run_u2` | `{{unseen_run_u2.agent_name}}` | `{{unseen_run_u2.tools}}` | `{{unseen_run_u2.kept_evals}}` (`{{unseen_run_u2.dev_count}}/{{unseen_run_u2.holdout_count}}`) | `{{unseen_run_u2.dev_trajectory}}` | `{{unseen_run_u2.v0_holdout_score}} -> {{unseen_run_u2.final_holdout_score}}` | `{{unseen_run_u2.dev_holdout_gap}}` | `{{unseen_run_u2.rollbacks}}` | `{{unseen_run_u2.llm_calls}}` / `{{unseen_run_u2.embedding_calls}}` / `{{unseen_run_u2.total_tokens}}` | `{{unseen_run_u2.wall_clock_seconds}}` |
| `unseen_run_u3` | `{{unseen_run_u3.agent_name}}` | `{{unseen_run_u3.tools}}` | `{{unseen_run_u3.kept_evals}}` (`{{unseen_run_u3.dev_count}}/{{unseen_run_u3.holdout_count}}`) | `{{unseen_run_u3.dev_trajectory}}` | `{{unseen_run_u3.v0_holdout_score}} -> {{unseen_run_u3.final_holdout_score}}` | `{{unseen_run_u3.dev_holdout_gap}}` | `{{unseen_run_u3.rollbacks}}` | `{{unseen_run_u3.llm_calls}}` / `{{unseen_run_u3.embedding_calls}}` / `{{unseen_run_u3.total_tokens}}` | `{{unseen_run_u3.wall_clock_seconds}}` |
| **Totals (`{{summary.runs_count}}` runs)** | — | — | `{{summary.total_kept_evals}}` total | — | — | — | `{{summary.total_rollbacks}}` total | `{{summary.total_llm_calls}}` / `{{summary.total_embedding_calls}}` / `{{summary.total_tokens}}` | `{{summary.total_wall_seconds}}` |
