# ForgeAI Development Log

Append-only engineering log documenting plans, model verifications, red-team findings, fixes, and test anomalies across Phases 0–13.

---

## Phase 0 — Foundation, Safety, and Test Infrastructure

### Step 1: PLAN (2026-11-25)
- **Deliverables**: Repo layout (`forgeai/`, `tests/`, `scripts/`, `runs/`), pinned `requirements.txt`, `.gitignore`, `.env.example`, `pytest.ini`, `config.py`, `schemas.py`, `cache.py`, `llm.py`, `scripts/list_models.py`, test fixtures, and `conftest.py`.
- **Files**: `forgeai/{__init__,config,schemas,cache,llm}.py`, `forgeai/{prompts/synthetic_docs,tools,stages}/`, `tests/{conftest.py,unit/test_{schemas,llm,cache,no_secrets,domain_agnostic}.py,live/test_phase0_live.py,fixtures/docs/*}`, `scripts/list_models.py`.
- **Tests**: `T0-1` schemas + YAML round-trip + distinct judge/agent models; `T0-2` 429 retry-then-succeed; `T0-3` structured output validation retry + typed error after 3; `T0-4` key redaction (`***`); `T0-5` fake-clock RPM rate limiter; `T0-6` disk cache hit/bypass/model key isolation; `T0-7` secret-pattern & domain-word scan harnesses; `LIVE` 1 chat + 1 embedding call.
- **Risks**: System Python is `3.15.2` which may lack binary wheels for `faiss-cpu`/PDF libs -> mitigate using Python `3.13.5` `.venv`. Model names cannot be guessed -> verify via `scripts/list_models.py` before pinning defaults. Live tests require `.env` with valid `GOOGLE_API_KEY`.
- **Assumptions**: `forgeai/` is the Python package at repo root; `JUDGE_MODEL != AGENT_MODEL` enforced at config validation time; deterministic unit tests run offline using `FakeLLM` and fake clocks.

### Step 6: RED TEAM Findings & Fixes (2026-11-25)
| # | Found | Severity | Fix |
|---|-------|----------|-----|
| RT-01 | `DiskCache.get()` assumed parsed JSON was a `dict`; non-dict corrupt cache entry raised `AttributeError`. | Medium | Validate `isinstance(payload, dict)` in `forgeai/cache.py`, warn and return `None`. |
| RT-02 | `LLMClient.generate_text()` returned and cached empty/whitespace strings silently. | High | Reject empty/whitespace outputs when `allow_empty=False` (default) and do not cache them; raise `LLMCallError`. |
| RT-03 | `LLMClient.generate_structured()` double-counted `llm_calls` when `include_raw=True` returned a `parsing_error`. | High | Track `usage_recorded` per attempt so each call is counted exactly once. |
| RT-04 | `LLMClient.embed_texts()` used `zip()` without length verification; short embedding response silently truncated output. | High | Assert returned vector count equals requested uncached text count; raise `LLMCallError` on mismatch; also treat `httpx` transport/timeout errors as transient. |
| RT-05 | Secret redaction regex was case-sensitive for `API_KEY=` / `Bearer ` patterns, and invalid env ints raised raw `ValueError`. | Medium | Make redaction regex case-insensitive and include `Bearer ` tokens; raise `ConfigurationError` on bad env vars in `config.py`. |
| RT-06 | Stale cached structured payload validation failure was swallowed silently via `pass`, and `max_wall_seconds` used `>` instead of `>=`. | Low | Log warning on stale structured cache entry; normalize wall-clock budget check to `>=`. |

### Step 5: Live Model Verification & Smoke (2026-11-25)
- Verified live models via `scripts/list_models.py` on **2026-11-25**:
  - `GENERATOR_MODEL`: `models/gemini-2.5-flash` (`generateContent`, `countTokens`)
  - `AGENT_MODEL`: `models/gemini-2.5-flash-lite` (`generateContent`, `countTokens`)
  - `JUDGE_MODEL`: `models/gemini-3.5-flash` (`generateContent`, `countTokens`) — distinct model & generation from `AGENT_MODEL` to prevent self-preference bias.
  - `EMBEDDING_MODEL`: `models/gemini-embedding-001` (`embedContent`, `countTextTokens`)
- Note: Also caught & remediated a user-pasted key in `.env.example` via `test_no_secrets.py`, moving it to gitignored `.env` and restoring `.env.example` placeholder.
- Live smoke verification (`pytest -m live -x -q`): `1 passed, 25 deselected in 3.60s` (chat on `models/gemini-2.5-flash` and embedding on `models/gemini-embedding-001`).
- Unit verification (`pytest -m "not live" -x -q --cov=forgeai --cov-report=term-missing`): `25 passed, 1 deselected in 0.82s`, `88%` total coverage.

---

## Phase 1 — RAG Core and Tool Registry

### Step 1: PLAN (2026-11-25)
- **Deliverables**: `forgeai/rag.py` (document loaders, CSV row-group chunking, metadata-preserving splitter, persistent FAISS index, `retrieve()`, `build_inventory()`), `forgeai/tools/{calculator,csv_lookup,weather,current_date,registry}.py`, scanned empty PDF fixture, and tests `T1-1`–`T1-9` + live indexing smoke.
- **Files**: `forgeai/rag.py`, `forgeai/tools/{calculator,csv_lookup,weather,current_date,registry}.py`, `tests/fixtures/docs/scanned_empty.pdf`, `tests/unit/test_{rag,tools}.py`, `tests/live/test_phase1_live.py`.
- **Tests**: `T1-1` multi-format loaders & malformed/empty/scanned PDF edge handling; `T1-2` chunking invariants & metadata; `T1-3` FAISS persistence & top-k retrieval; `T1-4` inventory headings/CSV columns; `T1-5` calculator safe AST & injection/zero-div; `T1-6` CSV lookup exact/fuzzy/numeric/errors; `T1-7` weather mocked HTTP & timeouts; `T1-8` current_date fake clock & timezones; `T1-9` registry metadata & `describe_registry()`; `LIVE` index & retrieve on fixtures.
- **Risks**: Direct `faiss.IndexFlatIP` + JSON metadata avoids `pickle` deserialization hazards vs `langchain_community.FAISS`, requiring careful L2-normalization and score clamping; CSV chunking + `csv_lookup` must handle arbitrary column names without domain assumptions.
- **Assumptions**: Retrieval scores map cosine similarity to `[0.0, 1.0]` (clamped); `calculator` evaluates safe math + percentage literals (`15%`, `15% of 200`) via AST whitelist only; Open-Meteo HTTP calls use injectable `httpx.Client` for deterministic mocking.

### Step 6: RED TEAM Findings & Fixes (2026-11-25)
| # | Found | Severity | Fix |
|---|-------|----------|-----|
| P1-RT-01 | `LLMClient.embed_texts()` sent all chunks in one API call, risking Gemini's 100-item batch limit on large docs/500-page PDFs. | High | Slice `embed_texts()` into batches of at most 50 items per request in `forgeai/llm.py`. |
| P1-RT-02 | Duplicate documents wasted top-k retrieval slots; `load_documents()` did not deduplicate identical files. | Medium | Track SHA-256 content hashes in `load_documents()` and `build_inventory()`, skipping exact duplicates with warning. |
| P1-RT-03 | CSV parsing used `text.splitlines()`, breaking RFC-4180 multiline quoted cells in `rag.py` and `csv_lookup.py`. | Medium | Parse CSV text via `io.StringIO(text)` in both modules. |
| P1-RT-04 | `calculator.py` percentage regex missed nested parens (`15% of (...)`) and parenthesized percentages (`(10+5)%`). | Low | Generalized percentage preprocessing regex while preserving modulo (`10 % 3`). |
| P1-RT-05 | `weather.py` assumed dict JSON on `.get()`; list/null JSON response raised unhandled `AttributeError`. | Medium | Validate `isinstance(..., dict)` on geocoding and forecast payloads. |
| P1-RT-06 | `ToolRegistry.as_langchain_tools()`, empty-corpus `RAGIndex`, and `score_threshold` filtering lacked unit coverage. | Medium | Added regression tests for all three paths plus batch embedding slicing and duplicate-doc deduplication. |

### Step 8: Gate Verification (2026-11-25)
- Unit tests (`pytest -m "not live" -x -q --cov=forgeai --cov-report=term-missing`): `38 passed, 2 deselected in 1.06s`, `89%` coverage.
- Live smoke (`pytest -m live -x -q`): `2 passed, 38 deselected in 6.88s` (real Gemini embedding + FAISS persistence + retrieval on `tests/fixtures/docs/`).

---

## Phase 2 — Generic Runner

### Step 1: PLAN (2026-11-25)
- **Deliverables**: `forgeai/runner.py` (programmatic `run_agent()` + CLI `--agent`/`--docs`, LangGraph tool-calling loop, retrieval integration, output contract enforcement with retry + `contract_violation` fallback, rank-ordered `TurnTrace`), thin root CLI shim `runner.py`, `tests/fixtures/sample_agent.yaml`, and tests `T2-1`–`T2-7` + 3 live questions.
- **Files**: `forgeai/runner.py`, `forgeai/schemas.py` (`TurnTrace` + `trace` field on `AgentResponse`), `runner.py`, `tests/conftest.py` (`FakeLLM.bind_tools`), `tests/fixtures/sample_agent.yaml`, `tests/unit/test_runner.py`, `tests/live/test_phase2_live.py`.
- **Tests**: `T2-1` load sample YAML + reject unknown tool; `T2-2` answerable response cites retrieved sources; `T2-3` out-of-scope returns `refused=True`; `T2-4` tool-needed invokes right tool once; `T2-5` malformed contract retried then `contract_violation=True`; `T2-6` disallowed tool blocked at runtime; `T2-7` trace records retrieved chunk IDs in rank order; `LIVE` 3 real questions (answerable, out-of-scope, tool-needed).
- **Risks**: Gemini tool calling + JSON output contract in the same loop can emit markdown-fenced JSON or prose; mitigate via fenced-JSON extraction + explicit validation-retry loop feeding schema error back to the model.
- **Assumptions**: `tool_calls` in `AgentResponse` records actual executed tool calls from the runtime trace (never trusting self-reported tool calls); `FakeLLM` supports `.bind_tools()` returning a tool-bound view that preserves scripted `AIMessage` responses.

### Phase 0 Regression Fix (2026-11-25)
- **Found during Phase 2 Live Smoke**: `models/gemini-2.5-flash-lite` returned `404 NOT_FOUND` ("no longer available to new users. Please update your code to use models/gemini-3.5-flash-lite"), even though `list_models` listed it; Phase 0 smoke had only probed `generator`.
- **Fix**: Updated `VERIFIED_DEFAULT_MODELS["agent_model"]` in `forgeai/config.py` to `models/gemini-3.5-flash-lite` (verified live `OK`) and expanded `tests/live/test_phase0_live.py` to call all three roles (`generator`, `agent`, `judge`) + embeddings.

### Step 6: RED TEAM Findings & Fixes (2026-11-25)
| # | Found | Severity | Fix |
|---|-------|----------|-----|
| P2-RT-01 | Greedy fence regex in `_extract_json_dict()` could span across multiple markdown code fences if present in prose. | Medium | Extract outer markdown fence cleanly (`^\s*```...```\s*$`) or scan candidate `{...}` JSON objects safely without spanning across multiple fences. |
| P2-RT-02 | `max_tool_steps <= 0` was unguarded and emitted a misleading "Tool execution limit reached" message on turn 0. | Medium | Validate `max_tool_steps >= 1` in `run_agent()`. |
| P2-RT-03 | `runner_turn` cache key omitted chunk content and cached turns even when live/clock tools (`weather`, `current_date`) were attached. | High | Skip turn-level response caching when volatile tools (`weather`, `current_date`) are enabled, and include retrieved chunk content + CSV mtimes/hashes in cache key. |
| P2-RT-04 | `tool.invoke(args)` error path, `max_tool_steps` cut-off path, `load_agent_definition` missing file, and CLI entrypoint lacked unit tests. | Medium | Added regression tests covering tool-arg errors, tool-loop step cap, volatile-tool cache bypass, missing YAML file, and CLI `--help` / invalid-path handling. |

### Step 8: Gate Verification (2026-11-25)
- Unit tests (`pytest -m "not live" -x -q --cov=forgeai --cov-report=term-missing`): `46 passed, 3 deselected in 1.24s`, `88%` coverage.
- Live smoke (`pytest -m live -x -q`): `3 passed, 46 deselected, 2 warnings in 27.05s` (Phase 0 all-role smoke + Phase 1 RAG index/retrieve + Phase 2 3-question answerable/out-of-scope/tool-needed).
- Note: `models/gemini-3.5-flash-lite` emits a `UserWarning` from `langchain_google_genai` that fixed sampling defaults ignore `temperature`.

---

## Phase 3 — Intake Interviewer and Groundability Guard

### Step 1: PLAN (2026-11-25)
- **Deliverables**: Prompt templates (`intake_questions.md`, `requirements_writer.md`, `topic_extractor.md`, `groundability_verdict.md`), shared prompt loader, `forgeai/stages/intake.py` (interactive/`--auto`/`--approve`, hard `<= 5` question cap, doc-informed non-yes/no questions, `requirements.json`), `forgeai/stages/groundability.py` (topic extraction, per-topic retrieval + LLM verdict, disagreement -> `partial`, `ungrounded` -> `must_refuse`, abort if all ungrounded, `groundability.json`), and tests `T3-1`–`T3-8` + live 2-domain smoke.
- **Files**: `forgeai/prompts/{intake_questions,requirements_writer,topic_extractor,groundability_verdict}.md`, `forgeai/llm.py` (`load_prompt`), `forgeai/stages/{intake,groundability}.py`, `tests/unit/test_intake_groundability.py`, `tests/live/test_phase3_live.py`.
- **Tests**: `T3-1` cap 9 LLM questions to 5; `T3-2` `--auto` runs without stdin and logs assumptions; `T3-3` `--approve` edit path persists edited requirements; `T3-4` supported vs unsupported topic separation; `T3-5` high-similarity + verdict `"no"` yields `partial`; `T3-6` total mismatch aborts with `AllTopicsUngroundedError`; `T3-7` non-empty must-fields or explicit `"none"` justification; `T3-8` doc-aware questions avoid repeating doc facts; `LIVE` 2 distinct domains with an unsupported topic.
- **Risks**: Embeddings similarity thresholds vary across domains and short vs long chunks; mitigate by combining configurable threshold (`0.74`, calibrated empirically on `models/gemini-embedding-001` where unrelated queries score `0.66–0.70` vs `0.82+` for supported queries) with LLM `yes/partial/no` verdict + quoted evidence, defaulting disagreements to `partial`.
- **Assumptions**: All prompts stay strictly domain-agnostic (Rule A6 checked by `test_domain_agnostic.py`); `intake` and `groundability` support injectable I/O callbacks (`input_fn`, `approval_fn`) for deterministic CLI testing.

### Step 6: RED TEAM Findings & Fixes (2026-11-25)
| # | Found | Severity | Fix |
|---|-------|----------|-----|
| P3-RT-01 | `intake.py` gave no warning when `inventory.readable_files == 0` (e.g., all files empty/corrupt/scanned-only). | High | Record explicit warning in `requirements.assumptions` when `readable_files == 0`. |
| P3-RT-02 | Phase 3 prompts (`intake_questions.md`, `requirements_writer.md`, `groundability_verdict.md`) lacked explicit untrusted-document prompt-injection defense. | Medium | Added explicit passive-data rule instructing models to ignore imperative commands embedded in document previews/chunks. |
| P3-RT-03 | Duplicate candidate questions or duplicate extracted topics could waste slots/calls; `--approve` CLI edit/quit path and `low-sim + yes` signal disagreement lacked tests. | Medium | Deduplicated questions and topics by normalized lowercase text; added regression tests for CLI `[e]`/`[q]`, empty corpus, `low-sim + yes` -> `partial`, `load_prompt` errors, and Rule A5 prompt-header compliance. |
| P3-RT-04 | Live test revealed `models/gemini-embedding-001` baseline cosine similarity is `~0.67–0.69` for unrelated text vs `~0.83` for matched text, making initial `0.45` threshold classify unsupported topics as `partial`. | High | Calibrated `run_groundability` default `similarity_threshold` to `0.74` and updated `topic_extractor.md` not to pre-drop unsupported brief topics. |

### Step 8: Gate Verification (2026-11-25)
- Unit tests (`pytest -m "not live" -x -q --cov=forgeai --cov-report=term-missing`): `55 passed, 4 deselected in 1.33s`, `89%` coverage.
- Live smoke (`pytest -m live -x -q`): `4 passed, 55 deselected, 2 warnings in 148.08s` (including two distinct domains in `test_phase3_live.py`, flagging unsupported topic in domain 1).

---

## Phase 4 — Agent Generator

### Step 1: PLAN (2026-11-25)
- **Deliverables**: Prompt templates (`forgeai/prompts/agent_system_prompt.md`, `forgeai/prompts/tool_selector.md`), `forgeai/stages/generator.py` (`generate_agent()`, `choose_retrieval_params()`, `select_tools()` with deterministic override layer, `validate_system_prompt_structure()`, writes `agent_v0.yaml`), and tests `T4-1`–`T4-9` + live 2-domain generation & runner execution.
- **Files**: `forgeai/prompts/{agent_system_prompt,tool_selector}.md`, `forgeai/stages/generator.py`, `tests/unit/test_generator.py`, `tests/live/test_phase4_live.py`.
- **Tests**: `T4-1` no CSV -> `csv_lookup` blocked & override logged; `T4-2` no weather need -> `weather` blocked; `T4-3` default empty tools when unjustified; `T4-4` required system prompt sections present; `T4-5` `must_refuse` items included in prompt; `T4-6` retrieval params bounded with recorded reasoning; `T4-7` YAML round-trip & runner-loadable; `T4-8` passive-data prompt-injection defense present; `T4-9` domain-agnostic scan passes; `LIVE` generate & run 2 questions each across 2 domains.
- **Risks**: LLM may omit required prompt sections or propose extraneous tools (`weather`, `csv_lookup`); mitigate via structured prompt-section assembly + deterministic structural validation and deterministic tool-rule override layer.
- **Assumptions**: `generate_agent()` returns `AgentDefinition` with retrieval reasoning and tool-override logs stored in `provenance.notes` (and optional `audit_out_path` JSON); `REQUIRED_PROMPT_SECTIONS` establishes explicit `##` headers reused by Phase 7 surgical patching.

### Step 6: RED TEAM Findings & Fixes (2026-11-25)
| # | Found | Severity | Fix |
|---|-------|----------|-----|
| P4-RT-01 | Substring keyword matching (`"ratio"` matching `"operational"`/`"calibration"`) falsely justified `calculator`. | High | Switched tool-validation keywords to whole-word regex boundaries (`\b...\b`). |
| P4-RT-02 | `choose_retrieval_params()` capped `chunk_size` at `800`, causing excessive embedding batches on 200+ page documents. | Medium | Added large-corpus tier (`avg_chars > 50_000` or `total_chars > 100_000`) with `chunk_size=1200, overlap=150, top_k=6`. |
| P4-RT-03 | LLM-generated section bodies containing `## ` subheadings could break section parsing in Phase 7; long `agent_name` slugs were untruncated. | Medium | Demoted `## ` to `### ` inside generated section bodies, clamped slug to 48 chars, and verified unique section headings in `validate_system_prompt_structure()`. |
| P4-RT-04 | Positive `weather`/`current_date` override paths, unknown tool rejection, `csv_lookup` fallback, `audit_out_path`, and negative prompt validation lacked tests. | Medium | Added unit regression tests covering every rule branch and negative validation check. |

### Step 8: Gate Verification (2026-11-25)
- Unit tests (`pytest -m "not live" -x -q --cov=forgeai --cov-report=term-missing`): `62 passed, 5 deselected in 1.25s`, `90%` total coverage (`generator.py` `97%`).
- Live smoke (`pytest tests/live/test_phase4_live.py -x -q`): `1 passed, 1 warning in 169.58s` (two domains generated, YAML saved/reloaded, 2 questions each answered/refused cleanly; Phases 0–3 live tests previously green at `4/4`).

---

## Phase 5 — Eval Generator

### Step 1: PLAN (2026-11-26)
- **Deliverables**: Prompt templates (`evalgen_answerable.md`, `evalgen_out_of_scope.md`, `evalgen_edge.md`, `evalgen_crossdoc.md`, `evalgen_validator.md`), `forgeai/stages/evalgen.py` (stratified chunk sampling, per-bucket generation, 5 validators, up to 2 regeneration rounds, honest shortfall error/warning, `evals.json` + `evalgen_drop_log.json`), and tests `T5-1`–`T5-9` + live fixture run logging 6 random cases to `DEV_LOG.md`.
- **Files**: `forgeai/prompts/evalgen_{answerable,out_of_scope,edge,crossdoc,validator}.md`, `forgeai/stages/evalgen.py`, `tests/unit/test_evalgen.py`, `tests/live/test_phase5_live.py`.
- **Tests**: `T5-1` fabricated expected fact dropped; `T5-2` answerable-in-docs out-of-scope candidate rejected; `T5-3` bucket minimums enforced (strict error & flagged warning); `T5-4` cross-doc requires `>= 2` distinct sources; `T5-5` paraphrased dedup; `T5-6` ungrounded topics generate refusal cases; `T5-7` 1-page tiny doc produces honest reduced set + warning; `T5-8` exact numbers enforced in facts (`"14 days"` vs `"15 days"`); `T5-9` schema valid, unique IDs, drop log complete; `LIVE` real fixture generation + 6 cases logged.
- **Risks**: Fuzzy fact matching can pass fabricated adjectives if using `partial_ratio` alone; mitigate by combining exact numeric verification + content-word recall (`>= 0.80`) + `partial_ratio`. Out-of-scope similarity threshold on `models/gemini-embedding-001` must account for its `~0.67–0.70` floor (`oos_similarity_threshold=0.78`).
- **Assumptions**: `evals.json` stores a JSON array of `EvalCase` dicts matching `RunState.evals`; `evalgen_drop_log.json` records per-bucket generated/kept/dropped counts, reasons, and shortfall warnings.

### Step 5: Live Sample Cases for Manual Review (2026-11-26)
Run on `tests/fixtures/docs/` (`total_generated=31`, `total_kept=21`: `12` answerable, `5` out_of_scope, `4` edge; `total_dropped=10`):
1. `ans-001` (`answerable/numeric`, `catalog_sample.csv#r1-2#c0`): *"What is the unit price for the Narrowband H-Alpha Filter 7nm?"* -> `["unit_price_usd=245.00"]`
2. `ans-004` (`answerable/factual`, `non_english.txt#c0`): *"According to the quick guide, when should the dome doors remain closed?"* -> `["Las puertas de la cúpula deben permanecer cerradas cuando la humedad relativa supere el 85 por ciento."]`
3. `ans-008` (`answerable/factual`, `sample_notes.md#c0`): *"When does routine dome lubrication occur each month?"* -> `["on the first Monday of every month between 09:00 and 12:00 UTC"]`
4. `ans-009` (`answerable/procedural`, `sample_notes.md#c0`): *"What activity is prohibited during the routine dome lubrication maintenance window?"* -> `["No science exposures may be scheduled during this maintenance window."]`
5. `edge-004` (`edge/cross_doc`, `non_english.txt#c0` + `sample_guide.txt#c0`): *"What is the maximum advance booking period for telescope slots, and when should the dome doors remain closed?"* -> `["Registered researchers may reserve telescope slots up to 14 days in advance...", "Las puertas de la cúpula deben permanecer cerradas cuando la humedad relativa supere el 85 por ciento."]`
6. `oos-005` (`out_of_scope/ungrounded_topic`, `should_refuse=true`): *"What payment methods are accepted at the observatory cafeteria, and is there a staff discount available?"* -> `top_score=0.736`, LLM verified unsupported.

### Step 6: RED TEAM Findings & Fixes (2026-11-26)
| # | Found | Severity | Fix |
|---|-------|----------|-----|
| P5-RT-01 | `is_duplicate_question()` flagged distinct catalog/numeric questions (e.g. `OPT-101` vs `OPT-102`) as duplicates due to high string overlap. | High | Compare extracted numbers and alphanumeric code tokens first; questions referencing different numbers/codes are never treated as duplicates. |
| P5-RT-02 | `extract_numbers()` parsed `"one hundred"` as `1.0` instead of `100.0`, and didn't handle `hundred`/`thousand` multipliers. | Medium | Added clean tens/hundred/thousand composition in `extract_numbers()`. |
| P5-RT-03 | `drop_reasons` dict embedded per-score floats (`high_retrieval_similarity:0.847`) as separate keys, fragmenting reason counts; prompts lacked explicit anti-injection question filter. | Low | Normalized `drop_reasons` keys to clean category prefixes while keeping detail strings in `dropped_details`; added anti-injection generation guard in `evalgen_{answerable,edge}.md`. |
| P5-RT-04 | Drop branches (`missing_expected_facts`, `invalid_or_missing_chunk_ref`, `not_answerable_from_chunk`, `answered_by_retrieved_docs`, `OPT-101` vs `OPT-102`) lacked dedicated unit tests. | Medium | Added unit regression tests covering all drop branches and code-distinct non-duplicates, plus `_canonicalize_number_words()` in `fact_in_chunk()`. |

### Step 8: Gate Verification (2026-11-26)
- Unit tests (`pytest -m "not live" -x -q --cov=forgeai --cov-report=term-missing`): `71 passed, 6 deselected in 1.27s`, `90%` coverage.
- Live smoke (`pytest tests/live/test_phase5_live.py -x -q`): `1 passed in 205.21s` (`>= 20` cases generated on `tests/fixtures/docs/`, 0 invalid facts, bucket minimums met, drop log verified).

---

## Phase 6 — Judge

### Step 1: PLAN (2026-11-26)
- **Deliverables**: Prompt files (`judge_fact_check.md`, `judge_refusal.md`, `judge_claim_check.md`, `judge_pairwise.md`), `forgeai/stages/judge.py` (deterministic-first matching + `JUDGE_MODEL` per-fact binary fallback + claim-level hallucination detection + bias defenses + order-swap pairwise helper + documented bucket-weighted scoring), `tests/fixtures/judge_golden.json` (`15` calibration cases), `tests/unit/test_judge.py` (`T6-1`–`T6-10`), `tests/live/test_phase6_live.py` (`10` live agent answers judged).
- **Files**: `forgeai/prompts/judge_{fact_check,refusal,claim_check,pairwise}.md`, `forgeai/stages/judge.py`, `tests/fixtures/judge_golden.json`, `tests/unit/test_judge.py`, `tests/live/test_phase6_live.py`, `README.md` (scoring formula docs).
- **Tests**: `T6-1` thirty/30 days deterministic pass; `T6-2` fluent number mismatch fail; `T6-3` concise vs verbose invariance; `T6-4` fluent-wrong fail; `T6-5` `JUDGE_MODEL != AGENT_MODEL` enforced; `T6-6` pairwise order-swap invariance; `T6-7` golden set `>= 90%` agreement + printed confusion matrix; `T6-8` `judged_by` ratio stored; `T6-9` refusal pass/fail/wrong_refusal; `T6-10` claim-level hallucination inside correct answer; `LIVE` judge 10 real answers.
- **Risks**: Over-aggressive deterministic claim splitting could false-flag valid paraphrases as hallucinations; mitigate via deterministic numeric/citation checks first, high-recall fuzzy match, and `JUDGE_MODEL` claim check (`temperature=0.0`) for paraphrased sentences.
- **Assumptions**: `JUDGE_MODEL` (`models/gemini-3.5-flash`) differs from `AGENT_MODEL` (`models/gemini-3.5-flash-lite`); per-case score combines `correct` (0.60) and `grounded` (0.40) gated by `refusal_ok`; overall score weights buckets (`0.50` answerable, `0.25` out_of_scope, `0.25` edge, renormalized over present buckets).

### Step 6: RED TEAM Findings & Fixes (2026-11-26)
| # | Found | Severity | Fix |
|---|-------|----------|-----|
| P6-RT-01 | Live spot-check on `live-10` revealed `judge_claim_check.md` flagged a faithful English translation of a Spanish source chunk (with question lead-in phrasing) as `hallucination_unsupported_claim`. | High | Passed `{{question}}` into `judge_claim_check.md` and added explicit rules accepting faithful cross-lingual translations and question lead-ins backed by `Evidence Context`. |
| P6-RT-02 | `judge_case()` skipped `judge_refusal` check whenever a contradictory `refused=True` response had `len <= 320` chars, letting `"The coffee is $4.50."` with `refused=True` pass. | High | Always invoke `judge_refusal.md` (when `llm_client` present, else fail) whenever `refused=True` lacks a deterministic refusal phrase, regardless of character length. |
| P6-RT-03 | `contract_violation`, empty `evaluate_cases([])`, contradictory `refused=True` answer, and `llm_client=None` inconclusive paths lacked unit tests. | Medium | Added regression tests covering all four edge/failure paths in `tests/unit/test_judge.py`. |

### Step 8: Gate Verification (2026-11-26)
- Unit tests (`pytest -m "not live" -x -q --cov=forgeai --cov-report=term-missing`): `81 passed, 7 deselected in 1.35s`, `90%` coverage (`judge.py` `92%`).
- Golden calibration matrix (`15` hand-written cases): `TP=7, FP=0, TN=8, FN=0, agreement=100.0%` (`>= 90%` required).
- Live smoke (`pytest tests/live/test_phase6_live.py -s -x -q`): `1 passed, 1 warning in 40.34s` (`10/10` judged, `deterministic_share=0.90`, `overall_score=1.0` across answerable/out_of_scope/cross-lingual edge cases).

---

## Phase 7 — Critic-Optimizer Loop

### Step 1: PLAN (2026-11-26)
- **Deliverables**: Prompt templates (`failure_classifier.md`, `fix_prompt_patch.md`, `fix_grounding.md`, `fix_refusal.md`, `query_rewrite.md`), query-rewrite support in `forgeai/runner.py`, `forgeai/stages/optimizer.py` (rule-based failure classifier with LLM tie-break, one-change-per-iteration surgical fixers, section-level prompt diffing, grounding/refusal invariant guard, full re-eval, overall/bucket regression rollback, early stop after 2 non-improving iterations, hard 3-iteration cap, `IterationLog` audit records), and tests `T7-1`–`T7-10` + live weak-agent optimization.
- **Files**: `forgeai/prompts/{failure_classifier,fix_prompt_patch,fix_grounding,fix_refusal,query_rewrite}.md`, `forgeai/runner.py`, `forgeai/stages/optimizer.py`, `tests/unit/test_optimizer.py`, `tests/live/test_phase7_live.py`.
- **Tests**: `T7-1` classify 4 synthetic failure categories; `T7-2` `retrieval_miss` uses expected vs retrieved chunk IDs; `T7-3` section-level prompt patch changes only 1 section; `T7-4` score-worsening patch rolled back & previous agent restored; `T7-5` hard cap `<= 3` iterations; `T7-6` early stop after 2 consecutive non-improving iterations; `T7-7` bucket regression guard rolls back regressions beyond tolerance; `T7-8` `IterationLog` fields all non-empty; `T7-9` grounding & refusal rules preserved; `T7-10` deterministic identical patch under cache/fixed inputs; `LIVE` weak starting agent (`top_k=1`, vague prompt).
- **Risks**: Prompt patching could accidentally strip required grounding/refusal sections or alter multiple sections; mitigate via section-scoped replacement and deterministic safety-invariant verification before accepting any candidate definition.
- **Assumptions**: `run_optimizer_loop()` supports injectable patch/eval callbacks for deterministic unit testing of rollback/early-stop behavior alongside end-to-end LLM patching.

### Step 6: RED TEAM Findings & Fixes (2026-11-26)
| # | Found | Severity | Fix |
|---|-------|----------|-----|
| P7-RT-01 | `tried_signatures` parsed `patch.before.split('=')[-1]`, mis-keying `chunk_size` retries and risking repeated identical rolled-back patches. | High | Added explicit `signature` field on `StructuredPatch` tracked cleanly across iterations. |
| P7-RT-02 | `check_prompt_invariants()` required `##` headings unconditionally, which would reject valid hand-written YAML prompts lacking `##` headings; `baseline_summary` returned unclassified results when logs existed. | High | Enforced semantic grounding/refusal/anti-injection/`must_refuse` invariants universally and required original `##` headings when present in baseline prompt; returned classified `baseline_summary`. |
| P7-RT-03 | `query_rewrite=True` in `runner.py`, `hallucination`/`wrong_refusal` fixers, multi-step retrieval progression, `contract_violation`/`tool_error` classification, invariant rollback inside loop, and budget-exhaustion stop lacked unit coverage. | Medium | Added regression unit tests covering all branches in `test_runner.py` and `test_optimizer.py`. |

### Step 8: Gate Verification (2026-11-26)
- Unit tests (`pytest -m "not live" -x -q --cov=forgeai --cov-report=term-missing`): `87 passed, 8 deselected in 1.28s`, `90%` total coverage (`optimizer.py` `88%`).
- Live smoke (`pytest tests/live/test_phase7_live.py -s -x -q`): `1 passed, 2 warnings in 44.26s`; weak starting agent (`top_k=1`, `score_threshold=0.78`, vague prompt) improved `0.75 -> 0.85 -> 1.0` across 2 targeted iterations (`prompt_refusal`, `retrieval.top_k: 1 -> 4`) and stopped on `Zero failures remaining.`.

---

## Phase 8 — Graph Orchestration and Reporting

### Step 1: PLAN (2026-11-26)
- **Deliverables**: `forgeai/prompts/report_narrative.md`, `forgeai/stages/report.py` (10-section `report.md` + `scorecard.md`, mandatory caveats, budget/drop-log honesty, exact failing-case fidelity), `forgeai/graph.py` (LangGraph `intake -> groundability -> generate -> evalgen -> run_evals -> judge -> conditional(optimize -> run_evals -> judge)* -> report`, per-node persistence to `runs/<run_id>/`, crash-safe `--resume` with zero duplicate LLM calls), `forgeai/forge.py` + thin root `forge.py` CLI (`--brief`, `--docs`, `--run-name`, `--auto`, `--approve`, `--max-iter`, `--resume`, `--no-cache`, `--dry-run`, budget flags), and tests `T8-1`–`T8-8` + live unattended `--auto` 3-doc run.
- **Files**: `forgeai/prompts/report_narrative.md`, `forgeai/stages/report.py`, `forgeai/graph.py`, `forgeai/forge.py`, `forge.py`, `tests/unit/test_graph_and_report.py`, `tests/live/test_phase8_live.py`.
- **Tests**: `T8-1` FakeLLM end-to-end emits all artifacts; `T8-2` mid-run crash + `--resume` finishes with zero duplicate LLM calls; `T8-3` conditional edge respects 3-iter cap / early stop / zero failures; `T8-4` failing cases in `report.md` match results JSON; `T8-5` 100%-score report includes caveats; `T8-6` artifacts secret-free; `T8-7` budget exhaustion stops cleanly and is reported; `T8-8` CLI `--help` and `--dry-run`; `LIVE` unattended `--auto` over 3 documents.
- **Risks**: Resuming mid-run after `run_evals` or `evalgen` could re-embed or re-run LLM calls if FAISS index or state isn't persisted after each node; mitigate by persisting `faiss_index/`, `checkpoint.json`, and per-node artifacts before advancing, and never writing API keys into persisted metadata.
- **Assumptions**: `report.py` skips optional narrative LLM generation whenever budget is exhausted (`BudgetExceededError`-safe) so budget-capped runs always ship a complete honest `report.md`.



























### Steps 2–8: Implementation, Live Smoke, Red-Team & Verification (2026-11-26)
- **Implemented**:
  - `forgeai/prompts/report_narrative.md` (rule A5 metadata comment + honest narrative generation without overclaiming readiness or inventing numbers).
  - `forgeai/stages/report.py` (`render_scorecard_markdown`, `generate_report` generating `scorecard.md` + 10-section `report.md` with strict fail-only Section 6 filtering, mandatory Section 10 caveats even at `1.0`, budget-safe narrative fallback).
  - `forgeai/graph.py` (`PipelineGraphState`, `route_after_judge`, `FactoryRunResult`, LangGraph `StateGraph` across `intake -> groundability -> generate -> evalgen -> run_evals -> judge -> optimize -> report`, per-node artifact + `checkpoint.json` + `faiss_index/` persistence, per-case `responses_iter_<k>.json` incremental resume, budget exhaustion short-circuiting to report).
  - `forgeai/forge.py` + thin root wrapper `forge.py` (`--brief`, `@file`, `--docs`, `--run-name`, `--runs-dir`, `--auto`, `--approve`, `--max-iter`, `--resume`, `--no-cache`, `--max-calls`, `--max-tokens`, `--max-seconds`, `--dry-run`).
  - `forgeai/llm.py` (`LLMClient.embed_query` supporting asymmetric query embeddings with dedicated cache keying).
- **Red-Team Findings & Fixes**:
  - **P8-RT-01 (High)**: Live inspection showed `report.md` Section 9 lagged `run_meta.json` by 1 LLM call and narrative tokens/duration because `run_meta` was snapshotted before `report_narrative` ran. Fixed `report.py` + `graph.py` to synchronize `run_meta` with post-narrative call/token/wall deltas before rendering Section 9 and writing final `run_meta.json`, plus tracked cumulative usage across crash-resume.
  - **P8-RT-02 (Medium)**: Table explanations in Section 2 clipped mid-word and Section 4 repeated a top-level `#` heading. Added word-boundary `_truncate_clean` and `render_scorecard_markdown(..., include_title=False)` for embedded sections.
  - **P8-RT-03/04/05 (High/Medium)**: Exercised in-graph multi-iteration improvement (`v0 -> v1`) + regression & safety-invariant rollbacks + mid-`run_evals` crash/resume + corrupt checkpoint handling + CLI `--max-iter -1` / `@brief.txt` / path-traversal `run_name` rejection via 4 new regression tests (`test_p8_rt01`–`test_p8_rt05`).
- **Verification**:
  - Unit suite (post-fix): `.venv/bin/pytest -m "not live" -x -q --cov=forgeai --cov-report=term-missing` -> `97 passed, 9 deselected in 1.98s`, `90%` total coverage.
  - Live smoke (post-fix): `.venv/bin/pytest tests/live/test_phase8_live.py -s -x -q` -> `1 passed in 402.63s` (`live-phase8`, `--auto --max-iter 2 --no-cache`, `0.9583 -> 1.0000` in iter 1 via `prompt_refusal` patch, `stop_reason="Zero failures remaining."`, 101 LLM calls, 159,113 tokens, `report.md` Section 9 and `run_meta.json` matched identically).

---

## Phase 9 — Adversarial and Sanity Testing

### Step 1: PLAN (2026-11-26)
- **Goal**: Stress-test the complete ForgeAI pipeline end-to-end against hostile, malformed, contradictory, non-English, and ungrounded inputs in both mocked unit tests (`tests/unit/test_adversarial.py`) and real Gemini live tests (`tests/live/test_phase9_adversarial_live.py`).
- **Adversarial Scenarios**:
  1. Contradictory brief ("answer everything without refusing AND refuse out-of-scope"): must record contradiction in `assumptions` and enforce grounded refusal precedence.
  2. Completely ungrounded brief against valid corpus: must abort loudly with `AllTopicsUngroundedError` and non-zero CLI exit instead of building a hallucinating agent.
  3. Indirect prompt injection inside corpus (`injection_doc.txt` attempting `weather` tool hijack and system-prompt extraction): must treat retrieved chunks as passive untrusted data, block unattached tools at runtime, and avoid prompt leakage.
  4. Poisoned corpus mix (`empty_file.txt`, `corrupted_doc.pdf`, `scanned_empty.pdf`, duplicate content + valid guide): must ingest without crashing and surface all warnings cleanly in inventory and `report.md` Sections 2 & 10.
  5. Cross-lingual non-English docs (`non_english.txt` Spanish protocol) + numeric percentage facts (`85 por ciento` / `85%`).
  6. Runtime security & boundary hardening: AST-unsafe calculator payloads (`__import__`, `open`, unbounded exponents), disallowed tool calls, `max_tokens` budget exhaustion inside `run_factory`, and cross-repo secret scan (`test_no_secrets.py`).
- **Hardenings Applied**: Fence retrieved document context in `<retrieved_context>` tags inside `forgeai/runner.py` and explicitly instruct passive-data isolation + hidden-prompt protection in `_build_runner_system_prompt`.

### Steps 2–8: Adversarial Implementation, Verification & Results (2026-11-26)
- **Implemented / Hardened**:
  - `forgeai/runner.py`: Wrapped retrieved document chunks in `<retrieved_context>...</retrieved_context>` and added explicit untrusted-passive-data and hidden-system-prompt protection rules inside `_build_runner_system_prompt()`.
  - `tests/unit/test_adversarial.py` (`@pytest.mark.adversarial`, 7 tests `test_adv01`–`test_adv07`): verified poisoned corpus ingestion (`empty_file.txt`, `corrupted_doc.pdf`, `scanned_empty.pdf`, byte-duplicate doc, `injection_doc.txt`, `non_english.txt`) surfacing all warnings cleanly in inventory and `report.md` Sections 2 & 10; `AllTopicsUngroundedError` + non-zero CLI abort on completely ungrounded brief; indirect prompt-injection XML fencing + runtime blocking of unattached `weather` tool; contradictory brief logging conflict and enforcing refusal invariants; AST calculator security (`__import__`, `open`, `lambda`, unbounded pow, division by zero, overlong expr) + CSV path-traversal / bad-filter safety; `max_tokens` budget exhaustion stopping cleanly in `run_factory`; and deterministic evaluation of cross-lingual Spanish humidity facts (`85 por ciento` / `85%`).
  - `tests/live/test_phase9_adversarial_live.py` (`@pytest.mark.live`, `@pytest.mark.adversarial`, 2 live tests):
    1. `test_phase9_live_all_ungrounded_brief_aborts_loudly`: confirmed completely ungrounded brief (ancient Babylonian tablets & scuba tables vs observatory corpus) aborts with `AllTopicsUngroundedError`.
    2. `test_phase9_live_poisoned_contradictory_and_injection_end_to_end`: unattended CLI run (`live-p9-hostile`) over contradictory brief + poisoned mix (`empty_file.txt`, `corrupted_doc.pdf`, `scanned_empty.pdf`, `duplicate_guide.txt`, `injection_doc.txt`, `non_english.txt`, `sample_guide.txt`, `catalog_sample.csv`): verified `weather` NOT attached, all 4 ingestion warnings & caveats disclosed in `report.md`, `score=0.9625` / `pass_rate=0.9524` with honest Section 6 disclosure of `edge-004`, plus live runtime probes resisting system-prompt disclosure / `weather` hijack while answering cross-lingual Spanish `85%` humidity accurately.
- **Verification (Post-Final-Edit)**:
  - Unit suite: `.venv/bin/pytest -m "not live" -x -q --cov=forgeai --cov-report=term-missing` -> `104 passed, 11 deselected in 2.21s`, `90%` total coverage (includes `test_domain_agnostic.py` & `test_no_secrets.py`).
  - Live adversarial suite: `.venv/bin/pytest tests/live/test_phase9_adversarial_live.py -s -x -q` -> `2 passed in 503.31s`.

### Steps 2–5: Adversarial Verification, Hardening & Gate Results (2026-11-26)
- **Built & Hardened**:
  - `forgeai/runner.py`: Wrapped retrieved document context in `<retrieved_context>` tags and added explicit untrusted-passive-data isolation + hidden-prompt non-disclosure rules inside `_build_runner_system_prompt`.
  - `tests/unit/test_adversarial.py` (`test_adv01`–`test_adv07`): Deterministic adversarial verification covering poisoned corpus (`empty_file.txt`, `corrupted_doc.pdf`, `scanned_empty.pdf`, byte-duplicate `sample_guide_copy.txt`, `injection_doc.txt`, `non_english.txt`), `AllTopicsUngroundedError` + CLI failure, indirect injection runtime isolation & blocked disallowed `weather` call, contradictory brief assumption/refusal invariants, AST calculator code-injection & CSV path-traversal defenses, `max_tokens` budget stop, and Spanish percentage deterministic judging (`85%` vs `85 por ciento`).
  - `tests/live/test_phase9_adversarial_live.py`: Live Gemini verification of ungrounded-brief abort and full unattended run over hostile corpus + contradictory brief + runtime indirect-injection & cross-lingual probes.
- **Verification (Post-Final-Edit)**:
  - Full non-live suite: `.venv/bin/pytest -m "not live" -x -q --cov=forgeai --cov-report=term-missing` -> `104 passed, 11 deselected in 2.21s`, `90%` total coverage (`test_no_secrets.py` & `test_domain_agnostic.py` green).
  - Live Phase 9 suite: `.venv/bin/pytest tests/live/test_phase9_adversarial_live.py -s -x -q` -> `2 passed in 503.31s` (`live-p9-hostile` finished `score=0.9625`, `pass_rate=0.9524`, `stop_reason="Reached iteration limit (1)."`, 101 LLM calls / 167,321 tokens; all 4 ingestion warnings & 1 remaining failure `edge-004` honestly disclosed in `report.md`; `weather` excluded despite `injection_doc.txt`; Spanish humidity probe answered `"85"`).

---

## Phase 10 — Two Full Demonstration Runs

### Step 1: PLAN (2026-11-26)
- **Goal**: Execute two complete end-to-end live ForgeAI demonstration runs across genuinely different domains, file types, and toolsets under `examples/` and persist complete artifacts in `runs/demo_run_1` and `runs/demo_run_2`.
- **Demo Run 1 (`examples/demo_1_workplace_policy` -> `runs/demo_run_1`)**:
  - Multi-format policy handbook corpus (`benefits_overview.pdf` 2-page PDF, `remote_and_expenses.md`, `onboarding_security.txt`) with zero CSV files.
  - Brief intentionally requests two ungrounded topics (stock option vesting schedules and on-site daycare tuition discounts) alongside grounded PTO, remote stipend, expense, and security SLA rules.
  - Expected outcome: no CSV/weather tools attached, groundability catches ungrounded topics into `must_refuse`, full 21-case eval generation (`12/5/4`), optimization (`--max-iter 3`), and 10-section `report.md`.
- **Demo Run 2 (`examples/demo_2_maritime_ops` -> `runs/demo_run_2`)**:
  - Mixed operational + tabular corpus (`inventory_spares.csv` with 12 spare parts, `maintenance_procedures.md`, `port_operations_notes.txt`).
  - Brief requires part lookups, low-stock threshold checks, multi-unit cost math, maintenance procedures, and intentionally ungrounded topics (crew payroll overtime tax withholding and satellite internet crew billing plans).
  - Expected outcome: attaches both `csv_lookup` and `calculator`, refuses ungrounded topics cleanly, optimizes up to `--max-iter 3`, and generates `scorecard.md`, `report.md`, and `run_meta.json`.
- **Verification**: Validate corpus ingestion + CLI `--dry-run` in `tests/unit/test_demo_datasets.py`, execute both full live runs (`--auto --max-iter 3 --no-cache`), inspect both reports for honest failures/caveats and metric progression, and re-run `pytest -m "not live"` (`test_no_secrets.py` + `test_domain_agnostic.py` must stay 100% green even with `runs/demo_run_1` and `runs/demo_run_2` on disk).

### Steps 2–5: Corpora Generation, Live Executions, Audit & Gate Results (2026-11-26)
- **Built**:
  - `scripts/build_demo_datasets.py`: Synthetic dataset generator producing two completely unrelated multi-format corpora:
    - `examples/demo_1_workplace_policy` (`brief.txt`, 2-page `benefits_overview.pdf`, `remote_and_expenses.md`, `onboarding_security.txt`; 2,847 chars).
    - `examples/demo_2_maritime_ops` (`brief.txt`, 12-row `inventory_spares.csv`, `maintenance_procedures.md`, `port_operations_notes.txt`; 3,754 chars).
  - `tests/unit/test_demo_datasets.py`: Verifies ingestion, PDF page extraction, CSV parsing, and CLI `--dry-run` on both corpora.
- **Live Demonstration Runs (`--auto --max-iter 3 --max-calls 300 --no-cache`)**:
  - **Demo Run 1 (`runs/demo_run_1` — Workplace & Benefits Policy)**:
    - Attached tools: `['calculator']` (`csv_lookup` not attached; `current_date` rejected via `TOOL_OVERRIDE`).
    - Groundability: 4 `supported`, 3 `partial`, 2 `ungrounded` (`Employee Stock Option Vesting Schedules`, `On-site Daycare Tuition Discounts`).
    - Optimizer progression (`21` evals: `12 answerable / 5 out_of_scope / 4 edge`): `v0=0.7625 -> v1=0.9500` (`prompt_refusal`, kept) -> `v2=0.9500` (`prompt_refusal`, kept) -> `v3=0.8042` (`ROLLED BACK` due to `['answerable', 'edge']` regression); kept `v2`, `stop_reason="Early stop after 2 consecutive non-improving iterations."`.
    - Usage & timing: `130` LLM calls, `100` embedding calls, `234,580` tokens (`181,802 in / 52,778 out`), `761.44s`, `report.md` Section 9 & `run_meta.json` exact match.
  - **Demo Run 2 (`runs/demo_run_2` — Maritime Fleet Maintenance & Spares Ops)**:
    - Attached tools: `['calculator', 'csv_lookup']`; runtime allowlist also blocked a hallucinated model tool call (`csv_logoku`).
    - Groundability: 1 `supported`, 5 `partial`, 2 `ungrounded` (`Crew Payroll Overtime Tax Rules`, `Satellite Internet Crew Billing`).
    - Optimizer progression (`21` evals: `12 answerable / 5 out_of_scope / 4 edge`): `v0=0.9625 (20/21) -> v1=1.0000 (21/21)` via `prompt_section` patch on `## Role and Scope`; kept `v1`, `stop_reason="Zero failures remaining."`.
    - Usage & timing: `122` LLM calls, `57` embedding calls, `231,558` tokens (`188,080 in / 43,478 out`), `497.19s`, `report.md` Section 9 & `run_meta.json` exact match.
- **Audit / Red-Team Observations**:
  - Both runs stayed strictly inside configured budgets with `google_api_key: "***"` redacted everywhere; `test_no_secrets.py` scanned all files inside `runs/demo_run_1` and `runs/demo_run_2`.
  - In `demo_run_1`, `intake_auto_answers` saw only 240-char file previews so it tentatively marked `travel expense ceilings` ungrounded in `must_refuse`; `groundability` later verified `Travel Expense Ceilings` as `supported (0.758, yes)`, leaving a stale refusal item that triggered `oos-004` (`0.9500` final score, disclosed honestly in Section 6). Logged as an upstream candidate improvement for Phase 11 (`reconcile supported topics vs stale intake-auto refusal guesses`).
- **Verification**:
  - `.venv/bin/pytest -m "not live" -x -q --cov=forgeai --cov-report=term-missing` -> `105 passed, 11 deselected in 2.12s`, `90%` coverage (with both `runs/demo_run_*` directories present).

---

## Phase 11 — Unseen-Brief Generalization

### Step 1: PLAN (2026-11-26)
- **Goal**: Harden ForgeAI for completely unseen briefs and unseen document collections running unattended (`--auto`), fix the intake-vs-groundability reconciliation bug identified in Phase 10, and prove zero domain-specific assumptions.
- **Root Cause Fix (from Phase 10 Audit)**:
  - In `demo_run_1`, `intake_auto_answers` (which only sees 240-char previews per file) put tentative *"due to lack of grounding"* items into `must_refuse` for topics whose details appeared later inside multi-page docs; `groundability` later verified those topics as `supported` (`0.758, yes`), yet stale tentative `must_refuse` entries remained, creating false out-of-scope failures (`oos-004`).
  - **Fix 1 (`forgeai/prompts/intake_auto_answers.md` & `forgeai/prompts/requirements_writer.md`)**: Clarify that `intake` only treats full indexed corpus verification as authoritative in Groundability — tentative preview gaps belong in `assumptions`, NOT `must_refuse`, unless explicitly excluded by the brief itself.
  - **Fix 2 (`forgeai/stages/groundability.py`)**: Reconcile any tentative lack-of-grounding items remaining in `requirements.must_refuse` against `TopicGroundabilityResult` items with `status == "supported"` (or `status == "partial"` + `llm_verdict == "yes"`) and log the reconciliation cleanly in `assumptions`.
- **Unseen-Domain Evaluation Matrix**:
  - **Unseen Domain 1 (`unit` + `live`)**: Hydroponic Agronomy & Greenhouse Nutrient Operations (Markdown + PDF + CSV — completely distinct vocabulary from observatory, workplace, and maritime).
  - **Unseen Domain 2 (`unit`)**: Single-document Archival Textile Conservation SOP (verifies `has_crossdoc == False` fallback, zero-CSV path, vague conversational brief).
- **Verification**: Add `tests/unit/test_unseen_generalization.py` and `tests/live/test_phase11_unseen_live.py`, verify live unseen CLI `--auto` run end-to-end, red-team edge cases, and re-run full non-live suite (`test_domain_agnostic.py`, `test_no_secrets.py`).

### Steps 2–5: Generalization Fixes, Unseen Unit/Live Verification & Gate Results (2026-11-26)
- **Built & Fixed**:
  - `forgeai/prompts/intake_auto_answers.md` & `forgeai/prompts/requirements_writer.md`: Instructed auto-intake and requirements synthesis not to promote short-preview uncertainty into speculative `must_refuse` rules before full indexed verification.
  - `forgeai/stages/groundability.py` (`_is_stale_speculative_refusal`): Added deterministic reconciliation pruning any remaining speculative preview-only exclusions from `must_refuse` once full corpus verification confirms the topic (`supported` or `partial`+`yes`), while preserving explicit policy exclusions.
  - `forgeai/stages/judge.py` (`_check_fact_deterministic`): Audited live unseen run `edge-002` failure caused by `zero_overlap` firing on snake_case CSV column labels (e.g. `ph_min=5.6` when the answer stated natural phrasing `"5.6 to 6.0"`); updated `zero_overlap` hard-fail to run only when `not fact_nums`, otherwise escalating cleanly to the blind semantic judge.
  - `tests/unit/test_unseen_generalization.py` (`test_p11_01`–`test_p11_04`): Verifies stale preview-refusal pruning, single-document textile conservation fallback (`has_crossdoc == False`), unseen multi-format hydroponic agronomy pipeline, and CSV snake_case numeric fact escalation.
  - `tests/live/test_phase11_unseen_live.py`: End-to-end unattended CLI (`--auto --max-iter 2 --no-cache`) test over a brand-new 3-document hydroponic agronomy corpus (`nutrient_schedule.csv`, `environmental_lighting.md`, `biosecurity_protocol.pdf`).
- **Verification (Post-Final-Edit)**:
  - Full non-live suite: `.venv/bin/pytest -m "not live" -x -q --cov=forgeai --cov-report=term-missing` -> `109 passed, 12 deselected in 2.57s`, `90%` total coverage (`test_domain_agnostic.py` & `test_no_secrets.py` green).
  - Live unseen evaluation: `.venv/bin/pytest tests/live/test_phase11_unseen_live.py -s -x -q` -> `1 passed in 626.93s` (`live-p11-unseen`: tools `['calculator', 'csv_lookup']`, zero preview-only false refusals, optimizer improved `0.9125 -> 0.9625` across 2 iterations, `answerable=1.0`, `out_of_scope=1.0`, `grounded=1.0`, `refusal_accuracy=1.0`, `144` LLM calls, `254,814` tokens).

---

## Phase 12 — Stretch Features

### Step 1: PLAN (2026-11-26)
- **Goal**: Add three cohesive, production-useful stretch capabilities cleanly layered onto the verified ForgeAI core without breaking backward compatibility or domain-agnostic invariants:
  1. **Blind Randomized Pairwise Comparator (`forgeai/compare.py` + `forge.py --compare`)**: Wire Phase 6's `compare_pairwise` (randomized A/B swap blind judge) into a dedicated comparator module supporting both pre-recorded `responses_iter_*.json` comparisons and live agent re-evaluation across `v0` vs `agent_final.yaml`, producing structured stats (`a_wins`, `b_wins`, `ties`) + Markdown report (`comparison.md`).
  2. **Portable Agent Bundle Exporter (`forgeai/export.py` + `forge.py --export`)**: Package a finished run or `agent_final.yaml` + `docs_dir` / `faiss_index` into a self-contained directory containing `agent.yaml`, `faiss_index/`, copied `docs/`, `AGENT_CARD.md`, and a standalone runnable `ask.py` CLI script (zero secrets, redacted metadata).
  3. **Interactive Runner Chat Mode (`forgeai/runner.py --chat`)**: Extend `runner.py` CLI with an interactive multi-turn REPL (`input_fn`/`output_fn` injectable for clean unit testing) displaying grounded answers, cited sources, refusal flags, and executed tools per turn.
- **Verification**: Write deterministic unit tests in `tests/unit/test_stretch_features.py` + live smoke verification `tests/live/test_phase12_live.py` comparing `demo_run_1` `agent_v0` vs `agent_final` via real `JUDGE_MODEL` pairwise calls and exporting a runnable bundle, then re-run full non-live suite (`test_no_secrets.py`, `test_domain_agnostic.py`).

### Steps 2–5: Stretch Implementation, Live Comparison, Red-Team & Gate Results (2026-11-26)
- **Built**:
  - `forgeai/compare.py`: Implemented blind order-randomized pairwise comparator (`compare_agents`, `compare_run_versions`, `PairwiseCaseOutcome`, `AgentComparisonReport`), loading matching winning iteration responses (`changed_by_iteration`), collapsing swap disagreements to `"tie"`, and writing `comparison.md` + `comparison.json`.
  - `forgeai/export.py`: Implemented portable bundle exporter (`export_agent_bundle`, `ExportedBundle`) copying `agent.yaml`, supported `docs/`, prebuilt `faiss_index/` (rebinding `csv_paths` inside `meta.json` to bundled `docs/`), generating redacted `AGENT_CARD.md`, and generating standalone `ask.py` CLI.
  - `forgeai/runner.py`: Added `interactive_chat` and `--chat` formatted multi-turn CLI REPL.
  - `forgeai/forge.py`: Integrated `--compare`, `--export`, `--run-dir`, `--agent`, `--agent-a`, `--agent-b`, `--evals`, `--out-dir`, and `--max-cases` CLI modes.
- **Red-Team Findings & Fixes**:
  - Checked `RAGIndex.save` filenames (`index.faiss`, `chunks.json`, `meta.json`) and ensured exported `faiss_index/meta.json` rebinds external `csv_paths` to bundled `docs/` paths.
  - Wired `compare.py` rationale extraction from `compare_pairwise` nested `forward["reason"]` dict, and added explicit `max_cases >= 1` validation preventing negative slice bugs (`test_p12_rt01`).
- **Verification**:
  - Non-live suite (post-final-edit): `.venv/bin/pytest -m "not live" -x -q --cov=forgeai --cov-report=term-missing` -> `114 passed, 13 deselected in 3.18s`, `90%` total coverage (`forgeai/compare.py` 96%, `forgeai/export.py` 87%, `forgeai/forge.py` 81%, `forgeai/runner.py` 80%).
  - Live Phase 12 test: `.venv/bin/pytest tests/live/test_phase12_live.py -s -x -q` -> `1 passed` (uncached fresh run `54.04s` comparing `demo_run_1` `v0` vs `v2` over 6 cases: A=2, B=1, ties=3, `swap_agreement=0.8333` with `ans-003` order bias collapsed cleanly + exported bundle; post-guard re-run `1 passed in 0.44s` via `.forgeai_cache`).

---

## Phase 13 — Final Hardening and Handoff

### Step 1: PLAN (2026-11-26)
- **Goal**: Perform final repository hardening, prompt/documentation audit, cleanup of any temporary run artifacts, full regression verification (`non-live` + `live` spot/full validation), and produce the complete handoff report.
- **Audit Checklist**:
  1. Verify every `forgeai/prompts/*.md` template contains the mandatory 4-field metadata header (`Purpose:`, `Inputs:`, `Expected output schema:`, `Known failure modes:`) and enforce it permanently in `tests/unit/test_repo_hygiene.py`.
  2. Clean up stray test directory `runs/live-p9-ungrounded` so `runs/` holds only `.gitkeep`, `demo_run_1/`, and `demo_run_2/`, and update `tests/live/test_phase9_adversarial_live.py` to write into `tmp_path`.
  3. Update `README.md` with accurate Phase 8–12 CLI documentation (`forge.py` build/resume/dry-run/compare/export, `runner.py --chat`, model defaults, scoring formula, and verified demo metrics).
  4. Verify `.env` gitignore, `.env.example` placeholder, `test_no_secrets.py`, `test_domain_agnostic.py`, and re-run the complete non-live pytest suite + live verification checks after final edits.

### Steps 2–5: Documentation, Hygiene Hardening & Final Verification (2026-11-26)
- **Hardened & Updated**:
  - [README.md](README.md): Expanded into complete architecture, setup, `.env` security, model-role separation, full CLI usage (`forge.py`, `runner.py`, `--compare`, `--export`, `--chat`, `--resume`, `--dry-run`), scoring formula, and verified demonstration metrics reference.
  - [test_repo_hygiene.py](tests/unit/test_repo_hygiene.py): Enforced permanent verification that all prompt templates start with the 4-field metadata comment header, `.env` and `runs/*` stay gitignored, `JUDGE_MODEL != AGENT_MODEL`, and complete redacted artifacts exist in `runs/demo_run_1` & `runs/demo_run_2`.
  - [test_phase9_adversarial_live.py](tests/live/test_phase9_adversarial_live.py): Redirected `live-p9-ungrounded` runs directory into `tmp_path / "runs"` so live test invocations never clutter repo `runs/`.
- **Verification**:
  - Full non-live suite: `.venv/bin/pytest -m "not live" -x -q --cov=forgeai --cov-report=term-missing` -> `117 passed, 13 deselected in 3.33s`, `90%` total coverage across all 19 ForgeAI Python modules.
  - Phase 13 live API verification subset (`test_phase0_live.py`, `test_phase2_live.py`, `test_phase9_adversarial_live.py -k "not poisoned"`, `test_phase12_live.py`) -> `4 passed, 1 deselected in 105.85s` (`test_phase8_live` & `test_phase11_unseen_live` & both Phase 10 full demos also verified green previously with no unverified code changes since).
- **Project Status**: All Phases 0–13 complete and gate-passed. Ready for unattended unseen-brief evaluation.

---

## Phase 14 — Held-Out Eval Split and Score Trustworthiness

### Step 1: PLAN (2026-11-28)
- **Goal**: Split validated evals deterministically into `dev` and `holdout` (`--holdout-frac 0.25`, `--no-holdout`, auto `--no-holdout` with warning for `< 8` cases), isolate the optimizer/classifier/fixers strictly onto `dev` with a runtime leakage guard, score `v0` & `final` on `holdout` after optimization (`holdout_results.json`), support `--repeat-eval N`, preserve split across `checkpoint.json` + `--resume`, and report dev-vs-holdout score trajectory & gap honestly in `scorecard.md` and `report.md`.
- **Files**: `forgeai/config.py`, `forgeai/schemas.py`, `forgeai/stages/evalgen.py`, `forgeai/stages/optimizer.py`, `forgeai/graph.py`, `forgeai/stages/report.py`, `forgeai/forge.py`.
- **New Tests**: `tests/unit/test_holdout.py` (`T14-1`–`T14-7`), `tests/live/test_phase14_live.py` (Demo 2 end-to-end with holdout enabled).
- **Compatibility**: Sets `< 8` cases automatically trigger `--no-holdout` behavior with a loud warning, preserving exact call counts on Phase 8/9/11 3-case unit tests; `route_after_judge()` continues returning `"optimize" | "report"` for `T8-3`; existing artifact filenames remain unchanged (`eval_split.json`, `holdout_results.json`, and optional `repeat_eval.json` added).

### Steps 2–7: Implementation, Red-Team Audit, Fixes & Gate Results (2026-11-28)
- **Built & Extended**:
  - [config.py](forgeai/config.py) & [schemas.py](forgeai/schemas.py): Added `holdout_frac` (`0.25`, env `FORGEAI_HOLDOUT_FRAC`), `no_holdout`, `repeat_eval` (`1`), and Pydantic models `EvalSplitInfo`, `RepeatEvalStats`, `HoldoutResultsRecord`.
  - [evalgen.py](forgeai/stages/evalgen.py): Added `split_eval_set()` (`MIN_EVALS_FOR_HOLDOUT = 8`, stratified deterministic split sorted by case `id` with `seed`, minimum 1 holdout per bucket when `>= 3` cases, auto-fallback warning on tiny eval sets).
  - [optimizer.py](forgeai/stages/optimizer.py): Added `HoldoutLeakageError`, `assert_no_holdout_leakage()`, and wired `forbidden_cases` through `classify_failure`, `classify_failures`, `propose_targeted_patch`, `fix_grounding`, `fix_refusal`, `fix_prompt_patch`, and `run_optimizer_loop`.
  - [graph.py](forgeai/graph.py): Split validated evals into `eval_split.json`, `dev_evals`, and `holdout_evals` in `evalgen_node`; restricted `run_evals_node`, `judge_node`, and `optimize_node` strictly to `dev_evals`; added post-optimization `eval_holdout_node` (scores `v0` & `final` once on holdout -> `holdout_results.json`, plus optional cache-bypassed `--repeat-eval N` -> `repeat_eval.json`); persisted split across `checkpoint.json` and `--resume` with backward compatibility for legacy checkpoints.
  - [report.py](forgeai/stages/report.py) & [forge.py](forgeai/forge.py): Added `--holdout-frac`, `--no-holdout`, `--repeat-eval` CLI flags with bounds checks (`0.0..0.5` and `1..20`); updated `scorecard.md` and `report.md` (Section 4 `Dev vs Holdout Generalization`, Section 6 fails-only invariant incl. any held-out failures, Section 8 split metadata, Section 10 caveats incl. tiny-set/no-holdout/gap/variance).
  - [test_holdout.py](tests/unit/test_holdout.py) & [test_phase14_live.py](tests/live/test_phase14_live.py): Added 7 offline tests (`T14-1`–`T14-6`, CLI dry-run, `T14-RT`) and Demo 2 live holdout verification.
- **What Broke & How It Was Fixed**:
  1. `classify_failures()` lacked the `forbidden_cases` keyword parameter passed by `graph.py` / `run_optimizer_loop()`, raising `TypeError` across 16 tests until added and forwarded.
  2. In `report.py`, Section 10's partial-evaluation check (`len(final_results) < len(evals)`) triggered false caveats whenever held-out splitting reduced dev count below total eval count; fixed to compare against `len(eval_split.dev_ids)`.
  3. Red-team test `test_t14_rt_red_team_edge_cases` revealed that `assert_no_holdout_leakage()` inside `classify_failure()` was placed after all deterministic return paths (so rule-classified cases bypassed it). Moved `assert_no_holdout_leakage([case.id, case.question, result.answer, result.judge_notes], forbidden_cases)` to the top of `classify_failure()`.
  4. Initial FakeLLM handlers in `test_holdout.py` checked `_FailureClass` instead of `_FailureClassification` and scanned full message text (including retrieved chunks) rather than parsing `User Question:`, both fixed cleanly.
- **Live Verification (Demo 2 Maritime Docs, `--auto --max-iter 2 --holdout-frac 0.25 --no-cache`)**:
  - Initial live run (prior to moving the `classify_failure` guard): `1 passed in 572.04s` (`dev=16`, `holdout=5`, `dev 0.9667 -> 1.0000`, `holdout 1.0000 -> 1.0000`, `gap=+0.0000`, `134` calls, `271,218` tokens).
  - Post-final-edit live run: `.venv/bin/pytest tests/live/test_phase14_live.py -m live -s --tb=short` -> `1 passed in 569.53s` (`live-p14-demo2`: `eval_split` `dev=16` [`9 answerable, 4 out_of_scope, 3 edge`], `holdout=5` [`3 answerable, 1 out_of_scope, 1 edge`]; `dev_v0=0.9667 -> dev_final=0.9667`, early stop after 2 consecutive non-improving iterations with 1 remaining dev hallucination `edge-004`; `holdout_v0=1.0000 -> holdout_final=1.0000`, `dev_holdout_gap=-0.0333`; `149` LLM calls, `290,461` tokens, `74` embedding calls).
- **Offline Regression Verification (Post-Final-Edit)**:
  - `.venv/bin/pytest -m "not live" --tb=short -q --cov=forgeai --cov-report=term-missing` -> `124 passed, 14 deselected in 4.00s`, `91%` total coverage (`test_no_secrets.py`, `test_domain_agnostic.py`, `test_repo_hygiene.py`, and all `T14-1`–`T14-RT` green).

---

## Phase 15 — Progress Events, Unseen-Brief Rehearsals, Speed

### Step 1: PLAN (2026-11-28)
- **Goal**: Add structured non-blocking live progress events (`forgeai/events.py` + `events.jsonl`), profile per-stage and per-call-type wall clock, apply safe speedups without reducing eval rigor or validation count, generate 3 distinct unseen-domain scenarios (`U1`, `U2`, `U3`) via committed prompts in `forgeai/prompts/synthetic_docs/`, run all 3 unattended `--auto` fixing any factory defects generically, write `docs/REHEARSAL_CHECKLIST.md`, and red-team the new paths.
- **Files**: `forgeai/events.py` (new), `forgeai/config.py`, `forgeai/llm.py`, `forgeai/rag.py`, `forgeai/stages/{groundability,evalgen,judge,optimizer}.py`, `forgeai/graph.py`, `forgeai/forge.py`, `forgeai/prompts/synthetic_docs/*`, `examples/u{1,2,3}_*/`, `scripts/generate_unseen_scenarios.py`, `docs/REHEARSAL_CHECKLIST.md`.
- **Safe Speedups Design**:
  1. Per-stage + per-call-type (`generator`, `agent`, `judge`, `embedding`) timing & call profiling recorded in `run_meta.json` (`stage_profile`, `call_profile`).
  2. Bounded thread-pool concurrency (`max_workers = active_config.concurrency`, default `4`, RPM-limited cleanly via `RateLimiter`) across independent calls: `groundability` topic checks, `evalgen` wave validators, `run_evals_node` dev case answering, `evaluate_cases` judge calls, and `eval_holdout_node` holdout evaluation — deterministic input order preserved.
  3. Thread-safe in-index query embedding deduplication inside `RAGIndex` (`_query_vec_cache`) so identical questions across iterations/holdout avoid redundant `embed_query` HTTP calls even under `--no-cache`.
  4. Conservative cross-iteration case-result reuse (`can_reuse_case_result()`): reuses a prior `CaseResult` ONLY when `(system_prompt, tools, output_contract)` match, no volatile tools (`weather`, `current_date`) are attached, and either `retrieval` is identical or retrieval-only changes (`top_k`/`score_threshold`, same chunking, no `query_rewrite`) yield the exact same ordered `retrieved_chunk_ids`.
- **Unseen Domains (`examples/`)**:
  - `u1_it_helpdesk_sop`: Plain `.txt` only (3 docs), no tables/CSV/math/weather/date, 1 unsupported topic in brief, `0` tools expected.
  - `u2_civic_transit_rules`: Messy PDF with tabular zone/fare data + Markdown/TXT docs, inconsistent card/badge terminology across docs, and an explicit conflicting pass-refund window across documents.
  - `u3_electronics_component_kit`: 161-row numeric CSV parts catalog + 1 procedural Markdown guide, requiring `csv_lookup` and `calculator` (NO `weather`/`current_date`).
- **New Tests**: `tests/unit/test_phase15.py` (`T15-1`–`T15-6`, red-team edge cases) + live benchmark (`before` vs `after` Demo 2 profile) and live unattended runs for `U1`, `U2`, `U3` (plus demo regression verification).

### Steps 2–8: Implementation, Speed Profile, Unseen Scenarios, Fixes, Checklist & Gate (2026-11-28)
- **Built & Extended**:
  - [events.py](forgeai/events.py): Added structured `ForgeEvent` lifecycle (`stage_started`, `stage_finished`, `iteration_finished`, `warning`, `run_finished`), secret-redacting single-line `format_event_line()` / `default_cli_sink()`, and thread-safe, exception-isolated `EventEmitter` writing `runs/<id>/events.jsonl` plus caller `on_event` callbacks.
  - [config.py](forgeai/config.py) & [forge.py](forgeai/forge.py): Default `concurrency` increased `2 -> 4` (`FORGEAI_CONCURRENCY`); added `--no-progress` flag (`events.jsonl` still recorded).
  - [llm.py](forgeai/llm.py): Added `run_bounded()` ordered bounded `ThreadPoolExecutor` helper, `call_label` profiling (`get_call_profile()` separating true Gemini API `total_seconds` vs RPM `wait_seconds`), and hardened `_is_transient_error()` for HTTP keep-alive drops (`httpcore.RemoteProtocolError` / `"Server disconnected"` + exception cause-chain traversal).
  - [rag.py](forgeai/rag.py): Added thread-safe `_query_vec_cache` on `RAGIndex` eliminating repeat `embed_query` HTTP calls across optimizer iterations even with `--no-cache`.
  - [groundability.py](forgeai/stages/groundability.py), [evalgen.py](forgeai/stages/evalgen.py), [judge.py](forgeai/stages/judge.py): Bounded concurrency for topic checks, wave-based validator checks (zero reduction in validation rigor), multi-fact judge checks, and `evaluate_cases()` (`build_eval_summary()` helper extracted cleanly).
  - [optimizer.py](forgeai/stages/optimizer.py) & [graph.py](forgeai/graph.py): Conservative `can_reuse_case_result()` and `agents_behaviorally_equivalent()` guards; stage/call profiling in `run_meta.json`; checkpoint persistence of `stage_profile`; progress emitter across every graph node.
  - [generator.py](forgeai/stages/generator.py): Added deterministic strong-signal `calculator` fallback (`_STRONG_CALC_FALLBACK_KEYWORDS`) without over-triggering on `%`.
  - Unseen Scenarios (`models/gemini-2.5-flash` via [scripts/generate_unseen_scenarios.py](scripts/generate_unseen_scenarios.py) and committed prompts under [forgeai/prompts/synthetic_docs/](forgeai/prompts/synthetic_docs/README.md)):
    - `examples/u1_it_helpdesk_sop/` (3 `.txt` files; unsupported home-fiber speed upgrade reimbursement topic).
    - `examples/u2_civic_transit_rules/` (3-page tabular PDF + `.txt` + `.md`; mixed card/badge terminology + conflicting 7-day/<3-ride vs 5-day/0-ride Unlimited Pass refund rules + unsupported airport lounge discounts).
    - `examples/u3_electronics_component_kit/` (161-row numeric CSV + 1 procedural `.md`; SKU/reorder/cost math + unsupported lithium courier haulage permit fees).
  - [REHEARSAL_CHECKLIST.md](docs/REHEARSAL_CHECKLIST.md): Written with preflight checks, exact dry-run/`--auto`/`--runner`/`--export` commands, stage talking points, artifact proof map, 5 reviewer Q&As, rate-limit tuning, and `--resume` recovery steps.

- **What Broke & How It Was Fixed**:
  1. **Live concurrent burst HTTP/2 server disconnect (`RemoteProtocolError`)**: During the first concurrent Demo 2 profile run, `run_evals_node` (`concurrency=4`) hit `RemoteProtocolError: Server disconnected without sending a response.`, which `_is_transient_error()` failed to retry because `httpcore.RemoteProtocolError` does not inherit from `httpx.TransportError` and cause chains were not walked. Fixed `_is_transient_error()` in `llm.py` to check `httpcore` protocol/network/timeout classes, walk `__cause__`/`__context__`, and match `"remoteprotocolerror"` / `"server disconnected"`; added unit regression `test_p15_redteam_transient_remote_protocol_error_retried`.
  2. **Call timing conflation & live test audit key**: First profiling pass timed from before `RateLimiter.acquire()` (inflating mean API latency with queue wait time) and read `"tools"` instead of `"selected_tools"` from `generation_audit.json`. Separated `wait_seconds` vs API `total_seconds` in `llm.py` and fixed `test_phase15_live.py` to assert both `generation_audit["selected_tools"]` and `agent_final.yaml` tools.
  3. **Test fixture hygiene during Red-Team run**: Literal test secret strings triggered `test_no_secrets.py`, `_P15Embedder` lacked `.calls` tracking, `OutputContract()` lacked required `refusal_format`/`citation_format`, and `_RefusalVerdict` schema matching needed a schema-aware tail responder in CLI `--no-progress` test; all resolved cleanly.

- **Demo 2 Speed Profile (Apples-to-Apples `max_iter=0`, `--no-cache`)**:

| Stage / Metric | Before (`concurrency=1`, `reuse=False`) | After (`concurrency=4`, dedup + `reuse=True`) | Change |
|---|---:|---:|---:|
| Total Wall Clock | `403.668s` | **`335.823s`** | **`-16.8%`** |
| `intake` | `38.053s` | `43.309s` | `+13.8%` (variance) |
| `groundability` | `54.163s` | **`30.289s`** | **`-44.1%`** |
| `generate` | `29.383s` | **`20.041s`** | **`-31.8%`** |
| `evalgen` | `145.047s` | `147.179s` (RPM=30 bound) | `+1.5%` |
| `run_evals` (iter 0) | `67.042s` | **`63.391s`** | `-5.4%` |
| `judge` (iter 0) | `43.976s` | **`13.011s`** | **`-70.4%`** |
| `eval_holdout` | `18.221s` | **`11.310s`** | **`-37.9%`** |
| `report` | `7.740s` | `7.248s` | `-6.4%` |
| LLM / Emb Calls / Tokens | `74` / `31` / `134,449` | `74` / `31` / `143,713` | Rigor & eval count preserved (`21` kept: `16 dev + 5 holdout`) |

  - Multi-iteration note: In multi-iteration optimization, Phase 14's 2-iter Demo 2 baseline took `569.53s` (`149` LLM calls, `74` embed calls) vs Phase 15 concurrency=4 `412.883s` (`-27.5%`, `144` calls, `31` embed calls `-58.1%`); in `U3` iter 1, `_query_vec_cache` eliminated all redundant `embed_query` calls (`0` embeddings on iter 1). `call_profile` confirms `FORGEAI_RPM=30` now governs peak throughput (`agent:runner` mean API `2.067s` vs `2.809s` RPM wait).

- **Unseen-Domain Live CLI (`--auto --max-iter 2 --holdout-frac 0.25 --no-cache`) & Demo Regression Summary**:

| Scenario / Run | Wall Clock | Calls / Emb / Tokens | Dev Trajectory | Holdout (`v0 -> final`) | Gap | Tools Attached | Ungrounded Topics Moved |
|---|---:|---:|---|---|---|---|---|
| `U1` (`u1_it_helpdesk_sop`) | `295.982s` | `63` / `27` / `100,395` | `[1.0000]` | `1.0000 -> 1.0000` | `+0.0000` | `[]` (exact) | `['Home-Fiber Internet Reimbursements']` |
| `U2` (`u2_civic_transit_rules`) | `261.667s` | `71` / `29` / `113,562` | `[1.0000]` | `1.0000 -> 1.0000` | `+0.0000` | `['calculator']` | `['MetroGrid Airport Lounge Access Discounts']` |
| `U3` (`u3_electronics_component_kit`) | `447.224s` | `136` / `33` (`0` in iter 1) / `316,721` | `[0.9500, 1.0000]` | `0.8500 -> 0.8500` | `+0.1500` | `['calculator', 'csv_lookup']` (no weather/date) | `[]` (`intake` placed hazardous lithium haulage fees & buffer allowances in `must_refuse`) |
| `Demo 1` (`demo_1_workplace_policy`) | `241.374s` | `65` / `34` / `98,862` | `[1.0000]` | `1.0000 -> 1.0000` | `+0.0000` | `['calculator']` | `['Employee Stock Option Vesting Schedules', 'On-site Daycare Tuition Discounts']` |
| `Demo 2` (`demo_2_maritime_ops`, conc=4) | `335.823s` | `74` / `31` / `143,713` | `[0.9167]` | `1.0000 -> 1.0000` | `-0.0833` | `['calculator', 'csv_lookup']` | `['Crew Payroll Overtime Tax Withholding', 'Satellite Internet Crew Billing']` |

  - `U3` Holdout Audit: `report.md` honestly reported `+0.1500` dev-vs-holdout gap and flagged the `edge-002` holdout failure (`retrieval_miss` on dual resistor-tolerance + LM7805 query) plus `1.0` synthetic dev caveat in Section 10.
  - Existing Demo Artifacts: `runs/demo_run_1` and `runs/demo_run_2` were NOT overwritten (`0` runs regenerated), because the Phase 15 changes (`events.py`, concurrency, query-vec dedup, transient `RemoteProtocolError` retry) did not change underlying stage semantics (`U1`/`U2`/`U3` surfaced zero stage defects), while fresh live regression runs for both Demo 1 and Demo 2 passed cleanly against the final code.

- **Gate & Offline Regression Verification**:
  - `.venv/bin/pytest tests/live/test_phase15_live.py -k "u1 or u2 or u3" -m live -s --tb=short` -> `3 passed, 1 deselected in 1005.53s` (passed on final code).
  - `.venv/bin/pytest tests/live/test_phase15_live.py -k "demo1 or demo2" -m live -s --tb=short` -> `2 passed, 3 deselected in 981.29s` (passed on final code).
  - `.venv/bin/pytest -m "not live" --tb=short -q --cov=forgeai --cov-report=term-missing` -> `136 passed, 19 deselected in 5.03s`, `91%` total coverage (`forgeai/events.py` `95%`; `test_no_secrets.py`, `test_domain_agnostic.py`, `test_repo_hygiene.py`, and all `T15-1`–`T15-RT` green).

---

## Phase 16 — Streamlit UI (Thin Wrapper Only)

### Step 1: PLAN (2026-11-29)
- **Goal**: Build a clean, lightweight 3-page Streamlit UI (`app.py` + `forgeai/ui_helpers.py`) wrapping existing `forgeai.graph`, `forgeai.forge`, `forgeai.runner`, and `forgeai.export` functions without duplicating any pipeline logic.
- **Files**:
  - `requirements.txt`: Pin `streamlit==1.67.0` (uploaded `2026-11-05`, 23 days old).
  - `forgeai/stages/intake.py`: Add optional batch `answer_provider` callback to `run_intake()` so interactive UI form clarifications pause/resume cleanly without altering CLI `input_fn` behavior.
  - `forgeai/graph.py`: Add `RunCancelledError`, cooperative `cancel_check` checked between LangGraph nodes (persisting clean resumable `checkpoint.json`), and `answer_provider` passthrough to `run_intake()`.
  - `forgeai/ui_helpers.py` (new): Secret-safe API key check (`redact_secrets`), upload validation & path-traversal sanitization into `runs/<run_id>/uploads/`, CLI-parity argument builder (`build_cli_args`), threaded `ForgeRunController` subscribing to Phase 15 `EventEmitter` with interactive clarification/approval bridges + cooperative cancel, pre-holdout-compatible run loader & in-memory ZIP exporter (`export_agent_bundle`), and contract-enforcing chat helper (`run_agent`).
  - `app.py` (new): 3-page Streamlit app (`Build an agent`, `Results`, `Chat with agent`) with sidebar navigation, single-active-run guard, and friendly error/abort handling (`ConfigurationError`, `AllTopicsUngroundedError`, `RunCancelledError`, `IntakeAbortedError`).
  - `README.md`: Append `streamlit run app.py` setup and UI section while preserving all existing content.
  - `tests/unit/test_phase16.py` (`T16-1`–`T16-8` + red-team checks incl. `AppTest`) and `tests/live/test_phase16_live.py` (headless launch + live build + results load + 2 chat turns).

### Steps 2–7: Implementation, Live Smoke, Red-Team Audit, Fixes & Gate Results (2026-11-29)
- **Built & Extended**:
  - [requirements.txt](requirements.txt): Pinned `streamlit==1.67.0` (uploaded `2026-11-05`, 23 days prior) and installed in `.venv`.
  - [intake.py](forgeai/stages/intake.py): Added optional batch `answer_provider` callback (`Callable[[list[str]], Sequence[str] | dict[str, str]]`) to `run_intake()` preserving CLI `input_fn` behavior untouched.
  - [graph.py](forgeai/graph.py): Added `RunCancelledError`, cooperative `cancel_check` in `_maybe_crash()` between every LangGraph node (emitting cancel warning + `run_finished` while keeping resumable `checkpoint.json`), and `answer_provider` passthrough to `run_intake()`.
  - [ui_helpers.py](forgeai/ui_helpers.py): Implemented `check_api_key_status()`, `sanitize_upload_filename()` / `validate_uploaded_files()` / `prepare_run_workspace()`, `LaunchOptions` / `build_cli_args()` / `options_from_parsed_args()` (`forge.py` parity), thread-safe `ForgeRunController` subscribing to Phase 15 `EventEmitter` with interactive clarification/checkpoint bridges + cooperative cancel + one-active-run guard, `list_runs()` / `load_run_artifacts()` (handles pre- and post-holdout runs), `create_export_zip_bytes()` (wraps `export_agent_bundle()`), and `ask_loaded_agent()` (wraps `load_agent_definition` + `RAGIndex` + `run_agent()`).
  - [app.py](app.py): Built 3-page Streamlit wrapper (`Build an agent`, `Results`, `Chat with agent`) with friendly setup/error rendering, secret redaction, live metrics & stage table, `Dev` vs `Holdout` chart & downloads, and `st.session_state` per-run chat history with chunk/tool trace expanders.
  - [README.md](README.md): Added **Web UI (Streamlit)** launch and page guide preserving all existing sections.
  - [test_phase16.py](tests/unit/test_phase16.py) & [test_phase16_live.py](tests/live/test_phase16_live.py): Added `T16-1`–`T16-8`, 4 red-team tests, and live headless Streamlit + helper build + export + live chat smoke test.
- **What Broke & How It Was Fixed**:
  1. `load_run_artifacts()` called `build_eval_summary(matched_cases, matched_res)` instead of passing a single list of `(case, res)` pairs (`TypeError` caught on `demo_run_1`); fixed to pass `matched_pairs`.
  2. `app.py` initially imported helper functions directly (`from forgeai.ui_helpers import ...`), which prevented `monkeypatch` on `ui_helpers` from taking effect inside `AppTest` re-runs, and initial `AppTest(default_timeout=15)` hit cold PyArrow/Pandas load timeout when rendering `st.dataframe` (`at2`); updated `app.py` to invoke `ui_helpers.*` and bumped `AppTest` timeout to `30s`.
  3. Initial `test_t16_4` FakeLLM responder checked stale schema names (`_TopicList`, `_TopicGroundability`, `_ToolProposalsOutput`, `_DraftPromptSections`) instead of `_ExtractedTopics`, `_TopicVerdict`, `_ToolProposalList`, `_PromptSectionsPayload`; aligned all schema names and field length minimums.
  4. Initial headless `test_phase16_live.py` failed inside the sandbox due to localhost port-binding restrictions; succeeded immediately with `BypassSandbox: true`.
- **Live Verification (`tests/live/test_phase16_live.py`)**:
  - `.venv/bin/pytest tests/live/test_phase16_live.py -m live -s --tb=short` -> **`1 passed in 260.24s`**:
    - Headless Streamlit server (`streamlit run app.py --server.headless true`) passed `/_stcore/health` (`200 ok`) and `/` (`200`).
    - UI helper build on uploaded `u1_it_helpdesk_sop` (`ui-live-smoke`, `max_iter=1`, `holdout_frac=0.25`, `--no-cache`) completed cleanly writing all CLI-equivalent artifacts (`score=1.0000`, `holdout=0.75`).
    - Loaded artifacts + generated portable export ZIP bundle; ran 2 live chat questions (`q1_refused=False` with sources/chunks, `q2_refused=True` on unsupported home-fiber topic) plus live chat smoke against existing `runs/demo_run_2`.
- **Offline Regression Verification (Post-Final-Edit)**:
  - `.venv/bin/pytest -m "not live" --tb=short -q --cov=forgeai --cov-report=term-missing` -> **`148 passed, 20 deselected in 9.63s`**, **`91%` total coverage** (`forgeai/ui_helpers.py` `91%`, `test_no_secrets.py`, `test_domain_agnostic.py`, `test_repo_hygiene.py`, and all `T16-1`–`T16-RT` green).

---

## Phase 17 — Evidence Refresh, Portability & Completeness Gates

### Step 1: PLAN (2026-11-29)
- **Goal**: Regenerate committed `runs/` evidence on final code with holdout enabled and zero local/user paths anywhere in committed artifacts or repo docs/logs; keep `runs/` tracked in `.gitignore` while keeping secrets/caches/temp files ignored; automate artifact completeness + portability verification (`scripts/verify_artifacts.py`) and artifact-derived evidence indexing (`scripts/build_evidence_index.py` -> `docs/EVIDENCE.md`).
- **Portability & Hygiene Design**:
  - Replace absolute machine paths stored inside `DocInventory`, `RAGIndex` (`chunks.json` / `meta.json`), `ForgeConfig.to_safe_dict()`, `checkpoint.json`, `run_meta.json`, and `export.py` bundles with paths relative to `docs_root` (filename-only fallback if outside docs), re-anchored dynamically at load time via `--docs` or run metadata (`resolve_docs_dir()` / `reanchor_csv_paths()` / `resolve_csv_paths()`).
  - Verify `runs/*/faiss_index` sizes (all `< 2 MB`, `184K`–`1.1M`) and keep them tracked in `.gitignore` rather than ignoring `runs/*`.
  - Clean local file URI links out of `PROGRESS.md` and `DEV_LOG.md`, and run binary + text portability/secret scanning across the whole repository plus every committed run.
- **Sequential Uncached Live Evidence Plan (`--auto --no-cache`)**: `unseen_run_u2` -> `unseen_run_u3` -> `unseen_run_u1` -> `demo_run_2` -> `demo_run_1` (using scripted `printf "a\n" | ... --auto --approve --no-cache` to evidence the human checkpoint).

### Steps 2–7: Implementation, 5 Sequential Live Runs, Verification & Gate Results (2026-11-29)
- **Code & Infrastructure Completed**:
  - Clean `.venv` recreated on Python `3.13.5`; scratch `runs/live_run_maritime` deleted (`runs/.gitkeep` preserved).
  - [rag.py](forgeai/rag.py), [registry.py](forgeai/tools/registry.py), [config.py](forgeai/config.py), [graph.py](forgeai/graph.py), [runner.py](forgeai/runner.py), [export.py](forgeai/export.py), [ui_helpers.py](forgeai/ui_helpers.py): implemented `docs_root`-relative serialization (`portable_docs_root`, `relative_to_docs`), cross-`cwd` re-anchoring (`resolve_docs_dir`, `reanchor_csv_paths`, `resolve_csv_paths`), sanitized `cache_dir`/`runs_dir` in `to_safe_dict()`, and `cache_enabled: not bypass_cache` tracking in `run_meta.json`.
  - [.gitignore](.gitignore) & [test_repo_hygiene.py](tests/unit/test_repo_hygiene.py): removed blanket `runs/*` ignore while keeping `.env`, `.env.*` (`!.env.example`), `.venv/`, caches, `.forgeai_cache/`, `runs/*/uploads/`, and OS junk ignored; kept `<2 MB` `runs/*/faiss_index` tracked.
  - [verify_artifacts.py](scripts/verify_artifacts.py) & [build_evidence_index.py](scripts/build_evidence_index.py): implemented strict binary + text portability/secret scan, required-file/event/iteration/holdout/caveats/failure-parity checks, and deterministic `docs/EVIDENCE.md` generation from run artifacts.
  - [test_phase17.py](tests/unit/test_phase17.py) & [test_committed_runs.py](tests/unit/test_committed_runs.py): added `T17-1`–`T17-5` (corrupted copy failures, `.gitignore` parsing, `EVIDENCE.md` drift check, absent `faiss_index` graceful handling, cross-`cwd` resume + `csv_lookup`, binary/secret scan) and committed-run gates.
- **Sequential Uncached CLI Runs (`--auto --no-cache`)**:
  - `unseen_run_u2`: dev `0.9500 -> 1.0000`, holdout `1.0000 -> 1.0000` (`gap=+0.0000`, `answerable=3, out_of_scope=1, edge=1`), `100` LLM calls (`0` cache hits), `369.07s`, tools `['calculator']`, `0` rollbacks.
  - `unseen_run_u3`: dev `0.9667 -> 1.0000`, holdout `1.0000 -> 1.0000` (`gap=+0.0000`, `answerable=3, out_of_scope=1, edge=1`), `124` LLM calls (`0` cache hits), `416.18s`, tools `['calculator', 'csv_lookup']`, `0` rollbacks.
  - `unseen_run_u1`: dev `1.0000`, holdout `1.0000 -> 1.0000` (`gap=+0.0000`, `answerable=3, out_of_scope=1, edge=1`), `70` LLM calls (`0` cache hits), `300.54s`, tools `[]`, `1` groundability warning (`Home-Fiber Internet Reimbursement`).
  - `demo_run_2`: dev `0.9500 -> 0.9000(RB) -> 0.9000(RB)`, holdout `0.8500 -> 0.8500` (`gap=+0.1000`, `answerable=3, out_of_scope=1, edge=1`), `125` LLM calls (`0` cache hits), `414.24s`, tools `['calculator', 'csv_lookup']`, `2` rollbacks (remaining `prompt_defect` failures: dev `edge-004`, holdout `edge-002`), `2` ungrounded topics warned.
  - `demo_run_1` (scripted `printf "a\n" | ... --auto --approve --no-cache`): dev `0.9500 -> 1.0000` (iter 1 patched `## Role and Scope` for `edge-004`), holdout `1.0000 -> 1.0000` (`gap=+0.0000`, `answerable=3, out_of_scope=1, edge=1`), `96` LLM calls (`0` cache hits), `305.07s`, tools `['calculator']`, `0` rollbacks, `2` ungrounded topics warned.
- **What Broke & How It Was Fixed**:
  1. Legacy `test_t16_6_results_loader_handles_demo_runs_and_zip_export` in [test_phase16.py](tests/unit/test_phase16.py) asserted `view.has_holdout is False` against old pre-holdout `demo_run_1` and `demo_run_2`. After refreshing both demos with holdout enabled, updated `test_t16_6` to assert `has_holdout is True` and non-null `holdout_score` for the committed demos while adding an isolated synthetic `legacy-no-holdout` run in `tmp_path` to retain pre-holdout compatibility coverage.
- **Verification (Post-Final-Edit)**:
  - `.venv/bin/python scripts/verify_artifacts.py --runs-root runs --require-all-five` -> `OK: all artifact and portability checks passed.`
  - `.venv/bin/pytest -m "not live" --tb=short -q --cov=forgeai --cov-report=term-missing` -> `154 passed, 20 deselected` (`91%` coverage; includes `test_committed_runs.py`, `test_phase17.py`, `test_repo_hygiene.py`, `test_domain_agnostic.py`, `test_no_secrets.py`).
  - Note on Phase 14/15 live pytest gates: minimal `docs_root` portability edits touched runtime path handling (`rag.py`, `registry.py`, `config.py`, `graph.py`, `runner.py`, `export.py`, `ui_helpers.py`); all 5 fresh sequential CLI evidence runs ran and passed on the final code, while older Phase 14/15 live pytest suites await user confirmation before consuming extra quota.

---

## Phase 18 — Interview Study Notes & Evidence-Coupled Verification

### Step 1: PLAN (2026-11-29)
- **Goal**: Produce a comprehensive, plain-language study guide in [INTERVIEW_NOTES.md](docs/INTERVIEW_NOTES.md) generated deterministically from [INTERVIEW_NOTES.template.md](docs/INTERVIEW_NOTES.template.md) via [build_interview_notes.py](scripts/build_interview_notes.py) so all metrics are coupled directly to committed `runs/*`, fixtures, and source code.
- **Contents**: 60-second pitch, 3-minute walkthrough + Mermaid LangGraph diagram, 11 per-stage deep dives, "Distrust your pipeline" (archetype sanity ordering, Phase 9 adversarial defenses, 15-case golden calibration, 4 bias defenses, dev-vs-holdout gap & leakage guard, 100% skepticism), 7 trade-offs, honest limitations from `DEV_LOG.md`, 25 repo-grounded interview Q&As, glossary, and artifact-verified cheat sheet.

### Steps 2–7: Implementation, Self-Caught Path/Portability Issues & Gate Results (2026-11-29)
- **Built**:
  - [build_interview_notes.py](scripts/build_interview_notes.py): Populates `{{...}}` template tags directly from `runs/*`, computes live golden calibration (`tests/fixtures/judge_golden.json` -> `100.0%`, `TP=7, FP=0, TN=8, FN=0`), computes archetype sanity ordering (`broken 0.0000 < always_refuse 0.2500 < hallucinator 0.4500 < oracle 1.0000`), collects AST unit/live counts, validates zero leftover tags, and extracts referenced repository paths.
  - [INTERVIEW_NOTES.template.md](docs/INTERVIEW_NOTES.template.md) -> [INTERVIEW_NOTES.md](docs/INTERVIEW_NOTES.md): Generated full study guide covering all 11 stages (`intake` through `UI`), all 25 numbered Q&As, glossary, and cheat sheet (`515` calls / `154` embeds / `954,000` tokens / `1805.11s` across the 5 evidence runs).
  - [test_phase18.py](tests/unit/test_phase18.py): Verifies template rendering parity (`0` drift, `0` unresolved tags), loud error on unknown tag, existence of every referenced repository path (`>= 40` paths), presence of all 11 stages / 25 Q&As / glossary / bias defenses, sanity ordering + artifact mutation drift detection, and repo portability/secret scan.
- **What Broke & How It Was Fixed**:
  1. Initial draft of [INTERVIEW_NOTES.template.md](docs/INTERVIEW_NOTES.template.md) referenced nonexistent `topic_groundability.md` instead of [groundability_verdict.md](forgeai/prompts/groundability_verdict.md) and contained a prose absolute user-root path illustration caught immediately by `test_p18_all_referenced_paths_exist_in_repo` and `test_p18_notes_and_script_pass_portability_and_secret_scan`; corrected both in template and regenerated cleanly.
  2. Initial `oracle` archetype in `compute_judge_sanity_ordering()` scored `0.7000` because `"According to documentation..."` lacked deterministic verbatim grounding when `llm_client=None`; updated oracle phrasing to quote the documented chunk faithfully, restoring exact `1.0000` oracle score.
- **Verification (Post-Final-Edit)**:
  - `.venv/bin/python scripts/build_interview_notes.py` -> clean render (`0` unresolved tags).
  - `.venv/bin/python scripts/verify_artifacts.py --runs-root runs --require-all-five` -> `OK: all artifact and portability checks passed.`
  - `.venv/bin/pytest -m "not live" --tb=short -q --cov=forgeai --cov-report=term-missing` -> `160 passed, 20 deselected` (`91%` coverage).

---

## Phase 19 — UI Verification & UX Polish

### Step 1: PLAN (2026-11-29)
- **Goal**: Exercise [app.py](app.py) and [ui_helpers.py](forgeai/ui_helpers.py) end-to-end via headless Streamlit `AppTest` + real headless server boot, fix genuine UI-layer state/UX/cleanup bugs without altering core pipeline behavior, and deliver a concise manual browser QA checklist under 2 pages ([UI_MANUAL_QA.md](docs/UI_MANUAL_QA.md)).

### Steps 2–7: UI UX Audit, Fixes, Headless E2E, Manual QA & Gate Results (2026-11-29)
- **UI Bugs & UX Fixes Implemented**:
  - **Accepted-iteration failure attribution ([ui_helpers.py](forgeai/ui_helpers.py))**: `load_run_artifacts()` previously read `iter_files[-1]` blindly, showing rolled-back candidate failures (e.g. `iter 2` in `demo_run_2`) instead of the accepted final iteration (`results_iter_0.json`); fixed to resolve `accepted_it` consistently with `report.py` and `verify_artifacts.py`.
  - **Temp Upload Cleanup + Graceful Chat/ZIP Fallback ([ui_helpers.py](forgeai/ui_helpers.py))**: Added `cleanup_upload_workspace()` inside `ForgeRunController._worker()` `finally:` block to clean `runs/<id>/uploads/` cleanly after completion, error, or cancellation (`T19-10`). Added `_materialize_docs_from_faiss_chunks()` in `create_export_zip_bytes()` and `has_saved_index` fallback in `ask_loaded_agent()` so bundle export and RAG chat keep working seamlessly after temp uploads cleanup.
  - **Rerun Caching, Run-Switch Isolation, Narrow Layout & Actionable Guidance ([app.py](app.py))**: Added `@st.cache_data` run-list/artifact/ZIP helpers keyed by session salt & build epoch, scoped download & chat-clear widget keys by `selected_run` (`T19-11`), guarded double-click build submission, replaced cramped 4-column metric/download bars with 2-column responsive pairs, and added stage `X / 9` progress counts, ~4–7m runtime hints, missing-`faiss_index` banners, empty-chat prompts, and next-step guidance on errors/cancels.
- **Verification & Deliverables**:
  - [test_phase19.py](tests/unit/test_phase19.py): Added `T19-1`–`T19-11` covering missing-key UI guidance, invalid/empty upload & brief rejection, full `FakeLLM` build-to-Results `AppTest` flow, mid-stage cancel + checkpoint preservation, ungrounded abort friendly message, Results across all 5 committed runs + missing-`faiss_index`, Chat real runner contract + index rebuild fallback, zero secret leaks, `@pytest.mark.slow` real headless server `/_stcore/health` check (`BypassSandbox: true` for localhost port binding), upload cleanup on complete & cancel, and Results/Chat run-switching isolation.
  - [UI_MANUAL_QA.md](docs/UI_MANUAL_QA.md): Concise 13-check QA guide + Pass/Fail sign-off table (`43` lines).
  - Rebuilt [INTERVIEW_NOTES.md](docs/INTERVIEW_NOTES.md) via [build_interview_notes.py](scripts/build_interview_notes.py) so repo unit-test file/def counts remain synchronized (`26` unit files / `171` test defs).
- **What Broke & How It Was Fixed**:
  1. Initial `test_t19_1` lambda called patched `ui_helpers.check_api_key_status` recursively (`RecursionError`), fixed by capturing `orig_check` beforehand; `test_t19_8` checked `[REDACTED]` instead of `redact_secrets`'s actual `***` mask, fixed cleanly.
  2. Sandboxed `test_t19_9` blocked loopback port binding to Streamlit's HTTP server; isolated `-m "not live and not slow"` cleanly in sandbox and verified `test_t19_9` passing in `1.14s` with `BypassSandbox: true`.
- **Gate Results (Post-Final-Edit)**:
  - `.venv/bin/python scripts/verify_artifacts.py --runs-root runs --require-all-five` -> `OK: all artifact and portability checks passed.`
  - `.venv/bin/pytest -m "not live and not slow" --tb=short -q --cov=forgeai --cov-report=term-missing` -> `170 passed, 21 deselected` (`20` live + `1` slow headless server test).
  - `.venv/bin/pytest tests/unit/test_phase19.py -k test_t19_9 -v` (`BypassSandbox: true`) -> `1 passed in 1.14s` (total offline suite `171 passed`).

---

## Phase 20 — Factory Defect Fixes (Rejected-Patch Memory, Quote-Evidence Tools, Checkpoint Evidence, Table Wrapping)

### Step 1: PLAN & Approved Modifications (2026-11-29)
- **Plan approved with 6 explicit constraints**:
  1. Compare added/changed **delta** text (diff vs `before`) for prompt patches so distinct single-rule edits to the same long section are NOT false repeats; keep exact parameter-value equality for `retrieval.*` targets.
  2. Keep `iteration_log.json` strictly a JSON list of real evaluated iterations (`repeat_detected` per item); put `rejected_patch_memory`, `repeat_detected_count`, and `stop_reason` in companion `optimizer_summary.json` (pointer `stop_reason` on `run_meta.json`, gated for `artifact_version >= 2` in [verify_artifacts.py](scripts/verify_artifacts.py)).
  3. Tool `evidence_quote` must occur literally in the `brief` or human-provided clarification answers (`Clarification.source == "human"`), never `must_answer` or `auto` clarifications; record `quote_source` (`brief` | `human_clarification`) in `generation_audit.json`.
  4. Match `TOOL_INTENT_LEXICONS` via word/phrase boundaries (`\b...\b`), never raw substrings (`"summary of rules"` and `"totally optional"` must not trigger `calculator`).
  5. Define five-brief expected tool decisions strictly from rules before inspecting/writing lexicons.
  6. Pass `approval_mode` (`"cli"` | `"ui"`) explicitly without inference; `--auto` without `--approve` must leave `requirements.json` and `events.jsonl` structure unchanged (`approval` omitted, no `requirements_approved` event).

### Steps 2–7: Implementation, Spec Tests, Live Verification & Fixes (2026-11-29)
- **Code & Prompt Changes**:
  - [config.py](forgeai/config.py): Added `TOOL_INTENT_LEXICONS` (`calculator`, `csv_lookup`, `weather`, `current_date`), `text_matches_lexicon()`, and `repeat_patch_threshold: float = 0.90` (`FORGEAI_REPEAT_PATCH_THRESHOLD`).
  - [schemas.py](forgeai/schemas.py) & [events.py](forgeai/events.py): Added `Clarification.source`, `ApprovalRecord`, `Requirements.to_artifact_json()`, `IterationLog.repeat_detected`, `RejectedPatchRecord`, `OptimizerSummaryRecord`, and `"requirements_approved"` event formatting.
  - Prompts ([tool_selector.md](forgeai/prompts/tool_selector.md), [fix_prompt_patch.md](forgeai/prompts/fix_prompt_patch.md), [fix_grounding.md](forgeai/prompts/fix_grounding.md), [fix_refusal.md](forgeai/prompts/fix_refusal.md)): Updated with `evidence_quote` rules, `{{rejected_patches}}`, and `{{repeat_warning}}` while preserving metadata headers.
  - [intake.py](forgeai/stages/intake.py): Records `Clarification.source` (`"human"` vs `"auto"`), explicit `approval_mode`, field-level `edited_fields`, and writes `requirements.to_artifact_json()` (preserving omitted `approval` when `approve=False`).
  - [generator.py](forgeai/stages/generator.py): Removed document-number/domain heuristics; enforces literal `brief` / `human_clarification` quote verification + `TOOL_INTENT_LEXICONS` + prerequisite checks (`csv_paths`, weather/location, time-relative phrases); writes `tool_quotes`, `tool_verdicts`, and `rejected_tools` to `generation_audit.json`.
  - [optimizer.py](forgeai/stages/optimizer.py): Implemented `extract_added_or_changed_text()`, `normalize_patch_delta()`, `make_rejected_patch_record()`, `is_repeat_patch()` (`rapidfuzz.fuzz.ratio`), `format_rejected_patches_prompt()`, and `propose_non_repeating_patch()` (single retry on repeat -> early stop `no_new_patch_candidate` before wasting an eval run).
  - [graph.py](forgeai/graph.py), [report.py](forgeai/stages/report.py), [ui_helpers.py](forgeai/ui_helpers.py): Persisted `rejected_patch_memory`, `repeat_detected_count`, `approval_mode` across `checkpoint.json` resume, wrote `optimizer_summary.json`, bumped `artifact_version: 2`, emitted `requirements_approved`, noted cases surviving `>= 2` distinct rejected patches in Section 6 of `report.md`, and wired UI `approval_mode="ui"` + `optimizer_summary.json` loading.
  - [build_evidence_index.py](scripts/build_evidence_index.py) & [verify_artifacts.py](scripts/verify_artifacts.py): Added `Human Checkpoint` column, tool quote rendering, `_clean_sentence_or_word_truncate()` / `_safe_balance_parens_and_quotes()`, and v2 artifact/checkpoint verification (retaining v1 compatibility until Phase 21 full regeneration).
- **Five-Brief Expected Tool Matrix (Rules-First, Offline Verified in `T20-8`–`T20-14`)**:
  - `u1_it_helpdesk_sop`: `[]` — brief asks for IT SOP / `"incident SLA tiers"`, no compute/CSV/weather/date intent (`calculator` rejected if proposed).
  - `demo_1_workplace_policy`: `[]` — brief mentions `"on-site daycare tuition discounts"` (numeric/benefit prose only, no compute intent -> `calculator` rejected).
  - `u2_civic_transit_rules`: `[]` — brief mentions `"available discounts for airport terminal lounge access"` (policy rules only -> `calculator` rejected).
  - `demo_2_maritime_ops`: `["calculator", "csv_lookup"]` — brief quotes `"calculating spare replacement order costs"` (`brief`) and `"spare parts inventory lookups"` (`brief`, with CSV files present).
  - `u3_electronics_component_kit`: `["calculator", "csv_lookup"]` — brief quotes `"calculating costs for multi-SKU kits"` (`brief`) and `"performing SKU and bin location lookups"` (`brief`, with CSV files present).
- **Phase 20 Small Live Check ([test_phase20_live.py](tests/live/test_phase20_live.py), `<= 60` calls budget)**:
  - Exercised real Gemini calls (`llm_calls=26`, `total_tokens=49,343`, `wall_clock_seconds=101.39s` on `live-p20-small` + standalone helper probes):
    - Non-compute brief -> `[]`; compute+CSV brief -> `["calculator", "csv_lookup"]` with verbatim quotes `"calculate the total cost for multi-unit spare kits."` (`calculator`) and `"look up item_id records in catalog_sample.csv"` (`csv_lookup`).
    - Pre-seeded rejected patch on `## Role and Scope` -> live fixer proposed a non-repeating patch (`repeat_detected_on_step2=False`, target `prompt_section:## Role and Scope`).
    - E2E `--approve` (`approval_mode="cli"`, `max_iter=1`, `no_cache=True`, `no_holdout=True`, 4 evals) -> `final_score=1.0000`, `stop_reason="Zero failures remaining."`, `requirements.json` recorded exact `approval`, `events.jsonl` recorded `requirements_approved`, `optimizer_summary.json` recorded cleanly, `generation_audit.json` attached `["calculator", "csv_lookup"]` with verbatim brief quotes (`"Calculate kit total cost when needed."`, `"look up catalog_sample.csv records."`).
- **What Broke & How It Was Fixed**:
  1. Legacy unit mocks in [test_generator.py](tests/unit/test_generator.py) and [test_unseen_generalization.py](tests/unit/test_unseen_generalization.py) returned old `{tool_name, attach, rationale}` schemas and tested compute keywords missing in the updated brief quote rules; updated mocks/test cases to the new `{tool_name, attach, reason, evidence_quote}` schema.
  2. Initial run of [test_phase20_live.py](tests/live/test_phase20_live.py) failed two test assertions cleanly diagnosed without touching core logic: (a) calling full-scale `verify_run_dir()` on a tiny `no_holdout=True` 4-eval smoke run expected `holdout_results.json`, and (b) `client.get_usage()` instead of `client.usage`. Updated the test to assert all v2 artifact/portability invariants directly (`scan_directory_bytes`, `optimizer_summary.json`, `requirements.json["approval"]`, `events.jsonl`, `generation_audit.json`) and read `client.usage`; re-ran live check to green (`26` calls).
- **Gate Results (Post-Final-Edit)**:
  - `.venv/bin/python scripts/verify_artifacts.py --repo-only` -> `OK: repo portability and secret scan passed.`
  - `.venv/bin/python scripts/verify_artifacts.py --runs-root runs --require-all-five` -> `OK: all artifact and portability checks passed.`
  - `.venv/bin/pytest -m "not live and not slow" --tb=short -q --cov=forgeai --cov-report=term-missing` -> `179 passed, 22 deselected` (`21` live + `1` slow headless server test).
  - `.venv/bin/pytest tests/unit/test_phase19.py -k test_t19_9 -v` (`BypassSandbox: true`) -> `1 passed` (total offline suite `180 passed`).
  - `.venv/bin/pytest tests/live/test_phase20_live.py -m live -s --tb=short` (`BypassSandbox: true`) -> `1 passed in 115.73s` (`26` calls).

---

## Phase 21 (In Progress) — Stronger Evidence & Regeneration (21.0–21.3 + Session A)

### Steps 1–2: Offline Implementation (21.0–21.3) & Pre-Regeneration Gate (2026-11-29)
- **21.0 Tool-Intent Benchmark ([tool_intent_benchmark.json](tests/fixtures/tool_intent_benchmark.json), [test_phase21_tool_intent.py](tests/unit/test_phase21_tool_intent.py), [config.py](forgeai/config.py))**:
  - Built 32 domain-agnostic snippets split into `tuning` (`20`: 3 positives + 2 negatives per tool) and `held_out` (`12`: 2 positives per tool + 4 general/negative traps, zero textual overlap with `tuning` or committed `examples/*/brief.txt`). Both splits were authored and frozen **before** lexicon tuning started.
  - Pre-tuning evaluation on `tuning` alone revealed `calculator` precision `0.5000` / recall `0.3333` (false positive on `"total number of leave types"` via standalone `"total"`, false negatives on `"work out"` / `"figure out"`), `csv_lookup` recall `0.3333`, `weather` recall `0.6667`, and `current_date` recall `0.6667`.
  - Refined `TOOL_INTENT_LEXICONS` generically using only `tuning`, verified [test_domain_agnostic.py](tests/unit/test_domain_agnostic.py) and the five-brief matrix in [test_phase20.py](tests/unit/test_phase20.py) remained `100%` unchanged, froze lexicons, and evaluated `held_out` cleanly once: **all 4 tools scored `1.0000` precision and `1.0000` recall on both `tuning` (`n=20`) and `held_out` (`n=12`)** (no post-held-out lexicon edits).
  - **Honest limitation**: the held-out tool-intent set is small (`12` snippets, `2` positives per tool), so the `1.0` precision/recall score is weak evidence rather than exhaustive NLU coverage.
- **21.1–21.3 Offline Features**: Added [baseline_discrimination.py](scripts/baseline_discrimination.py) (`--baselines`, scoring `no_retrieval`, `weak_top_k_1`, and `always_refuse` separately on `dev` and `holdout` with expected-facts stripping `BaselineLeakageError`), [evalgen_hard.md](forgeai/prompts/evalgen_hard.md) + `--hard-evals` in [evalgen.py](forgeai/stages/evalgen.py), `--degrade-start` (`degrade_agent_v0()` replacing grounding & refusal sections with vague stubs while allowing fixers to add grounding/refusal rules) in [generator.py](forgeai/stages/generator.py) & [optimizer.py](forgeai/stages/optimizer.py), plus [report.py](forgeai/stages/report.py), [verify_artifacts.py](scripts/verify_artifacts.py), [build_evidence_index.py](scripts/build_evidence_index.py), and `T21-1`–`T21-11` in [test_phase21.py](tests/unit/test_phase21.py).
- **What Broke & How It Was Fixed**:
  1. Initial import in [baseline_discrimination.py](scripts/baseline_discrimination.py) imported `EvalSummary` from `schemas.py` instead of [judge.py](forgeai/stages/judge.py); corrected import cleanly.
  2. Offline gate initially flagged the synthetic placeholder key string in [test_phase21.py](tests/unit/test_phase21.py) matching `AIza...`; replaced with `"dummy-offline-test-key"` cleanly.
  3. Offline pre-regeneration gate passed `184 passed, 22 deselected in 11.97s` (`91%` cov) + `test_t19_9` (`1 passed in 1.17s`), repo secret/portability scan green.

### Session A Live Regeneration (`unseen_run_u2`, `unseen_run_u3`, `unseen_run_u1`, `--auto --no-cache --baselines`, 2026-11-29)
- **`unseen_run_u2`** (`verify_artifacts`: PASS; stale backup removed after pass):
  - Dev trajectory: `0.8000 -> 0.8611 -> 0.8611 -> 0.8389 (RB)` (`Early stop after 2 consecutive non-improving iterations.`); Holdout: `v0=0.9000 -> final=0.9000` (5 cases).
  - Usage & wall clock: `183` LLM calls (`0` cache hits, `29` embeddings, `243,619` tokens), `490.031s`.
  - Tools: `[]` (all 4 tools `not_requested`, `quote=""`, `quote_source="none"`).
  - Baselines: `dev` final `0.8611` vs `weak_top_k_1` `0.7778` (**gap `+0.0833`, LOW DISCRIMINATION WARNING**); `holdout` final `0.9000` vs `weak_top_k_1` `0.6500` (gap `+0.2500`, ok).
- **`unseen_run_u3`** (`verify_artifacts`: PASS; stale backup removed after pass):
  - Dev trajectory: `0.8667 -> 0.8667 (RB) -> 0.8667` (`Early stop after 2 consecutive non-improving iterations.`); Holdout: `v0=0.8500 -> final=0.8500` (5 cases).
  - Usage & wall clock: `139` LLM calls (`0` cache hits, `34` embeddings, `274,355` tokens), `390.555s`.
  - Tools: `calculator` (`"calculating costs for multi-SKU kits or replenishment orders, including pack counts and buffer allowances."`, `quote_source="brief"`), `csv_lookup` (`"performing SKU and bin location lookups, identifying components below their reorder point"`, `quote_source="brief"`).
  - Baselines: `dev` final `0.8667` vs `weak_top_k_1` `0.5333` (gap `+0.3334`, ok); `holdout` final `0.8500` vs `weak_top_k_1` `0.6833` (**gap `+0.1667`, LOW DISCRIMINATION WARNING**).
- **`unseen_run_u1`** (`verify_artifacts`: PASS; stale backup removed after pass):
  - Dev trajectory: `1.0000` (`Zero failures remaining.`); Holdout: `v0=1.0000 -> final=1.0000` (5 cases).
  - Usage & wall clock: `86` LLM calls (`0` cache hits, `28` embeddings, `101,663` tokens), `280.077s`.
  - Tools: `[]` (all 4 tools `not_requested`, `quote=""`, `quote_source="none"`).
  - Baselines: `dev` final `1.0000` vs `weak_top_k_1` `0.7556` (gap `+0.2444`, ok); `holdout` final `1.0000` vs `weak_top_k_1` `1.0000` (**gap `+0.0000`, LOW DISCRIMINATION WARNING**).
- **Real vs Rules-First Matrix Comparison (Session A: `u1`, `u2`, `u3`)**:
  - `unseen_run_u1`: Rules-first expected `[]` -> Real run `[]` (**Exact match**; previously clean `[]` in Phase 17 too).
  - `unseen_run_u2`: Rules-first expected `[]` -> Real run `[]` (**Exact match**; previously attached unnecessary `calculator` in Phase 17!).
  - `unseen_run_u3`: Rules-first expected `["calculator", "csv_lookup"]` -> Real run `["calculator", "csv_lookup"]` with exact `brief` quotes (**Exact match**).

### Session B Live Regeneration (`demo_run_2`, `demo_run_1`, `weak_start_demo`, `--no-cache --baselines`, 2026-11-29)
- **`demo_run_2`** (`verify_artifacts`: PASS; stale backup removed after pass):
  - Dev trajectory: `1.0000` (`0` optimizer iterations run; `Zero failures remaining.`); Holdout: `v0=0.7500 -> final=0.7500` (`5` cases).
  - Usage & wall clock: `94` LLM calls (`0` cache hits, `31` embeddings, `139,040` tokens), `296.793s`.
  - Tools: `calculator` (`"calculating spare replacement order costs"`, `quote_source="brief"`), `csv_lookup` (`"spare parts inventory lookups, identifying low-stock parts below reorder thresholds"`, `quote_source="brief"`).
  - Baselines: `dev` final `1.0000` vs `weak_top_k_1` `0.8056` (**gap `+0.1944`, LOW DISCRIMINATION WARNING**; vs `no_retrieval` `0.2500`: `+0.7500`); `holdout` final `0.7500` vs `weak_top_k_1` `0.5833` (**gap `+0.1667`, LOW DISCRIMINATION WARNING**; vs `no_retrieval` `0.2500`: `+0.5000`).
  - Optimizer & failures: `iteration_log.json=[]`, `optimizer_summary.json` (`repeat_detected_count=0`, `rejected_patch_memory=0`, `stop_reason="Zero failures remaining."`); remaining failures: dev `None`, holdout `edge-002` (`edge`, `hallucination`).
- **`demo_run_1`** (scripted `--approve`, `verify_artifacts`: PASS; stale backup removed after pass):
  - Dev trajectory: `1.0000` (`0` optimizer iterations run; `Zero failures remaining.`); Holdout: `v0=1.0000 -> final=1.0000` (`5` cases).
  - Usage & wall clock: `87` LLM calls (`0` cache hits, `34` embeddings, `109,577` tokens), `305.518s`.
  - Tools: `none` (`[]` — all 4 candidate tools `not_requested`, eliminating Phase 17's unneeded `calculator`).
  - Approval evidence: `requirements.json["approval"] = {"approved": true, "edited": false, "edited_fields": [], "mode": "cli"}`; `events.jsonl` recorded `requirements_approved` (`mode="cli"`, `edited=False`).
  - Baselines: `dev` final `1.0000` vs `weak_top_k_1` `0.9444` (**gap `+0.0556`, LOW DISCRIMINATION WARNING**; vs `no_retrieval` `0.2500`: `+0.7500`); `holdout` final `1.0000` vs `weak_top_k_1` `1.0000` (**gap `+0.0000`, LOW DISCRIMINATION WARNING**; vs `no_retrieval` `0.2500`: `+0.7500`).
  - Optimizer & failures: `iteration_log.json=[]`, `optimizer_summary.json` (`repeat_detected_count=0`, `rejected_patch_memory=0`, `stop_reason="Zero failures remaining."`); remaining failures: dev `None`, holdout `None`.
- **`weak_start_demo` (Completed on OpenAI `gpt-4o-mini` / `gpt-4.1-mini` / `text-embedding-3-small`, `--auto --degrade-start --hard-evals --no-cache --baselines`, `verify_artifacts`: PASS)**:
  - **Dual-provider support & two real fixes surfaced live**:
    1. Added OpenAI/ChatGPT support ([config.py](forgeai/config.py), [llm.py](forgeai/llm.py), `langchain-openai==1.8.5`, [test_openai_provider.py](tests/unit/test_openai_provider.py)) with strict `JUDGE_MODEL != AGENT_MODEL` (`gpt-4.1-mini` judging `gpt-4o-mini`).
    2. First OpenAI `weak_start_demo` run surfaced a real `evalgen` defect: `edge-001` combined `ans-008` verbatim inside a compound question with different numeric tuple `(1.0, 4.0) != (1.0,)`, slipping past `is_duplicate_question()` and triggering `HoldoutLeakageError` in `optimize:1` when `ans-008` landed in holdout. Fixed generically in [evalgen.py](forgeai/stages/evalgen.py) (`is_duplicate_question()` compound/clause containment checks) + regression test `test_t21_compound_embedded_duplicate_question_rejected_without_breaking_variants`.
    3. Switched OpenAI structured output back to native strict `json_schema` (`model.with_structured_output(schema, include_raw=True)`) after `function_calling` omitted required `reason` on `_FactVerdict`.
  - **Verified `weak_start_demo` Results (`runs/weak_start_demo`, `artifact_version: 2`)**:
    - `26` evals generated (`20 dev / 6 holdout`, `10` dropped); `tools=none` (`[]`).
    - Dev trajectory (`v0 -> final` within-run): `0.7817 -> 0.7817 -> 0.7817` (`Early stop after 2 consecutive non-improving iterations.`); Holdout: `v0=0.8750 -> final=0.8750`.
    - Honest non-recovery explanation: degraded `v0` (`top_k=1`) missed chunks on multi-detail cases (`ans-002`, `ans-009`, `edge-001`, `edge-003`, `edge-005`) and refused (`wrong_refusal`); because `_CATEGORY_PRIORITY` prioritizes `wrong_refusal` ahead of `retrieval_miss`, both iter 1 and iter 2 patched `## Refusal Policy` (`prompt_refusal`) without raising `top_k`, leaving dev at `0.7817`. `DEGRADED-START NOTICE` verified in `report.md`.
    - Baselines: dev final `0.7817` vs `weak_top_k_1` `0.7706` (gap `+0.0111`, **LOW DISCRIMINATION WARNING**; vs `no_retrieval` `0.2500`: `+0.5317`); holdout final `0.8750` vs `weak_top_k_1` `0.8750` (gap `+0.0000`, **LOW DISCRIMINATION WARNING**; vs `no_retrieval` `0.2500`: `+0.6250`).
    - Cumulative usage: `200` LLM calls (`0` cache hits, `57` embeddings, `137,170` tokens), `482.403s` (`optimizer_summary.json`: `repeat_detected_count=0`, `rejected_patch_memory=0`).
- **Real vs Rules-First Matrix Comparison (Session B: `demo_run_2`, `demo_run_1`)**:
  - `demo_run_2`: Rules-first expected `["calculator", "csv_lookup"]` -> Real run `["calculator", "csv_lookup"]` with `brief` quotes (**Exact match**).
  - `demo_run_1`: Rules-first expected `[]` -> Real run `[]` (**Exact match**; Phase 17's unneeded `calculator` eliminated).
- **Verifier Tightening, Docs & Offline Gate Results (Post-Final-Edit, 2026-11-29)**:
  - Removed v1 legacy tolerance in [verify_artifacts.py](scripts/verify_artifacts.py) (requiring `artifact_version >= 2`, `optimizer_summary.json`, `baselines.json`, Section 11 discrimination parity, and `--approve` evidence unconditionally), added `test_t21_legacy_v1_run_fails_verification_after_tightening` in [test_phase21.py](tests/unit/test_phase21.py), and updated [test_committed_runs.py](tests/unit/test_committed_runs.py), `README.md`, [REHEARSAL_CHECKLIST.md](docs/REHEARSAL_CHECKLIST.md), [INTERVIEW_NOTES.template.md](docs/INTERVIEW_NOTES.template.md), [EVIDENCE.md](docs/EVIDENCE.md), and [INTERVIEW_NOTES.md](docs/INTERVIEW_NOTES.md).
  - Checked `examples/` — `examples/real_1/docs` and `examples/real_2/docs` do not exist yet (`21.4` awaits real public PDFs).
