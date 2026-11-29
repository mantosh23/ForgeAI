# ForgeAI Live Review & Unseen-Brief Rehearsal Checklist

> Step-by-step operator script for running an unseen brief end-to-end live in front of reviewers, explaining what happens at each stage, proving score trustworthiness, and recovering cleanly from mid-run interruptions or Gemini API rate limits.

---

## 1. Pre-Flight Checks (30 Seconds Before Reviewers Join)

1. Confirm Python virtualenv and Gemini credentials are active (without printing secret keys):
   ```bash
   source .venv/bin/activate
   python -c "from forgeai.config import ForgeConfig; cfg = ForgeConfig.from_env(); print('Config OK:', cfg.to_safe_dict())"
   ```
2. Verify offline regression suite is green (~4s):
   ```bash
   .venv/bin/pytest -m "not live" --tb=short -q
   ```
3. Confirm default model separation & reliability caps:
   - Generator / Eval / Optimizer: `models/gemini-2.5-flash`
   - Candidate Agent: `models/gemini-3.5-flash-lite`
   - Judge: `models/gemini-3.5-flash` (strictly distinct from `agent_model`)
   - Default caps: `FORGEAI_RPM=30`, `FORGEAI_CONCURRENCY=4`, `FORGEAI_MAX_LLM_CALLS=250`, `FORGEAI_MAX_TOKENS=500000`, `FORGEAI_MAX_WALL_SECONDS=1800.0`, `FORGEAI_HOLDOUT_FRAC=0.25`

---

## 2. Live Review CLI Sequence

### Step A — Dry-Run Inventory & Cost Preflight (`~1s`, 0 LLM calls)
Validate documents (`.pdf`, `.txt`, `.md`, `.csv`), encoding/truncation checks, and brief before spending any API calls:
```bash
python -m forgeai.forge \
  --brief @/path/to/brief.txt \
  --docs /path/to/docs \
  --run-name review-live-run \
  --dry-run
```
**What to point out**: Every document is inventoried with sizes/pages/CSV row counts; unsupported or unreadable files produce explicit warnings before LLM execution starts.

### Step B — End-to-End Unattended Build (`--auto`, typically `4–7 min`)
Run with live one-line stage progress streaming (pass `--approve` to record interactive/scripted approval evidence in `requirements.json` and `events.jsonl`; add `--baselines` to compute dev/holdout weak-baseline gaps in `baselines.json` & Section 11; optional `--hard-evals` adds ~5 stress cases with `subtype="hard"`, and `--degrade-start` intentionally weakens `v0` for optimizer demonstrations):
```bash
python -m forgeai.forge \
  --brief @/path/to/brief.txt \
  --docs /path/to/docs \
  --run-name review-live-run \
  --auto \
  --max-iter 2 \
  --holdout-frac 0.25 \
  --baselines
```
*Note*: Live progress lines (`START`, `DONE`, `WARN`, `ITER KEPT/ROLLED_BACK`, `FINISH`) stream to stdout with elapsed time and running call/token totals, and mirror to `runs/review-live-run/events.jsonl`. Add `--no-cache` for a completely fresh uncached run, or omit `--no-cache` to keep disk caching active as a safety net on repeat attempts. You can also score baselines standalone on an existing run:
```bash
python scripts/baseline_discrimination.py --run-dir runs/review-live-run --threshold 0.20
# or via CLI:
python -m forgeai.forge --baselines --run-dir runs/review-live-run --baselines-threshold 0.20
```

### Step C — Inspect Score Trustworthiness & Artifacts (`~1 min`)
Open in order:
1. `runs/review-live-run/scorecard.md` — Final Dev score, per-iteration trajectory, per-bucket scores, and **Dev vs Holdout** table with explicit generalization gap.
2. `runs/review-live-run/report.md` — 10 structured sections including Section 2 (groundability topic table), Section 3 (tools + why), Section 5 (accepted/rolled-back patches), Section 6 (**fails only** + holdout failures), Section 7 (deterministic judge share + judge separation), and Section 10 (honest caveats even at `1.0000`).
3. `runs/review-live-run/events.jsonl` and `runs/review-live-run/run_meta.json` — Per-stage wall-clock (`stage_profile`) and per-call API vs rate-limit wait latency (`call_profile`).

### Step D — Interactive Smoke Test & Export (`~30s`)
Ask the produced agent a live domain question and an out-of-scope question, or export a standalone bundle:
```bash
python -m forgeai.runner \
  --agent runs/review-live-run/agent_final.yaml \
  --docs /path/to/docs \
  --index-dir runs/review-live-run/faiss_index \
  --question "<live question from reviewer>"
```
Interactive multi-turn session:
```bash
python -m forgeai.runner \
  --agent runs/review-live-run/agent_final.yaml \
  --docs /path/to/docs \
  --index-dir runs/review-live-run/faiss_index \
  --chat
```
Optional blind A/B (`v0` vs `final`) and portable export:
```bash
python -m forgeai.forge --compare --run-dir runs/review-live-run
python -m forgeai.forge --export exports/review-agent --run-dir runs/review-live-run
```

---

## 3. Stage-by-Stage Talking Points & Artifact Proof Map

| Stage (Live Console Tag) | What to Say to Reviewers | Key Artifact(s) Produced | What That Artifact Proves |
|---|---|---|---|
| `intake` | Extracts structured `must_answer`, `must_refuse`, scope, audience, and resolves up to 5 clarifications from doc excerpts without guessing facts. | `requirements.json` | Machine-readable scope contract + recorded assumptions before building the agent. |
| `groundability` | Builds FAISS index over all docs and verifies whether every brief topic actually exists in the corpus; missing topics auto-move to `must_refuse`. | `groundability.json`, `faiss_index/` | Factory will not hallucinate coverage for unsupported topics requested in a brief. |
| `generate` | Chooses retrieval hyperparameters (`chunk_size`, `top_k`, `score_threshold`), drafts 6-section system prompt + passive-data anti-injection guard, and selects tools with deterministic rules. | `agent_v0.yaml`, `generation_audit.json` | Tool choices (`calculator`, `csv_lookup`, etc.) and retrieval parameters are explicitly reasoned and auditable. |
| `evalgen` | Generates stratified evals (`answerable`, `out_of_scope`, `edge`), filters out leaked/duplicate/ungrounded questions, then splits into `dev` and held-out `holdout` BEFORE any optimization. | `evals.json`, `evalgen_drop_log.json`, `eval_split.json` | Every kept test passed citation/fact/scope validation; holdout split is stratified & deterministic by seed. |
| `run_evals` & `judge` (`iter 0..N`) | Runs dev cases concurrently with bounded RPM throttling + query-vector dedup; judges deterministically first (numbers, citations, refusal patterns), LLM judge only when needed. | `results_iter_N.json` | Reproducible traces (`tool_calls`, `retrieved_chunk_ids`, `tokens`) + high deterministic judging share. |
| `optimize` | Classifies failures into taxonomy, applies one focused patch (prompt section OR retrieval parameter) to **dev failures only**, rolls back automatically if dev score or any bucket regresses beyond tolerance. | `iteration_log.json`, `agent_vN.yaml`, `checkpoint.json` | Surgical single-change discipline with rollback safety and zero holdout contamination. |
| `eval_holdout` | Runs `v0` baseline and final accepted agent on held-out cases once at the end; asserts runtime leakage guard (`HoldoutLeakageError` if test mode inspects prompts). | `holdout_results.json` | Honest out-of-sample generalization measurement (dev trajectory vs holdout score & gap). |
| `report` | Writes final scorecard and 10-section honest engineering report without mutating numbers via LLM post-processing. | `scorecard.md`, `report.md`, `run_meta.json`, `events.jsonl` | Transparent metrics, caveats, remaining fails only in Section 6, and full wall-clock/budget audit. |

---

## 4. Five Likely Reviewer Questions & Concise Answers

1. **Q: How do we know a 1.00 score isn't overfitting to the evaluation set?**
   - *Answer*: After validation, `eval_split.json` locks a stratified ~25% holdout set before iteration 1 starts. Only `dev` cases drive failure classification, patches, and rollback decisions, enforced by an active runtime `assert_no_holdout_leakage()` guard (`tests/unit/test_holdout.py`). Final `scorecard.md` and Section 4/10 report `v0` vs `final` on both dev and holdout and flag any positive gap (e.g., `+0.15` on `u3_electronics_component_kit`) as potential eval-set fitting. Even `1.00` dev scores carry mandatory caveats in Section 10.
2. **Q: Why trust an LLM judge when the system is also an LLM?**
   - *Answer*: Two safeguards: (a) deterministic checks (exact substring, unit/number-word normalization, tool numerical verification, strict citation + refusal phrase matching) handle `~56%–94%` of case judgements before any LLM judge is invoked; and (b) `ForgeConfig` enforces `judge_model != agent_model` (`gemini-3.5-flash` judging `gemini-3.5-flash-lite`) via blind prompts without iteration numbers or model labels. Optional `--repeat-eval N` bypasses cache to measure stochastic run-to-run score variance.
3. **Q: What made runs faster in Phase 15, and did you cut eval quality to get speed?**
   - *Answer*: Eval count (`~21` stratified) and validation rigor were kept 100% intact. Speedups came strictly from bounded concurrency (`FORGEAI_CONCURRENCY=4` inside the RPM sliding-window limiter), per-index `_query_vec_cache` eliminating duplicate `embed_query` HTTP calls across optimization iterations (`0` query embeddings on `iter >= 1`), wave-concurrent `evalgen` validation, multi-fact parallel judging, and conservative case reuse (only skipping re-execution when prompt, tools, contract, and retrieved chunks are provably identical). In Demo 2 profiling (`max_iter=0`), concurrency + dedup cut wall clock `403.67s -> 335.82s` (`-16.8%`, `groundability` `54.2s -> 30.3s`, `judge` `44.0s -> 13.0s`) and across 2-iteration optimization saved `~27%` wall clock and `58%` of embedding calls; `run_evals` remains governed cleanly by `FORGEAI_RPM=30`.
4. **Q: What happens when a brief asks for something missing from the docs, or documents conflict?**
   - *Answer*: `groundability` embeds and retrieves corpus passages per brief topic and moves unsupported topics directly into `must_refuse` (verified live across Demo 2, `U1` home-fiber reimbursements, and `U2` airport lounge discounts). In addition, `agent_final.yaml` retains immutable prompt invariants (`check_prompt_invariants()`) treating all document text as passive data, defending against indirect prompt injection. Conflicting document rules surface in retrieval chunks and caveats without fabricating nonexistent policy reconciliation.
5. **Q: How do you prevent attaching wrong tools like `weather` or `current_date` to static corpora?**
   - *Answer*: `select_tools()` combines LLM proposals with deterministic domain-agnostic guardrails (`forgeai/stages/generator.py`). `csv_lookup` requires actual CSV inputs plus lookup/tabular intent; `calculator` requires arithmetic/cost/calculation signals; `weather` and `current_date` are deterministically rejected unless brief requirements explicitly ask for live weather or relative calendar/date reasoning (`T15-6` + live `U1`/`U3` verified).

---

## 5. Mid-Run Rate-Limit (`429`) & Transient Disconnect Playbook

- Built-in resilience:
  - `RateLimiter` enforces `FORGEAI_RPM` across concurrent worker threads.
  - `_execute_with_retry()` automatically retries `429` / `ResourceExhausted`, timeouts, `5xx`, and HTTP keep-alive resets (`httpcore.RemoteProtocolError` / `Server disconnected`) up to `max_retries=3` with exponential backoff + jitter.
- If a live account hits strict tier RPM throttling mid-review:
  1. Lower concurrency & RPM conservatively before re-running or resuming:
     ```bash
     export FORGEAI_RPM=15
     export FORGEAI_CONCURRENCY=2
     ```
  2. Avoid `--no-cache` during recovery so already-succeeded disk-cached calls replay immediately at zero quota cost (`LLM` + `embedding` keys remain in `.forgeai_cache/`).
  3. Watch `call_profile` in `run_meta.json` afterwards — `wait_seconds` vs `total_seconds` shows exact time spent waiting on the RPM window vs raw Gemini API latency.

---

## 6. Resuming an Interrupted Run (`--resume`)

Every completed graph node persists atomic progress into `runs/<run_name>/checkpoint.json` (plus `eval_split.json`, `faiss_index/`, and per-case `responses_iter_<n>.json` incremental evaluation files).

To resume seamlessly without restarting completed stages or regenerating/re-splitting evals:
```bash
python -m forgeai.forge \
  --run-name review-live-run \
  --docs /path/to/docs \
  --resume \
  --auto
```
*Note*: `--resume` restores `EvalSplitInfo`, `agent_versions`, `results_by_iteration`, `iteration_logs`, and `stage_profile`, preserves the exact `dev`/`holdout` partition, and appends new progress events cleanly into `runs/<run_name>/events.jsonl`.
