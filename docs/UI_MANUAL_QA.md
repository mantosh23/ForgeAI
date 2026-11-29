# ForgeAI Streamlit UI — Manual QA Script (Under 2 Pages)

Run the app cleanly from the project root before testing:

```bash
.venv/bin/streamlit run app.py
```

| # | Area | Manual Steps | Expected Result |
|---:|---|---|---|
| 1 | **Start the App** | Launch `streamlit run app.py`, open `http://localhost:8501`. | Sidebar shows **ForgeAI** (`Build an agent`, `Results`, `Chat with agent`), API key green banner, and `Generator`, `Agent`, `Judge` model IDs. |
| 2 | **Key-Missing State** | Temporarily unset `GOOGLE_API_KEY` (or move `.env` aside briefly) and reload browser, then restore `.env`. | Warning banner shows `GOOGLE_API_KEY` missing + copy `.env.example` instruction; **Start Build** is disabled; Chat shows key notice; zero tracebacks. |
| 3 | **Upload Validation** | Click **Start Build** with empty brief; then upload a `.py`/`.exe` or `0`-byte file alongside valid `.pdf`/`.md`/`.txt`/`.csv`. | Empty brief shows red validation error + retry instruction; unsupported extension rejected loudly in uploader; duplicate valid filenames deduplicate safely. |
| 4 | **Auto Build Run** | Paste `examples/u1_it_helpdesk_sop/brief.txt`, upload its 3 `.txt` docs, keep **Auto mode** checked, click **Start Build**. | Green launch confirmation appears; build advances through all stages automatically (`~5 min`) and finishes with **Results** / **Chat** links. |
| 5 | **Human Checkpoint** | On `examples/demo_1_workplace_policy`, enable **Human checkpoint**, click **Start Build**. When paused, edit `Tone` or `Must Answer` and click **Approve & Continue** (also test **Reject & Stop** on a spare run). | Execution pauses with editable form (`Scope`, `Audience`, `Tone`, `Must Answer`, `Must Refuse`); approval resumes build using edited fields; reject stops cleanly without traceback. |
| 6 | **Live Progress** | Watch Status Panel during active run (stages, metrics, iteration table). | Elapsed seconds, LLM calls/budget bar, tokens, embeddings, `X / 9` stage count, and `Optimization Iterations` update live as each stage completes. |
| 7 | **Cancel & Resume** | Start a build, wait until `groundability` or `evalgen` starts, click **Cancel Run**. | Status stops cleanly (`cancelled`), displays checkpoint next-step info, removes temp `runs/<id>/uploads/`, and keeps `runs/<id>/checkpoint.json` ready for CLI `--resume`. |
| 8 | **Abort Scenario** | Upload `examples/u1_it_helpdesk_sop/docs` with a completely unrelated brief (e.g. "recipes and weather forecast only"). | Pipeline aborts cleanly at `groundability` (`AllTopicsUngroundedError`), displaying a friendly error + next step without any Python traceback or key echo. |
| 9 | **Results (All 5 Runs)** | Open **Results**, switch through `demo_run_1`, `demo_run_2`, `unseen_run_u1`, `unseen_run_u2`, `unseen_run_u3`. | Every run renders Dev Score, Pass Rate, Holdout Score, Dev-Holdout Gap, Trajectory chart, Tools, Ungrounded Topics, Change Log, and Failing Cases (`demo_run_2` shows `edge-004` & `edge-002`) with zero stale data from prior selection. |
| 10 | **Downloads & Bundle** | On **Results**, click **Download `agent_final.yaml`**, **`report.md`**, **`evals.json`**, and **Download Export Bundle (`.zip`)**. | All 4 files download cleanly with `<run_id>_*` filenames; `.zip` contains `agent.yaml`, `AGENT_CARD.md`, `ask.py`, `docs/`, and `faiss_index/` (`0` secrets). |
| 11 | **Chat with Agent** | Open **Chat with agent**, select `demo_run_2`, verify empty-state hint, then ask: (a) maintenance torque rule (answerable), (b) `"Calculate 3 * unit_price for SP-104"` (tools), (c) crew payroll overtime tax (OOS). Click **Clear chat**. | (a) Cites `[source: maintenance_procedures.md]`; (b) trace expander shows `csv_lookup` + `calculator`; (c) shows `REFUSED` banner cleanly; **Clear chat** empties only the selected run's turns. |
| 12 | **Narrow Window** | Resize browser window to mobile/tablet width (`~500-640px`), visit Build, Results, Chat. | 2-column metric/download grids wrap cleanly without clipped button text or overlapping metrics. |
| 13 | **Refresh Mid-Run** | Start a build and press Browser Refresh (`Cmd+R` / `F5`) mid-execution. | UI reloads cleanly without crashing; background artifacts remain on disk under `runs/<id>/` and inspectable on **Results** once finished. |

---

## QA Sign-Off Record

| Check # | PASS / FAIL | Observations / Screenshot Notes |
|---:|:---:|---|
| 1. Start App | | |
| 2. Key-Missing State | | |
| 3. Upload Validation | | |
| 4. Auto Build Run | | |
| 5. Human Checkpoint | | |
| 6. Live Progress | | |
| 7. Cancel & Resume | | |
| 8. Abort Scenario | | |
| 9. Results (5 Runs) | | |
| 10. Downloads & Bundle | | |
| 11. Chat with Agent | | |
| 12. Narrow Window | | |
| 13. Refresh Mid-Run | | |
