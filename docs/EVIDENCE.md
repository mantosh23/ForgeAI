# ForgeAI Committed Evidence Index

> Auto-generated directly from committed artifacts under `runs/*` via `scripts/build_evidence_index.py`.

## Summary Matrix

| Run | Domain | Docs | Tools Attached | Ungrounded Topics | Evals Kept / Dropped (Dev/Hold) | Dev Trajectory | Holdout (`v0 -> final`) | Gap | Best Baseline / Gap | Rollbacks | Human Checkpoint | LLM Calls (Cache Hits) | Wall Clock | What Still Fails and Why |
|---|---|---:|---|---|---|---:|---:|---:|---|---:|---|---:|---:|---|
| `demo_run_1` | Workplace Policy & Benefits | 3 | `none` (document-grounded RAG only) | `Employee Stock Option Vesting Schedules`, `On-site Daycare Tuition Discounts` | 21 / 3 (16/5) | `1.0000` | `1.0000 -> 1.0000` | `+0.0000` | dev: `weak_top_k_1` 0.9444 (`+0.0556!`); ho: `weak_top_k_1` 1.0000 (`+0.0000!`) | 0 | yes (edited: no) | 87 (0) | `305.52s` | 0 failing cases in final dev and holdout sets (synthetic sample conformance only). |
| `demo_run_2` | Maritime Operations & Spares | 3 | `calculator` (quote: "calculating spare replacement order costs"; The user brief explicitly requests calculating costs, which requires arithmetic capabilities.), `csv_lookup` (quote: "spare parts inventory lookups, identifying low-stock parts below reorder thresholds"; The user brief explicitly asks for inventory lookups and identifying parts based on thresholds, which...) | `Crew Payroll Tax Rules`, `Satellite Internet Billing Plans` | 21 / 1 (16/5) | `1.0000` | `0.7500 -> 0.7500` | `+0.2500` | dev: `weak_top_k_1` 0.8056 (`+0.1944!`); ho: `weak_top_k_1` 0.5833 (`+0.1667!`) | 0 | no | 94 (0) | `296.79s` | Remaining failures — holdout: edge-002 (hallucination). |
| `unseen_run_u1` | IT Helpdesk SOPs (U1) | 3 | `none` (document-grounded RAG only) | `Home-Fiber Internet Speed Upgrade Reimbursement Information` | 21 / 2 (16/5) | `1.0000` | `1.0000 -> 1.0000` | `+0.0000` | dev: `weak_top_k_1` 0.7556 (`+0.2444`); ho: `weak_top_k_1` 1.0000 (`+0.0000!`) | 0 | no | 86 (0) | `280.08s` | 0 failing cases in final dev and holdout sets (synthetic sample conformance only). |
| `unseen_run_u2` | Civic Transit Rules (U2) | 3 | `none` (document-grounded RAG only) | `MetroGrid Airport Lounge Discounts` | 21 / 0 (16/5) | `0.8000 -> 0.8611 -> 0.8611 -> 0.8389(RB)` | `0.9000 -> 0.9000` | `-0.0389` | dev: `weak_top_k_1` 0.7778 (`+0.0833!`); ho: `weak_top_k_1` 0.6500 (`+0.2500`) | 1 | no | 183 (0) | `490.03s` | Remaining failures — dev: ans-010 (hallucination), ans-012 (prompt_defect), edge-003 (wrong_refusal); holdout: ans-003 (retrieval_miss). |
| `unseen_run_u3` | Electronics Component Lab (U3) | 2 | `calculator` (quote: "calculating costs for multi-SKU kits or replenishment orders, including pack counts and buffer allowances."; The user brief explicitly states the need for calculating costs for multi-SKU kits or replenishment orders.), `csv_lookup` (quote: "performing SKU and bin location lookups, identifying components below their reorder point"; The user brief explicitly requires performing SKU and bin location lookups and identifying components...) | None flagged | 21 / 1 (16/5) | `0.8667 -> 0.8667(RB) -> 0.8667` | `0.8500 -> 0.8500` | `+0.0167` | dev: `weak_top_k_1` 0.5333 (`+0.3334`); ho: `weak_top_k_1` 0.6833 (`+0.1667!`) | 1 | no | 139 (0) | `390.56s` | Remaining failures — dev: ans-002 (retrieval_miss), edge-001 (retrieval_miss), edge-003 (prompt_defect); holdout: edge-002 (prompt_defect). |
| `weak_start_demo` | Workplace Policy (Degraded Start + Hard Evals) | 3 | `none` (document-grounded RAG only) | `Employee Stock Option Vesting Schedules`, `On-site Daycare Tuition Discounts` | 26 / 10 (20/6) | `0.7817 -> 0.7817 -> 0.7817` | `0.8750 -> 0.8750` | `-0.0933` | dev: `weak_top_k_1` 0.7706 (`+0.0111!`); ho: `weak_top_k_1` 0.8750 (`+0.0000!`) | 0 | no | 200 (0) | `482.40s` | Remaining failures — dev: ans-002 (wrong_refusal), ans-009 (wrong_refusal), edge-001 (wrong_refusal), edge-003 (retrieval_miss), edge-005 (wrong_refusal); holdout: edge-002 (wrong_refusal). |

## Exact Reproduction Commands

- **`demo_run_1`**: `python forge.py --brief @examples/demo_1_workplace_policy/brief.txt --docs examples/demo_1_workplace_policy/docs --run-name demo_run_1 --auto --approve --baselines --no-cache`
- **`demo_run_2`**: `python forge.py --brief @examples/demo_2_maritime_ops/brief.txt --docs examples/demo_2_maritime_ops/docs --run-name demo_run_2 --auto --baselines --no-cache`
- **`unseen_run_u1`**: `python forge.py --brief @examples/u1_it_helpdesk_sop/brief.txt --docs examples/u1_it_helpdesk_sop/docs --run-name unseen_run_u1 --auto --baselines --no-cache`
- **`unseen_run_u2`**: `python forge.py --brief @examples/u2_civic_transit_rules/brief.txt --docs examples/u2_civic_transit_rules/docs --run-name unseen_run_u2 --auto --baselines --no-cache`
- **`unseen_run_u3`**: `python forge.py --brief @examples/u3_electronics_component_kit/brief.txt --docs examples/u3_electronics_component_kit/docs --run-name unseen_run_u3 --auto --baselines --no-cache`
- **`weak_start_demo`**: `python forge.py --brief @examples/demo_1_workplace_policy/brief.txt --docs examples/demo_1_workplace_policy/docs --run-name weak_start_demo --auto --degrade-start --hard-evals --baselines --no-cache`

Interactive human-checkpoint verification example (`--approve`):
```bash
python forge.py --brief @examples/demo_1_workplace_policy/brief.txt --docs examples/demo_1_workplace_policy/docs --run-name demo_run_1_checkpoint --auto --approve --no-cache
```
