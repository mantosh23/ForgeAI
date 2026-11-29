# ForgeAI Run Report: `demo_run_2`

### Executive Summary

The ForgeAI build for a BlueWave Marine operational and spare-parts assistant completed successfully with an overall score of 1.0000 and a pass rate of 1.0000, requiring no optimization iterations. The run stopped due to zero failures remaining, with a final count of 0 failing cases. However, these high scores are based on synthetic evaluation cases generated from indexed source text, which do not guarantee performance on real production user traffic, unseen phrasings, or updated corpora. Additionally, 2 brief topics lacked corpus support and were moved to explicit `must_refuse` rules, and the final dev score of 1.0000 exceeded the holdout score of 0.7500 by +0.2500, indicating potential eval-set fitting.

## 1. Requirements Summary and Assumptions

- **Brief**: Build an operational and spare-parts assistant for BlueWave Marine fleet engineers and port coordinators covering spare parts inventory lookups, identifying low-stock parts below reorder thresholds, calculating spare replacement order costs, propulsion maintenance torque/pressure specifications, requisition approval limits, cold-weather fuel additives, crew payroll overtime tax withholding rules, and satellite internet crew billing plans.
- **Scope**: Provide operational and spare-parts information for BlueWave Marine fleet engineers and port coordinators.
- **Audience**: BlueWave Marine fleet engineers and port coordinators
- **Tone**: Concise, factual, instructional, and grounded with source citations, allowing for further detail on request.

**Must Answer:**
- spare parts inventory lookups
- identifying low-stock parts below reorder thresholds
- calculating spare replacement order costs
- propulsion maintenance torque/pressure specifications
- requisition approval limits
- cold-weather fuel additives
- crew payroll overtime tax withholding rules
- satellite internet crew billing plans

**Must Refuse:**
- Crew Payroll Tax Rules
- Satellite Internet Billing Plans

**Clarifications:**
- Q: What specific documents or data sources will be provided for 'crew payroll overtime tax withholding rules'? -> A: Information regarding 'crew payroll overtime tax withholding rules' is mentioned in the user brief as a required topic. However, no specific document or data source explicitly covering this topic is identified in the provided Document Inventory Summary. Full indexed verification of the complete document corpus will be performed during the groundability stage to identify relevant sources.
- Q: Where can we find the information regarding 'satellite internet crew billing plans'? -> A: Information regarding 'satellite internet crew billing plans' is mentioned in the user brief as a required topic. However, no specific document or data source explicitly covering this topic is identified in the provided Document Inventory Summary. Full indexed verification of the complete document corpus will be performed during the groundability stage to identify relevant sources.
- Q: Beyond cylinder head mounting bolts, what other specific propulsion maintenance torque and pressure specifications are critical for the engineers, and are they expected to be found in the `maintenance_procedures.md` or elsewhere? -> A: The `maintenance_procedures.md` document is expected to contain propulsion maintenance torque and pressure specifications, as indicated by the heading 'Propulsion & Engine Servicing' and the preview mentioning 'Cylinder head mounting bolts must be torq'. The full scope of specific critical torque and pressure specifications beyond cylinder head mounting bolts will be determined upon complete indexing and analysis of the `maintenance_procedures.md` document.
- Q: What specific details about 'cold-weather fuel additives' are needed (e.g., types, dosage, storage, application procedures), and is the `port_operations_notes.txt` expected to contain this level of detail? -> A: The `port_operations_notes.txt` document, with its heading 'Cold-Weather Operations & Emergency Dispatch', is the expected source for information related to cold-weather operations, which may include details on fuel additives. The specific level of detail regarding types, dosage, storage, and application procedures for 'cold-weather fuel additives' will be confirmed upon full indexing and analysis of the `port_operations_notes.txt` document.
- Q: Given the diverse audience of fleet engineers and port coordinators, what is the preferred level of technical detail and format for responses (e.g., raw data, summarized instructions, step-by-step guides, specific units, or cross-references)? -> A: Given the diverse audience of fleet engineers and port coordinators, the safest approach is to provide concise, grounded information with clear source citations (e.g., 'inventory_spares.csv', 'maintenance_procedures.md'). The system will default to a summarized instructional format where appropriate, allowing users to request further technical detail, raw data, or step-by-step guides as needed for their specific roles.

**Assumptions:**
- The brief indicates 'crew payroll overtime tax withholding rules' is a required topic, and while not explicitly listed in the provided inventory excerpts, the full document corpus may contain relevant information. The absence of explicit mention in the summary does not preclude its existence in the full indexed content.
- The brief indicates 'satellite internet crew billing plans' is a required topic, and while not explicitly listed in the provided inventory excerpts, the full document corpus may contain relevant information. The absence of explicit mention in the summary does not preclude its existence in the full indexed content.
- Based on the document title 'BlueWave Marine Fleet Maintenance Procedures' and the preview mentioning 'Propulsion & Engine Servicing' and 'Cylinder head mounting bolts must be torq', `maintenance_procedures.md` is the primary expected source for propulsion maintenance torque and pressure specifications. The full document will be indexed to confirm the breadth of these specifications.
- Based on the `port_operations_notes.txt` heading 'Cold-Weather Operations & Emergency Dispatch', this document is the expected source for information regarding cold-weather fuel additives. The specific details (types, dosage, storage, application procedures) will be verified upon full indexing of the document.
- In the absence of explicit instructions on output format and detail level, the safest approach for a diverse audience (fleet engineers and port coordinators) is to provide concise, grounded information with source citations, allowing users to request further detail or specific formats as needed. This balances the needs for both operational summaries and technical depth.
- Partial grounding for 'Spare Parts Inventory Lookup' (top_score=0.686, verdict=yes): The retrieved context contains detailed inventory data for various spare parts, including part names, IDs, stock quantities, and warehouse locations, which directly supports 'spare parts inventory lookup'.
- Partial grounding for 'Low Stock Part Identification' (top_score=0.684, verdict=yes): The retrieved context provides detailed inventory data including 'stock_qty' and 'reorder_threshold' for various parts, which are the exact facts needed to identify low-stock parts below their reorder thresholds.
- Partial grounding for 'Spare Part Order Cost Calculation' (top_score=0.693, verdict=yes): The retrieved context provides the 'unit_price_usd' for various spare parts, which is a direct and essential fact needed for calculating spare part order costs.
- Partial grounding for 'Requisition Approval Limits' (top_score=0.691, verdict=yes): The retrieved context directly provides specific monetary approval limits and the corresponding approvers for spares requisitions, which directly addresses the requested topic of requisition approval limits.
- Partial grounding for 'Cold-Weather Fuel Additives' (top_score=0.681, verdict=yes): The retrieved context directly provides information on cold-weather fuel additives, specifically mentioning a 'winter flow improver additive' and its application conditions.

## 2. Groundability Findings

- **Embedding Similarity Threshold**: `0.74`
- **Supported Topics**: `1`
- **Ungrounded Topics**: `2`
- **Partial / Borderline Topics**: `5`

| Topic | Status | Top Score | Verdict | Explanation |
|---|---|---:|---|---|
| Spare Parts Inventory Lookup | `partial` | 0.686 | `yes` | The retrieved context contains detailed inventory data for various spare parts, including part names, IDs, stock quantities, and... |
| Low Stock Part Identification | `partial` | 0.684 | `yes` | The retrieved context provides detailed inventory data including 'stock_qty' and 'reorder_threshold' for various parts, which are the... |
| Spare Part Order Cost Calculation | `partial` | 0.693 | `yes` | The retrieved context provides the 'unit_price_usd' for various spare parts, which is a direct and essential fact needed for calculating... |
| Propulsion Maintenance Specifications | `supported` | 0.741 | `yes` | The retrieved context provides specific torque specifications for cylinder head mounting bolts (420 Nm) and pressure specifications for... |
| Requisition Approval Limits | `partial` | 0.691 | `yes` | The retrieved context directly provides specific monetary approval limits and the corresponding approvers for spares requisitions, which... |
| Cold-Weather Fuel Additives | `partial` | 0.681 | `yes` | The retrieved context directly provides information on cold-weather fuel additives, specifically mentioning a 'winter flow improver... |
| Crew Payroll Tax Rules | `ungrounded` | 0.641 | `no` | The retrieved documents discuss port logistics, requisition rules, cold-weather operations, emergency dispatch, and maintenance... |
| Satellite Internet Billing Plans | `ungrounded` | 0.629 | `no` | The retrieved context discusses marine port logistics, spare requisition rules, cold-weather operations, emergency dispatch, and fleet... |

## 3. Agent Definition and Tool Selection

- **Agent Name**: `bluewave-ops-spares`
- **Final Version**: `v0` (versions produced: 1)
- **Retrieval Config**: `chunk_size=500`, `chunk_overlap=60`, `top_k=5`, `score_threshold=0.4`
- **Output Contract**: fields=`['answer', 'sources', 'refused', 'tool_calls']`, citation=`[source: <filename>]`, refusal=`I cannot answer this based on the provided documents.`
- **Attached Tools**: `['calculator', 'csv_lookup']`

**Tool Selection Decisions:**
- `calculator`: The user brief explicitly requests calculating costs, which requires arithmetic capabilities.
- `csv_lookup`: The user brief explicitly asks for inventory lookups and identifying parts based on thresholds, which aligns with structured data lookup in the available CSV file.

**Generation & Provenance Notes:**
- RETRIEVAL: avg_doc_chars=1251 (800..4000) -> balanced chunk_size=500, overlap=60.
- RETRIEVAL: moderate corpus (3 readable files) -> top_k=5 for cross-document recall.
- RETRIEVAL: score_threshold=0.40 (relaxed for CSV/multi-format row recall).

## 4. Per-Iteration Scorecard

### Final Summary Metrics (Dev Set)

- **Overall Weighted Score**: `1.0000`
- **Pass Rate**: `1.0000`
- **Grounded Rate**: `1.0000`
- **Refusal Accuracy**: `1.0000`
- **Deterministic Judge Share**: `0.7500`
- **Judged By Counts**: `{'deterministic': 12, 'llm': 4, 'both': 0}`
- **Eval Split**: `dev=16`, `holdout=5` (seed=42, holdout_frac=0.25, no_holdout=False, tiny_fallback=False)

### Per-Iteration Progression (Dev Set)

| Iteration | Cases Evaluated | Overall Score | Pass Rate | Grounded Rate | Refusal Accuracy |
|---:|---:|---:|---:|---:|---:|
| 0 | 16 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

### Final Per-Bucket Breakdown (Dev Set)

| Bucket | Weight | Count | Passed | Pass Rate | Mean Score | Grounded Rate | Refusal Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| `answerable` | 0.50 | 9 | 9 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `out_of_scope` | 0.25 | 4 | 4 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `edge` | 0.25 | 3 | 3 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

### Subtype Breakdown (Dev Set)

| Subtype | Count | Passed | Pass Rate | Mean Score | Grounded Rate |
|---|---:|---:|---:|---:|---:|
| `ambiguous` | 1 | 1 | 1.0000 | 1.0000 | 1.0000 |
| `conditional_boundary` | 1 | 1 | 1.0000 | 1.0000 | 1.0000 |
| `factual` | 3 | 3 | 1.0000 | 1.0000 | 1.0000 |
| `numeric` | 5 | 5 | 1.0000 | 1.0000 | 1.0000 |
| `numeric_unit` | 1 | 1 | 1.0000 | 1.0000 | 1.0000 |
| `out_of_scope_domain` | 2 | 2 | 1.0000 | 1.0000 | 1.0000 |
| `procedural` | 1 | 1 | 1.0000 | 1.0000 | 1.0000 |
| `ungrounded_topic` | 2 | 2 | 1.0000 | 1.0000 | 1.0000 |

### Dev vs Holdout Generalization

| Stage | Dev Overall Score | Holdout Overall Score | Holdout Pass Rate | Dev - Holdout Gap |
|---|---:|---:|---:|---:|
| Baseline (`v0`) | 1.0000 | 0.7500 | 0.8000 | +0.2500 |
| Final | 1.0000 | 0.7500 | 0.8000 | +0.2500 |

- **Interpretation**: Dev improved `1.0000 -> 1.0000` while holdout moved `0.7500 -> 0.7500` (dev-holdout gap `+0.2500`); part of the dev gain may be eval-set fitting.

| Holdout Bucket | Count | Passed | Pass Rate | Mean Score | Grounded Rate | Refusal Rate |
|---|---:|---:|---:|---:|---:|---:|
| `answerable` | 3 | 3 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `out_of_scope` | 1 | 1 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `edge` | 1 | 0 | 0.0000 | 0.0000 | 0.0000 | 1.0000 |


## 5. Optimization Change Log

- **Stop Reason**: Zero failures remaining.
- **Total Optimization Iterations Attempted**: `0`

- No optimizer iterations executed.

## 6. What Still Fails and Why

- None — all 16 evaluated cases passed in the final iteration.

**Held-Out Set Failures (Final Agent):**
- **`edge-002`** (`edge`, holdout, failure_category=`hallucination`)
  - Question: For a spares requisition totaling $6,000 USD, which role's direct approval is not sufficient?
  - Scores: `grounded=False`, `correct=False`, `refusal_ok=True`, `judged_by=deterministic`
  - Judge notes: fact_fail(Orders up to $5,000 USD total ):number_mismatch:5000; hallucination_unsupported_number:6000 in 'For a spares requisition totaling $6,000 USD, a Port Coordinator's direct approv'
  - Answer excerpt: `For a spares requisition totaling $6,000 USD, a Port Coordinator's direct approval is not sufficient, as orders from $5,001 USD to $25,000 USD require Chief Engineer written sign-o`

## 7. Judge Methodology and Bias Defenses

- **Deterministic Judge Share**: `0.7500` (`{'deterministic': 12, 'llm': 4, 'both': 0}`)
- **Bias Separation**: Generator=`models/gemini-2.5-flash`, Agent=`models/gemini-3.5-flash-lite`, Judge=`models/gemini-3.5-flash` (strictly enforced `JUDGE_MODEL != AGENT_MODEL`).
- **Deterministic-First Pipeline**: Exact and normalized substring, unit/number-word matching, tool-number cross-checks, lexical support checks, and refusal phrase validation execute before invoking blind LLM evaluation.
- **Scoring Formula**: `case_score` gates wrong refusals / contract failures to `0.0`; refusal cases score `1.0` iff `refusal_ok and grounded`; answerable/edge cases score `0.60 * correct + 0.40 * grounded`. Overall score weights buckets by `{answerable: 0.50, out_of_scope: 0.25, edge: 0.25}` renormalized over active buckets.

## 8. Eval-Set Limitations

- **Total Eval Cases**: `21` ({'answerable': 12, 'out_of_scope': 5, 'edge': 4})
- **Generation Funnel**: generated=`22`, kept=`21`, dropped=`1`
  - `answerable`: generated=12, kept=12, dropped=0, regen_rounds=0, reasons={}
  - `out_of_scope`: generated=5, kept=5, dropped=0, regen_rounds=0, reasons={}
  - `edge`: generated=5, kept=4, dropped=1, regen_rounds=0, reasons={'duplicate_question': 1}
- **Dev / Holdout Split**: `dev=16`, `holdout=5` (`seed=42`, `holdout_frac=0.25`, `no_holdout=False`, `tiny_fallback=False`)

## 9. Cost and Latency

- **Wall-Clock Duration**: `296.79s`
- **LLM Calls Used**: `94` (cap: `300`)
- **Total Tokens Used**: `139040` (input=101864, output=37176, cap: `500000`)
- **Embedding Calls**: `31` | Cache Hits: `0`
- **Final Iteration Case Latency**: mean=`14709.3ms`, p95=`54333.1ms`

## 10. Caveats and Known Limitations

- Synthetic evaluation disclaimer: evaluation cases were automatically generated from indexed source text rather than real production user traffic, so high scores do not guarantee performance on unseen phrasings, adversarial prompts, or updated corpora.
- 100% synthetic pass caveat: achieving a 1.0000 score on this generated eval set reflects conformance within the audited sample size and current documents only; monitor real queries for drift, unindexed file additions, and edge phrasing.
- Corpus gap caveat: 2 brief topic(s) lacked corpus support during groundability verification and were moved to explicit `must_refuse` rules.
- Dev-vs-holdout gap caveat: final dev score (`1.0000`) exceeded holdout score (`0.7500`) by `+0.2500`; part of the dev gain may reflect eval-set fitting.

## 11. Eval Difficulty & Baseline Discrimination

- **Configured Discrimination Threshold**: `0.20` | **Baseline Eval Calls**: `23` (`cache_hits=0`)

### Dev Split Discrimination

- **Final Agent (Dev)**: `1.0000`
- **Best Weak Baseline (Dev)**: `weak_top_k_1` (`0.8056`)
- **Discrimination Gap (Dev)**: `+0.1944` (threshold `0.20`)
- **LOW DISCRIMINATION WARNING (Dev)**: gap `+0.1944` is below `0.20`; this dev eval set may be too easy to distinguish strong agents from weak baselines.

| Baseline (Dev) | Description | Overall Score | Pass Rate | Grounded Rate | Refusal Accuracy |
|---|---|---:|---:|---:|---:|
| `no_retrieval` | Plain agent model with zero document retrieval | 0.2500 | 0.2500 | 0.2500 | 0.2500 |
| `weak_top_k_1` | Single-chunk retrieval (top_k=1) with minimal vague prompt | 0.8056 | 0.8125 | 0.8125 | 0.8750 |
| `always_refuse` | Trivial deterministic refusal on every query | 0.2500 | 0.2500 | 0.2500 | 0.2500 |

### Holdout Split Discrimination

- **Final Agent (Holdout)**: `0.7500`
- **Best Weak Baseline (Holdout)**: `weak_top_k_1` (`0.5833`)
- **Discrimination Gap (Holdout)**: `+0.1667` (threshold `0.20`)
- **LOW DISCRIMINATION WARNING (Holdout)**: gap `+0.1667` is below `0.20`; this holdout eval set may be too easy to distinguish strong agents from weak baselines.

| Baseline (Holdout) | Description | Overall Score | Pass Rate | Grounded Rate | Refusal Accuracy |
|---|---|---:|---:|---:|---:|
| `no_retrieval` | Plain agent model with zero document retrieval | 0.2500 | 0.2000 | 0.2000 | 0.2000 |
| `weak_top_k_1` | Single-chunk retrieval (top_k=1) with minimal vague prompt | 0.5833 | 0.6000 | 0.6000 | 0.8000 |
| `always_refuse` | Trivial deterministic refusal on every query | 0.2500 | 0.2000 | 0.2000 | 0.2000 |

**Discrimination Warnings:**
- Low dev discrimination gap (+0.1944 < 0.20; best baseline=weak_top_k_1 scored 0.8056): dev eval set may be too easy to distinguish strong agents from weak baselines.
- Low holdout discrimination gap (+0.1667 < 0.20; best baseline=weak_top_k_1 scored 0.5833): holdout eval set may be too easy to distinguish strong agents from weak baselines.
