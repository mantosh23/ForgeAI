# ForgeAI Run Report: `unseen_run_u3`

### Executive Summary

A ForgeAI assistant designed for VoltCraft Bench Electronics Lab component inventory and assembly management has completed its build and optimization run. The system achieved a final overall score of 0.8667 and a pass rate of 0.8125. Optimization stopped early after 2 consecutive non-improving iterations, leaving 3 remaining failing cases. It is important to note that evaluation cases were synthetically generated from indexed source text, so high scores do not guarantee performance on real production user traffic or unseen phrasings. Additionally, 1 candidate patch was rolled back during optimization due to safety invariant violations or score regressions.

## 1. Requirements Summary and Assumptions

- **Brief**: This VoltCraft Bench Electronics Lab requires a dedicated assistant to manage component inventory and assembly procedures. Key tasks include performing SKU and bin location lookups, identifying components below their reorder point, and calculating costs for multi-SKU kits or replenishment orders, including pack counts and buffer allowances. Adherence to strict ESD and reflow soldering protocols is essential for quality assurance. Please note that inquiries regarding hazardous lithium waste courier haulage permit fees are outside the scope of this system.
- **Scope**: Manage component inventory and assembly procedures for a VoltCraft Bench Electronics Lab.
- **Audience**: Technicians and inventory clerks in an electronics lab.
- **Tone**: Precise and technical for procedures (ESD, reflow soldering); clear and operational for inventory management; detailed enough to be actionable.

**Must Answer:**
- Perform SKU and bin location lookups.
- Identify components below their reorder point.
- Calculate costs for multi-SKU kits, including pack counts and Bill-of-Materials (BOM) information.
- Calculate costs for replenishment orders, including pack counts.
- Provide information on strict ESD and reflow soldering protocols.

**Must Refuse:**
- Inquiries regarding hazardous lithium waste courier haulage permit fees.
- Define, quantify, or apply 'buffer allowances' in cost calculations.

**Clarifications:**
- Q: What is the expected technical expertise level of the primary users of this assistant (e.g., engineers, technicians, inventory clerks), and how should this influence the assistant's language and level of detail in responses? -> A: The primary users are expected to be technicians or inventory clerks working in an electronics lab. The assistant's language should be precise and technical when discussing procedures like ESD and reflow soldering, and clear and operational for inventory management tasks. Responses should be detailed enough to be actionable without being overly academic.
- Q: When performing cost calculations for multi-SKU kits or replenishment orders, how should 'buffer allowances' be defined, quantified, and applied in the calculations? -> A: The assistant cannot define, quantify, or apply 'buffer allowances' in cost calculations as this information is not provided in the user brief or document inventory summary. This requires further explicit definition or policy rules.
- Q: For calculating costs of 'multi-SKU kits,' where will the assistant obtain the Bill-of-Materials (BOM) information (i.e., which specific SKUs and their quantities) for each kit? -> A: The assistant will obtain Bill-of-Materials (BOM) information from an indexed source, which is indicated by the 'Kit Bill-of-Materials (BOM) Verification' section in `lab_assembly_procedure.md`.
- Q: What is the preferred response format for the assistant (e.g., concise answers, step-by-step instructions, conversational, direct quotes), and what level of citation granularity is expected for information derived from the documents? -> A: The assistant should provide concise, grounded answers, using step-by-step instructions for procedural queries. All information derived from documents should include citations to the source filename.
- Q: Beyond the specified hazardous lithium waste inquiries, how should the assistant handle other questions that are outside its defined scope or cannot be answered by the provided documents? -> A: The assistant should state that the question is outside its defined scope or cannot be answered by the provided documents, and politely refuse to provide an ungrounded response.

**Assumptions:**
- The user brief describes tasks typical for electronics technicians or inventory clerks in a lab setting, implying a need for precise, technical language for procedures (ESD, reflow) and clear, operational language for inventory management.
- The user brief mentions 'buffer allowances' but the provided document inventory summary does not contain any definition, quantification, or application rules for these allowances. Therefore, the assistant cannot incorporate them into calculations without additional information.
- The presence of a 'Kit Bill-of-Materials (BOM) Verification' section in `lab_assembly_procedure.md` implies that BOM data for specific kits (SKUs and quantities) exists and will be accessible to the assistant for cost calculations, subject to full indexed verification in the groundability stage.
- In an automated requirements intake with no human present, the safest and most reliable approach is to default to concise, grounded responses, using step-by-step instructions for procedural tasks, and always citing the source filename for traceability and verification.
- In the absence of specific instructions for handling general out-of-scope or unanswerable questions, the safest and most conservative operational behavior is to explicitly state that the information is not available within the system's defined scope or documents, consistent with the rule against inventing facts or providing ungrounded answers.
- Partial grounding for 'SKU and Bin Location Lookups' (top_score=0.724, verdict=yes): The retrieved context explicitly lists 'sku' and 'bin_location' as columns in the `components_catalog.csv` and provides specific values for these fields in each row, directly supporting the ability to perform lookups for both.
- Partial grounding for 'Calculate Multi-SKU Kit Costs' (top_score=0.693, verdict=yes): The context provides unit prices and pack sizes for individual SKUs, mentions Kit Bill-of-Materials (BOM) and component counts for kits, and includes a kitting buffer fee. This information is sufficient to calculate multi-SKU kit costs.
- Partial grounding for 'Calculate Replenishment Order Costs' (top_score=0.766, verdict=partial): The retrieved context provides detailed instructions for calculating the *quantity* of items and the *number of packs* to order, including buffer fees and waste allowances applied to quantities. However, it does not contain any information regarding the monetary *costs* associated with these replenishment orders, such as unit prices or total order costs.

## 2. Groundability Findings

- **Embedding Similarity Threshold**: `0.74`
- **Supported Topics**: `4`
- **Ungrounded Topics**: `0`
- **Partial / Borderline Topics**: `3`

| Topic | Status | Top Score | Verdict | Explanation |
|---|---|---:|---|---|
| SKU and Bin Location Lookups | `partial` | 0.724 | `yes` | The retrieved context explicitly lists 'sku' and 'bin_location' as columns in the `components_catalog.csv` and provides specific values... |
| Identify Components Below Reorder Point | `supported` | 0.746 | `yes` | The context defines what it means for a component to be below its reorder point and provides examples of components with their... |
| Calculate Multi-SKU Kit Costs | `partial` | 0.693 | `yes` | The context provides unit prices and pack sizes for individual SKUs, mentions Kit Bill-of-Materials (BOM) and component counts for kits... |
| Calculate Replenishment Order Costs | `partial` | 0.766 | `partial` | The retrieved context provides detailed instructions for calculating the *quantity* of items and the *number of packs* to order... |
| ESD Protocols | `supported` | 0.762 | `yes` | The retrieved context explicitly details several ESD protocols, including requirements for ESD mats, wrist straps, footwear, tools, and... |
| Reflow Soldering Protocols | `supported` | 0.803 | `yes` | The retrieved context explicitly details reflow soldering protocols, including specific temperature and time ranges for the... |
| Buffer Allowances in Cost Calculations | `supported` | 0.749 | `yes` | The retrieved context explicitly defines and quantifies 'buffer allowances' (6% lab bench kitting buffer fee, 5% bench calibration waste... |

## 3. Agent Definition and Tool Selection

- **Agent Name**: `voltcraft-lab-assistant`
- **Final Version**: `v2` (versions produced: 2)
- **Retrieval Config**: `chunk_size=800`, `chunk_overlap=100`, `top_k=5`, `score_threshold=0.25`
- **Output Contract**: fields=`['answer', 'sources', 'refused', 'tool_calls']`, citation=`[source: <filename>]`, refusal=`I cannot answer this based on the provided documents.`
- **Attached Tools**: `['calculator', 'csv_lookup']`

**Tool Selection Decisions:**
- `calculator`: The user brief explicitly states the need for calculating costs for multi-SKU kits or replenishment orders.
- `csv_lookup`: The user brief explicitly requires performing SKU and bin location lookups and identifying components below their reorder point, which aligns with the structured data in the CSV file.

**Generation & Provenance Notes:**
- RETRIEVAL: avg_doc_chars=20354 (>4000) with 6 headings -> chunk_size=800, overlap=100 to keep structured sections whole.
- RETRIEVAL: moderate corpus (2 readable files) -> top_k=5 for cross-document recall.
- RETRIEVAL: score_threshold=0.40 (relaxed for CSV/multi-format row recall).
- iter-2 (retrieval): High score_threshold=0.40 filtered relevant chunks.

## 4. Per-Iteration Scorecard

### Final Summary Metrics (Dev Set)

- **Overall Weighted Score**: `0.8667`
- **Pass Rate**: `0.8125`
- **Grounded Rate**: `1.0000`
- **Refusal Accuracy**: `1.0000`
- **Deterministic Judge Share**: `0.6250`
- **Judged By Counts**: `{'deterministic': 10, 'llm': 6, 'both': 0}`
- **Eval Split**: `dev=16`, `holdout=5` (seed=42, holdout_frac=0.25, no_holdout=False, tiny_fallback=False)

### Per-Iteration Progression (Dev Set)

| Iteration | Cases Evaluated | Overall Score | Pass Rate | Grounded Rate | Refusal Accuracy |
|---:|---:|---:|---:|---:|---:|
| 0 | 16 | 0.8667 | 0.8125 | 1.0000 | 1.0000 |
| 1 | 16 | 0.8667 | 0.8750 | 0.9375 | 0.9375 |
| 2 | 16 | 0.8667 | 0.8125 | 1.0000 | 1.0000 |

### Final Per-Bucket Breakdown (Dev Set)

| Bucket | Weight | Count | Passed | Pass Rate | Mean Score | Grounded Rate | Refusal Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| `answerable` | 0.50 | 9 | 8 | 0.8889 | 0.9333 | 1.0000 | 1.0000 |
| `out_of_scope` | 0.25 | 4 | 4 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `edge` | 0.25 | 3 | 1 | 0.3333 | 0.6000 | 1.0000 | 1.0000 |

### Subtype Breakdown (Dev Set)

| Subtype | Count | Passed | Pass Rate | Mean Score | Grounded Rate |
|---|---:|---:|---:|---:|---:|
| `cross_doc` | 1 | 0 | 0.0000 | 0.4000 | 1.0000 |
| `factual` | 1 | 0 | 0.0000 | 0.4000 | 1.0000 |
| `negation` | 1 | 1 | 1.0000 | 1.0000 | 1.0000 |
| `numeric` | 4 | 4 | 1.0000 | 1.0000 | 1.0000 |
| `numeric_unit` | 1 | 0 | 0.0000 | 0.4000 | 1.0000 |
| `out_of_scope_domain` | 1 | 1 | 1.0000 | 1.0000 | 1.0000 |
| `procedural` | 4 | 4 | 1.0000 | 1.0000 | 1.0000 |
| `ungrounded_topic` | 3 | 3 | 1.0000 | 1.0000 | 1.0000 |

### Dev vs Holdout Generalization

| Stage | Dev Overall Score | Holdout Overall Score | Holdout Pass Rate | Dev - Holdout Gap |
|---|---:|---:|---:|---:|
| Baseline (`v0`) | 0.8667 | 0.8500 | 0.8000 | +0.0167 |
| Final | 0.8667 | 0.8500 | 0.8000 | +0.0167 |

- **Interpretation**: Dev moved `0.8667 -> 0.8667` while holdout moved `0.8500 -> 0.8500` (dev-holdout gap `+0.0167`), indicating consistent metrics across dev and the 5 held-out case(s).

| Holdout Bucket | Count | Passed | Pass Rate | Mean Score | Grounded Rate | Refusal Rate |
|---|---:|---:|---:|---:|---:|---:|
| `answerable` | 3 | 3 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `out_of_scope` | 1 | 1 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `edge` | 1 | 0 | 0.0000 | 0.4000 | 1.0000 | 1.0000 |


## 5. Optimization Change Log

- **Stop Reason**: Early stop after 2 consecutive non-improving iterations.
- **Total Optimization Iterations Attempted**: `2`

- **Iteration 1 [ROLLED BACK]** (`retrieval` on `retrieval.top_k`): `0.8667 -> 0.8667` | diff: `top_k=5 -> top_k=8` | reason: Retrieval missed expected chunk(s) in 2 case(s) at top_k=5. | ROLLED BACK: bucket regression beyond tolerance in ['edge']. | cost: `{'calls': 26, 'tokens': 76240}`
- **Iteration 2 [KEPT]** (`retrieval` on `retrieval.score_threshold`): `0.8667 -> 0.8667` | diff: `score_threshold=0.40 -> score_threshold=0.25` | reason: High score_threshold=0.40 filtered relevant chunks. | cost: `{'calls': 0, 'tokens': 0}`

## 6. What Still Fails and Why

- **`ans-002`** (`answerable`, failure_category=`retrieval_miss`)
  - Question: What is the bin location for the 1k Ohm 0.25W Metal Film resistor (CMP-1002)?
  - Scores: `grounded=True`, `correct=False`, `refusal_ok=True`, `judged_by=llm`
  - Retrieved chunks: `['components_catalog.csv#r91-92#c43', 'components_catalog.csv#r61-62#c28', 'components_catalog.csv#r33-34#c14', 'components_catalog.csv#r35-36#c15', 'components_catalog.csv#r31-32#c13']` | Cited: `['components_catalog.csv']`
  - Judge notes: fact_llm(fail):The candidate answer states the bin location is Rack-A1-02, which contradicts th
  - Answer excerpt: `The bin location for the 1k Ohm 1/4W Metal Film Resistor (RES-1002) is Rack-A1-02.`
- **`edge-001`** (`edge`, failure_category=`retrieval_miss`)
  - Question: Given that the 1k Ohm 0.25W Metal Film resistor (CMP-1002) has a stock quantity of 180 and a reorder point of 200, what ESD precaution should be taken regarding its packaging before it is ready for use?
  - Scores: `grounded=True`, `correct=False`, `refusal_ok=True`, `judged_by=deterministic`
  - Retrieved chunks: `['lab_assembly_procedure.md#c2', 'lab_assembly_procedure.md#c0', 'lab_assembly_procedure.md#c3', 'components_catalog.csv#r91-92#c43', 'components_catalog.csv#r61-62#c28']` | Cited: `['lab_assembly_procedure.md']`
  - Judge notes: fact_fail(stock_qty=180):number_mismatch:180; fact_fail(reorder_point=200):number_mismatch:200; fact_ok(Components must remain in ESD-):exact_substring
  - Answer excerpt: `Components must remain in ESD-safe packaging until ready for use.`
- **`edge-003`** (`edge`, failure_category=`prompt_defect`)
  - Question: What is the minimum duration in seconds for the preheat/soak zone during SMD assembly?
  - Scores: `grounded=True`, `correct=False`, `refusal_ok=True`, `judged_by=deterministic`
  - Retrieved chunks: `['lab_assembly_procedure.md#c1', 'lab_assembly_procedure.md#c2', 'lab_assembly_procedure.md#c4', 'lab_assembly_procedure.md#c0', 'lab_assembly_procedure.md#c3']` | Cited: `['lab_assembly_procedure.md']`
  - Judge notes: fact_fail(60-120 seconds):number_mismatch:120
  - Answer excerpt: `The minimum duration for the preheat/soak zone during SMD assembly is 60 seconds [source: lab_assembly_procedure.md].`

**Held-Out Set Failures (Final Agent):**
- **`edge-002`** (`edge`, holdout, failure_category=`prompt_defect`)
  - Question: If the stock quantity for the LM7805 5V Voltage Regulator (CMP-1005) is 80, what are the visual inspection rules that apply to all incoming components?
  - Scores: `grounded=True`, `correct=False`, `refusal_ok=True`, `judged_by=both`
  - Judge notes: fact_fail(stock_qty=80):number_mismatch:80; fact_fail(component_name=LM7805 5V Volta):number_mismatch:7805; fact_ok(Visual Inspection: Check for p):fuzzy_match:97.0
  - Answer excerpt: `All incoming components must undergo a visual inspection to check for physical damage, correct labeling, and quantity against the packing slip [source: lab_assembly_procedure.md]. `

## 7. Judge Methodology and Bias Defenses

- **Deterministic Judge Share**: `0.6250` (`{'deterministic': 10, 'llm': 6, 'both': 0}`)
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

- **Wall-Clock Duration**: `390.56s`
- **LLM Calls Used**: `139` (cap: `300`)
- **Total Tokens Used**: `274355` (input=231328, output=43027, cap: `500000`)
- **Embedding Calls**: `34` | Cache Hits: `0`
- **Final Iteration Case Latency**: mean=`15568.8ms`, p95=`30038.6ms`

## 10. Caveats and Known Limitations

- Synthetic evaluation disclaimer: evaluation cases were automatically generated from indexed source text rather than real production user traffic, so high scores do not guarantee performance on unseen phrasings, adversarial prompts, or updated corpora.
- Optimizer rollback caveat: 1 candidate patch(es) were rolled back after violating safety invariants or causing score regressions.

## 11. Eval Difficulty & Baseline Discrimination

- **Configured Discrimination Threshold**: `0.20` | **Baseline Eval Calls**: `24` (`cache_hits=0`)

### Dev Split Discrimination

- **Final Agent (Dev)**: `0.8667`
- **Best Weak Baseline (Dev)**: `weak_top_k_1` (`0.5333`)
- **Discrimination Gap (Dev)**: `+0.3334` (threshold `0.20`)

| Baseline (Dev) | Description | Overall Score | Pass Rate | Grounded Rate | Refusal Accuracy |
|---|---|---:|---:|---:|---:|
| `no_retrieval` | Plain agent model with zero document retrieval | 0.2500 | 0.2500 | 0.2500 | 0.2500 |
| `weak_top_k_1` | Single-chunk retrieval (top_k=1) with minimal vague prompt | 0.5333 | 0.5000 | 0.5625 | 0.5625 |
| `always_refuse` | Trivial deterministic refusal on every query | 0.2500 | 0.2500 | 0.2500 | 0.2500 |

### Holdout Split Discrimination

- **Final Agent (Holdout)**: `0.8500`
- **Best Weak Baseline (Holdout)**: `weak_top_k_1` (`0.6833`)
- **Discrimination Gap (Holdout)**: `+0.1667` (threshold `0.20`)
- **LOW DISCRIMINATION WARNING (Holdout)**: gap `+0.1667` is below `0.20`; this holdout eval set may be too easy to distinguish strong agents from weak baselines.

| Baseline (Holdout) | Description | Overall Score | Pass Rate | Grounded Rate | Refusal Accuracy |
|---|---|---:|---:|---:|---:|
| `no_retrieval` | Plain agent model with zero document retrieval | 0.2500 | 0.2000 | 0.2000 | 0.2000 |
| `weak_top_k_1` | Single-chunk retrieval (top_k=1) with minimal vague prompt | 0.6833 | 0.6000 | 0.8000 | 0.8000 |
| `always_refuse` | Trivial deterministic refusal on every query | 0.2500 | 0.2000 | 0.2000 | 0.2000 |

**Discrimination Warnings:**
- Low holdout discrimination gap (+0.1667 < 0.20; best baseline=weak_top_k_1 scored 0.6833): holdout eval set may be too easy to distinguish strong agents from weak baselines.
