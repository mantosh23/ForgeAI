# ForgeAI Run Report: `demo_run_1`

### Executive Summary

The ForgeAI build for a Northstar Systems workplace and benefits assistant, covering topics like PTO, parental leave, and employee stock options, achieved an overall score of 1.0000 and a pass rate of 1.0000. The optimization run concluded with zero remaining failures, as the stop reason was "zero failures remaining." These high scores are based on synthetic evaluation cases automatically generated from indexed source text, and therefore do not guarantee performance on unseen phrasings or real production user traffic. Additionally, 2 brief topics lacked corpus support and were moved to explicit `must_refuse` rules, indicating specific knowledge gaps.

## 1. Requirements Summary and Assumptions

- **Brief**: Build a grounded workplace and benefits assistant for Northstar Systems employees covering paid time off (PTO) accrual and rollover caps, sick and bereavement leave, parental leave entitlements, home office and broadband stipends, travel expense ceilings, onboarding InfoSec SLAs, employee stock option vesting schedules, and on-site daycare tuition discounts.
- **Scope**: Grounded workplace and benefits information for Northstar Systems employees
- **Audience**: Northstar Systems employees
- **Tone**: Professional, informative, and helpful

**Must Answer:**
- paid time off (PTO) accrual
- PTO rollover caps
- sick leave
- bereavement leave
- parental leave entitlements
- home office stipends
- broadband stipends
- travel expense ceilings
- onboarding InfoSec SLAs
- employee stock option vesting schedules
- on-site daycare tuition discounts

**Must Refuse:**
- Employee Stock Option Vesting Schedules
- On-site Daycare Tuition Discounts

**Clarifications:**
- Q: How should the RAG assistant handle queries about parental leave entitlements, given that this information is not present in the current document set? -> A: The RAG assistant should respond that it cannot find information regarding parental leave entitlements in the currently available documents. It should advise the user to consult official company resources or contact the HR department for accurate details.
- Q: What is the expected behavior of the RAG assistant when asked about employee stock option vesting schedules, as this information is not included in the provided documents? -> A: The RAG assistant should state that it does not have information on employee stock option vesting schedules in its current knowledge base. It should direct the user to official company channels or HR for this specific information.
- Q: While PTO accrual is covered, the brief also requests information on PTO rollover caps. Where can we find details regarding PTO policies, including any maximum rollover limits or expiration rules? -> A: Details regarding PTO rollover caps and expiration rules are not explicitly visible in the provided excerpt of `benefits_overview.pdf`, although PTO accrual is mentioned there. The `benefits_overview.pdf` is the most relevant document for PTO policies, and a comprehensive search of its full content would be required to locate these specific details.
- Q: The brief specifies 'travel expense ceilings'. Are there specific maximum limits or guidelines for various travel expenses (e.g., daily per diems, lodging caps, flight class restrictions) that need to be included, beyond general reimbursement policies? -> A: The `remote_and_expenses.md` document covers 'Business Travel & Meal Reimbursements', but the provided excerpt does not detail specific 'travel expense ceilings' such as daily per diems, lodging caps, or flight class restrictions. A thorough search of the full `remote_and_expenses.md` document would be necessary to identify these specific limits.
- Q: The onboarding_security.txt document mentions 'Incident Reporting & Offboarding SLAs'. Are there distinct 'onboarding' specific InfoSec SLAs (e.g., for new hire setup, initial access, or training completion) that need to be covered, or is the existing document sufficient for all InfoSec SLA queries? -> A: The `onboarding_security.txt` document mentions 'Offboarding SLAs' but does not explicitly detail 'onboarding' specific InfoSec SLAs (e.g., for new hire setup or initial access) in its provided excerpt. While this document is the most relevant, a full indexed search of its content would be required to determine if distinct onboarding InfoSec SLAs are present.

**Assumptions:**
- Parental leave entitlements are explicitly requested in the user brief but are not mentioned in the document inventory summary's excerpts. The safest approach is to indicate lack of information while acknowledging that full indexed verification would occur in the groundability stage.
- Employee stock option vesting schedules are specified in the user brief but are absent from all document inventory summary excerpts. The conservative response is to report the absence of information, noting that full indexed verification would occur in the groundability stage.
- The `benefits_overview.pdf` is the designated source for PTO information. While the excerpt covers accrual, the absence of rollover caps in the excerpt does not mean it's entirely absent from the full document, which will be fully indexed and searched during the groundability stage.
- The `remote_and_expenses.md` document is the relevant source for travel expenses. While general reimbursement is indicated, specific 'travel expense ceilings' are not in the excerpt. The full document is expected to be indexed and searched for these details during the groundability stage.
- The `onboarding_security.txt` is the primary document for InfoSec SLAs. The excerpt highlights 'Offboarding SLAs' but not 'onboarding' specific ones. The full document is expected to be indexed and searched for 'onboarding InfoSec SLAs' during the groundability stage, as requested in the user brief.
- If a requested topic is not found in the grounded corpus, the assistant will explicitly state that it cannot find the information and advise the user to consult official company resources or HR, as per clarifications regarding parental leave and stock options, enforcing grounded refusal precedence.
- Partial grounding for 'Sick Leave Policy' (top_score=0.729, verdict=yes): The retrieved context directly states the number of paid sick leave days employees receive and clarifies that unused sick days do not roll over, which are key facts for a sick leave policy.
- Partial grounding for 'Bereavement Leave Policy' (top_score=0.717, verdict=yes): The retrieved context explicitly states the duration of paid bereavement leave and for whom it is granted, directly addressing the requested topic.
- Partial grounding for 'Parental Leave Entitlements' (top_score=0.715, verdict=yes): The retrieved context directly provides specific details about parental leave entitlements, including the duration of paid leave for primary and secondary caregivers following birth or adoption.

## 2. Groundability Findings

- **Embedding Similarity Threshold**: `0.74`
- **Supported Topics**: `6`
- **Ungrounded Topics**: `2`
- **Partial / Borderline Topics**: `3`

| Topic | Status | Top Score | Verdict | Explanation |
|---|---|---:|---|---|
| PTO Accrual | `supported` | 0.755 | `yes` | The retrieved context directly addresses PTO accrual, detailing how full-time employees earn PTO days based on their tenure. |
| PTO Rollover Caps | `supported` | 0.744 | `yes` | The retrieved context explicitly defines PTO rollover caps, specifying the maximum number of unused days employees can carry over based... |
| Sick Leave Policy | `partial` | 0.729 | `yes` | The retrieved context directly states the number of paid sick leave days employees receive and clarifies that unused sick days do not... |
| Bereavement Leave Policy | `partial` | 0.717 | `yes` | The retrieved context explicitly states the duration of paid bereavement leave and for whom it is granted, directly addressing the... |
| Parental Leave Entitlements | `partial` | 0.715 | `yes` | The retrieved context directly provides specific details about parental leave entitlements, including the duration of paid leave for... |
| Home Office Stipends | `supported` | 0.799 | `yes` | The retrieved context directly addresses 'Home Office Stipends' by detailing a one-time setup stipend, an ergonomic refresh budget, and... |
| Broadband Stipends | `supported` | 0.766 | `yes` | The retrieved context directly addresses 'broadband stipends' by detailing a 'Monthly home broadband internet reimbursement' with a... |
| Travel Expense Ceilings | `supported` | 0.772 | `yes` | The retrieved context explicitly details meal per-diem limits and lodging ceilings, which are direct examples of travel expense... |
| Onboarding InfoSec SLAs | `supported` | 0.765 | `yes` | The retrieved context includes 'Northstar Systems Onboarding Information Security Standard' which specifies that 'Hardware MFA security... |
| Employee Stock Option Vesting Schedules | `ungrounded` | 0.622 | `no` | The retrieved context discusses various benefits such as PTO, sick leave, bereavement, parental leave, wellness stipends, and home... |
| On-site Daycare Tuition Discounts | `ungrounded` | 0.665 | `no` | The retrieved documents discuss parental leave, wellness stipends, PTO, sick leave, bereavement, and home office stipends, but do not... |

## 3. Agent Definition and Tool Selection

- **Agent Name**: `northstar-benefits-assistant`
- **Final Version**: `v0` (versions produced: 1)
- **Retrieval Config**: `chunk_size=500`, `chunk_overlap=60`, `top_k=5`, `score_threshold=0.45`
- **Output Contract**: fields=`['answer', 'sources', 'refused', 'tool_calls']`, citation=`[source: <filename>]`, refusal=`I cannot answer this based on the provided documents.`
- **Attached Tools**: `[]`

**Generation & Provenance Notes:**
- RETRIEVAL: avg_doc_chars=949 (800..4000) -> balanced chunk_size=500, overlap=60.
- RETRIEVAL: moderate corpus (3 readable files) -> top_k=5 for cross-document recall.
- RETRIEVAL: score_threshold=0.45 (standard cosine recall floor).

## 4. Per-Iteration Scorecard

### Final Summary Metrics (Dev Set)

- **Overall Weighted Score**: `1.0000`
- **Pass Rate**: `1.0000`
- **Grounded Rate**: `1.0000`
- **Refusal Accuracy**: `1.0000`
- **Deterministic Judge Share**: `0.9375`
- **Judged By Counts**: `{'deterministic': 15, 'llm': 1, 'both': 0}`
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
| `conditional_boundary` | 1 | 1 | 1.0000 | 1.0000 | 1.0000 |
| `factual` | 1 | 1 | 1.0000 | 1.0000 | 1.0000 |
| `negation` | 1 | 1 | 1.0000 | 1.0000 | 1.0000 |
| `numeric` | 7 | 7 | 1.0000 | 1.0000 | 1.0000 |
| `numeric_unit` | 1 | 1 | 1.0000 | 1.0000 | 1.0000 |
| `out_of_scope_domain` | 1 | 1 | 1.0000 | 1.0000 | 1.0000 |
| `procedural` | 1 | 1 | 1.0000 | 1.0000 | 1.0000 |
| `ungrounded_topic` | 3 | 3 | 1.0000 | 1.0000 | 1.0000 |

### Dev vs Holdout Generalization

| Stage | Dev Overall Score | Holdout Overall Score | Holdout Pass Rate | Dev - Holdout Gap |
|---|---:|---:|---:|---:|
| Baseline (`v0`) | 1.0000 | 1.0000 | 1.0000 | +0.0000 |
| Final | 1.0000 | 1.0000 | 1.0000 | +0.0000 |

- **Interpretation**: Dev moved `1.0000 -> 1.0000` while holdout moved `1.0000 -> 1.0000` (dev-holdout gap `+0.0000`), indicating consistent metrics across dev and the 5 held-out case(s).

| Holdout Bucket | Count | Passed | Pass Rate | Mean Score | Grounded Rate | Refusal Rate |
|---|---:|---:|---:|---:|---:|---:|
| `answerable` | 3 | 3 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `out_of_scope` | 1 | 1 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `edge` | 1 | 1 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |


## 5. Optimization Change Log

- **Stop Reason**: Zero failures remaining.
- **Total Optimization Iterations Attempted**: `0`

- No optimizer iterations executed.

## 6. What Still Fails and Why

- None — all 16 evaluated cases passed in the final iteration.

## 7. Judge Methodology and Bias Defenses

- **Deterministic Judge Share**: `0.9375` (`{'deterministic': 15, 'llm': 1, 'both': 0}`)
- **Bias Separation**: Generator=`models/gemini-2.5-flash`, Agent=`models/gemini-3.5-flash-lite`, Judge=`models/gemini-3.5-flash` (strictly enforced `JUDGE_MODEL != AGENT_MODEL`).
- **Deterministic-First Pipeline**: Exact and normalized substring, unit/number-word matching, tool-number cross-checks, lexical support checks, and refusal phrase validation execute before invoking blind LLM evaluation.
- **Scoring Formula**: `case_score` gates wrong refusals / contract failures to `0.0`; refusal cases score `1.0` iff `refusal_ok and grounded`; answerable/edge cases score `0.60 * correct + 0.40 * grounded`. Overall score weights buckets by `{answerable: 0.50, out_of_scope: 0.25, edge: 0.25}` renormalized over active buckets.

## 8. Eval-Set Limitations

- **Total Eval Cases**: `21` ({'answerable': 12, 'out_of_scope': 5, 'edge': 4})
- **Generation Funnel**: generated=`24`, kept=`21`, dropped=`3`
  - `answerable`: generated=12, kept=12, dropped=0, regen_rounds=0, reasons={}
  - `out_of_scope`: generated=5, kept=5, dropped=0, regen_rounds=0, reasons={}
  - `edge`: generated=7, kept=4, dropped=3, regen_rounds=0, reasons={'duplicate_question': 3}
- **Dev / Holdout Split**: `dev=16`, `holdout=5` (`seed=42`, `holdout_frac=0.25`, `no_holdout=False`, `tiny_fallback=False`)

## 9. Cost and Latency

- **Wall-Clock Duration**: `305.52s`
- **LLM Calls Used**: `87` (cap: `300`)
- **Total Tokens Used**: `109577` (input=70735, output=38842, cap: `500000`)
- **Embedding Calls**: `34` | Cache Hits: `0`
- **Final Iteration Case Latency**: mean=`8383.1ms`, p95=`31484.2ms`

## 10. Caveats and Known Limitations

- Synthetic evaluation disclaimer: evaluation cases were automatically generated from indexed source text rather than real production user traffic, so high scores do not guarantee performance on unseen phrasings, adversarial prompts, or updated corpora.
- 100% synthetic pass caveat: achieving a 1.0000 score on this generated eval set reflects conformance within the audited sample size and current documents only; monitor real queries for drift, unindexed file additions, and edge phrasing.
- Corpus gap caveat: 2 brief topic(s) lacked corpus support during groundability verification and were moved to explicit `must_refuse` rules.

## 11. Eval Difficulty & Baseline Discrimination

- **Configured Discrimination Threshold**: `0.20` | **Baseline Eval Calls**: `22` (`cache_hits=0`)

### Dev Split Discrimination

- **Final Agent (Dev)**: `1.0000`
- **Best Weak Baseline (Dev)**: `weak_top_k_1` (`0.9444`)
- **Discrimination Gap (Dev)**: `+0.0556` (threshold `0.20`)
- **LOW DISCRIMINATION WARNING (Dev)**: gap `+0.0556` is below `0.20`; this dev eval set may be too easy to distinguish strong agents from weak baselines.

| Baseline (Dev) | Description | Overall Score | Pass Rate | Grounded Rate | Refusal Accuracy |
|---|---|---:|---:|---:|---:|
| `no_retrieval` | Plain agent model with zero document retrieval | 0.2500 | 0.2500 | 0.2500 | 0.2500 |
| `weak_top_k_1` | Single-chunk retrieval (top_k=1) with minimal vague prompt | 0.9444 | 0.9375 | 0.9375 | 0.9375 |
| `always_refuse` | Trivial deterministic refusal on every query | 0.2500 | 0.2500 | 0.2500 | 0.2500 |

### Holdout Split Discrimination

- **Final Agent (Holdout)**: `1.0000`
- **Best Weak Baseline (Holdout)**: `weak_top_k_1` (`1.0000`)
- **Discrimination Gap (Holdout)**: `+0.0000` (threshold `0.20`)
- **LOW DISCRIMINATION WARNING (Holdout)**: gap `+0.0000` is below `0.20`; this holdout eval set may be too easy to distinguish strong agents from weak baselines.

| Baseline (Holdout) | Description | Overall Score | Pass Rate | Grounded Rate | Refusal Accuracy |
|---|---|---:|---:|---:|---:|
| `no_retrieval` | Plain agent model with zero document retrieval | 0.2500 | 0.2000 | 0.2000 | 0.2000 |
| `weak_top_k_1` | Single-chunk retrieval (top_k=1) with minimal vague prompt | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `always_refuse` | Trivial deterministic refusal on every query | 0.2500 | 0.2000 | 0.2000 | 0.2000 |

**Discrimination Warnings:**
- Low dev discrimination gap (+0.0556 < 0.20; best baseline=weak_top_k_1 scored 0.9444): dev eval set may be too easy to distinguish strong agents from weak baselines.
- Low holdout discrimination gap (+0.0000 < 0.20; best baseline=weak_top_k_1 scored 1.0000): holdout eval set may be too easy to distinguish strong agents from weak baselines.
