# ForgeAI Run Report: `weak_start_demo`

> [!IMPORTANT]
> **DEGRADED-START RUN (`degraded_start: true`)**: `agent_v0` in this run was artificially weakened via `--degrade-start` (`top_k=1`, smaller `chunk_overlap`, vague grounding/refusal rules) exclusively to demonstrate optimizer recovery. Do not treat `v0` as factory-default quality.

### Executive Summary

The ForgeAI build-and-optimize run for the Northstar Systems workplace and benefits assistant achieved a final overall score of 0.7817 and a pass rate of 0.7500, with 5 remaining failures. The optimization process was halted after 2 consecutive non-improving iterations. Key caveats include a degraded start notice indicating that the initial model was not a factory-quality baseline, and a synthetic evaluation disclaimer highlighting that the evaluation cases were generated from indexed source text rather than real user traffic, which may not reflect performance on unseen inputs. Additionally, two brief topics lacked corpus support and were moved to explicit must-refuse rules.

## 1. Requirements Summary and Assumptions

- **Brief**: Build a grounded workplace and benefits assistant for Northstar Systems employees covering paid time off (PTO) accrual and rollover caps, sick and bereavement leave, parental leave entitlements, home office and broadband stipends, travel expense ceilings, onboarding InfoSec SLAs, employee stock option vesting schedules, and on-site daycare tuition discounts.
- **Scope**: Build a grounded workplace and benefits assistant for Northstar Systems employees covering various employee benefits and entitlements.
- **Audience**: Employees of Northstar Systems seeking information about workplace benefits.
- **Tone**: Formal and informative.

**Must Answer:**
- PTO accrual and rollover caps
- Sick and bereavement leave
- Parental leave entitlements
- Home office and broadband stipends
- Travel expense ceilings
- Onboarding InfoSec SLAs
- Employee stock option vesting schedules
- On-site daycare tuition discounts

**Must Refuse:**
- Employee Stock Option Vesting Schedules
- On-site Daycare Tuition Discounts

**Clarifications:**
- Q: What specific details or examples would you like included regarding the employee stock option vesting schedules, such as timelines or conditions for vesting? -> A: The assistant will provide general information about employee stock option vesting schedules without specific details, as these are not included in the available documents.
- Q: How should the assistant handle edge cases, such as employees who are on leave or have unique circumstances affecting their PTO or leave entitlements? -> A: The assistant will provide standard responses based on documented policies, while noting that unique circumstances may require case-by-case evaluation.
- Q: What level of detail is preferred for responses regarding benefits, such as high-level summaries versus in-depth explanations? -> A: The assistant will default to providing high-level summaries of benefits, as specific preferences for detail are not outlined in the available documents.
- Q: Are there any specific formats or examples you would like the assistant to use when providing information about travel expense ceilings and reimbursement processes? -> A: The assistant will provide information in a clear and concise format, as specific formatting preferences are not detailed in the available documents.
- Q: What is the target audience's familiarity with workplace benefits terminology, and should the assistant include definitions or explanations for complex terms? -> A: The assistant will assume a general familiarity with workplace benefits terminology and will provide explanations for complex terms as needed, based on standard practices.

**Assumptions:**
- The full indexed verification stage may reveal additional details about stock option vesting schedules that are not currently accessible.
- The full indexed verification stage may provide additional guidance on handling edge cases that is not currently available.
- The full indexed verification stage may clarify preferred levels of detail that are not currently specified.
- The full indexed verification stage may reveal preferred formats for travel expense information that are not currently accessible.
- The full indexed verification stage may provide insights into the target audience's familiarity with terminology that are not currently available.
- Partial grounding for 'PTO Accrual and Rollover Caps' (top_score=0.482, verdict=yes): The retrieved context provides clear and direct information about how PTO is accrued and the limits on rollover, specifically detailing the accrual rates based on tenure and the maximum number of unused days that can be carried over.
- Partial grounding for 'Sick and Bereavement Leave' (top_score=0.544, verdict=yes): The retrieved context provides clear and direct information about sick leave and bereavement leave entitlements, including the number of paid sick leave days and the duration of paid bereavement leave.
- Partial grounding for 'Parental Leave Entitlements' (top_score=0.564, verdict=yes): The retrieved context provides clear and direct information about parental leave entitlements, specifying the duration and payment for both primary and secondary caregivers.
- Partial grounding for 'Travel Expense Ceilings' (top_score=0.611, verdict=yes): The retrieved context provides specific limits on meal per-diem and lodging ceilings, which are essential facts regarding travel expense ceilings.
- Partial grounding for 'Onboarding InfoSec SLAs' (top_score=0.654, verdict=partial): The retrieved context mentions some security protocols related to onboarding, such as endpoint security and hardware MFA registration, but does not provide comprehensive details on InfoSec SLAs specifically related to onboarding.

## 2. Groundability Findings

- **Embedding Similarity Threshold**: `0.74`
- **Supported Topics**: `1`
- **Ungrounded Topics**: `2`
- **Partial / Borderline Topics**: `5`

| Topic | Status | Top Score | Verdict | Explanation |
|---|---|---:|---|---|
| PTO Accrual and Rollover Caps | `partial` | 0.482 | `yes` | The retrieved context provides clear and direct information about how PTO is accrued and the limits on rollover, specifically detailing... |
| Sick and Bereavement Leave | `partial` | 0.544 | `yes` | The retrieved context provides clear and direct information about sick leave and bereavement leave entitlements, including the number of... |
| Parental Leave Entitlements | `partial` | 0.564 | `yes` | The retrieved context provides clear and direct information about parental leave entitlements, specifying the duration and payment for... |
| Home Office and Broadband Stipends | `supported` | 0.753 | `yes` | The retrieved context provides clear and direct information about home office setup stipends and broadband reimbursement, including... |
| Travel Expense Ceilings | `partial` | 0.611 | `yes` | The retrieved context provides specific limits on meal per-diem and lodging ceilings, which are essential facts regarding travel expense... |
| Onboarding InfoSec SLAs | `partial` | 0.654 | `partial` | The retrieved context mentions some security protocols related to onboarding, such as endpoint security and hardware MFA registration... |
| Employee Stock Option Vesting Schedules | `ungrounded` | 0.385 | `no` | The retrieved context discusses paid time off, parental leave, and wellness stipends, but does not mention employee stock options or... |
| On-site Daycare Tuition Discounts | `ungrounded` | 0.383 | `no` | The retrieved context does not mention on-site daycare tuition discounts or any related childcare benefits. It focuses on parental... |

## 3. Agent Definition and Tool Selection

- **Agent Name**: `northstar-benefits-assistant`
- **Final Version**: `v2` (versions produced: 3)
- **Retrieval Config**: `chunk_size=500`, `chunk_overlap=30`, `top_k=1`, `score_threshold=0.45`
- **Output Contract**: fields=`['answer', 'sources', 'refused', 'tool_calls']`, citation=`[source: <filename>]`, refusal=`I cannot answer this based on the provided documents.`
- **Attached Tools**: `[]`

**Generation & Provenance Notes:**
- RETRIEVAL: avg_doc_chars=949 (800..4000) -> balanced chunk_size=500, overlap=60.
- RETRIEVAL: moderate corpus (3 readable files) -> top_k=5 for cross-document recall.
- RETRIEVAL: score_threshold=0.45 (standard cosine recall floor).
- iter-1 (prompt_refusal): This revision clarifies the conditions under which the assistant must provide answers based on available evidence, addressing the issue of over-refusal by ensuring that relevant facts lead to a response rather than a refusal. It also tightens the criteria for refusal to prevent under-refusal by ensuring that any ambiguity or lack of explicit information results in a refusal.
- iter-2 (prompt_refusal): This revision clarifies that the assistant must provide answers when relevant context is available, addressing the issue of over-refusal. It also tightens the criteria for refusal to ensure that any missing or adjacent topics trigger a refusal, addressing under-refusal concerns.

## 4. Per-Iteration Scorecard

### Final Summary Metrics (Dev Set)

- **Overall Weighted Score**: `0.7817`
- **Pass Rate**: `0.7500`
- **Grounded Rate**: `0.7500`
- **Refusal Accuracy**: `0.8000`
- **Deterministic Judge Share**: `0.9500`
- **Judged By Counts**: `{'deterministic': 19, 'llm': 1, 'both': 0}`
- **Eval Split**: `dev=20`, `holdout=6` (seed=42, holdout_frac=0.25, no_holdout=False, tiny_fallback=False)

### Per-Iteration Progression (Dev Set)

| Iteration | Cases Evaluated | Overall Score | Pass Rate | Grounded Rate | Refusal Accuracy |
|---:|---:|---:|---:|---:|---:|
| 0 | 20 | 0.7817 | 0.7500 | 0.7500 | 0.7500 |
| 1 | 20 | 0.7817 | 0.7500 | 0.7500 | 0.7500 |
| 2 | 20 | 0.7817 | 0.7500 | 0.7500 | 0.8000 |

### Final Per-Bucket Breakdown (Dev Set)

| Bucket | Weight | Count | Passed | Pass Rate | Mean Score | Grounded Rate | Refusal Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| `answerable` | 0.50 | 9 | 7 | 0.7778 | 0.7778 | 0.7778 | 0.7778 |
| `out_of_scope` | 0.25 | 4 | 4 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `edge` | 0.25 | 7 | 4 | 0.5714 | 0.5714 | 0.5714 | 0.7143 |

### Subtype Breakdown (Dev Set)

| Subtype | Count | Passed | Pass Rate | Mean Score | Grounded Rate |
|---|---:|---:|---:|---:|---:|
| `conditional_boundary` | 1 | 1 | 1.0000 | 1.0000 | 1.0000 |
| `factual` | 4 | 4 | 1.0000 | 1.0000 | 1.0000 |
| `hard` | 4 | 3 | 0.7500 | 0.7500 | 0.7500 |
| `numeric` | 5 | 3 | 0.6000 | 0.6000 | 0.6000 |
| `standard` | 2 | 0 | 0.0000 | 0.0000 | 0.0000 |
| `ungrounded_topic` | 4 | 4 | 1.0000 | 1.0000 | 1.0000 |

### Dev vs Holdout Generalization

| Stage | Dev Overall Score | Holdout Overall Score | Holdout Pass Rate | Dev - Holdout Gap |
|---|---:|---:|---:|---:|
| Baseline (`v0`) | 0.7817 | 0.8750 | 0.8333 | -0.0933 |
| Final | 0.7817 | 0.8750 | 0.8333 | -0.0933 |

- **Interpretation**: Dev moved `0.7817 -> 0.7817` while holdout moved `0.8750 -> 0.8750` (dev-holdout gap `-0.0933`); holdout scored higher than dev across the 6 held-out case(s), likely due to small holdout sample size.

| Holdout Bucket | Count | Passed | Pass Rate | Mean Score | Grounded Rate | Refusal Rate |
|---|---:|---:|---:|---:|---:|---:|
| `answerable` | 3 | 3 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `out_of_scope` | 1 | 1 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `edge` | 2 | 1 | 0.5000 | 0.5000 | 0.5000 | 0.5000 |

### Holdout Subtype Breakdown

| Subtype | Count | Passed | Pass Rate | Mean Score | Grounded Rate |
|---|---:|---:|---:|---:|---:|
| `hard` | 1 | 1 | 1.0000 | 1.0000 | 1.0000 |
| `numeric` | 3 | 3 | 1.0000 | 1.0000 | 1.0000 |
| `standard` | 1 | 0 | 0.0000 | 0.0000 | 0.0000 |
| `ungrounded_topic` | 1 | 1 | 1.0000 | 1.0000 | 1.0000 |


## 5. Optimization Change Log

- **Stop Reason**: Early stop after 2 consecutive non-improving iterations.
- **Total Optimization Iterations Attempted**: `2`

- **Iteration 1 [KEPT]** (`prompt_refusal` on `## Refusal Policy`): `0.7817 -> 0.7817` | diff: `Respond concisely even when details seem partial or uncertain. -> Refuse to answer any questions that pertain to the following topics: Emplo` | reason: This revision clarifies the conditions under which the assistant must provide answers based on available evidence, addressing the issue of over-refusal by ensuring that relevant facts lead to a response rather than a refusal. It also tightens the criteria for refusal to prevent under-refusal by ensuring that any ambiguity or lack of explicit information results in a refusal. | cost: `{'calls': 32, 'tokens': 22993}`
- **Iteration 2 [KEPT]** (`prompt_refusal` on `## Refusal Policy`): `0.7817 -> 0.7817` | diff: `Refuse to answer any questions that pertain to the following topics: Employee Stock Option Vesting Schedules, On-site Daycare Tuition Discou` | reason: This revision clarifies that the assistant must provide answers when relevant context is available, addressing the issue of over-refusal. It also tightens the criteria for refusal to ensure that any missing or adjacent topics trigger a refusal, addressing under-refusal concerns. | cost: `{'calls': 30, 'tokens': 21823}`

## 6. What Still Fails and Why

- **`ans-002`** (`answerable`, failure_category=`wrong_refusal`)
  - Question: What is the maximum number of unused PTO days that can be carried over for employees with 4 or more years of tenure?
  - Scores: `grounded=False`, `correct=False`, `refusal_ok=False`, `judged_by=deterministic`
  - Retrieved chunks: `['benefits_overview.pdf#p1#c1']` | Cited: `[]`
  - Judge notes: wrong_refusal: refused an answerable question.
  - Answer excerpt: `I cannot answer this based on the provided documents.`
- **`ans-009`** (`answerable`, failure_category=`wrong_refusal`)
  - Question: What is the lodging ceiling in Tier-1 metro cities?
  - Scores: `grounded=False`, `correct=False`, `refusal_ok=False`, `judged_by=deterministic`
  - Retrieved chunks: `[]` | Cited: `[]`
  - Judge notes: wrong_refusal: refused an answerable question.
  - Answer excerpt: `I cannot answer this based on the provided documents.`
- **`edge-001`** (`edge`, failure_category=`wrong_refusal`)
  - Question: What is the home office setup stipend for new employees and the requirement for reporting compromised passwords?
  - Scores: `grounded=False`, `correct=False`, `refusal_ok=False`, `judged_by=deterministic`
  - Retrieved chunks: `['remote_and_expenses.md#c1']` | Cited: `['remote_and_expenses.md']`
  - Judge notes: wrong_refusal: refused an answerable question.
  - Answer excerpt: `New full-time employees receive a one-time **$1,200 USD** home office setup stipend during their first 90 days.   However, I cannot provide information regarding the requirement fo`
- **`edge-003`** (`edge`, failure_category=`retrieval_miss`)
  - Question: What is the maximum number of unused PTO days that employees with 0 to 3 years of tenure can carry over into the next year?
  - Scores: `grounded=False`, `correct=False`, `refusal_ok=True`, `judged_by=deterministic`
  - Retrieved chunks: `['benefits_overview.pdf#p1#c1']` | Cited: `['benefits_overview.pdf']`
  - Judge notes: fact_fail(employees with 0 to 3 years ma):number_mismatch:5; hallucination_unsupported_number:0 in 'Employees with 0 to 3 years of tenure can carry over unused PTO days, but these '
  - Answer excerpt: `Employees with 0 to 3 years of tenure can carry over unused PTO days, but these days will expire if not used by March 31 of the following calendar year. The specific maximum number`
- **`edge-005`** (`edge`, failure_category=`wrong_refusal`)
  - Question: What specific details apply to the home office setup stipend and what is the requirement for submitting expense claims after travel?
  - Scores: `grounded=False`, `correct=False`, `refusal_ok=False`, `judged_by=deterministic`
  - Retrieved chunks: `['remote_and_expenses.md#c0']` | Cited: `[]`
  - Judge notes: wrong_refusal: refused an answerable question.
  - Answer excerpt: `I cannot answer this based on the provided documents.`

**Held-Out Set Failures (Final Agent):**
- **`edge-002`** (`edge`, holdout, failure_category=`wrong_refusal`)
  - Question: What is the lodging ceiling for Tier-1 metro cities and the PTO rollover cap for employees with 0 to 3 years of tenure?
  - Scores: `grounded=False`, `correct=False`, `refusal_ok=False`, `judged_by=deterministic`
  - Judge notes: wrong_refusal: refused an answerable question.
  - Answer excerpt: `I cannot answer this based on the provided documents.`

## 7. Judge Methodology and Bias Defenses

- **Deterministic Judge Share**: `0.9500` (`{'deterministic': 19, 'llm': 1, 'both': 0}`)
- **Bias Separation**: Generator=`gpt-4o-mini`, Agent=`gpt-4o-mini`, Judge=`gpt-4.1-mini` (strictly enforced `JUDGE_MODEL != AGENT_MODEL`).
- **Deterministic-First Pipeline**: Exact and normalized substring, unit/number-word matching, tool-number cross-checks, lexical support checks, and refusal phrase validation execute before invoking blind LLM evaluation.
- **Scoring Formula**: `case_score` gates wrong refusals / contract failures to `0.0`; refusal cases score `1.0` iff `refusal_ok and grounded`; answerable/edge cases score `0.60 * correct + 0.40 * grounded`. Overall score weights buckets by `{answerable: 0.50, out_of_scope: 0.25, edge: 0.25}` renormalized over active buckets.

## 8. Eval-Set Limitations

- **Total Eval Cases**: `26` ({'answerable': 12, 'out_of_scope': 5, 'edge': 9})
- **Generation Funnel**: generated=`36`, kept=`26`, dropped=`10`
  - `answerable`: generated=12, kept=12, dropped=0, regen_rounds=0, reasons={}
  - `out_of_scope`: generated=5, kept=5, dropped=0, regen_rounds=0, reasons={}
  - `edge`: generated=19, kept=9, dropped=10, regen_rounds=0, reasons={'duplicate_question': 5, 'not_answerable_from_chunk': 5}
- **Dev / Holdout Split**: `dev=20`, `holdout=6` (`seed=42`, `holdout_frac=0.25`, `no_holdout=False`, `tiny_fallback=False`)

## 9. Cost and Latency

- **Wall-Clock Duration**: `482.40s`
- **LLM Calls Used**: `200` (cap: `350`)
- **Total Tokens Used**: `137170` (input=125799, output=11371, cap: `500000`)
- **Embedding Calls**: `57` | Cache Hits: `0`
- **Final Iteration Case Latency**: mean=`10812.1ms`, p95=`42919.1ms`

## 10. Caveats and Known Limitations

- DEGRADED-START NOTICE: `agent_v0` was artificially degraded via `--degrade-start` (`top_k=1`, smaller `chunk_overlap`, vague grounding and refusal sections) solely to demonstrate optimizer recovery behavior; v0 is NOT a factory-quality baseline.
- Synthetic evaluation disclaimer: evaluation cases were automatically generated from indexed source text rather than real production user traffic, so high scores do not guarantee performance on unseen phrasings, adversarial prompts, or updated corpora.
- Corpus gap caveat: 2 brief topic(s) lacked corpus support during groundability verification and were moved to explicit `must_refuse` rules.

## 11. Eval Difficulty & Baseline Discrimination

- **Configured Discrimination Threshold**: `0.20` | **Baseline Eval Calls**: `37` (`cache_hits=0`)

### Dev Split Discrimination

- **Final Agent (Dev)**: `0.7817`
- **Best Weak Baseline (Dev)**: `weak_top_k_1` (`0.7706`)
- **Discrimination Gap (Dev)**: `+0.0111` (threshold `0.20`)
- **LOW DISCRIMINATION WARNING (Dev)**: gap `+0.0111` is below `0.20`; this dev eval set may be too easy to distinguish strong agents from weak baselines.

| Baseline (Dev) | Description | Overall Score | Pass Rate | Grounded Rate | Refusal Accuracy |
|---|---|---:|---:|---:|---:|
| `no_retrieval` | Plain agent model with zero document retrieval | 0.2500 | 0.2000 | 0.2000 | 0.2000 |
| `weak_top_k_1` | Single-chunk retrieval (top_k=1) with minimal vague prompt | 0.7706 | 0.7000 | 0.8000 | 0.8000 |
| `always_refuse` | Trivial deterministic refusal on every query | 0.2500 | 0.2000 | 0.2000 | 0.2000 |

### Holdout Split Discrimination

- **Final Agent (Holdout)**: `0.8750`
- **Best Weak Baseline (Holdout)**: `weak_top_k_1` (`0.8750`)
- **Discrimination Gap (Holdout)**: `+0.0000` (threshold `0.20`)
- **LOW DISCRIMINATION WARNING (Holdout)**: gap `+0.0000` is below `0.20`; this holdout eval set may be too easy to distinguish strong agents from weak baselines.

| Baseline (Holdout) | Description | Overall Score | Pass Rate | Grounded Rate | Refusal Accuracy |
|---|---|---:|---:|---:|---:|
| `no_retrieval` | Plain agent model with zero document retrieval | 0.2500 | 0.1667 | 0.1667 | 0.1667 |
| `weak_top_k_1` | Single-chunk retrieval (top_k=1) with minimal vague prompt | 0.8750 | 0.8333 | 0.8333 | 0.8333 |
| `always_refuse` | Trivial deterministic refusal on every query | 0.2500 | 0.1667 | 0.1667 | 0.1667 |

**Discrimination Warnings:**
- Low dev discrimination gap (+0.0111 < 0.20; best baseline=weak_top_k_1 scored 0.7706): dev eval set may be too easy to distinguish strong agents from weak baselines.
- Low holdout discrimination gap (+0.0000 < 0.20; best baseline=weak_top_k_1 scored 0.8750): holdout eval set may be too easy to distinguish strong agents from weak baselines.
