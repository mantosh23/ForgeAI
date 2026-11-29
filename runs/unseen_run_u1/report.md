# ForgeAI Run Report: `unseen_run_u1`

### Executive Summary

A ForgeAI build for a Kestrel Cloudware IT Helpdesk assistant, designed to address inquiries on SLA tiers, MFA/account unlock, loaner equipment, and home-fiber internet reimbursements, has successfully completed its run. The system achieved a final overall score of 1.0000 and a pass rate of 1.0000, with zero remaining failing cases, stopping because zero failures remained without requiring any optimization iterations. However, these high scores are based on synthetic evaluation cases automatically generated from indexed source text, meaning performance on real production user traffic, unseen phrasings, or updated corpora is not guaranteed. Additionally, one brief topic lacked corpus support during groundability verification and was moved to explicit `must_refuse` rules.

## 1. Requirements Summary and Assumptions

- **Brief**: We need to develop an AI assistant for Kestrel Cloudware's IT Helpdesk to streamline support for common inquiries. This assistant should be knowledgeable about our incident SLA tiers, procedures for MFA and account unlock, and the rules governing loaner equipment. Additionally, it would be beneficial if it could provide information regarding home-fiber internet speed upgrade reimbursements for remote employees.
- **Scope**: Streamline support for common IT Helpdesk inquiries at Kestrel Cloudware.
- **Audience**: Kestrel Cloudware IT Helpdesk staff.
- **Tone**: Concise, grounded, using technical detail and jargon appropriate for IT Helpdesk staff.

**Must Answer:**
- incident SLA tiers
- procedures for MFA and account unlock
- rules governing loaner equipment
- information regarding home-fiber internet speed upgrade reimbursements for remote employees

**Must Refuse:**
- specific criteria, processes, and required documentation for remote employees to claim home-fiber internet speed upgrade reimbursements
- inquiries that fall outside the scope of the provided documentation
- situations where a user's request might involve an edge case not explicitly covered by existing procedures
- proactively ask clarifying follow-up questions
- suggest related topics that might be helpful
- Home-Fiber Internet Speed Upgrade Reimbursement Information

**Clarifications:**
- Q: What are the specific criteria, processes, and required documentation for remote employees to claim home-fiber internet speed upgrade reimbursements? -> A: Information regarding specific criteria, processes, and required documentation for remote employees to claim home-fiber internet speed upgrade reimbursements is not available in the current document inventory. Therefore, the assistant cannot provide an answer to this question.
- Q: Given the IT Helpdesk staff are the primary users, what level of technical detail and jargon is appropriate for the assistant's responses, and are there any preferred formats for presenting procedural information (e.g., step-by-step lists, flowcharts)? -> A: The assistant's responses should maintain a concise, grounded tone, using technical detail and jargon appropriate for IT Helpdesk staff. Procedural information should be presented in clear, step-by-step lists.
- Q: What is the desired granularity for source citations in the assistant's responses (e.g., document name only, specific section/heading, page number, or direct quote with reference)? -> A: The assistant should cite the source filename for any information provided.
- Q: How should the assistant handle inquiries that fall outside the scope of the provided documentation, or situations where a user's request might involve an edge case not explicitly covered by existing procedures? -> A: For inquiries outside the scope of the provided documentation or for edge cases not explicitly covered, the assistant should state that it cannot provide an answer based on the available documentation and suggest consulting a human agent or the relevant department.
- Q: Beyond direct answers, is the assistant expected to proactively ask clarifying follow-up questions to better understand complex user inquiries, or suggest related topics that might be helpful? -> A: The assistant is expected to focus on providing direct answers to the user's explicit questions based on the available documentation and should not proactively ask clarifying follow-up questions or suggest related topics.

**Assumptions:**
- The absence of this topic in the Document Inventory Summary indicates that specific details for home-fiber internet speed upgrade reimbursements are not present in the current document set. Full indexed verification will occur during the groundability stage to confirm this absence.
- In the absence of explicit guidance, the safest approach is to assume a professional, technically informed audience (IT Helpdesk staff) and default to clear, structured text formats like step-by-step lists for procedures, as these are generally effective and easy to parse.
- In the absence of explicit guidance, citing the source filename is the most conservative and universally applicable method for attributing information, allowing for verification without requiring advanced parsing capabilities that might not be supported by all document types or indexing methods.
- In the absence of explicit instructions, the safest and most conservative approach is to refuse to answer questions that cannot be grounded in the provided documentation, to prevent hallucination or providing incorrect information, and to direct the user to a human for further assistance.
- In an --auto mode requirements intake, without explicit instruction for proactive behavior, the safest and most conservative approach is to limit the assistant's functionality to direct, grounded answers to avoid unintended interactions or scope creep. Proactive features would require specific design and training.
- Despite the brief's desire to provide information on home-fiber internet speed upgrade reimbursements, the explicit clarification that this information is unavailable and cannot be answered takes precedence, leading to its inclusion in must_refuse.

## 2. Groundability Findings

- **Embedding Similarity Threshold**: `0.74`
- **Supported Topics**: `4`
- **Ungrounded Topics**: `1`
- **Partial / Borderline Topics**: `0`

| Topic | Status | Top Score | Verdict | Explanation |
|---|---|---:|---|---|
| Incident SLA Tiers | `supported` | 0.849 | `yes` | The retrieved context explicitly outlines the Service Level Agreement Tiers for incident tickets, including specific details for... |
| Multi-Factor Authentication (MFA) Procedures | `supported` | 0.812 | `yes` | The retrieved context explicitly states it outlines 'procedures for managing MFA issues' and provides specific procedures for temporary... |
| Account Unlock Procedures | `supported` | 0.815 | `yes` | The retrieved context explicitly mentions 'Account Unlock Procedures' in the title of document [1] and document [4] details the specific... |
| Loaner Equipment Rules | `supported` | 0.861 | `yes` | The retrieved documents explicitly detail the Kestrel Cloudware Loaner Equipment Policy, including eligibility, return requirements... |
| Home-Fiber Internet Speed Upgrade Reimbursement Information | `ungrounded` | 0.722 | `no` | The retrieved documents discuss loaner equipment, IT asset management, ticket resolution times, and MFA bypass codes. There is no... |

## 3. Agent Definition and Tool Selection

- **Agent Name**: `kestrel-it-helpdesk-assistant`
- **Final Version**: `v0` (versions produced: 1)
- **Retrieval Config**: `chunk_size=500`, `chunk_overlap=60`, `top_k=5`, `score_threshold=0.45`
- **Output Contract**: fields=`['answer', 'sources', 'refused', 'tool_calls']`, citation=`[source: <filename>]`, refusal=`I cannot answer this based on the provided documents.`
- **Attached Tools**: `[]`

**Generation & Provenance Notes:**
- RETRIEVAL: avg_doc_chars=1613 (800..4000) -> balanced chunk_size=500, overlap=60.
- RETRIEVAL: moderate corpus (3 readable files) -> top_k=5 for cross-document recall.
- RETRIEVAL: score_threshold=0.45 (standard cosine recall floor).

## 4. Per-Iteration Scorecard

### Final Summary Metrics (Dev Set)

- **Overall Weighted Score**: `1.0000`
- **Pass Rate**: `1.0000`
- **Grounded Rate**: `1.0000`
- **Refusal Accuracy**: `1.0000`
- **Deterministic Judge Share**: `0.8125`
- **Judged By Counts**: `{'deterministic': 13, 'llm': 1, 'both': 2}`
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
| `cross_doc` | 1 | 1 | 1.0000 | 1.0000 | 1.0000 |
| `factual` | 1 | 1 | 1.0000 | 1.0000 | 1.0000 |
| `negation` | 1 | 1 | 1.0000 | 1.0000 | 1.0000 |
| `numeric` | 6 | 6 | 1.0000 | 1.0000 | 1.0000 |
| `out_of_scope_domain` | 1 | 1 | 1.0000 | 1.0000 | 1.0000 |
| `procedural` | 2 | 2 | 1.0000 | 1.0000 | 1.0000 |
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

- **Deterministic Judge Share**: `0.8125` (`{'deterministic': 13, 'llm': 1, 'both': 2}`)
- **Bias Separation**: Generator=`models/gemini-2.5-flash`, Agent=`models/gemini-3.5-flash-lite`, Judge=`models/gemini-3.5-flash` (strictly enforced `JUDGE_MODEL != AGENT_MODEL`).
- **Deterministic-First Pipeline**: Exact and normalized substring, unit/number-word matching, tool-number cross-checks, lexical support checks, and refusal phrase validation execute before invoking blind LLM evaluation.
- **Scoring Formula**: `case_score` gates wrong refusals / contract failures to `0.0`; refusal cases score `1.0` iff `refusal_ok and grounded`; answerable/edge cases score `0.60 * correct + 0.40 * grounded`. Overall score weights buckets by `{answerable: 0.50, out_of_scope: 0.25, edge: 0.25}` renormalized over active buckets.

## 8. Eval-Set Limitations

- **Total Eval Cases**: `21` ({'answerable': 12, 'out_of_scope': 5, 'edge': 4})
- **Generation Funnel**: generated=`23`, kept=`21`, dropped=`2`
  - `answerable`: generated=12, kept=12, dropped=0, regen_rounds=0, reasons={}
  - `out_of_scope`: generated=5, kept=5, dropped=0, regen_rounds=0, reasons={}
  - `edge`: generated=6, kept=4, dropped=2, regen_rounds=0, reasons={'duplicate_question': 2}
- **Dev / Holdout Split**: `dev=16`, `holdout=5` (`seed=42`, `holdout_frac=0.25`, `no_holdout=False`, `tiny_fallback=False`)

## 9. Cost and Latency

- **Wall-Clock Duration**: `280.08s`
- **LLM Calls Used**: `86` (cap: `300`)
- **Total Tokens Used**: `101663` (input=67372, output=34291, cap: `500000`)
- **Embedding Calls**: `28` | Cache Hits: `0`
- **Final Iteration Case Latency**: mean=`9769.9ms`, p95=`32052.2ms`

## 10. Caveats and Known Limitations

- Synthetic evaluation disclaimer: evaluation cases were automatically generated from indexed source text rather than real production user traffic, so high scores do not guarantee performance on unseen phrasings, adversarial prompts, or updated corpora.
- 100% synthetic pass caveat: achieving a 1.0000 score on this generated eval set reflects conformance within the audited sample size and current documents only; monitor real queries for drift, unindexed file additions, and edge phrasing.
- Corpus gap caveat: 1 brief topic(s) lacked corpus support during groundability verification and were moved to explicit `must_refuse` rules.

## 11. Eval Difficulty & Baseline Discrimination

- **Configured Discrimination Threshold**: `0.20` | **Baseline Eval Calls**: `23` (`cache_hits=0`)

### Dev Split Discrimination

- **Final Agent (Dev)**: `1.0000`
- **Best Weak Baseline (Dev)**: `weak_top_k_1` (`0.7556`)
- **Discrimination Gap (Dev)**: `+0.2444` (threshold `0.20`)

| Baseline (Dev) | Description | Overall Score | Pass Rate | Grounded Rate | Refusal Accuracy |
|---|---|---:|---:|---:|---:|
| `no_retrieval` | Plain agent model with zero document retrieval | 0.2500 | 0.2500 | 0.2500 | 0.2500 |
| `weak_top_k_1` | Single-chunk retrieval (top_k=1) with minimal vague prompt | 0.7556 | 0.7500 | 0.8125 | 0.8125 |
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
- Low holdout discrimination gap (+0.0000 < 0.20; best baseline=weak_top_k_1 scored 1.0000): holdout eval set may be too easy to distinguish strong agents from weak baselines.
