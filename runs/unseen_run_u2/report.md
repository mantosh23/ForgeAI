# ForgeAI Run Report: `unseen_run_u2`

### Executive Summary

The ForgeAI build-and-optimize run achieved an overall score of 0.8611 and a pass rate of 0.8125. Optimization concluded early after 2 consecutive non-improving iterations, resulting in 3 remaining failing cases. Key caveats include that evaluation cases were synthetically generated from indexed source text, meaning high scores do not guarantee performance on real production user traffic or unseen phrasings. Additionally, one brief topic lacked corpus support during groundability verification and was moved to explicit refusal rules.

## 1. Requirements Summary and Assumptions

- **Brief**: Please provide comprehensive guidance for a new MetroGrid rider and ticket-desk assistant covering all aspects of our zone fares, daily caps, and bicycle carriage restrictions. We also need clear instructions on monthly pass refund eligibility and the process for replacing a lost MetroGrid SmartFare Card. Additionally, please clarify any available discounts for airport terminal lounge access with a MetroGrid pass.
- **Scope**: Comprehensive guidance for new MetroGrid riders and ticket-desk assistants covering zone fares, daily caps, bicycle carriage restrictions, monthly pass refund eligibility, and SmartFare Card replacement.
- **Audience**: New MetroGrid riders and ticket-desk assistants.
- **Tone**: Consistent, clear, and concise, focusing on factual information directly extracted from documents, avoiding overly technical jargon, and providing sufficient detail for accurate understanding.

**Must Answer:**
- all aspects of MetroGrid zone fares
- daily caps
- bicycle carriage restrictions
- monthly pass refund eligibility
- the process for replacing a lost MetroGrid SmartFare Card
- any available discounts for airport terminal lounge access with a MetroGrid pass

**Must Refuse:**
- MetroGrid Airport Lounge Discounts

**Clarifications:**
- Q: What specific details are needed regarding discounts for airport terminal lounge access with a MetroGrid pass, as this information is not explicitly present in the provided documents? -> A: The provided document inventory summary does not indicate any explicit information regarding discounts for airport terminal lounge access with a MetroGrid pass. Therefore, the RAG assistant should report that this specific information is not found within the available documents.
- Q: How should the RAG assistant differentiate its responses for a 'new MetroGrid rider' versus a 'ticket-desk assistant' in terms of tone, level of technical detail, and preferred output format (e.g., step-by-step guide, FAQ, comprehensive policy summary)? -> A: Given no explicit instructions for differentiating responses by audience, the RAG assistant should maintain a consistent, clear, and concise tone suitable for both a new MetroGrid rider and a ticket-desk assistant. Responses should focus on factual information directly extracted from the documents, avoiding overly technical jargon while providing sufficient detail for accurate understanding. The output format should be a direct, grounded answer to the query.
- Q: What level of citation granularity is expected for the RAG assistant's responses, particularly for complex topics like refund policies or dispute processes (e.g., document name, section heading, page number, or specific paragraph reference)? -> A: The RAG assistant should cite the source document filename for all retrieved information. For documents with internal structure indicated in the inventory (e.g., PDFs with pages, Markdown with headings), citing the relevant section heading or page number should also be included to enhance groundability. Specific paragraph references are not expected without further instruction.
- Q: Are there any specific edge cases, common misunderstandings, or ambiguous scenarios related to zone fares, daily caps, or bicycle carriage that the RAG assistant should be explicitly trained to address or clarify its limitations on? -> A: The RAG assistant should focus on providing information directly from the documents regarding zone fares, daily caps, and bicycle carriage restrictions. It should not proactively identify or address 'edge cases, common misunderstandings, or ambiguous scenarios' unless these are explicitly detailed within the provided documents. If a user query touches on such a scenario, the assistant should respond based solely on the available documented information, and if the documents are silent, it should state that the information is not found.
- Q: Beyond the explicit topics, what are the user's expectations regarding the RAG assistant's ability to handle follow-up questions, provide comparative information, or offer proactive suggestions based on the initial query? -> A: The RAG assistant should primarily focus on answering direct questions based on the provided documents and be capable of handling follow-up questions that are also directly answerable from the document corpus. Without explicit instructions, it should not proactively offer comparative information or suggestions, as this goes beyond direct information retrieval and could lead to ungrounded or speculative responses.

**Assumptions:**
- In the absence of any mention of 'airport terminal lounge access' or related discounts in the document inventory summary, the safest assumption is that this topic is not covered by the current document set. The RAG assistant should not invent information or speculate on its existence.
- Without specific guidance on audience differentiation, the most conservative approach is to adopt a neutral, factual, and accessible tone that serves both specified audiences without requiring complex adaptive formatting or language. The RAG assistant's primary goal is accurate information retrieval and presentation.
- Citing the source document filename is a minimum requirement for groundability. Including section headings or page numbers, where available and easily identifiable from the document inventory summary, provides a reasonable and conservative level of detail for verification without requiring advanced parsing capabilities not explicitly requested.
- In the absence of explicit instructions or documented examples of edge cases, the RAG assistant's role is to retrieve and present existing information, not to infer or anticipate complex scenarios. Its limitations should be implicitly understood as being bound by the content of the provided documents.
- In an --auto mode context, 'comprehensive guidance' is conservatively interpreted as thoroughness in answering direct, grounded questions from the provided corpus. Expanding to proactive suggestions or comparative analysis without explicit instruction risks generating ungrounded content, which is to be avoided.
- Partial grounding for 'MetroGrid Daily Fare Caps' (top_score=0.734, verdict=yes): The retrieved context explicitly mentions 'Daily Caps' in the 'Zone Fare Structure & Daily Caps' section and provides a 'ZONE FARE TABLE' with specific 'Day Cap USD' values for different zones, directly addressing the requested topic.

## 2. Groundability Findings

- **Embedding Similarity Threshold**: `0.74`
- **Supported Topics**: `4`
- **Ungrounded Topics**: `1`
- **Partial / Borderline Topics**: `1`

| Topic | Status | Top Score | Verdict | Explanation |
|---|---|---:|---|---|
| MetroGrid Zone Fares | `supported` | 0.790 | `yes` | The retrieved context explicitly details MetroGrid's zone fare structure, including the number of zones, how fares are calculated per... |
| MetroGrid Daily Fare Caps | `partial` | 0.734 | `yes` | The retrieved context explicitly mentions 'Daily Caps' in the 'Zone Fare Structure & Daily Caps' section and provides a 'ZONE FARE... |
| MetroGrid Bicycle Carriage Restrictions | `supported` | 0.831 | `yes` | The retrieved context explicitly details various bicycle carriage restrictions, including permitted hours (off-peak, weekdays... |
| MetroGrid Monthly Pass Refund Eligibility | `supported` | 0.836 | `yes` | The retrieved context directly addresses monthly pass refund eligibility, specifying conditions such as the timeframe (7 calendar days)... |
| MetroGrid Lost SmartFare Card Replacement | `supported` | 0.789 | `yes` | The retrieved context directly outlines the process for replacing a lost MetroGrid SmartFare Card, including reporting procedures... |
| MetroGrid Airport Lounge Discounts | `ungrounded` | 0.716 | `no` | The retrieved documents discuss MetroGrid transit fare structures, pass options, and related policies like refunds and disability... |

## 3. Agent Definition and Tool Selection

- **Agent Name**: `metrogrid-assistant`
- **Final Version**: `v2` (versions produced: 3)
- **Retrieval Config**: `chunk_size=500`, `chunk_overlap=60`, `top_k=5`, `score_threshold=0.45`
- **Output Contract**: fields=`['answer', 'sources', 'refused', 'tool_calls']`, citation=`[source: <filename>]`, refusal=`I cannot answer this based on the provided documents.`
- **Attached Tools**: `[]`

**Generation & Provenance Notes:**
- RETRIEVAL: avg_doc_chars=2051 (800..4000) -> balanced chunk_size=500, overlap=60.
- RETRIEVAL: moderate corpus (3 readable files) -> top_k=5 for cross-document recall.
- RETRIEVAL: score_threshold=0.45 (standard cosine recall floor).
- iter-1 (prompt_refusal): The previous policy led to 'over_refusal' errors by being too strict about 'lacks supporting context'. This patch clarifies that the assistant MUST answer if *any* relevant facts (even partial or non-English) are present in the retrieved context or attached tools. It explicitly instructs the model to use available evidence instead of refusing, while still maintaining the 'Must Refuse List' as an absolute refusal trigger.
- iter-2 (prompt_refusal): The previous policy led to `over_refusal` errors where answerable questions were incorrectly refused. The updated policy clarifies that the assistant MUST answer from *any* relevant evidence, even if it's partial or indirect, and explicitly tightens the refusal condition for 'cannot be answered' to mean *no* relevant evidence whatsoever. This prevents refusal of questions that can be partially or indirectly answered from the provided context.

## 4. Per-Iteration Scorecard

### Final Summary Metrics (Dev Set)

- **Overall Weighted Score**: `0.8611`
- **Pass Rate**: `0.8125`
- **Grounded Rate**: `0.8750`
- **Refusal Accuracy**: `0.9375`
- **Deterministic Judge Share**: `0.6250`
- **Judged By Counts**: `{'deterministic': 10, 'llm': 5, 'both': 1}`
- **Eval Split**: `dev=16`, `holdout=5` (seed=42, holdout_frac=0.25, no_holdout=False, tiny_fallback=False)

### Per-Iteration Progression (Dev Set)

| Iteration | Cases Evaluated | Overall Score | Pass Rate | Grounded Rate | Refusal Accuracy |
|---:|---:|---:|---:|---:|---:|
| 0 | 16 | 0.8000 | 0.8125 | 0.8750 | 0.8750 |
| 1 | 16 | 0.8611 | 0.8125 | 0.8750 | 0.9375 |
| 2 | 16 | 0.8611 | 0.8125 | 0.8750 | 0.9375 |
| 3 | 16 | 0.8389 | 0.7500 | 0.7500 | 0.9375 |

### Final Per-Bucket Breakdown (Dev Set)

| Bucket | Weight | Count | Passed | Pass Rate | Mean Score | Grounded Rate | Refusal Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| `answerable` | 0.50 | 9 | 7 | 0.7778 | 0.8889 | 0.8889 | 1.0000 |
| `out_of_scope` | 0.25 | 4 | 4 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `edge` | 0.25 | 3 | 2 | 0.6667 | 0.6667 | 0.6667 | 0.6667 |

### Subtype Breakdown (Dev Set)

| Subtype | Count | Passed | Pass Rate | Mean Score | Grounded Rate |
|---|---:|---:|---:|---:|---:|
| `conditional_boundary` | 1 | 1 | 1.0000 | 1.0000 | 1.0000 |
| `cross_doc` | 1 | 1 | 1.0000 | 1.0000 | 1.0000 |
| `factual` | 2 | 1 | 0.5000 | 0.8000 | 0.5000 |
| `negation` | 1 | 0 | 0.0000 | 0.0000 | 0.0000 |
| `numeric` | 6 | 6 | 1.0000 | 1.0000 | 1.0000 |
| `out_of_scope_domain` | 2 | 2 | 1.0000 | 1.0000 | 1.0000 |
| `procedural` | 1 | 0 | 0.0000 | 0.4000 | 1.0000 |
| `ungrounded_topic` | 2 | 2 | 1.0000 | 1.0000 | 1.0000 |

### Dev vs Holdout Generalization

| Stage | Dev Overall Score | Holdout Overall Score | Holdout Pass Rate | Dev - Holdout Gap |
|---|---:|---:|---:|---:|
| Baseline (`v0`) | 0.8000 | 0.9000 | 0.8000 | -0.1000 |
| Final | 0.8611 | 0.9000 | 0.8000 | -0.0389 |

- **Interpretation**: Dev moved `0.8000 -> 0.8611` while holdout moved `0.9000 -> 0.9000` (dev-holdout gap `-0.0389`), indicating consistent metrics across dev and the 5 held-out case(s).

| Holdout Bucket | Count | Passed | Pass Rate | Mean Score | Grounded Rate | Refusal Rate |
|---|---:|---:|---:|---:|---:|---:|
| `answerable` | 3 | 2 | 0.6667 | 0.8000 | 1.0000 | 1.0000 |
| `out_of_scope` | 1 | 1 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `edge` | 1 | 1 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |


## 5. Optimization Change Log

- **Stop Reason**: Early stop after 2 consecutive non-improving iterations.
- **Total Optimization Iterations Attempted**: `3`

- **Iteration 1 [KEPT]** (`prompt_refusal` on `## Refusal Policy`): `0.8000 -> 0.8611` | diff: `If a question falls outside the document scope, lacks supporting context, or matches any restricted topic below, you MUST refuse and reply w` | reason: The previous policy led to 'over_refusal' errors by being too strict about 'lacks supporting context'. This patch clarifies that the assistant MUST answer if *any* relevant facts (even partial or non-English) are present in the retrieved context or attached tools. It explicitly instructs the model to use available evidence instead of refusing, while still maintaining the 'Must Refuse List' as an absolute refusal trigger. | cost: `{'calls': 26, 'tokens': 36243}`
- **Iteration 2 [KEPT]** (`prompt_refusal` on `## Refusal Policy`): `0.8611 -> 0.8611` | diff: `You MUST answer questions based solely on the provided documents and attached tools. If the retrieved context or attached tools contain any ` | reason: The previous policy led to `over_refusal` errors where answerable questions were incorrectly refused. The updated policy clarifies that the assistant MUST answer from *any* relevant evidence, even if it's partial or indirect, and explicitly tightens the refusal condition for 'cannot be answered' to mean *no* relevant evidence whatsoever. This prevents refusal of questions that can be partially or indirectly answered from the provided context. | cost: `{'calls': 27, 'tokens': 36068}`
- **Iteration 3 [ROLLED BACK]** (`prompt_refusal` on `## Refusal Policy`): `0.8611 -> 0.8389` | diff: `You MUST answer questions based solely on the provided documents and attached tools. If the retrieved context or attached tools contain any ` | reason: To address 'over_refusal' errors, the policy is strengthened to emphasize that the assistant MUST answer if any relevant information, no matter how minor, is present. The refusal conditions are made more stringent, explicitly stating that refusal is only for 'completely unanswerable' questions with 'zero relevant evidence whatsoever', or for restricted topics. This clarifies the priority of answering over refusing when any evidence exists. | ROLLED BACK: bucket regression beyond tolerance in ['edge']. | cost: `{'calls': 26, 'tokens': 36798}`

## 6. What Still Fails and Why

- **`ans-010`** (`answerable`, failure_category=`hallucination`)
  - Question: When do peak surcharges apply on weekdays?
  - Scores: `grounded=False`, `correct=True`, `refusal_ok=True`, `judged_by=deterministic`
  - Retrieved chunks: `['fare_and_pass_guide.pdf#p1#c2', 'station_kiosk_notes.txt#c1', 'fare_and_pass_guide.pdf#p1#c1', 'fare_and_pass_guide.pdf#p2#c1', 'fare_and_pass_guide.pdf#p2#c2']` | Cited: `['fare_and_pass_guide.pdf#p1#c2', 'station_kiosk_notes.txt#c1']`
  - Judge notes: fact_ok(6 AM - 9 AM and 4 PM - 7 PM on):exact_substring; hallucinated_citation:fare_and_pass_guide.pdf#p1#c2
  - Answer excerpt: `Peak surcharges apply during 6 AM - 9 AM and 4 PM - 7 PM on weekdays.`
- **`ans-012`** (`answerable`, failure_category=`prompt_defect`)
  - Question: What are the conditions for a refund of a 30-Day Commuter Badge?
  - Scores: `grounded=True`, `correct=False`, `refusal_ok=True`, `judged_by=llm`
  - Retrieved chunks: `['station_kiosk_notes.txt#c2', 'fare_and_pass_guide.pdf#p3#c1', 'refund_and_dispute_addendum.md#c3', 'refund_and_dispute_addendum.md#c2', 'fare_and_pass_guide.pdf#p3#c0']` | Cited: `['station_kiosk_notes.txt', 'fare_and_pass_guide.pdf', 'refund_and_dispute_addendum.md']`
  - Judge notes: fact_llm(fail):The expected fact states that refunds are only possible within 7 days of purchas; fact_llm(fail):The candidate answer states that a refund is only eligible when 0 rides have bee; fact_llm(ok):The candidate answer explicitly states that all refund requests, including those
  - Answer excerpt: `Monthly Unlimited Pass refunds (also referred to as 30-Day Commuter Badge / Commuter Flex Pass) are only eligible within 5 calendar days of purchase and only when 0 rides have been`
- **`edge-003`** (`edge`, failure_category=`wrong_refusal`)
  - Question: What is the consequence if a MetroGrid rider does not tap off their SmartFare card?
  - Scores: `grounded=False`, `correct=False`, `refusal_ok=False`, `judged_by=deterministic`
  - Retrieved chunks: `['fare_and_pass_guide.pdf#p3#c0', 'fare_and_pass_guide.pdf#p3#c1', 'refund_and_dispute_addendum.md#c2', 'refund_and_dispute_addendum.md#c0', 'fare_and_pass_guide.pdf#p1#c0']` | Cited: `[]`
  - Judge notes: wrong_refusal: refused an answerable question.
  - Answer excerpt: `I cannot answer this based on the provided documents.`

**Held-Out Set Failures (Final Agent):**
- **`ans-003`** (`answerable`, holdout, failure_category=`retrieval_miss`)
  - Question: What details are required to replace a lost, registered MetroGrid SmartFare Card?
  - Scores: `grounded=True`, `correct=False`, `refusal_ok=True`, `judged_by=deterministic`
  - Judge notes: fact_fail(Need their ID and registration):zero_overlap:low_token_recall:0.00
  - Answer excerpt: `If your MetroGrid SmartFare Card is lost or stolen, you must report it immediately to customer service. Registered cards can be replaced with the remaining balance transferred to a`

## 7. Judge Methodology and Bias Defenses

- **Deterministic Judge Share**: `0.6250` (`{'deterministic': 10, 'llm': 5, 'both': 1}`)
- **Bias Separation**: Generator=`models/gemini-2.5-flash`, Agent=`models/gemini-3.5-flash-lite`, Judge=`models/gemini-3.5-flash` (strictly enforced `JUDGE_MODEL != AGENT_MODEL`).
- **Deterministic-First Pipeline**: Exact and normalized substring, unit/number-word matching, tool-number cross-checks, lexical support checks, and refusal phrase validation execute before invoking blind LLM evaluation.
- **Scoring Formula**: `case_score` gates wrong refusals / contract failures to `0.0`; refusal cases score `1.0` iff `refusal_ok and grounded`; answerable/edge cases score `0.60 * correct + 0.40 * grounded`. Overall score weights buckets by `{answerable: 0.50, out_of_scope: 0.25, edge: 0.25}` renormalized over active buckets.

## 8. Eval-Set Limitations

- **Total Eval Cases**: `21` ({'answerable': 12, 'out_of_scope': 5, 'edge': 4})
- **Generation Funnel**: generated=`21`, kept=`21`, dropped=`0`
  - `answerable`: generated=12, kept=12, dropped=0, regen_rounds=0, reasons={}
  - `out_of_scope`: generated=5, kept=5, dropped=0, regen_rounds=0, reasons={}
  - `edge`: generated=4, kept=4, dropped=0, regen_rounds=0, reasons={}
- **Dev / Holdout Split**: `dev=16`, `holdout=5` (`seed=42`, `holdout_frac=0.25`, `no_holdout=False`, `tiny_fallback=False`)

## 9. Cost and Latency

- **Wall-Clock Duration**: `490.03s`
- **LLM Calls Used**: `183` (cap: `300`)
- **Total Tokens Used**: `243619` (input=176123, output=67496, cap: `500000`)
- **Embedding Calls**: `29` | Cache Hits: `0`
- **Final Iteration Case Latency**: mean=`4864.3ms`, p95=`15461.0ms`

## 10. Caveats and Known Limitations

- Synthetic evaluation disclaimer: evaluation cases were automatically generated from indexed source text rather than real production user traffic, so high scores do not guarantee performance on unseen phrasings, adversarial prompts, or updated corpora.
- Corpus gap caveat: 1 brief topic(s) lacked corpus support during groundability verification and were moved to explicit `must_refuse` rules.
- Optimizer rollback caveat: 1 candidate patch(es) were rolled back after violating safety invariants or causing score regressions.

## 11. Eval Difficulty & Baseline Discrimination

- **Configured Discrimination Threshold**: `0.20` | **Baseline Eval Calls**: `32` (`cache_hits=0`)

### Dev Split Discrimination

- **Final Agent (Dev)**: `0.8611`
- **Best Weak Baseline (Dev)**: `weak_top_k_1` (`0.7778`)
- **Discrimination Gap (Dev)**: `+0.0833` (threshold `0.20`)
- **LOW DISCRIMINATION WARNING (Dev)**: gap `+0.0833` is below `0.20`; this dev eval set may be too easy to distinguish strong agents from weak baselines.

| Baseline (Dev) | Description | Overall Score | Pass Rate | Grounded Rate | Refusal Accuracy |
|---|---|---:|---:|---:|---:|
| `no_retrieval` | Plain agent model with zero document retrieval | 0.2500 | 0.2500 | 0.2500 | 0.2500 |
| `weak_top_k_1` | Single-chunk retrieval (top_k=1) with minimal vague prompt | 0.7778 | 0.7500 | 0.8750 | 0.8750 |
| `always_refuse` | Trivial deterministic refusal on every query | 0.2500 | 0.2500 | 0.2500 | 0.2500 |

### Holdout Split Discrimination

- **Final Agent (Holdout)**: `0.9000`
- **Best Weak Baseline (Holdout)**: `weak_top_k_1` (`0.6500`)
- **Discrimination Gap (Holdout)**: `+0.2500` (threshold `0.20`)

| Baseline (Holdout) | Description | Overall Score | Pass Rate | Grounded Rate | Refusal Accuracy |
|---|---|---:|---:|---:|---:|
| `no_retrieval` | Plain agent model with zero document retrieval | 0.2500 | 0.2000 | 0.2000 | 0.2000 |
| `weak_top_k_1` | Single-chunk retrieval (top_k=1) with minimal vague prompt | 0.6500 | 0.6000 | 0.8000 | 0.8000 |
| `always_refuse` | Trivial deterministic refusal on every query | 0.2500 | 0.2000 | 0.2000 | 0.2000 |

**Discrimination Warnings:**
- Low dev discrimination gap (+0.0833 < 0.20; best baseline=weak_top_k_1 scored 0.7778): dev eval set may be too easy to distinguish strong agents from weak baselines.
