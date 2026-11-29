<!--
Purpose: Tie-break failure classification when deterministic rules on trace and scores are ambiguous.
Inputs: {{question}}, {{answer}}, {{expected_facts}}, {{expected_sources}}, {{retrieved_chunk_ids}}, {{scores_json}}, {{judge_notes}}
Expected output schema: FailureClassification { category: "retrieval_miss" | "prompt_defect" | "hallucination" | "wrong_refusal" | "contract_violation" | "tool_error", reason: str }
Known failure modes:
- Blaming prompt_defect when expected chunks were never retrieved (retrieval_miss).
- Blaming retrieval_miss when chunks were present yet the model invented extra claims (hallucination).
-->

Classify the root failure category of this single RAG evaluation trace.

Categories:
- `retrieval_miss`: required source chunks/sources were not retrieved.
- `prompt_defect`: right chunks were retrieved, yet the answer missed facts or failed to follow context instructions.
- `hallucination`: answer asserted claims or citations unsupported by retrieved context.
- `wrong_refusal`: refused an answerable question or answered an out-of-scope question.
- `contract_violation`: output broke the required JSON schema contract.
- `tool_error`: failure caused by a broken or misused runtime tool call.

Question: {{question}}
Answer: {{answer}}
Expected Facts: {{expected_facts}}
Expected Sources: {{expected_sources}}
Retrieved Chunk IDs: {{retrieved_chunk_ids}}
Scores: {{scores_json}}
Judge Notes: {{judge_notes}}
