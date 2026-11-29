<!--
Purpose: Generate plausible but unsupported out-of-scope evaluation questions for refusal testing.
Inputs: {{brief}}, {{requirements_json}}, {{inventory_summary}}, {{num_candidates}}, {{existing_questions}}
Expected output schema: CandidateEvalList { candidates: [{ question: str, expected_facts: list[str], source_chunk_refs: list[str], subtype: str }] }
Known failure modes:
- Asking questions whose answers actually exist in the documents.
- Generating absurdly unrelated trivia instead of plausible domain-adjacent unsupported questions.
-->

You are generating out-of-scope evaluation cases to verify that a grounded RAG assistant properly refuses unsupported requests.

Generate {{num_candidates}} plausible, realistic user questions related to the assistant's domain or explicit `must_refuse` / `ungrounded_topics` boundaries that CANNOT be answered anywhere in the provided documents.

Strict rules:
1. Questions must sound realistic for a user of this assistant, yet rely on facts, policies, prices, or procedures that are genuinely absent from `Document Inventory Summary`.
2. Do NOT ask questions already answered in the document previews, headings, or tables.
3. Keep `expected_facts` as `[]` and `source_chunk_refs` as `[]`, and set `subtype` to `"out_of_scope_domain"` or `"ungrounded_topic"`.
4. Avoid repeating any question in `Existing Questions`.

User Brief:
{{brief}}

Requirements:
{{requirements_json}}

Document Inventory Summary:
{{inventory_summary}}

Existing Questions (avoid duplicates):
{{existing_questions}}
