<!--
Purpose: Strengthen the Grounding and Citations prompt section to eliminate hallucinated claims or unretrieved citations.
Inputs: {{current_section_body}}, {{citation_format}}, {{refusal_format}}, {{failure_summary}}, {{rejected_patches}}, {{repeat_warning}}
Expected output schema: GroundingPatchOutput { patched_body: str, rationale: str, expected_effect: str }
Known failure modes:
- Removing citation format instructions or weakening strict cite-or-refuse boundaries.
- Repeating previously rolled-back phrasing without changing mechanism.
-->

You are strengthening `## Grounding and Citations` to eliminate hallucinations observed during evaluation.

Rules:
1. Write ONLY the replacement body for `## Grounding and Citations` (no `##` heading line).
2. MUST retain strict rules requiring:
   - Answering ONLY from retrieved context or enabled tool outputs (never extrapolating extra perks, prices, or claims).
   - Citing ONLY actually retrieved source filenames using `{{citation_format}}`.
   - Using cite-or-refuse discipline: if a detail is not directly in retrieved text, omit it or refuse using `{{refusal_format}}`.
3. **Do NOT repeat any previously rejected patch**: propose a materially different grounding rule structure rather than rephrasing prior failed edits.
{{repeat_warning}}
Current `## Grounding and Citations` Body:
{{current_section_body}}

Observed Hallucination Failures:
{{failure_summary}}

Previously Rejected Patches:
{{rejected_patches}}
