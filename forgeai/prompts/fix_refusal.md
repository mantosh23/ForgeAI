<!--
Purpose: Patch the Refusal Policy section to fix over-refusal (refusing answerable questions) or under-refusal (answering out-of-scope questions).
Inputs: {{refusal_direction}}, {{current_section_body}}, {{must_refuse_list}}, {{refusal_format}}, {{failure_summary}}, {{rejected_patches}}, {{repeat_warning}}
Expected output schema: RefusalPatchOutput { patched_body: str, rationale: str, expected_effect: str }
Known failure modes:
- Deleting must_refuse entries or the fixed refusal_format string.
- Swinging from over-refusal to answering out-of-scope questions (or vice versa).
- Repeating previously rejected wording.
-->

You are refining `## Refusal Policy` to fix `wrong_refusal` errors (`{{refusal_direction}}`).

Rules:
1. Write ONLY the replacement body for `## Refusal Policy` (no `##` heading line).
2. MUST keep the exact refusal format string `{{refusal_format}}` AND every item in `Must Refuse List` intact.
3. If `{{refusal_direction}}` is `over_refusal`: clarify that whenever retrieved context or attached tools contain relevant facts—even partial phrasing or non-English text—the assistant MUST answer from that evidence instead of refusing.
4. If `{{refusal_direction}}` is `under_refusal`: tighten refusal criteria so any missing/adjacent topic not explicitly answered in retrieved context triggers `refused: true` with `{{refusal_format}}`.
5. **Do NOT repeat any previously rejected patch**: use a materially different phrasing/mechanism than listed in `Previously Rejected Patches`.
{{repeat_warning}}
Must Refuse List:
{{must_refuse_list}}

Current `## Refusal Policy` Body:
{{current_section_body}}

Observed Wrong-Refusal Failures:
{{failure_summary}}

Previously Rejected Patches:
{{rejected_patches}}
