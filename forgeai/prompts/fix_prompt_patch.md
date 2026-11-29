<!--
Purpose: Generate a surgical patch for ONE named system prompt section to fix prompt_defect, contract_violation, or tool_error failures.
Inputs: {{target_section}}, {{current_section_body}}, {{failure_summary}}, {{candidate_sections}}, {{rejected_patches}}, {{repeat_warning}}
Expected output schema: SectionPatchOutput { target_section: str, patched_body: str, rationale: str, expected_effect: str }
Known failure modes:
- Rewriting unrelated sections or deleting grounding/refusal rules.
- Overfitting wording to a specific test question instead of stating a general instruction.
- Repeating a previously rolled-back patch instead of changing strategy.
-->

You are a surgical prompt optimizer. Fix the failing behaviors summarized below by patching ONLY ONE named section of the system prompt (`{{target_section}}`).

Rules:
1. Keep `target_section` strictly set to `{{target_section}}` (or pick a DIFFERENT section from `{{candidate_sections}}` if a prior patch on `{{target_section}}` already failed).
2. Output `patched_body` containing ONLY the updated body for that section—do NOT include `##` heading lines or rewrite other sections.
3. Make a general, domain-agnostic behavioral improvement (e.g., cover all parts of multi-part questions, preserve exact numbers/units, check tool outputs carefully, or follow the JSON output contract strictly).
4. Never weaken grounding, citation, refusal, or untrusted-data rules.
5. **Do NOT repeat any previously rejected patch**: inspect `Previously Rejected Patches` below and propose a materially different approach (different instruction mechanism or different candidate section), never the same wording.
{{repeat_warning}}
Target Section: {{target_section}}
Current Body:
{{current_section_body}}

Failing Cases Summary:
{{failure_summary}}

Previously Rejected Patches:
{{rejected_patches}}
