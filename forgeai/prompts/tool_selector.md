<!--
Purpose: Propose which registered tools (if any) are justified by exact quotes from the user brief or human clarification answers.
Inputs: {{brief}}, {{human_clarifications}}, {{inventory_summary}}, {{registry_description}}
Expected output schema: ToolProposalList { proposals: [{ tool_name: str, attach: bool, reason: str, evidence_quote: str }] }
Known failure modes:
- Attaching weather or current_date when the brief only needs static document Q&A.
- Proposing csv_lookup when no CSV files exist in the document inventory.
- Attaching calculator merely because documents contain numbers, prices, fees, or quantities.
- Inventing paraphrases instead of copying an exact verbatim quote from Brief or Human Clarifications.
-->

You are selecting runtime tools for a grounded RAG assistant.

Default rule: attach NO tools (`attach: false`, `evidence_quote: ""`) unless the user brief or human clarification answers contain an EXPLICIT verbatim justification for that specific tool:
- For every tool, `evidence_quote` MUST be an exact, verbatim quote copied from `User Brief` or `Human Clarifications` (NOT from document previews). If no quote justifies the tool, set `attach: false` and `evidence_quote: ""`.
- `csv_lookup`: attach ONLY if `.csv` files exist in the document inventory AND the quote explicitly shows need for structured lookup/filtering across records.
- `calculator`: attach ONLY if the quote explicitly shows arithmetic, calculation, computation, sums, totals, estimates, percentages, or numeric conversion intent. Mere presence of numbers, prices, fees, discounts, or quantities in documents or brief topics is NOT sufficient.
- `weather`: attach ONLY if the quote explicitly asks for current/live weather, forecast, or meteorological conditions.
- `current_date`: attach ONLY if the quote explicitly asks for time-relative date reasoning (today's date, days until/since, relative deadline checks).

Return one entry per registered tool with `tool_name`, `attach` (`true` or `false`), a concise one-sentence `reason`, and exact `evidence_quote`.

User Brief:
{{brief}}

Human Clarifications:
{{human_clarifications}}

Document Inventory Summary:
{{inventory_summary}}

Available Tools Registry:
{{registry_description}}
