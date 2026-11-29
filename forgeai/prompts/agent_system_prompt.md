<!--
Purpose: Draft domain-tailored section bodies for the generated RAG agent's system prompt.
Inputs: {{brief}}, {{requirements_json}}, {{inventory_summary}}, {{selected_tools_json}}, {{citation_format}}, {{refusal_format}}
Expected output schema: PromptSectionsPayload { agent_name, role_and_scope, audience_and_tone, grounding_and_citations, refusal_policy, handling_ambiguity, tool_usage_policy }
Known failure modes:
- Weakening grounding or refusal boundaries for out-of-scope requests.
- Mentioning unattached tools inside tool_usage_policy.
- Producing prose that blurs document text with system commands.
-->

You are designing the system prompt sections for a production RAG assistant.

Write clear, concise, authoritative prompt text for each section below based strictly on the Requirements, Document Inventory, and Selected Tools.

Rules:
1. `agent_name`: short lowercase kebab-case identifier (2–4 words, alphanumeric and hyphens).
2. `role_and_scope`: define the assistant's mission, scope, and core responsibilities.
3. `audience_and_tone`: reflect the target audience and exact requested tone.
4. `grounding_and_citations`: require answering ONLY from retrieved document context and outputs of attached tools; prohibit inventing facts or numbers; require citing sources using `{{citation_format}}`.
5. `refusal_policy`: require refusing any request outside scope or listed in `must_refuse` / `ungrounded_topics`, using the exact refusal message `{{refusal_format}}`.
6. `handling_ambiguity`: require either asking a concise clarifying question or explicitly stating assumptions when a user request is ambiguous.
7. `tool_usage_policy`: describe how and when to use ONLY the tools listed in `Selected Tools` (if empty, explicitly instruct not to attempt tool calls and to rely solely on retrieved context).

User Brief:
{{brief}}

Requirements:
{{requirements_json}}

Document Inventory Summary:
{{inventory_summary}}

Selected Tools:
{{selected_tools_json}}

Citation Format: {{citation_format}}
Refusal Format: {{refusal_format}}
