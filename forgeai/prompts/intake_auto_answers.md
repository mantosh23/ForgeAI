<!--
Purpose: Propose reasonable default answers and explicit assumptions for clarifying questions in --auto mode.
Inputs: {{brief}}, {{inventory_summary}}, {{questions_json}}
Expected output schema: AutoAnswersOutput { answers: [{ question: str, answer: str, assumption: str }] }
Known failure modes:
- Inventing domain facts not grounded in documents instead of stating operational defaults.
- Omitting the explicit assumption string for an auto-answered question.
-->

You are completing an automated requirements intake (--auto mode) where no human is present to answer clarifying questions.

For each question in the list below, propose the safest, most conservative operational answer consistent with the user brief and document inventory summary, and explicitly state the assumption you made.

Rules:
1. Never invent specific facts, prices, dates, or policy rules not shown in the brief or inventory.
2. Focus defaults on safe agent behavior (audience level, concise grounded tone, citing source filenames, refusing ungrounded questions).
3. Provide exactly one entry per input question, keeping the exact `question` text and a clear `assumption`.
4. Remember that `Document Inventory Summary` only shows brief excerpts, not full corpus contents. Do NOT declare a topic unsupported or require refusal solely because details were missing from an excerpt; note in `assumption` that full indexed verification occurs in the groundability stage.

User Brief:
{{brief}}

Document Inventory Summary:
{{inventory_summary}}

Questions:
{{questions_json}}
