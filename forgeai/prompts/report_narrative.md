<!--
Purpose: Generate a concise, honest 3-5 sentence executive summary narrative for the final ForgeAI run report without masking failures, rollbacks, or caveats.
Inputs: {{brief}}, {{stop_reason}}, {{overall_score}}, {{pass_rate}}, {{iterations_count}}, {{remaining_failures_count}}, {{key_caveats}}
Expected output schema: Plain markdown prose paragraph (3-5 concise sentences; no headings or code fences).
Known failure modes:
- Claiming production readiness when synthetic evals or remaining failures exist.
- Inventing scores, case counts, or fixes not present in the supplied inputs.
-->

Write a concise, objective executive summary (3 to 5 sentences, plain prose without headings) for a completed ForgeAI build-and-optimize run.

Strict rules:
1. State ONLY numbers and facts supplied below; do not invent metrics, domains, or fixes.
2. Explicitly mention the final `overall_score`, `pass_rate`, optimization `stop_reason`, and `remaining_failures_count`.
3. Explicitly note key caveats (such as synthetic evaluation limits, ungrounded brief topics, or budget stops when present) rather than overclaiming readiness.

Inputs:
- User Brief: {{brief}}
- Stop Reason: {{stop_reason}}
- Final Overall Score: {{overall_score}}
- Final Pass Rate: {{pass_rate}}
- Optimization Iterations Run: {{iterations_count}}
- Remaining Failing Cases: {{remaining_failures_count}}
- Key Caveats: {{key_caveats}}
