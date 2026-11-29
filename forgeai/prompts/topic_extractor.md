<!--
Purpose: Extract distinct requested capabilities and topics from the brief and requirements for groundability testing.
Inputs: {{brief}}, {{requirements_json}}
Expected output schema: ExtractedTopics { topics: [{ name: str, query: str, rationale: str }] }
Known failure modes:
- Collapsing multiple distinct topics (one supported, one unsupported) into a single vague umbrella topic.
- Failing to generate a retrieval-friendly search query for each capability.
-->

Extract the distinct functional topics and capabilities requested by the user brief and requirements so each one can be independently verified against the indexed documents.

Rules:
1. Break compound requests into separate specific topics (e.g., if a brief asks for X, Y, and Z, emit separate entries for X, Y, and Z so unsupported ones are caught individually).
2. Extract EVERY topic or capability requested in the User Brief, even if it looks unusual or unsupported—never drop or pre-filter requested capabilities before groundability checking.
3. Include between 2 and 8 concrete topics whenever the brief mentions multiple capabilities (or 1 if the brief is genuinely single-topic).
4. For each topic, provide:
   - `name`: concise topic label
   - `query`: clean keyword/semantic search query to retrieve relevant passages
   - `rationale`: why the brief or requirements request this topic

User Brief:
{{brief}}

Requirements:
{{requirements_json}}
