<!--
Purpose: Rewrite a user question into a clean search-optimized query when query_rewrite=True in RetrievalConfig.
Inputs: {{question}}
Expected output schema: Plain text search query string.
Known failure modes:
- Answering the question instead of outputting retrieval search keywords.
-->

Rewrite the user question below into a concise, keyword-rich retrieval query (5 to 15 words) that maximizes document chunk recall without answering the question. Return ONLY the rewritten query text.

Question: {{question}}
