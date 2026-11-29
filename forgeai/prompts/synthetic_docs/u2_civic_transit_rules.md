<!--
Purpose: Generate unseen scenario U2 (Messy Regional Metro & SmartFare Transit Operations) containing a tabular PDF, messy Markdown/TXT notes, inconsistent terminology, and one cross-doc conflicting rule.
Inputs: None (self-contained specification).
Expected output schema: _GeneratedMessyScenario (brief, pdf_title, pdf_pages lines with aligned table columns, addendum_md, kiosk_notes_txt).
Known failure modes: Cleaning up terminology instead of preserving realistic inconsistencies, omitting aligned tabular fare rows in the PDF, or failing to include the explicit cross-document rule conflict.
-->

Generate a realistic, deliberately **messy** synthetic corpus and brief for **Scenario U2: MetroGrid Regional Transit & Fare Pass Policy**.

Requirements:
1. **`pdf_pages`**: Generate content for a **3-page PDF (`fare_and_pass_guide.pdf`)** formatted as lines of plain ASCII text suitable for monospace/Helvetica extraction (`pypdf`), including **explicit pipe-delimited or fixed-column fare & zone tables** (`Zone | Single Ride USD | Day Cap USD | Monthly Pass USD | Peak Surcharge`), rider eligibility tiers, bike-on-train boarding rules, and pass refund policy:
   - Specifically state inside Page 3 of the PDF: **"Monthly Unlimited Pass refunds are eligible within 7 calendar days of purchase if fewer than 3 rides have been tapped."**
2. **Inconsistent terminology across documents**:
   - Page 1-2 of PDF refers to `"MetroGrid SmartFare Card"`, `"Inter-Zone Transfer"`, and `"Commuter Flex Pass"`.
   - `station_kiosk_notes.txt` refers to the same items inconsistently as `"SmartFare Tap Badge"`, `"cross-boundary hop"`, and `"30-Day Commuter Badge"`.
   - `refund_and_dispute_addendum.md` refers to `"GridPass Token"` / `"Monthly Unlimited Pass"`, `"rail zone hop"`, and includes **ONE near-duplicate conflicting rule**:
     **"Update Note: Monthly Unlimited Pass refunds are only eligible within 5 calendar days of purchase and only when 0 rides have been recorded."**
   Also include minor realistic formatting messiness in `.txt` / `.md` (mixed bullet styles `*` vs `-`, capitalization inconsistencies, an informal "NOTE:" callout) while keeping core facts extractable and grounded.
3. **`brief`**: One 3-sentence brief asking for a MetroGrid rider & ticket-desk assistant covering zone fares & daily caps, bicycle carriage restrictions, monthly pass refund eligibility, lost-card replacement rules, AND **one unsupported topic**: **airport terminal lounge access discounts** (which MUST NOT appear anywhere in the 3 documents). Do NOT ask for arithmetic formulas or weather/date lookups.
