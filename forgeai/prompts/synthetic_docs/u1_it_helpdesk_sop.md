<!--
Purpose: Generate unseen scenario U1 (Corporate IT Helpdesk & Workstation Support SOPs) as a clean short plain-text corpus plus brief.
Inputs: None (self-contained specification).
Expected output schema: _GeneratedTextScenario (brief plus 3 plain .txt documents).
Known failure modes: Accidentally adding CSV tables, arithmetic calculation problems, weather/date questions, or contradicting the unsupported brief topic.
-->

Generate a realistic, internally consistent synthetic documentation set and user brief for **Scenario U1: Internal IT Helpdesk & Workstation Support** at a mid-sized software firm (**Kestrel Cloudware**, NOT mentioning any HR/payroll/maritime concepts).

Requirements:
1. Output **exactly 3 short plain-text `.txt` documents** (no Markdown formatting, no CSV, no JSON tables — clean plain paragraphs and hyphen bullet lists, ~700-1100 characters each):
   - `ticket_sla_tiers.txt`: Incident priority P1/P2/P3/P4 initial response times, resolution targets, escalation channels, and weekend coverage windows.
   - `mfa_and_account_unlock.txt`: Procedures and verification steps for hardware security key loss, MFA token resets, self-service portal lockouts, and temporary 24-hour bypass codes.
   - `loaner_equipment_rules.txt`: Short-term loaner laptop eligibility, maximum borrowing duration, damage reporting timeline, and return inspection requirements.
2. Output a concise **`brief`** (1 paragraph, 2-4 sentences) asking to build a grounded IT Helpdesk assistant covering SLA tiers, MFA recovery, loaner laptops, AND **deliberately including one unsupported topic**: **home-fiber internet speed upgrade reimbursements** (make sure NONE of the 3 documents mention home internet, ISP, fiber, or reimbursement rates anywhere!).
3. Keep all numbers concrete, crisp, and non-computational (pure lookup facts, NO arithmetic/math formulas or unit conversions required, NO weather or current-date lookups).
