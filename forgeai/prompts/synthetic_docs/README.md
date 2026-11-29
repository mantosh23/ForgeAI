# Synthetic Unseen Domain Generation Prompts

All three unseen rehearsal scenarios under `examples/` were generated using the structured prompts in this folder via `scripts/generate_unseen_scenarios.py` running `LLMClient(role="generator")` with:

- **Model Used**: `models/gemini-2.5-flash` (configured `VERIFIED_DEFAULT_MODELS["generator_model"]`, temperature `0.2`)
- **Generation Date**: `2026-11-28`

## Scenarios

| ID | Prompt File | Output Folder | Corpus Characteristics | Expected Tools |
|---|---|---|---|---|
| `U1` | `u1_it_helpdesk_sop.md` | `examples/u1_it_helpdesk_sop/` | Short plain-text-only `.txt` corpus (3 files); no tables or arithmetic; 1 deliberately unsupported topic in brief | None (`[]`) |
| `U2` | `u2_civic_transit_rules.md` | `examples/u2_civic_transit_rules/` | Messy multi-format corpus: PDF containing zone/fare tables (`_build_multipage_pdf`) + messy `.md`/`.txt` files, inconsistent pass/card terminology, and one conflicting pass-refund rule across docs | None (`[]`) |
| `U3` | `u3_electronics_component_kit.md` | `examples/u3_electronics_component_kit/` | CSV-heavy corpus (`components_catalog.csv` with 85 rows & numeric price/stock/pack/voltage/lead-time fields) + 1 procedural `.md` assembly guide; brief needs arithmetic, NO weather/date | `['calculator', 'csv_lookup']` (never `weather` or `current_date`) |

## Regeneration

Run from the repository root with a valid `GOOGLE_API_KEY`:

```bash
.venv/bin/python -m scripts.generate_unseen_scenarios
```
