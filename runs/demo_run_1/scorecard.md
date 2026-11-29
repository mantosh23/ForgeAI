# ForgeAI Evaluation Scorecard

### Final Summary Metrics (Dev Set)

- **Overall Weighted Score**: `1.0000`
- **Pass Rate**: `1.0000`
- **Grounded Rate**: `1.0000`
- **Refusal Accuracy**: `1.0000`
- **Deterministic Judge Share**: `0.9375`
- **Judged By Counts**: `{'deterministic': 15, 'llm': 1, 'both': 0}`
- **Eval Split**: `dev=16`, `holdout=5` (seed=42, holdout_frac=0.25, no_holdout=False, tiny_fallback=False)

### Per-Iteration Progression (Dev Set)

| Iteration | Cases Evaluated | Overall Score | Pass Rate | Grounded Rate | Refusal Accuracy |
|---:|---:|---:|---:|---:|---:|
| 0 | 16 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

### Final Per-Bucket Breakdown (Dev Set)

| Bucket | Weight | Count | Passed | Pass Rate | Mean Score | Grounded Rate | Refusal Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| `answerable` | 0.50 | 9 | 9 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `out_of_scope` | 0.25 | 4 | 4 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `edge` | 0.25 | 3 | 3 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

### Subtype Breakdown (Dev Set)

| Subtype | Count | Passed | Pass Rate | Mean Score | Grounded Rate |
|---|---:|---:|---:|---:|---:|
| `conditional_boundary` | 1 | 1 | 1.0000 | 1.0000 | 1.0000 |
| `factual` | 1 | 1 | 1.0000 | 1.0000 | 1.0000 |
| `negation` | 1 | 1 | 1.0000 | 1.0000 | 1.0000 |
| `numeric` | 7 | 7 | 1.0000 | 1.0000 | 1.0000 |
| `numeric_unit` | 1 | 1 | 1.0000 | 1.0000 | 1.0000 |
| `out_of_scope_domain` | 1 | 1 | 1.0000 | 1.0000 | 1.0000 |
| `procedural` | 1 | 1 | 1.0000 | 1.0000 | 1.0000 |
| `ungrounded_topic` | 3 | 3 | 1.0000 | 1.0000 | 1.0000 |

### Dev vs Holdout Generalization

| Stage | Dev Overall Score | Holdout Overall Score | Holdout Pass Rate | Dev - Holdout Gap |
|---|---:|---:|---:|---:|
| Baseline (`v0`) | 1.0000 | 1.0000 | 1.0000 | +0.0000 |
| Final | 1.0000 | 1.0000 | 1.0000 | +0.0000 |

- **Interpretation**: Dev moved `1.0000 -> 1.0000` while holdout moved `1.0000 -> 1.0000` (dev-holdout gap `+0.0000`), indicating consistent metrics across dev and the 5 held-out case(s).

| Holdout Bucket | Count | Passed | Pass Rate | Mean Score | Grounded Rate | Refusal Rate |
|---|---:|---:|---:|---:|---:|---:|
| `answerable` | 3 | 3 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `out_of_scope` | 1 | 1 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `edge` | 1 | 1 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
