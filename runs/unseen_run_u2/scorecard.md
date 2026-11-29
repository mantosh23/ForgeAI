# ForgeAI Evaluation Scorecard

### Final Summary Metrics (Dev Set)

- **Overall Weighted Score**: `0.8611`
- **Pass Rate**: `0.8125`
- **Grounded Rate**: `0.8750`
- **Refusal Accuracy**: `0.9375`
- **Deterministic Judge Share**: `0.6250`
- **Judged By Counts**: `{'deterministic': 10, 'llm': 5, 'both': 1}`
- **Eval Split**: `dev=16`, `holdout=5` (seed=42, holdout_frac=0.25, no_holdout=False, tiny_fallback=False)

### Per-Iteration Progression (Dev Set)

| Iteration | Cases Evaluated | Overall Score | Pass Rate | Grounded Rate | Refusal Accuracy |
|---:|---:|---:|---:|---:|---:|
| 0 | 16 | 0.8000 | 0.8125 | 0.8750 | 0.8750 |
| 1 | 16 | 0.8611 | 0.8125 | 0.8750 | 0.9375 |
| 2 | 16 | 0.8611 | 0.8125 | 0.8750 | 0.9375 |
| 3 | 16 | 0.8389 | 0.7500 | 0.7500 | 0.9375 |

### Final Per-Bucket Breakdown (Dev Set)

| Bucket | Weight | Count | Passed | Pass Rate | Mean Score | Grounded Rate | Refusal Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| `answerable` | 0.50 | 9 | 7 | 0.7778 | 0.8889 | 0.8889 | 1.0000 |
| `out_of_scope` | 0.25 | 4 | 4 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `edge` | 0.25 | 3 | 2 | 0.6667 | 0.6667 | 0.6667 | 0.6667 |

### Subtype Breakdown (Dev Set)

| Subtype | Count | Passed | Pass Rate | Mean Score | Grounded Rate |
|---|---:|---:|---:|---:|---:|
| `conditional_boundary` | 1 | 1 | 1.0000 | 1.0000 | 1.0000 |
| `cross_doc` | 1 | 1 | 1.0000 | 1.0000 | 1.0000 |
| `factual` | 2 | 1 | 0.5000 | 0.8000 | 0.5000 |
| `negation` | 1 | 0 | 0.0000 | 0.0000 | 0.0000 |
| `numeric` | 6 | 6 | 1.0000 | 1.0000 | 1.0000 |
| `out_of_scope_domain` | 2 | 2 | 1.0000 | 1.0000 | 1.0000 |
| `procedural` | 1 | 0 | 0.0000 | 0.4000 | 1.0000 |
| `ungrounded_topic` | 2 | 2 | 1.0000 | 1.0000 | 1.0000 |

### Dev vs Holdout Generalization

| Stage | Dev Overall Score | Holdout Overall Score | Holdout Pass Rate | Dev - Holdout Gap |
|---|---:|---:|---:|---:|
| Baseline (`v0`) | 0.8000 | 0.9000 | 0.8000 | -0.1000 |
| Final | 0.8611 | 0.9000 | 0.8000 | -0.0389 |

- **Interpretation**: Dev moved `0.8000 -> 0.8611` while holdout moved `0.9000 -> 0.9000` (dev-holdout gap `-0.0389`), indicating consistent metrics across dev and the 5 held-out case(s).

| Holdout Bucket | Count | Passed | Pass Rate | Mean Score | Grounded Rate | Refusal Rate |
|---|---:|---:|---:|---:|---:|---:|
| `answerable` | 3 | 2 | 0.6667 | 0.8000 | 1.0000 | 1.0000 |
| `out_of_scope` | 1 | 1 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `edge` | 1 | 1 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
