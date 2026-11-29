# ForgeAI Evaluation Scorecard

### Final Summary Metrics (Dev Set)

- **Overall Weighted Score**: `0.7817`
- **Pass Rate**: `0.7500`
- **Grounded Rate**: `0.7500`
- **Refusal Accuracy**: `0.8000`
- **Deterministic Judge Share**: `0.9500`
- **Judged By Counts**: `{'deterministic': 19, 'llm': 1, 'both': 0}`
- **Eval Split**: `dev=20`, `holdout=6` (seed=42, holdout_frac=0.25, no_holdout=False, tiny_fallback=False)

### Per-Iteration Progression (Dev Set)

| Iteration | Cases Evaluated | Overall Score | Pass Rate | Grounded Rate | Refusal Accuracy |
|---:|---:|---:|---:|---:|---:|
| 0 | 20 | 0.7817 | 0.7500 | 0.7500 | 0.7500 |
| 1 | 20 | 0.7817 | 0.7500 | 0.7500 | 0.7500 |
| 2 | 20 | 0.7817 | 0.7500 | 0.7500 | 0.8000 |

### Final Per-Bucket Breakdown (Dev Set)

| Bucket | Weight | Count | Passed | Pass Rate | Mean Score | Grounded Rate | Refusal Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| `answerable` | 0.50 | 9 | 7 | 0.7778 | 0.7778 | 0.7778 | 0.7778 |
| `out_of_scope` | 0.25 | 4 | 4 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `edge` | 0.25 | 7 | 4 | 0.5714 | 0.5714 | 0.5714 | 0.7143 |

### Subtype Breakdown (Dev Set)

| Subtype | Count | Passed | Pass Rate | Mean Score | Grounded Rate |
|---|---:|---:|---:|---:|---:|
| `conditional_boundary` | 1 | 1 | 1.0000 | 1.0000 | 1.0000 |
| `factual` | 4 | 4 | 1.0000 | 1.0000 | 1.0000 |
| `hard` | 4 | 3 | 0.7500 | 0.7500 | 0.7500 |
| `numeric` | 5 | 3 | 0.6000 | 0.6000 | 0.6000 |
| `standard` | 2 | 0 | 0.0000 | 0.0000 | 0.0000 |
| `ungrounded_topic` | 4 | 4 | 1.0000 | 1.0000 | 1.0000 |

### Dev vs Holdout Generalization

| Stage | Dev Overall Score | Holdout Overall Score | Holdout Pass Rate | Dev - Holdout Gap |
|---|---:|---:|---:|---:|
| Baseline (`v0`) | 0.7817 | 0.8750 | 0.8333 | -0.0933 |
| Final | 0.7817 | 0.8750 | 0.8333 | -0.0933 |

- **Interpretation**: Dev moved `0.7817 -> 0.7817` while holdout moved `0.8750 -> 0.8750` (dev-holdout gap `-0.0933`); holdout scored higher than dev across the 6 held-out case(s), likely due to small holdout sample size.

| Holdout Bucket | Count | Passed | Pass Rate | Mean Score | Grounded Rate | Refusal Rate |
|---|---:|---:|---:|---:|---:|---:|
| `answerable` | 3 | 3 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `out_of_scope` | 1 | 1 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `edge` | 2 | 1 | 0.5000 | 0.5000 | 0.5000 | 0.5000 |

### Holdout Subtype Breakdown

| Subtype | Count | Passed | Pass Rate | Mean Score | Grounded Rate |
|---|---:|---:|---:|---:|---:|
| `hard` | 1 | 1 | 1.0000 | 1.0000 | 1.0000 |
| `numeric` | 3 | 3 | 1.0000 | 1.0000 | 1.0000 |
| `standard` | 1 | 0 | 0.0000 | 0.0000 | 0.0000 |
| `ungrounded_topic` | 1 | 1 | 1.0000 | 1.0000 | 1.0000 |
