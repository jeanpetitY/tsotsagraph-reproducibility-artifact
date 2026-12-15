# Cross-task Ambiguity Evaluation

Ambiguous sources have an exact tie between their two highest frozen lexical scores. Values are label-only accuracy to context-aware accuracy.

| Task | Ambiguous N | Ambiguous accuracy | Delta | Corrections / regressions | McNemar p | Non-ambiguous N | Non-ambiguous accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| chebi-components | 65 | 78.5% to 80.0% | +1.5% | 1 / 0 | 1 | 37 | 94.6% to 94.6% |
| fdc-components | 24 | 95.8% to 95.8% | +0.0% | 0 / 0 | 1 | 100 | 100.0% to 100.0% |
| foodon-food | 0 | -- | -- | 0 / 0 | -- | 136 | 99.3% to 99.3% |
| foodon-ingredient | 1 | 100.0% to 100.0% | +0.0% | 0 / 0 | 1 | 525 | 99.4% to 99.4% |
| ncit-components | 89 | 62.9% to 77.5% | +14.6% | 18 / 5 | 0.01062 | 21 | 95.2% to 95.2% |
