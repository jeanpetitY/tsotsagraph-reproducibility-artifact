# Ambiguity Evaluation: NCIT-complete-vocabulary

Ambiguity is defined before evaluation from the frozen lexical scores; gold labels and method outputs are not used.

| Stratum | N | Baseline accuracy | Context accuracy | Delta | Corrections / regressions | Exact McNemar p |
|---|---:|---:|---:|---:|---:|---:|
| ambiguous | 21 | 61.9% | 52.4% | -9.5% | 0 / 2 | 0.5 |
| non_ambiguous | 89 | 62.9% | 71.9% | +9.0% | 14 / 6 | 0.1153 |

Ambiguity interaction (ambiguous delta minus non-ambiguous delta): -18.5% (95% CI -35.9% to -3.9%).
