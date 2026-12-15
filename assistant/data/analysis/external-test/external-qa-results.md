# Independent External QA Test Results

LLM-only behavior is computed on the 55 non-unsupported questions; grounded-system behavior is computed on all 240 questions. These behavior and macro-status values are therefore not directly comparable without the paired common-subset analysis below.

| Condition | Behavior (95% CI) | Macro status | Supported coverage | Supported exact (95% CI) | Supported F1 (95% CI) | Abstention | Clarification |
|---|---:|---:|---:|---:|---:|---:|---:|
| LLM-only (closed book) | 0.709 [0.582, 0.818] | 0.473 | 0.830 | 0.064 [0.000, 0.149] | 0.072 [0.009, 0.153] | N/A | 0.000 |
| Semantic retrieval + LLM | 0.392 [0.329, 0.454] | 0.518 | 0.894 | 0.170 [0.064, 0.277] | 0.259 [0.149, 0.378] | 0.281 | 0.000 |
| KG query-only | 0.754 [0.700, 0.808] | 0.309 | 0.064 | 0.043 [0.000, 0.106] | 0.061 [0.000, 0.140] | 0.957 | 0.125 |
| TSOTSAGraph-grounded hybrid KAG | 0.750 [0.692, 0.804] | 0.383 | 0.170 | 0.064 [0.000, 0.149] | 0.082 [0.018, 0.164] | 0.919 | 0.250 |
| Always abstain | 0.771 [0.717, 0.825] | 0.250 | 0.000 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 1.000 | 0.000 |

## Paired Comparisons Against Hybrid KAG

| Comparator | Metric | N | Difference (95% CI) | Holm-adjusted p | Significant |
|---|---|---:|---:|---:|:---:|
| llm_only | behavior | 55 | -0.527 [-0.673, -0.382] | 3.93e-07 | yes |
| llm_only | supported_exact | 47 | 0.000 [-0.085, 0.085] | 1 | no |
| llm_only | clarification | 8 | 0.250 [0.000, 0.625] | 1 | no |
| llm_only | supported_f1 | 47 | 0.010 [-0.081, 0.103] | N/A | N/A |
| semantic_rag | behavior | 240 | 0.358 [0.267, 0.450] | 1.55e-11 | yes |
| semantic_rag | supported_exact | 47 | -0.106 [-0.234, 0.021] | 0.719 | no |
| semantic_rag | grounded_abstention | 185 | 0.638 [0.568, 0.708] | 8.47e-33 | yes |
| semantic_rag | clarification | 8 | 0.250 [0.000, 0.625] | 1 | no |
| semantic_rag | supported_f1 | 47 | -0.177 [-0.311, -0.052] | N/A | N/A |
| kg_query_only | behavior | 240 | -0.004 [-0.037, 0.029] | 1 | no |
| kg_query_only | supported_exact | 47 | 0.021 [-0.043, 0.085] | 1 | no |
| kg_query_only | grounded_abstention | 185 | -0.038 [-0.070, -0.011] | 0.0391 | yes |
| kg_query_only | clarification | 8 | 0.125 [0.000, 0.375] | 1 | no |
| kg_query_only | supported_f1 | 47 | 0.021 [-0.043, 0.106] | N/A | N/A |
| always_abstain | behavior | 240 | -0.021 [-0.062, 0.021] | 0.849 | no |
| always_abstain | supported_exact | 47 | 0.064 [0.000, 0.149] | 0.75 | no |
| always_abstain | grounded_abstention | 185 | -0.081 [-0.124, -0.043] | 0.000122 | yes |
| always_abstain | clarification | 8 | 0.250 [0.000, 0.625] | 1 | no |
| always_abstain | supported_f1 | 47 | 0.082 [0.018, 0.167] | N/A | N/A |

## Reference Error Analysis

- `ambiguous_abstain`: 6
- `supported_abstain`: 35
- `supported_clarify`: 4
- `supported_incorrect_answer`: 4
- `supported_partial_answer`: 1
- `unsupported_answer`: 11
- `unsupported_clarify`: 4
