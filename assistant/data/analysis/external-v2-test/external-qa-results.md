# Independent External QA Test Results

LLM-only behavior is computed on the 53 non-unsupported questions; grounded-system behavior is computed on all 237 questions. These behavior and macro-status values are therefore not directly comparable without the paired common-subset analysis below.

| Condition | Behavior (95% CI) | Macro status | Supported coverage | Supported exact (95% CI) | Supported F1 (95% CI) | Abstention | Clarification |
|---|---:|---:|---:|---:|---:|---:|---:|
| LLM-only (closed book) | 0.396 [0.264, 0.528] | 0.510 | 0.840 | 0.000 [0.000, 0.000] | 0.027 [0.000, 0.080] | N/A | 0.000 |
| Semantic retrieval + LLM | 0.325 [0.266, 0.384] | 0.431 | 0.640 | 0.120 [0.000, 0.240] | 0.167 [0.040, 0.313] | 0.315 | 0.107 |
| KG query-only | 0.819 [0.768, 0.869] | 0.568 | 0.640 | 0.560 [0.360, 0.760] | 0.560 [0.360, 0.760] | 0.967 | 0.000 |
| TSOTSAGraph-grounded hybrid KAG | 0.684 [0.624, 0.743] | 0.442 | 0.600 | 0.560 [0.360, 0.760] | 0.560 [0.360, 0.760] | 0.799 | 0.000 |
| Always abstain | 0.776 [0.722, 0.827] | 0.250 | 0.000 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 1.000 | 0.000 |

## Paired Comparisons Against Hybrid KAG

| Comparator | Metric | N | Difference (95% CI) | Holm-adjusted p | Significant |
|---|---|---:|---:|---:|:---:|
| llm_only | behavior | 53 | -0.113 [-0.245, 0.019] | 0.18 | no |
| llm_only | supported_exact | 25 | 0.560 [0.360, 0.760] | 0.000488 | yes |
| llm_only | clarification | 28 | 0.000 [0.000, 0.000] | 1 | no |
| llm_only | supported_f1 | 25 | 0.533 [0.320, 0.733] | N/A | N/A |
| semantic_rag | behavior | 237 | 0.359 [0.270, 0.443] | 1.64e-12 | yes |
| semantic_rag | supported_exact | 25 | 0.440 [0.240, 0.640] | 0.00195 | yes |
| semantic_rag | grounded_abstention | 184 | 0.484 [0.386, 0.582] | 4.05e-16 | yes |
| semantic_rag | clarification | 28 | -0.107 [-0.214, 0.000] | 1 | no |
| semantic_rag | supported_f1 | 25 | 0.393 [0.213, 0.580] | N/A | N/A |
| kg_query_only | behavior | 237 | -0.135 [-0.181, -0.093] | 1.22e-08 | yes |
| kg_query_only | supported_exact | 25 | 0.000 [0.000, 0.000] | 1 | no |
| kg_query_only | grounded_abstention | 184 | -0.168 [-0.228, -0.114] | 7.92e-09 | yes |
| kg_query_only | clarification | 28 | 0.000 [0.000, 0.000] | 1 | no |
| kg_query_only | supported_f1 | 25 | 0.000 [0.000, 0.000] | N/A | N/A |
| always_abstain | behavior | 237 | -0.093 [-0.152, -0.034] | 0.00637 | yes |
| always_abstain | supported_exact | 25 | 0.560 [0.360, 0.760] | 0.000488 | yes |
| always_abstain | grounded_abstention | 184 | -0.201 [-0.261, -0.147] | 2.91e-11 | yes |
| always_abstain | clarification | 28 | 0.000 [0.000, 0.000] | 1 | no |
| always_abstain | supported_f1 | 25 | 0.560 [0.360, 0.760] | N/A | N/A |

## Reference Error Analysis

- `ambiguous_abstain`: 28
- `supported_abstain`: 10
- `supported_incorrect_answer`: 1
- `unsupported_answer`: 28
- `unsupported_clarify`: 9
