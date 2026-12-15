# Final QA Results

| Condition | Accuracy (95% CI) | Macro-F1 (95% CI) | Coverage | Evidence | Citations | Provenance |
|---|---:|---:|---:|---:|---:|---:|
| LLM-only (closed book) | 12.24% [9.11%, 15.62%] | 16.67% [13.48%, 19.90%] | 80.73% | 0.00% | 0.00% | 0.00% |
| Semantic retrieval + LLM | 70.57% [65.89%, 75.00%] | 77.13% [73.15%, 81.08%] | 95.83% | 98.70% | 98.70% | 48.44% |
| KG query-only | 96.61% [94.79%, 98.18%] | 96.68% [94.79%, 98.31%] | 96.88% | 96.88% | N/A | 95.05% |
| TSOTSAGraph-grounded hybrid KAG | 99.22% [98.18%, 100.00%] | 99.47% [98.69%, 100.00%] | 99.48% | 99.48% | 99.48% | 99.22% |
| Hybrid KAG without semantic retrieval | 96.35% [94.27%, 98.18%] | 96.67% [94.79%, 98.31%] | 96.88% | 96.88% | 96.88% | 95.05% |
| Hybrid KAG without RDF evidence | 99.48% [98.70%, 100.00%] | 99.48% [98.70%, 100.00%] | 99.48% | 0.00% | 0.00% | 99.22% |
| Hybrid KAG without provenance | 99.48% [98.70%, 100.00%] | 99.48% [98.70%, 100.00%] | 99.48% | 99.48% | 99.48% | 0.00% |

## Paired Comparisons Against Hybrid KAG

| Comparator | Accuracy difference (95% CI) | Exact McNemar p | Holm-adjusted p | Significant |
|---|---:|---:|---:|:---:|
| llm_only | 86.98% [83.59%, 90.36%] | 5.71e-101 | 3.43e-100 | yes |
| semantic_rag | 28.65% [24.22%, 33.07%] | 1.54e-33 | 7.7e-33 | yes |
| kg_query_only | 2.60% [1.04%, 4.43%] | 0.00635 | 0.019 | yes |
| no_semantic | 2.86% [1.30%, 4.69%] | 0.000977 | 0.00391 | yes |
| no_evidence | -0.26% [-0.78%, 0.00%] | 1 | 1 | no |
| no_provenance | -0.26% [-0.78%, 0.00%] | 1 | 1 | no |
