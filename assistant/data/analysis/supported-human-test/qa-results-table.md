# Final QA Results

| Condition | Accuracy (95% CI) | Macro-F1 (95% CI) | Coverage | Evidence | Citations | Provenance |
|---|---:|---:|---:|---:|---:|---:|
| LLM-only (closed book) | 7.00% [3.00%, 12.00%] | 10.75% [6.11%, 16.23%] | 68.00% | 0.00% | 0.00% | 0.00% |
| Semantic retrieval + LLM | 64.00% [54.00%, 73.00%] | 74.98% [66.93%, 82.32%] | 94.00% | 99.00% | 99.00% | 47.00% |
| KG query-only | 47.00% [37.00%, 57.00%] | 47.00% [37.00%, 57.00%] | 47.00% | 47.00% | N/A | 45.00% |
| TSOTSAGraph-grounded hybrid KAG | 48.00% [38.00%, 58.00%] | 48.96% [39.00%, 58.92%] | 49.00% | 49.00% | 49.00% | 49.00% |
| Hybrid KAG without semantic retrieval | 47.00% [37.00%, 57.00%] | 47.00% [37.00%, 57.00%] | 47.00% | 47.00% | 47.00% | 45.00% |
| Hybrid KAG without RDF evidence | 49.00% [39.00%, 59.00%] | 49.00% [40.00%, 59.00%] | 49.00% | 0.00% | 0.00% | 49.00% |
| Hybrid KAG without provenance | 48.00% [38.00%, 58.00%] | 48.96% [39.00%, 58.92%] | 49.00% | 49.00% | 49.00% | 0.00% |

## Paired Comparisons Against Hybrid KAG

| Comparator | Accuracy difference (95% CI) | Exact McNemar p | Holm-adjusted p | Significant |
|---|---:|---:|---:|:---:|
| llm_only | 41.00% [30.00%, 52.00%] | 8.23e-10 | 4.94e-09 | yes |
| semantic_rag | -16.00% [-28.00%, -3.98%] | 0.0195 | 0.0976 | no |
| kg_query_only | 1.00% [-2.00%, 5.00%] | 1 | 1 | no |
| no_semantic | 1.00% [-2.00%, 4.00%] | 1 | 1 | no |
| no_evidence | -1.00% [-3.00%, 0.00%] | 1 | 1 | no |
| no_provenance | 0.00% [0.00%, 0.00%] | 1 | 1 | no |
