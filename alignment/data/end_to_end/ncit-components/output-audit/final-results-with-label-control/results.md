# Adjudicated Complete-Vocabulary Matcher Comparison

Evaluation covers 110 sources and 105 gold-positive sources.

| System | Predictions | Correct | Precision | Recall | F1 | Coverage |
|---|---:|---:|---:|---:|---:|---:|
| bertmaplt | 73 | 31 | 0.425 | 0.295 | 0.348 | 0.664 |
| logmap | 75 | 31 | 0.413 | 0.295 | 0.344 | 0.682 |
| olala-qwen3 | 110 | 55 | 0.500 | 0.524 | 0.512 | 1.000 |
| ontoaligner-fuzzy | 110 | 50 | 0.455 | 0.476 | 0.465 | 1.000 |
| ontoaligner-sbert | 110 | 64 | 0.582 | 0.610 | 0.595 | 1.000 |
| ontoaligner-tfidf | 110 | 48 | 0.436 | 0.457 | 0.447 | 1.000 |
| proposed-context | 105 | 85 | 0.810 | 0.810 | 0.810 | 0.955 |
| qwen-label-only-control | 103 | 68 | 0.660 | 0.648 | 0.654 | 0.936 |

## Paired comparison against proposed-context

| Baseline | Baseline correct | Proposed correct | Delta | Corrected | Regressed | p |
|---|---:|---:|---:|---:|---:|---:|
| bertmaplt | 31 | 85 | +0.514 | 56 | 2 | 1.18794e-14 |
| logmap | 31 | 85 | +0.514 | 57 | 3 | 6.25385e-14 |
| olala-qwen3 | 55 | 85 | +0.286 | 31 | 1 | 1.53668e-08 |
| ontoaligner-fuzzy | 50 | 85 | +0.333 | 35 | 0 | 5.82077e-11 |
| ontoaligner-sbert | 64 | 85 | +0.200 | 28 | 7 | 0.00050826 |
| ontoaligner-tfidf | 48 | 85 | +0.352 | 43 | 6 | 5.72777e-08 |
| qwen-label-only-control | 68 | 85 | +0.162 | 17 | 0 | 1.52588e-05 |
