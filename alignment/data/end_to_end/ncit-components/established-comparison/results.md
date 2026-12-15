# Established Matcher Comparison

One prediction per TSOTSA source; abstention is permitted. Precision, recall, F1, coverage, and top-one accuracy use the same frozen gold.

**Important:** The proposed pipeline and established matchers search the same complete 209,910-concept NCIt snapshot. Relevance judgments were originally constructed from a lexical pool, so novel outputs still require a method-blind pooled audit before an unqualified superiority claim.

| System | Scope | Precision | Recall | F1 | Coverage | Top-1 | Recall@k |
|---|---|---:|---:|---:|---:|---:|---:|
| Lexical | candidate-constrained | 0.314 | 0.355 | 0.333 | 0.955 | 0.355 | 1.000 |
| Embedding | candidate-constrained | 0.639 | 0.419 | 0.506 | 0.554 | 0.581 | 1.000 |
| Qwen3-8B label-only | candidate-constrained | 0.660 | 0.667 | 0.663 | 0.855 | 0.667 | 1.000 |
| Qwen3-8B + context | candidate-constrained | 0.790 | 0.850 | 0.819 | 0.909 | 0.850 | 1.000 |
| OntoAligner fuzzy | complete target vocabulary | 0.455 | 0.538 | 0.493 | 1.000 | 0.455 | 0.538 |
| OntoAligner TF-IDF | complete target vocabulary | 0.273 | 0.323 | 0.296 | 1.000 | 0.273 | 0.613 |
| OntoAligner SBERT | complete target vocabulary | 0.491 | 0.581 | 0.532 | 1.000 | 0.491 | 0.860 |
| OLaLa + Qwen3-8B | complete target vocabulary | 0.464 | 0.548 | 0.502 | 1.000 | 0.464 | 0.978 |
| LogMap 4.0 | complete target vocabulary | 0.413 | 0.333 | 0.369 | 0.682 | 0.282 | 0.473 |
| BERTMapLt 0.9.3 | complete target vocabulary | 0.425 | 0.333 | 0.373 | 0.664 | 0.282 | 0.602 |
| Qwen3-8B-context-full-vocabulary | complete target vocabulary | 0.667 | 0.753 | 0.707 | 0.955 | 0.753 | 0.935 |

## Paired comparison with Qwen3-8B + context

The exact McNemar tests use only the 93 gold-positive test sources.

| Baseline | Baseline correct | Proposed correct | Delta | Corrected | Regressed | p |
|---|---:|---:|---:|---:|---:|---:|
| OntoAligner fuzzy | 50 | 70 | +0.215 | 28 | 8 | 0.00119324 |
| OntoAligner TF-IDF | 30 | 70 | +0.430 | 44 | 4 | 1.51383e-09 |
| OntoAligner SBERT | 54 | 70 | +0.172 | 26 | 10 | 0.011331 |
| OLaLa + Qwen3-8B | 51 | 70 | +0.204 | 28 | 9 | 0.00256321 |
| LogMap 4.0 | 31 | 70 | +0.419 | 45 | 6 | 1.83236e-08 |
| BERTMapLt 0.9.3 | 31 | 70 | +0.419 | 43 | 4 | 2.78119e-09 |

## Applicability exclusions

- **PARIS:** PARIS requires populated relational knowledge graphs to estimate instance, relation, and class equivalences. The reversible benchmark proxy contains class declarations and annotations only, while the original task predicts rdf:type from TSOTSA individuals to NCIt classes; coercing it into PARIS would evaluate a different task.
- **BERTMap full:** A feasibility run generated 3,506,082 positive and 14,024,544 negative intra-ontology examples before fine-tuning. Three default epochs would process more than 52 million examples for 110 test sources, so the run was stopped before training and no metric is reported. BERTMapLt is reported instead.
