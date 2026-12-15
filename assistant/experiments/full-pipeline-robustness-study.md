# Full-Pipeline Robustness and Abstention Study

## Objective

Apply the same frozen perturbation and unsupported-relation cases to semantic
RAG, KG query-only, and hybrid KAG. This study measures robustness of complete
systems rather than only deterministic structured access.

## Frozen inputs

- `data/benchmark/benchmark.robustness.jsonl`
- `data/benchmark/benchmark.abstention.jsonl`
- the clean test predictions for each condition
- the v2.1.0 graph, Qdrant snapshot, E5 revision, prompts, and Qwen revision

No prompt, retrieval, parsing, or threshold may be adapted after inspecting a
noisy prediction. A condition must use the same configuration as its clean test
run.

## Conditions

1. Semantic RAG plus Qwen3-8B.
2. KG query-only.
3. Full hybrid KAG plus Qwen3-8B.

Closed-book generation is excluded from entity-linking diagnostics because it
does not expose resolved graph entities, but its answer robustness may be
reported separately.

## Measurements

For every paired clean/noisy item, record answer exactness, answer F1, coverage,
resolved entity IRIs, evidence validity, citation validity, provenance validity,
and abstention reason. Report each measure overall and by perturbation family.

The pipeline trace must attribute a failure to the earliest failed stage:

1. semantic retrieval;
2. entity resolution;
3. intent classification;
4. query construction;
5. graph execution;
6. evidence selection; or
7. LLM verbalization/JSON parsing.

Use paired bootstrap intervals for clean-to-noisy changes and exact McNemar
tests with Holm correction for answer correctness. Unsupported questions report
appropriate abstention and unsupported-answer rates for every condition.

