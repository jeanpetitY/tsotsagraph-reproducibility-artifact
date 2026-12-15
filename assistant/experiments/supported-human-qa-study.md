# Fact-Conditioned Independently Phrased Supported QA

## Purpose

This confirmatory study complements, but never replaces, the unconstrained and
entity-conditioned external QA evaluations. Those collections measure natural
information needs and expose the limited coverage of the frozen release. This
study isolates a different question: when a requested fact is known to exist,
do independently phrased questions preserve the advantage of structured graph
access over closed-book and semantic-retrieval baselines?

The 100 fact cards are sampled before authoring from the frozen test population,
with 20 questions for each of five intents. Foods are disjoint across cards and
known v2.1.0 errata are excluded. Two human authors each receive 50 cards, ten
per intent. They see readable facts and intent names, but no source question,
RDF, SPARQL, identifier, prompt, prediction, or private gold record.

Because the underlying facts occur in the existing graph-derived test set, the
study measures robustness to fresh human wording rather than generalization to
unseen facts. This limitation is part of the frozen interpretation and must not
be softened after results are known.

## Freeze and verification

The confirmatory hypotheses, systems, model revisions, parameters, metrics,
failure policy, package checksums, and implementation checksums are frozen in
`experiments/supported-human-qa-protocol.json`. Verify them before opening the
completed author packets:

```bash
uv run python main.py benchmark-supported-protocol-verify \
  --protocol experiments/supported-human-qa-protocol.json
```

Preserve returned files separately under
`data/benchmark/supported-authoring/completed/`; never overwrite the original
blank packets. Finalize the benchmark before starting any evaluated system:

```bash
uv run python main.py benchmark-supported-authoring-finalize \
  --protocol experiments/supported-human-qa-protocol.json \
  --key data/benchmark/supported-authoring/private-gold-key.jsonl \
  --packet author-a=data/benchmark/supported-authoring/completed/author-a.csv \
  --packet author-b=data/benchmark/supported-authoring/completed/author-b.csv \
  --output data/benchmark/supported/supported.test.jsonl \
  --manifest data/benchmark/supported/supported.manifest.json
```

Run `benchmark-validate` on the finalized JSONL using a dedicated validation
report. All 100 items must pass before evaluation. Blank, duplicated, or
system-specific wording is a protocol failure, not a discretionary exclusion.

## Frozen conditions

Evaluate the unchanged LLM-only, semantic RAG, KG query-only, hybrid KAG, and
three hybrid ablation conditions. Use Qwen3-8B at the pinned revision,
temperature 0, seed 42, a 1,024-token output limit, and thinking disabled.
Semantic retrieval uses the pinned multilingual-e5-large revision with
`top-k=10`; hybrid KAG admits at most 12 graph evidence items.

The output directories are preregistered in
`experiments/supported-human-qa-final-analysis.json`. The input path for every
run is `data/benchmark/supported/supported.test.jsonl`. After the model server
and Qdrant are running, execute the complete frozen workflow with the exact
model name exposed by vLLM:

```bash
MODEL=/absolute/path/to/the/pinned/Qwen3-8B/snapshot \
  bash experiments/run_supported_human_qa.sh
```

The launcher verifies the frozen protocol, validates all benchmark items, runs
the seven preregistered conditions, and performs the final paired analysis. A
repeated invocation resumes checkpointed predictions. Inspect the complete
command sequence without executing it with:

```bash
DRY_RUN=1 bash experiments/run_supported_human_qa.sh
```

Report exact accuracy as primary, token macro-F1 and trace metrics as secondary,
and all results by preregistered intent. Use paired bootstrap intervals and
two-sided exact McNemar tests with Holm correction. Generation and query errors
remain incorrect, and all effect sizes are reported even when non-significant.

## Confirmatory contrast correction and final results

The frozen aggregate-analysis configuration compares every condition against
hybrid KAG for descriptive reporting. The protocol, however, preregisters only
H1 (hybrid versus RAG), H2 (KG-query versus closed-book), and H3 (hybrid versus
KG-query). The post-run contrast script executes exactly that three-test family
without changing predictions, scores, hypotheses, or exclusions:

```bash
uv run python experiments/evaluate_supported_confirmatory.py \
  --llm-only data/runs/supported-human/llm-only/test.predictions.jsonl \
  --semantic-rag data/runs/supported-human/semantic-llm/test.predictions.jsonl \
  --kg-query-only data/runs/supported-human/kg-query/test.predictions.jsonl \
  --hybrid-kag data/runs/supported-human/hybrid-kag/test.predictions.jsonl \
  --output-dir data/analysis/supported-human-test \
  --bootstrap-samples 10000 \
  --seed 42
```

The final results are 0.070 closed-book, 0.640 semantic RAG, 0.470 KG-query,
and 0.480 hybrid exact accuracy. H1 is rejected in the opposite direction
($\Delta=-0.160$, Holm-adjusted $p=.0390$); H2 is supported
($\Delta=0.400$, adjusted $p=4.54\times10^{-9}$); H3 is not significant
($\Delta=0.010$, adjusted $p=1$). The aggregate and confirmatory reports are
`data/analysis/supported-human-test/qa-results-analysis.json` and
`data/analysis/supported-human-test/confirmatory-comparisons.json`.

During execution, two vLLM servers were found sharing one port with 4,096- and
8,192-token limits. The mixed-server semantic-RAG output was archived as
invalid, the 4,096-token listener was stopped, and only the affected condition
was rerun unchanged against the single 8,192-token server. No failed row was
removed; the final run contains one model-generation error, counted incorrect
under the frozen failure policy.
