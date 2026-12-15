# TSOTSAGraph Grounded QA

This module implements the reproducible question-answering experiments used to
evaluate the downstream utility of TSOTSAGraph. It keeps the API and experiment
code together while separating graph retrieval, benchmark construction, model
runs, and evaluation outputs.

## Experimental Input

All reported runs use the immutable linked release below by default:

| Input | Value |
|---|---|
| Release | `v2.1.0` |
| Graph | `download/releases/v2.1.0/tsotsa_food_kg_v2.1.0.ttl` |
| Triples | 994,965 |
| SHA-256 | `23a0af9ba8a849a4349e417aa64e3a4f781b7babeb4831bd15d36ec8dd4ea0d8` |
| Manifest | `download/releases/v2.1.0/manifest.json` |

The graph checksum, byte size, and release version are checked before an audit
or experiment starts. A run on a modified graph therefore fails instead of
silently producing incomparable results.

## Setup

```bash
cd assistant
cp .env.example .env
uv sync
```

Verify the frozen input:

```bash
uv run python main.py verify-release
```

Audit the population available for benchmark construction:

```bash
uv run python main.py audit-population \
  --output data/benchmark/population-audit.json
```

Generate the final deterministic benchmark:

```bash
uv run python main.py benchmark-generate \
  --per-category 100 \
  --seed 42 \
  --development-ratio 0.2 \
  --output data/benchmark/benchmark.jsonl \
  --development-output data/benchmark/benchmark.development.jsonl \
  --test-output data/benchmark/benchmark.test.jsonl \
  --manifest data/benchmark/benchmark.manifest.json
```

This command generates nutrient lookup, nutrient comparison, food composition,
clean ingredient-list, and country-consumption questions. Numeric comparisons
require the same component, RDF unit, and explicit measurement basis. Ingredient
questions require at least two typed ingredient resources with one clean common
name each; preparation, state, and curation labels invalidate the complete
question. Country questions require an explicit graph link to the pinned African
country vocabulary.

`benchmark.jsonl` is the authoritative complete benchmark. The same command
also writes `benchmark.development.jsonl` for prompt and parameter development,
and the held-out `benchmark.test.jsonl` for final evaluation. Their counts and
checksums are recorded in the common manifest; the partition files must not be
edited independently.

Validate every generated SPARQL query, gold answer, evidence triple, provenance
IRI, checksum, and food-level split:

```bash
uv run python main.py benchmark-validate \
  --input data/benchmark/benchmark.jsonl \
  --manifest data/benchmark/benchmark.manifest.json \
  --output data/benchmark/validation-report.json
```

Generate the held-out robustness and grounded-abstention challenges:

```bash
uv run python main.py benchmark-challenges-generate \
  --input data/benchmark/benchmark.test.jsonl \
  --robustness-count 100 \
  --abstention-count 50 \
  --seed 42 \
  --robustness-output data/benchmark/benchmark.robustness.jsonl \
  --abstention-output data/benchmark/benchmark.abstention.jsonl \
  --manifest data/benchmark/benchmark.challenges.manifest.json
```

The clean test set remains unchanged. `benchmark.robustness.jsonl` contains
paired test questions with controlled entity typos, missing spaces, case noise,
or grammatical noise while preserving the exact clean answer and evidence.
`benchmark.abstention.jsonl` asks natural questions about relations unsupported
by the frozen graph, such as live prices or allergy safety, and therefore tests
evidence-aware abstention rather than general world knowledge.

There is no human-review stage. A question enters `benchmark.jsonl` only when
its complete answer can be reconstructed from the frozen graph and passes the
automatic semantic eligibility rules. `benchmark-validate` independently
executes every stored query and checks its gold answer, evidence, provenance,
checksum, and split isolation.

Stored SPARQL is an executable gold oracle used to construct and validate the
benchmark. It must never be supplied to an evaluated QA condition. Systems
receive only the natural-language question and whatever evidence their declared
experimental condition is allowed to retrieve.

### Independently phrased supported benchmark

The unconstrained external benchmark measures natural information needs and
therefore intentionally contains many questions unsupported by the frozen
release. A separate fact-conditioned protocol measures supported QA without
silently filtering those external questions after observing system outputs.
It samples 100 held-out graph facts before authoring, balances five intents
(20 each), excludes known release errata, and assigns disjoint food resources
to two human authors. Authors see readable fact cards but no RDF, SPARQL, IRIs,
stored benchmark wording, or system predictions.

Prepare the two author packages deterministically:

```bash
uv run python main.py benchmark-supported-authoring-prepare \
  --benchmark data/benchmark/benchmark.test.jsonl \
  --errata ../quality_evaluation/data/v2.1.0/factual-audit/evaluation/factual-audit-errata.csv \
  --output-dir data/benchmark/supported-authoring \
  --per-category 20 \
  --seed 42
```

Send only `author-a-authoring-package.zip` and
`author-b-authoring-package.zip` to their respective authors. The archives
contain one CSV and the common guidelines; they deliberately exclude
`private-gold-key.jsonl`. Once both CSV files are complete, merge their fresh
wording with the hidden executable gold. Preserve returned files in the
`completed/` directory and do not overwrite the original blank packets:

```bash
uv run python main.py benchmark-supported-authoring-finalize \
  --protocol experiments/supported-human-qa-protocol.json \
  --key data/benchmark/supported-authoring/private-gold-key.jsonl \
  --packet author-a=data/benchmark/supported-authoring/completed/author-a.csv \
  --packet author-b=data/benchmark/supported-authoring/completed/author-b.csv \
  --output data/benchmark/supported/supported.test.jsonl \
  --manifest data/benchmark/supported/supported.manifest.json
```

The original graph-derived test items provide hidden facts and executable gold,
but their question strings are never shown to the authors. This experiment is
reported as a fact-conditioned independently phrased supported benchmark, not
as an unconstrained external-question sample or a new factual generalization
set. All QA systems must remain frozen before the completed packets are opened.
The preregistered hypotheses, checksums, analysis, and immutable system settings
are documented in `experiments/supported-human-qa-protocol.json` and verified
with `benchmark-supported-protocol-verify`.

After both packets are finalized, run all seven frozen conditions and their
paired statistical analysis through the single reproducibility launcher:

```bash
MODEL=/absolute/path/to/the/pinned/Qwen3-8B/snapshot \
  bash experiments/run_supported_human_qa.sh
```

Use `DRY_RUN=1` to inspect the exact commands without executing any evaluation.

The frozen aggregate configuration uses hybrid KAG as a common reporting
reference. The preregistered protocol instead names three confirmatory
contrasts (H1: hybrid--RAG, H2: KG-query--closed-book, H3: hybrid--KG-query).
After the launcher finishes, execute those unchanged contrasts directly over
the frozen predictions:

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

Final outputs are under `data/analysis/supported-human-test/`. Semantic RAG
reaches 0.640 exact accuracy and 0.750 macro-F1; KG query-only and hybrid KAG
reach 0.470 and 0.480 accuracy with 1.000 and 0.980 conditional accuracy.
H1 is rejected in the opposite direction, H2 is supported, and H3 is not
significant. Predictions and per-question scores are unchanged by the
confirmatory contrast correction.

Evaluate the symbolic KG query-only baseline on the held-out clean test set:

```bash
uv run python main.py kg-query-evaluate \
  --input data/benchmark/benchmark.test.jsonl \
  --output data/runs/kg-query/test.predictions.jsonl \
  --summary data/runs/kg-query/test.summary.json
```

For every item, the baseline receives only the natural-language question. It
classifies the relation, resolves food and component labels against the frozen
release, constructs a category-specific SPARQL query, and returns the answer,
supporting triples, and provenance. The stored gold SPARQL, answer, and entity
IRIs are unavailable during prediction and are read only by the evaluator.

Formally, for a question \(q\), entity and intent resolution produces
\(E(q)=(e,\tau)\). A deterministic template function constructs
\(T(e,\tau)=Q_{SPARQL}\), and execution over graph \(G\) returns the answer
and its trace: \(f_{KG}(q,G)=Execute(T(E(q)),G)=(a,\mathcal{E},\mathcal{P})\),
where \(\mathcal{E}\) is RDF evidence and \(\mathcal{P}\) is provenance.

Evaluate the same frozen baseline on paired noise and unsupported relations:

```bash
uv run python main.py kg-query-challenges-evaluate \
  --robustness-input data/benchmark/benchmark.robustness.jsonl \
  --abstention-input data/benchmark/benchmark.abstention.jsonl \
  --clean-predictions data/runs/kg-query/test.predictions.jsonl \
  --robustness-output data/runs/kg-query/robustness.predictions.jsonl \
  --abstention-output data/runs/kg-query/abstention.predictions.jsonl \
  --summary data/runs/kg-query/challenges.summary.json
```

This command does not tune or adapt the system on noisy cases. It reuses the
clean predictions to calculate paired accuracy loss and reports results by
perturbation family and question category.

## Semantic Retrieval Baseline

The semantic condition connects to the versioned Qdrant collection produced by
`indexation`. It independently loads the same pinned
`intfloat/multilingual-e5-large` revision and filters retrieval to food records
from release `v2.1.0`. No benchmark SPARQL, food IRI, answer IRI, or gold section
is supplied to Qdrant.

Inspect one natural-language query:

```bash
uv run python main.py semantic-search \
  "What nutrients are reported for Eru fufu?" \
  --top-k 5
```

Evaluate retrieval on the development partition before introducing an LLM:

```bash
uv run python main.py semantic-retrieval-evaluate \
  --input data/benchmark/benchmark.development.jsonl \
  --output data/runs/semantic-retrieval/development.predictions.jsonl \
  --summary data/runs/semantic-retrieval/development.summary.json \
  --top-k 1 --top-k 3 --top-k 5 --top-k 10 \
  --embedding-device cpu
```

Evaluate the same model without retrieval or graph evidence:

```bash
uv run python main.py llm-only-evaluate \
  --input data/benchmark/benchmark.development.jsonl \
  --output data/runs/llm-only/development.predictions.jsonl \
  --summary data/runs/llm-only/development.summary.json \
  --endpoint http://127.0.0.1:8765/v1/chat/completions \
  --model Qwen/Qwen3-8B \
  --max-tokens 1024 \
  --no-thinking \
  --workers 4
```

This closed-book condition receives only the natural-language question. It has
no access to Qdrant, TSOTSAGraph, benchmark SPARQL, or gold metadata.

Once the retrieval cutoff has been selected on the development partition, run
the grounded generation condition against an OpenAI-compatible endpoint:

```bash
uv run python main.py semantic-llm-evaluate \
  --input data/benchmark/benchmark.development.jsonl \
  --output data/runs/semantic-llm/development.predictions.jsonl \
  --summary data/runs/semantic-llm/development.summary.json \
  --top-k 10 \
  --endpoint http://127.0.0.1:8765/v1/chat/completions \
  --model Qwen/Qwen3-8B \
  --max-tokens 1024 \
  --no-thinking \
  --embedding-device cpu \
  --workers 4
```

Only the natural question and ranked Qdrant evidence are visible during
generation. Gold answers, entity IRIs, categories, supporting triples, and
SPARQL are introduced only by the evaluator after the prediction is complete.
The run reports answer quality, coverage, citation validity, and provenance
retrieval separately. A response that remains invalid JSON after all retries is
counted as an explicit generation-error abstention; transport and server errors
still stop the run. A deterministic context-window rejection is reported as a
`context_length_error`. Completed generations are checkpointed beside the
prediction file and automatically reused after an interrupted run.

## Final Statistical Analysis

Analyze all frozen test predictions without rerunning retrieval or generation:

```bash
uv run python main.py qa-results-analyze \
  --config experiments/qa-final-analysis.json \
  --output-dir data/analysis/final-test \
  --bootstrap-samples 10000 \
  --seed 42
```

The command requires identical question identifiers across conditions. It
reports paired 95% percentile-bootstrap intervals, two-sided exact McNemar
tests with Holm correction, category-level metrics, and an auditable error list
for the full hybrid KAG condition.

Create the deterministic experimental artifact after generating the reports:

```bash
uv run python main.py qa-results-archive \
  --config experiments/qa-final-artifact.json \
  --output releases/TSOTSAGraph-QA-final-v2.zip
```

The archive builder verifies the frozen benchmark and prediction hashes, adds
an internal SHA-256 manifest, normalizes ZIP metadata, and writes a checksum
sidecar. Repeated builds from identical inputs produce the same archive digest.

Frozen predictions can be rescored after a documented evaluator correction
without invoking retrieval or the LLM again:

```bash
uv run python main.py semantic-llm-rescore \
  --benchmark data/benchmark/benchmark.development.jsonl \
  --input data/runs/semantic-llm/development.prompt-v2.predictions.jsonl \
  --output data/runs/semantic-llm/development.prompt-v2.rescored.predictions.jsonl \
  --summary data/runs/semantic-llm/development.prompt-v2.rescored.summary.json
```

Evaluate the hybrid KAG condition after freezing the semantic-LLM prompt:

```bash
uv run python main.py hybrid-kag-evaluate \
  --input data/benchmark/benchmark.development.jsonl \
  --output data/runs/hybrid-kag/development.predictions.jsonl \
  --summary data/runs/hybrid-kag/development.summary.json \
  --top-k 10 \
  --max-graph-evidence 12 \
  --endpoint http://127.0.0.1:8765/v1/chat/completions \
  --model Qwen/Qwen3-8B \
  --max-tokens 1024 \
  --no-thinking \
  --embedding-device cpu \
  --workers 4
```

The run reports the deterministic graph-stage accuracy separately from final
LLM accuracy. Qdrant rank disambiguates resources sharing an exact graph alias;
lexical matches and relation-compatible semantic candidates fill any remaining
positions. The verbalizer receives at most 12 supporting
triples to keep prompts within the frozen model context window; the prediction
trace retains the complete graph evidence. Gold SPARQL and benchmark entities
remain hidden until scoring.

Run each hybrid ablation by adding exactly one of the following options to the
hybrid command and using a distinct output directory:

```text
--ablation no-semantic
--ablation no-evidence
--ablation no-provenance
```

`no-semantic` uses lexical graph entity resolution without Qdrant candidates.
`no-evidence` hides supporting triples from the verbalizer while retaining the
structured graph answer. `no-provenance` hides source IRIs from the verbalizer.
The existing semantic retrieval plus LLM condition is the independent
`no-graph-query` comparison.

## Full-Pipeline Robustness

After freezing the clean test runs, evaluate semantic RAG on the identical
perturbation and unsupported-relation sets:

```bash
uv run python main.py semantic-llm-challenges-evaluate \
  --robustness-input data/benchmark/benchmark.robustness.jsonl \
  --abstention-input data/benchmark/benchmark.abstention.jsonl \
  --clean-predictions data/runs/semantic-llm/test.predictions.jsonl \
  --clean-summary data/runs/semantic-llm/test.summary.json \
  --robustness-output data/runs/semantic-llm/robustness.predictions.jsonl \
  --abstention-output data/runs/semantic-llm/abstention.predictions.jsonl \
  --summary data/runs/semantic-llm/challenges.summary.json \
  --top-k 10 \
  --endpoint http://127.0.0.1:8765/v1/chat/completions \
  --model "$MODEL" \
  --temperature 0 \
  --seed 42 \
  --max-tokens 1024 \
  --no-thinking \
  --embedding-device cpu \
  --workers 4
```

Then evaluate the complete hybrid KAG pipeline without changing its clean-test
configuration:

```bash
uv run python main.py hybrid-kag-challenges-evaluate \
  --robustness-input data/benchmark/benchmark.robustness.jsonl \
  --abstention-input data/benchmark/benchmark.abstention.jsonl \
  --clean-predictions data/runs/hybrid-kag/test.predictions.jsonl \
  --clean-summary data/runs/hybrid-kag/test.summary.json \
  --robustness-output data/runs/hybrid-kag/robustness.predictions.jsonl \
  --abstention-output data/runs/hybrid-kag/abstention.predictions.jsonl \
  --summary data/runs/hybrid-kag/challenges.summary.json \
  --top-k 10 \
  --max-graph-evidence 12 \
  --endpoint http://127.0.0.1:8765/v1/chat/completions \
  --model "$MODEL" \
  --temperature 0 \
  --seed 42 \
  --max-tokens 1024 \
  --no-thinking \
  --embedding-device cpu \
  --workers 4
```

Both commands verify the clean summary before inference and fail if the model,
prompt, decoding, retrieval cutoff, or KAG evidence cap differs. They checkpoint
each generated response, enrich every prediction with challenge metadata, and
report clean-to-noisy loss by perturbation and question family. Failure analysis
assigns the earliest observable failed stage: semantic retrieval, entity
resolution, intent classification, query construction, graph execution, model
generation, abstention, or final verbalization.

After all three conditions have finished, produce the paired comparison:

```bash
uv run python main.py qa-challenges-analyze \
  --config experiments/qa-challenge-analysis.json \
  --output-dir data/analysis/challenges \
  --bootstrap-samples 10000 \
  --seed 42
```

The analysis verifies identical challenge identifiers, computes bootstrap
confidence intervals and exact McNemar tests with Holm correction, and writes
JSON, CSV, and a compact Markdown table for the paper.

The evaluator reports food Recall@k, complete multi-food retrieval, expected
section recall, RDF-evidence Recall@k, MRR, and nDCG overall and by question
family. Food retrieval and evidence retrieval are kept separate: retrieving the
right food but the wrong nutritional chunk does not receive full evidence
credit. Hyperparameters are selected on development; the held-out test command
is run only after the retrieval protocol is frozen.

Start the API:

```bash
uv run python main.py serve
```

The interactive documentation is available at `http://localhost:8000/docs`.

## Benchmark Protocol

### Independently authored questions

The graph-derived benchmark is complemented by a first collection of questions
written independently by two people who had not seen TSOTSAGraph: Author A has a
humanities/literature background and Author B a biological-sciences
background. Neither is presented as a nutrition or medical expert. They
receive neither a food list nor graph predicates, answers, question families,
or system outputs. Once both CSV forms are complete, freeze them for blind
adjudication with:

```bash
uv run python main.py benchmark-external-prepare \
  --source author-a=data/benchmark/external/author-a.csv \
  --source author-b=data/benchmark/external/author-b.csv \
  --output-dir data/benchmark/external/prepared
```

Preparation preserves the submitted wording, removes exact normalized
duplicates, flags possible near duplicates, and writes checksummed questions,
a duplicate report, and an annotation sheet that hides author identity. It does
not query TSOTSAGraph or infer answers. Graph answerability, gold evidence, and
provenance are assigned only during the subsequent adjudication stage described
in `experiments/external-qa-study.md`.

After adjudication, validate every RDF assertion and freeze entity-disjoint
development/test partitions:

```bash
uv run python main.py benchmark-external-validate \
  --questions data/benchmark/external/prepared/external-questions.jsonl \
  --annotations data/benchmark/external/prepared/external-gold-annotation.csv \
  --output-dir data/benchmark/external/final \
  --development-ratio 0.2 \
  --seed 42
```

The final external benchmark preserves naturally unsupported and ambiguous
questions as abstention and clarification cases. Questions are grouped by food
IRI or adjudicated food mention before splitting, preventing the same food from
appearing in both development and test.

The frozen external snapshot contains all 300 independently authored
questions: 12 answerable, 44 partially answerable, 11 ambiguous, and 233
unsupported by explicit assertions in release v2.1.0. It is split into 60
development and 240 test questions, with zero validation issues. These counts
measure the graph's real coverage under unconstrained questioning; they were
not specified to the authors in advance. Alignment links can normalize a
concept, but facts attached to an external target are not treated as graph
evidence because the linked resources are not materialized in this release.

This first collection is retained as an open-domain coverage stress test. The
second collection is entity-conditioned: its authors formulate natural food
and nutrition questions from a frozen list of food names, without seeing the
graph, schema, RDF identifiers, answers, or system outputs. Store that
collection under `data/benchmark/external-v2/`; never overwrite the first
frozen benchmark. Freeze the new questions before inspecting system behavior,
use only its development partition for configuration choices, and evaluate the
test partition once.

Prepare, audit, and freeze the entity-conditioned collection with:

```bash
uv run python main.py benchmark-external-prepare \
  --source author-a=data/benchmark/external-v2/raw/author-a.csv \
  --source author-b=data/benchmark/external-v2/raw/author-b.csv \
  --output-dir data/benchmark/external-v2/prepared

uv run python main.py benchmark-external-audit

uv run python main.py benchmark-external-validate \
  --questions data/benchmark/external-v2/prepared/external-questions.jsonl \
  --annotations data/benchmark/external-v2/prepared/external-gold-annotation.csv \
  --output-dir data/benchmark/external-v2/final
```

The second snapshot contains 296 unique questions after four exact duplicates
were removed: 24 are answerable, 3 partially answerable, 36 ambiguous, and 233
unsupported by explicit facts in release v2.1.0. Its deterministic audit first
resolves maximal food-name spans, then verifies the requested relation, value,
unit, RDF evidence, and provenance. It does not use predictions from any
evaluated QA condition. The low support rate, especially for generic dishes
submitted by Author B, is retained as a measured coverage result rather than
repaired with external Web knowledge.

Independently validate the answerability boundary on the frozen test split with
a blind, status-stratified sample. The command includes all 25 supported or
partially supported test questions plus seeded samples of 25 ambiguous and 50
unsupported questions; neither gold labels nor system outputs enter the form.

```bash
uv run python main.py benchmark-external-agreement-prepare \
  --annotations data/benchmark/external-v2/prepared/external-gold-annotation.csv \
  --questions data/benchmark/external-v2/final/external-benchmark.test.jsonl \
  --output-dir data/benchmark/external-v2/independent-audit \
  --unsupported-count 50 \
  --ambiguous-count 25 \
  --seed 42
```

After the independent annotator completes the blind CSV, preserve that file and
compute exact four-class agreement separately from supported-versus-other
agreement. Passing the frozen test split also reports post-stratified agreement
under the actual test distribution rather than the deliberately balanced audit
sample alone:

```bash
uv run python main.py benchmark-external-agreement-evaluate \
  --reference data/benchmark/external-v2/prepared/external-gold-annotation.csv \
  --annotations data/benchmark/external-v2/independent-audit/external-qa-answerability-blind.csv \
  --population data/benchmark/external-v2/final/external-benchmark.test.jsonl \
  --output data/benchmark/external-v2/independent-audit/agreement.json \
  --bootstrap-samples 10000 \
  --seed 42
```

The report includes observed agreement, Cohen's kappa, Gwet's AC1, bootstrap
intervals, per-reference-status agreement, the full confusion table, and
post-stratified exact agreement. It records the checksums of the reference,
completed annotation, and population files.

The deterministic KG query-only condition obtains 56.0% exact accuracy and
64.0% coverage on the 25 supported test questions, while correctly abstaining
on 96.74% of the 184 unsupported test questions. It does not yet clarify
ambiguous questions and does not implement every relation represented in the
gold, so its overall macro status-behavior accuracy is 56.76%. These figures
are reported as baseline limitations, not hidden by the unsupported majority.

Verify that observations judged incorrect by the factual audit do not occur in
the frozen QA answers or evidence:

```bash
uv run python main.py benchmark-quality-overlap-audit \
  --audit ../quality_evaluation/data/v2.1.0/factual-audit/annotator-a.csv \
  --adjudications ../quality_evaluation/data/v2.1.0/factual-audit/evaluation/factual-audit-disagreements.csv \
  --benchmark data/benchmark/benchmark.development.jsonl \
  --benchmark data/benchmark/benchmark.test.jsonl \
  --benchmark data/benchmark/external-v2/final/external-benchmark.test.jsonl \
  --output data/analysis/quality-overlap/qa-known-errors-overlap.json
```

The command exits unsuccessfully if any known incorrect observation appears
anywhere in a benchmark record. Food-level overlap is reported separately and
does not count as contamination when the audited observation itself is absent.

Evaluate one frozen condition on the external development split with:

```bash
uv run python main.py external-qa-evaluate \
  --condition kg-query \
  --input data/benchmark/external-v2/final/external-benchmark.development.jsonl \
  --output data/runs/external-v2/kg-query/development.predictions.jsonl \
  --summary data/runs/external-v2/kg-query/development.summary.json
```

Available conditions are `llm-only`, `semantic-rag`, `kg-query`, and
`hybrid-kag`. Parameters are selected only on development; the frozen
configuration is then applied once to the external test split. The evaluator
separates supported-answer quality, grounded abstention, and ambiguity
clarification, and reports a status-balanced score to prevent the unsupported
majority from inflating performance.

For the retained first open-domain collection, accepted component mappings were
also tested by repeating a graph condition with pinned target terminology:

```bash
uv run python main.py external-qa-evaluate \
  --condition kg-query \
  --input data/benchmark/external/final/external-benchmark.test.jsonl \
  --output data/runs/external/kg-query-mappings/test.predictions.jsonl \
  --summary data/runs/external/kg-query-mappings/test.summary.json \
  --mapping-terms ../alignment/source/ncit/ncit_terms.jsonl \
  --mapping-terms ../alignment/source/chebi/chebi_terms.jsonl \
  --mapping-terms ../alignment/source/fdc/nutrients.csv
```

Only terminology reachable through an accepted `rdf:type`, `skos:exactMatch`,
or `skos:closeMatch` assertion is exposed. On the frozen external test set this
ablation changes no prediction, showing that those independently authored
questions do not exercise the external mappings; this negative result prevents
claiming a downstream mapping benefit that the benchmark does not measure.

Reproduce the paired comparison and bind both predictions and all terminology
snapshots in a machine-readable report:

```bash
uv run python experiments/evaluate_mapping_qa_ablation.py \
  --baseline data/runs/external/kg-query/test.predictions.jsonl \
  --mapped data/runs/external/kg-query-mappings/test.predictions.jsonl \
  --mapping-term ../alignment/source/ncit/ncit_terms.jsonl \
  --mapping-term ../alignment/source/chebi/chebi_terms.jsonl \
  --mapping-term ../alignment/source/fdc/nutrients.csv \
  --output data/analysis/external-mapping-ablation.json
```

After all four frozen test runs are complete, generate the paired statistical
analysis without rerunning retrieval or generation:

```bash
uv run python main.py external-qa-analyze \
  --config experiments/external-v2-qa-final-analysis.json \
  --output-dir data/analysis/external-v2-test \
  --bootstrap-samples 10000 \
  --seed 42
```

The analysis includes an explicit deterministic `Always abstain` control and
keeps metric domains separate: supported-answer exactness and F1,
graph-relative abstention, ambiguity clarification, and behavior on the common
question subset. On the 237-question test partition, KG query-only and hybrid
KAG both obtain 56.0% exact accuracy and macro-F1 on the 25 supported
questions. Hybrid KAG substantially outperforms semantic RAG in exact accuracy
(+44.0 points; Holm-adjusted $p=0.00195$) and grounded abstention (+48.4
points; Holm-adjusted $p<10^{-15}$). KG query-only nevertheless has higher
overall behavior accuracy than the hybrid (81.9% versus 68.4%) because it
abstains correctly on 96.7% of unsupported questions, compared with 79.9% for
the hybrid. The always-abstain control reaches 77.6% micro behavior accuracy
but 0% supported-answer coverage, so micro behavior is never interpreted in
isolation. The analysis also reports deterministic 95% percentile-bootstrap
intervals, paired two-sided exact McNemar tests, Holm correction within each
metric family, category-level scores, input checksums, and an auditable hybrid
error file.

The benchmark covers nutrient lookup and comparison, food composition, clean
ingredient relations, and country-level geographic provenance. Every item
records:

- a stable identifier and development or test split;
- a canonical answer, accepted variants, units, and numeric tolerance;
- the food and entity IRIs involved;
- an executable SPARQL query and supporting RDF triples;
- source or provenance IRIs.

Foods are kept in a single split to prevent entity leakage. Automatic numeric
gold data exclude malformed, unitless, estimated, and trace values. Comparisons
require the same component and unit, and the pipeline never assumes a per-100-g
basis unless it is explicitly represented in RDF.

Primary benchmark questions use system-neutral wording and never name
TSOTSAGraph, RAG, KAG, or the evaluated model. Every experimental condition
therefore receives the same natural question. Graph release identity and source
attribution remain in benchmark metadata, evidence, and provenance fields. Any
future questions explicitly about TSOTSAGraph itself must be reported as a
separate graph-literacy or provenance subset.

Question text uses semantic food names rather than source-specific resource
identifiers. Common names are preferred; known dataset suffixes such as
`fruitveg81`, `food101`, `uecfood256`, `fao`, and `usda`, plus terminal curation
indices such as `01`, are removed from fallback display labels. Original IRIs
and dataset provenance remain unchanged in every benchmark record.

## Experimental Conditions

The planned comparison isolates the contribution of semantic retrieval,
structured graph querying, and answer generation:

1. **LLM-only (closed book):** the model answers without TSOTSAGraph evidence.
2. **Semantic retrieval + LLM:** a RAG baseline retrieves textualized graph
   records by semantic similarity and gives them to the model, without SPARQL
   traversal or structured query execution.
3. **KG query-only:** deterministic entity linking and SPARQL query templates
   return answers directly from TSOTSAGraph, without LLM answer generation.
   Coverage is reported because this condition supports only question families
   represented by its query templates.
4. **TSOTSAGraph-grounded hybrid:** semantic entity retrieval, structured graph
   querying, evidence selection, and provenance are combined before the LLM
   verbalizes the answer.
5. **Ablations:** semantic retrieval, structured graph context, evidence, and
   provenance are removed independently from the hybrid system.

All model-based conditions use the same pinned model and decoding settings.
Every condition uses the same frozen graph release, benchmark split, and entity
leakage controls. The KG query-only condition is evaluated as a symbolic
baseline and is therefore not forced to use a language model.

Primary metrics include exact or tolerance-aware answer accuracy, list
precision/recall/F1, coverage, appropriate abstention, evidence recall, citation
validity, and provenance traceability. An LLM judge may be reported only as a
secondary analysis.

Robustness is reported as clean accuracy, noisy accuracy, and the paired
accuracy drop. The robustness subset also reports entity-linking accuracy by
perturbation family. Abstention is scored separately as the proportion of
unsupported questions for which the system declines to make an unsupported
claim.

## Current Benchmark Snapshot

The committed seed-42 snapshot contains 480 automatically verified questions:
100 nutrient lookups, 100 nutrient comparisons, 100 food-composition questions,
100 country-consumption questions, and 80 clean ingredient-list questions. It
contains 96 development and 384 test questions over 480 distinct foods. Its
checksum is recorded in `data/benchmark/benchmark.manifest.json`, and the full
validation report contains zero issues. Keleng keleng and Eru fufu are pinned as
cultural-focus foods whenever they are eligible for a question family.

## KG Query-Only Snapshot

On the 384 held-out clean test questions, the deterministic KG query-only
baseline obtains 96.61% answer accuracy, 96.88% coverage, 99.73% conditional
accuracy, 94.53% entity-linking accuracy, and 100% question-type accuracy. It
answers all nutrient lookups and country questions correctly. The remaining 12
abstentions consist of ten unresolved homonymous food resources and two
ambiguous numeric comparisons; they are retained for error analysis rather than
resolved with gold benchmark metadata.

On the paired robustness subset, clean accuracy is 97%, noisy accuracy is 53%,
and the robustness drop is 44 percentage points. Case variation preserves 100%
accuracy, grammatical noise 80%, missing spaces 47.62%, and entity typos 0%.
This exposes exact lexical entity linking as the symbolic baseline's main
weakness. On the unsupported-relation subset, all 50 questions trigger an
appropriate abstention and none produces an unsupported answer.

## API Routes

| Route | Purpose |
|---|---|
| `GET /assistant/release` | Return the verified graph identity |
| `POST /assistant/chat` | Run the current deterministic retrieval baseline |
| `GET /assistant/tools` | List graph retrieval operations |
| `POST /assistant/feedback` | Store a human assessment |
| `GET /health` | Check API availability |

`POST /assistant/chat` is an inspection baseline, not the final LLM evaluation.
Model adapters and batch evaluation commands will consume the same versioned
benchmark and emit immutable run records under `data/runs/`.
