# Established Matcher Applicability Study

## Objective

Compare the proposed candidate-constrained methods with established executable
ontology-matching systems where task semantics permit a scientifically valid
comparison.

## Applicability audit

Before execution, classify each alignment task by source/target entity type and
required relation:

- FoodOn food and ingredient tasks: individual-to-class `rdf:type` prediction;
- ChEBI and NCIt component tasks: individual-to-class `rdf:type` prediction;
- FoodKG tasks: instance-to-instance SKOS relation prediction;
- FDC: entity-to-database-record SKOS relation prediction.

LogMap and BERTMap primarily produce ontology correspondences. They must not be
reported as direct baselines on heterogeneous instance-to-class or
instance-to-record tasks unless the transformation and output-relation mapping
are specified in advance. OLaLa may be evaluated if its candidate and relation
interfaces can preserve abstention and the task's relation semantics.

## Executed comparison

The NCIt component test contains 110 TSOTSA sources, 93 of which have an
accepted target, and a complete target vocabulary of 209,910 concepts. The
following established methods were executed on the same deterministic proxy:

- LogMap 4.0, from its official July 2021 standalone release;
- BERTMapLt from DeepOnto 0.9.3;
- OntoAligner 1.9.3 with fuzzy, TF-IDF, and SBERT matchers; and
- OLaLa with Qwen3-8B through OntoAligner 1.9.3.

All external matchers search the complete target vocabulary. Their top-one F1
scores range from 0.296 to 0.532, compared with 0.819 for the candidate-
constrained Qwen3-8B context method. On the 93 positive sources, the context
method correctly resolves 79; OntoAligner SBERT, the strongest external top-one
baseline, resolves 54. The paired exact McNemar test gives 27 corrections, two
regressions, and p=1.62e-6. OLaLa retrieves the gold target within its top five
for 97.8% of positive sources but reaches only 46.4% top-one accuracy, showing
that final disambiguation, rather than candidate retrieval alone, is the main
bottleneck in this setting.

LogMap's native complete alignment contains 105 mappings and attains precision
0.419, recall 0.473, and F1 0.444. Its common top-one score is reported
separately. BERTMapLt's native complete alignment contains 125 mappings and
attains precision 0.448, recall 0.602, and F1 0.514; its common top-one F1 is
0.373. A BERTMap feasibility run generated 3,506,082 positive and 14,024,544
negative intra-ontology training examples; the default three epochs would
process more than 52 million examples, so it was stopped before training and
is not reported as a completed result.

PARIS is not executed because the reversible proxy contains class declarations
and annotations rather than two populated relational graphs. Applying PARIS to
it would remove the evidence on which PARIS estimates relation functionality
and instance equivalence, and would therefore evaluate a different task.

## Interpretation constraint

The initial established-matcher comparison was conservative because its gold
was constructed from the lexical candidate pool: a plausible new target outside
that pool was counted as incorrect. The completed method-blind audit documented
below removes this known top-one relevance-pool bias. Consequently, the
adjudicated results under `output-audit/final-results/` supersede the initial
comparison for the paper's complete-vocabulary claim.

The generated table and paired tests are written to
`data/evaluation/established_matchers/ncit-components/` by
`established_matchers/summarize_results.py`.

The comparison must distinguish native matcher output from adapted output and
must include every produced mapping in the audit artifact.

## Complete-vocabulary proposed-method protocol

The primary follow-up removes the search-space asymmetry. It uses the same 110
held-out TSOTSA sources and the same complete 209,910-concept NCIT snapshot as
the established matchers. Candidate generation searches the full snapshot with
lexical and multilingual-E5 retrieval, retains each top 10, and forms an
unweighted reciprocal-rank-fusion pool of at most 20 concepts. The fixed
label-only Qwen3-8B baseline and graph-context policy rerank that pool.

Candidate recall is reported before top-one selection. This separates failures
to retrieve the accepted target from failures to disambiguate retrieved
candidates. A method-blind audit of every previously unjudged top-one output
then extends the original lexical-pool gold before the final comparison.

After running the retrieval and context-snapshot commands in the module
README, execute the label-only prior on the GPU server:

```bash
MODEL=/path/to/pinned/Qwen3-8B

uv run python main.py llm-rerank \
  --target ncit \
  --input data/end_to_end/ncit-components/ncit_union_top20.jsonl \
  --output data/end_to_end/ncit-components/ncit_llm_qwen3_8b.jsonl \
  --endpoint http://127.0.0.1:8765/v1/chat/completions \
  --model "$MODEL" --temperature 0 --seed 42 --max-tokens 128 --workers 8
```

Run the proposed contextual method with the study-specific context snapshot,
then apply its unchanged deterministic policy and evaluate the held-out split:

```bash
ALIGNMENT_NCIT_CONTEXT_FILE=data/end_to_end/ncit-components/ncit_context.jsonl \
uv run python main.py llm-context-rerank \
  --target ncit \
  --input data/end_to_end/ncit-components/ncit_union_top20.jsonl \
  --baseline-ranking data/end_to_end/ncit-components/ncit_llm_qwen3_8b.jsonl \
  --output data/end_to_end/ncit-components/ncit_context_qwen3_8b_raw.jsonl \
  --endpoint http://127.0.0.1:8765/v1/chat/completions \
  --model "$MODEL" --temperature 0 --seed 42 --max-tokens 256 --workers 8

uv run python main.py llm-context-rescore \
  --input data/end_to_end/ncit-components/ncit_context_qwen3_8b_raw.jsonl \
  --output data/end_to_end/ncit-components/ncit_context_qwen3_8b_test.jsonl

uv run python main.py context-evaluate \
  --input data/end_to_end/ncit-components/ncit_context_qwen3_8b_test.jsonl \
  --gold data/gold/ncit/ncit_component_reviewed.csv \
  --split data/splits/ncit_component_split.json --partition test \
  --output data/end_to_end/ncit-components/ncit_context_qwen3_8b_evaluation.json
```

To isolate RDF context from the effect of making a second model call, run the
same complete-vocabulary policy while excluding every RDF facet. This control
keeps the model, fused candidates, first-pass decision, prompt contract,
decoding parameters, and number of calls fixed:

```bash
ALIGNMENT_NCIT_CONTEXT_FILE=data/end_to_end/ncit-components/ncit_context.jsonl \
uv run python main.py llm-context-rerank \
  --target ncit \
  --input data/end_to_end/ncit-components/ncit_union_top20.jsonl \
  --baseline-ranking data/end_to_end/ncit-components/ncit_llm_qwen3_8b.jsonl \
  --output data/end_to_end/ncit-components/ncit_no_graph_equal_call_qwen3_8b_raw.jsonl \
  --endpoint http://127.0.0.1:8765/v1/chat/completions \
  --model "$MODEL" --temperature 0 --seed 42 --max-tokens 256 --workers 8 \
  --exclude-context-facet definition \
  --exclude-context-facet hierarchy \
  --exclude-context-facet type \
  --exclude-context-facet unit

uv run python main.py llm-context-rescore \
  --input data/end_to_end/ncit-components/ncit_no_graph_equal_call_qwen3_8b_raw.jsonl \
  --output data/end_to_end/ncit-components/ncit_no_graph_equal_call_qwen3_8b_test.jsonl

uv run python main.py context-evaluate \
  --input data/end_to_end/ncit-components/ncit_no_graph_equal_call_qwen3_8b_test.jsonl \
  --gold data/end_to_end/ncit-components/output-audit/evaluation/ncit_component_extended_gold_with_label_control.csv \
  --split data/splits/ncit_component_split.json --partition test \
  --output data/end_to_end/ncit-components/complete-vocabulary-no-graph-equal-call-test-evaluation.json

python experiments/evaluate_equal_call_control.py \
  --context data/end_to_end/ncit-components/ncit_context_qwen3_8b_test.jsonl \
  --control data/end_to_end/ncit-components/ncit_no_graph_equal_call_qwen3_8b_test.jsonl \
  --gold data/end_to_end/ncit-components/output-audit/evaluation/ncit_component_extended_gold_with_label_control.csv \
  --output data/end_to_end/ncit-components/complete-vocabulary-equal-call-control-comparison.json \
  --bootstrap-samples 10000 --seed 42
```

The no-RDF equal-call control obtains F1 0.6794, versus 0.8095 with RDF
context. Context corrects 14 positive-source decisions without regression
(accuracy delta 0.1333, source-bootstrap 95% CI [0.0762, 0.2000], exact
McNemar p=0.000122). One no-RDF prediction was absent from the pre-existing
extended gold and is conservatively counted as incorrect; no post-hoc judgment
is added after inspecting the control output.

## Method-blind incremental output audit

The original gold was created from a lexical pool. To avoid counting every
novel matcher output as automatically incorrect, pool the top-one outputs of
all complete-vocabulary systems and reuse every pair-level decision already in
the gold. Only previously unjudged pairs are independently annotated. The
generated CSVs use the same ten-column schema as the original agreement study,
but each pooled pair is judged independently because multiple NCIT classes may
validly type one source component.

The frozen run pools eight configurations, reuses 538 system-pair judgments, and
exposes 134 unique novel pairs from 61 sources. Annotators receive one CSV and
`novel-output-context.jsonl`; they must not receive
`novel-output-pool.jsonl`, which contains hidden system provenance. Follow
[`docs/MATCHER_OUTPUT_AUDIT_GUIDELINES.md`](../docs/MATCHER_OUTPUT_AUDIT_GUIDELINES.md).

Freeze each completed review independently before unblinding. The command
validates the full 134-pair set, immutable columns, final statuses, and
`rdf:type` relations, then records checksums and decision counts:

```bash
uv run python main.py matcher-audit-freeze \
  --manifest data/end_to_end/ncit-components/output-audit/manifest.json \
  --review data/end_to_end/ncit-components/output-audit/novel-output-review-annotator-a.csv \
  --annotator A \
  --output data/end_to_end/ncit-components/output-audit/frozen/annotator-a.json
```

Repeat with annotator B only after the independently completed file is
returned. Once both freeze records exist, compute pair-level agreement and a
source-cluster bootstrap interval:

```bash
uv run python main.py matcher-audit-evaluate \
  --manifest data/end_to_end/ncit-components/output-audit/manifest.json \
  --annotator-a data/end_to_end/ncit-components/output-audit/novel-output-review-annotator-a.csv \
  --annotator-b data/end_to_end/ncit-components/output-audit/novel-output-review-annotator-b.csv \
  --output-dir data/end_to_end/ncit-components/output-audit/evaluation \
  --bootstrap-samples 10000 \
  --seed 42
```

The evaluation reports observed binary agreement and Cohen's kappa before
adjudication. It also creates `disagreements.csv` with blank expert-decision
columns; neither frozen independent review is edited during adjudication.

After an expert completes `adjudicated_status`, `adjudicated_relation`, and
`adjudication_note` for every disagreement, merge the consensus and adjudicated
pairs with the historical gold:

```bash
uv run python main.py matcher-audit-build-gold \
  --manifest data/end_to_end/ncit-components/output-audit/manifest.json \
  --historical-gold data/gold/ncit/ncit_component_reviewed.csv \
  --annotator-a data/end_to_end/ncit-components/output-audit/novel-output-review-annotator-a.csv \
  --annotator-b data/end_to_end/ncit-components/output-audit/novel-output-review-annotator-b.csv \
  --adjudication data/end_to_end/ncit-components/output-audit/evaluation/disagreements.csv \
  --output data/end_to_end/ncit-components/output-audit/evaluation/ncit_component_extended_gold.csv
```

Finally, rescore all eight frozen top-one outputs against the extended judged
pool. The command verifies every prediction checksum and rejects any accepted
top-one output that remains outside the adjudicated gold:

```bash
uv run python main.py matcher-audit-rescore \
  --manifest data/end_to_end/ncit-components/output-audit/manifest.json \
  --gold data/end_to_end/ncit-components/output-audit/evaluation/ncit_component_extended_gold.csv \
  --proposed-system proposed-context \
  --output-dir data/end_to_end/ncit-components/output-audit/final-results
```

The final report contains precision, recall, F1, coverage, top-one accuracy,
and exact paired McNemar tests against the proposed contextual method. These
adjudicated results replace, rather than supplement, the conservative scores
that treated every previously unseen target as incorrect.

## Frozen adjudicated results

The two annotators agreed on 127 of 134 novel pairs (94.8% observed agreement;
Cohen's $\kappa=0.863$, source-cluster bootstrap 95% CI [0.752, 0.948]). Expert
adjudication resolved the seven remaining pairs. The extended gold contains 549
judged pairs and 105 positive sources among the 110 held-out sources.

The proposed contextual method obtains precision, recall, and F1 of 0.810. The
strongest established comparator, OntoAligner SBERT, obtains precision 0.582,
recall 0.610, and F1 0.595. On the 105 gold-positive sources, the proposed
method improves top-one correctness by 0.200 over OntoAligner SBERT; the exact
paired McNemar test gives $p=0.000508$. All six established comparisons favor
the proposed method and remain significant at $p<0.001$ after adjudication.
