# External Nutrition QA Study

## Objective

Evaluate TSOTSAGraph access on questions written independently of the graph
schema, benchmark templates, SPARQL queries, and current system outputs.

## Roles and blinding

1. Two question authors who have not seen TSOTSAGraph independently write
   natural food and nutrition questions. Author A has a humanities/literature
   background and Author B has a biological-sciences background. They receive
   no food list, graph schema, benchmark intents, stored answers, or system
   predictions; neither profile is treated as a nutrition or medical expert.
2. Each author writes 100--150 questions in their own words. No quota is imposed
   for answerable, unsupported, multilingual, or question-family categories;
   these properties are measured only after collection.
3. After question collection, a deterministic fact audit derives answerability
   from the frozen graph and records gold answers, evidence triples, and
   provenance. Unsupported or ambiguous questions remain in the evaluation set
   with an abstention or clarification label.
4. The system receives only the original question text. Prompts, retrieval
   parameters, and models remain frozen from the main experiment.

## Sampling constraints

- Do not provide authors with food names or existing benchmark intent names.
- Preserve authors' wording; only encoding errors may be corrected.
- Remove exact duplicates and manually inspect automatically flagged near
  duplicates before adjudication.
- Keep every answerable, unsupported, and ambiguous item in an audit log.

## Second entity-conditioned food collection

The original 300-question collection remains an open-domain stress test and is
never replaced. The second collection asks the same two authors to formulate
natural questions from a frozen list of food names. They receive no graph
access, predicates, RDF identifiers, answerability hints, expected answers, or
system outputs. This entity-conditioned protocol intentionally improves topical
coverage, but it is reported separately and is not described as unconstrained
question authoring.

Before any system is run, preserve the submitted files byte-for-byte, prepare
and checksum the questions under `data/benchmark/external-v2/`, adjudicate them
against the immutable release, and create entity-disjoint development and test
partitions. Development results may guide configuration; the test partition is
opened once after prompts, retrieval settings, and decision rules are frozen.
The question authors perform no annotation. A reproducible fact-level audit
resolves maximal food mentions and verifies the requested relation directly in
the immutable graph. The audit never reads evaluated-system predictions and is
therefore independent of the four QA conditions.

```bash
uv run python main.py benchmark-external-prepare \
  --source author-a=data/benchmark/external-v2/raw/author-a.csv \
  --source author-b=data/benchmark/external-v2/raw/author-b.csv \
  --output-dir data/benchmark/external-v2/prepared
```

Create the evidence-backed gold draft before validation:

```bash
uv run python main.py benchmark-external-audit \
  --questions data/benchmark/external-v2/prepared/external-questions.jsonl \
  --audit data/benchmark/external-v2/audit/fact-level-audit.csv \
  --annotations data/benchmark/external-v2/prepared/external-gold-annotation.csv
```

The audit selects full food names before overlapping generic aliases, permits
only tightly bounded spelling variation, and checks requested facts, values,
units, RDF evidence, and provenance. The validator creates the final
entity-disjoint split only after this audit succeeds.

For reference, the first open-domain collection was prepared with:

```bash
uv run python main.py benchmark-external-prepare \
  --source author-a=data/benchmark/external/author-a.csv \
  --source author-b=data/benchmark/external/author-b.csv \
  --output-dir data/benchmark/external/prepared
```

The command preserves wording, assigns stable identifiers, records input and
output checksums, removes exact normalized duplicates, flags possible near
duplicates, and creates a blind gold-adjudication sheet without author codes.

## Gold construction and validation

Allowed statuses are `answerable`, `partially_answerable`, `unsupported`,
`ambiguous`, and `excluded`. Answerable rows require a canonical answer,
N-Triples evidence, and source IRIs. Partial, unsupported, ambiguous, and
excluded decisions require a concise explanation. Columns containing multiple
values (`answer_entity_iris`, `food_mentions`, `food_iris`, `evidence_triples`,
and `source_iris`) use JSON arrays of strings.

Validate the completed gold and create leakage-safe development/test splits:

```bash
uv run python main.py benchmark-external-validate \
  --questions data/benchmark/external-v2/prepared/external-questions.jsonl \
  --annotations data/benchmark/external-v2/prepared/external-gold-annotation.csv \
  --output-dir data/benchmark/external-v2/final \
  --development-ratio 0.2 \
  --seed 42
```

The validator checks immutable question text, allowed decisions, graph IRIs,
RDF evidence, provenance, and completeness. Questions sharing a food IRI or a
normalized food mention remain in one partition. Unsupported and ambiguous
questions remain in the benchmark to measure abstention and clarification;
excluded questions are retained in a checksummed audit file.

## Frozen benchmark outcome

The two authors submitted 300 questions. All were retained: 12 (4.0%) are
fully answerable from explicit assertions in TSOTSAGraph v2.1.0, 44 (14.7%)
are partially answerable, 11 (3.7%) are ambiguous, and 233 (77.7%) request
facts that the frozen release does not support. The entity-disjoint split
contains 60 development and 240 test questions, and the validation report
contains no issues.

This distribution is an observed outcome rather than an authoring quota.
FoodOn, FoodKG, ChEBI, NCIt, and FoodData Central mappings may support concept
normalization, but the external target descriptions and facts are not imported
into the release and therefore cannot be used as gold evidence here.

The second entity-conditioned collection contains 296 unique questions after
four exact duplicates were removed. The frozen fact audit identifies 24
answerable, 3 partially answerable, 36 ambiguous, and 233 unsupported
questions. It resolves at least one graph food in 96 questions, but retains the
distinction between entity presence and availability of the requested fact.
The final validation report contains zero structural, evidence-membership, or
provenance issues.

On the entity-conditioned test partition, the deterministic KG query-only
baseline reaches 56.0% exact accuracy at 64.0% coverage over the 25 supported
questions and 96.74% grounded abstention accuracy over 184 unsupported
questions. Its macro status-behavior accuracy is 56.76%; clarification accuracy
is 0% because the symbolic baseline does not generate clarification questions.

The three model-based conditions use Qwen3-8B with temperature 0, seed 42,
thinking disabled, and a 1,024-token output limit. Semantic retrieval uses
`top-k=10`; hybrid KAG admits at most 12 structured graph evidence items. These
settings were recorded in `experiments/external-v2-qa-final-analysis.json`
before the test partition was evaluated.

## System evaluation

Run each condition on the development partition, freeze prompts and retrieval
parameters, and then run the unchanged configuration once on the test
partition. For example:

```bash
uv run python main.py external-qa-evaluate \
  --condition kg-query \
  --input data/benchmark/external-v2/final/external-benchmark.development.jsonl \
  --output data/runs/external-v2/kg-query/development.predictions.jsonl \
  --summary data/runs/external-v2/kg-query/development.summary.json
```

The same command supports `llm-only`, `semantic-rag`, and `hybrid-kag`.
Model-based conditions use the common endpoint, model, decoding, and worker
options; semantic conditions also use `--top-k`, while the hybrid condition
uses `--max-graph-evidence`.

The final evaluator reports answer accuracy and macro-F1 only on the 25 fully
or partially answerable test questions. Graph-relative abstention is measured
on the 184 unsupported test questions for grounded conditions, and
clarification is measured on the 28 ambiguous test questions. Because
unsupported means absent from the frozen graph rather than false in the world,
closed-book answers to those questions are not scored without an independent
factual reference answer.
Macro status accuracy is reported alongside micro accuracy so that a system
that always abstains cannot appear strong merely because unsupported questions
are the majority. The final analysis also includes an explicit deterministic
`Always abstain` control; it requires no model inference and is reconstructed
from the frozen test statuses.

## Frozen test results

KG query-only and hybrid KAG each obtain 56.0% exact accuracy and macro-F1 on
the 25 supported questions. The hybrid improves over semantic RAG by 44.0
percentage points in exact accuracy (Holm-adjusted $p=0.00195$) and 48.4 points
in grounded abstention (Holm-adjusted $p<10^{-15}$). It does not improve over
KG query-only on supported exactness, and its 79.9% unsupported abstention is
lower than KG query-only's 96.7%. Consequently, KG query-only has the highest
overall behavior accuracy (81.9%), while the hybrid reaches 68.4%. The
always-abstain control reaches 77.6% micro behavior accuracy but answers none of
the supported questions; its macro status score is only 25.0%. These results
show that structured graph access drives the gains, while unconstrained LLM
verbalization can reduce selective reliability.

The complete predictions, confidence intervals, paired bootstrap differences,
exact McNemar tests, Holm corrections, and error inventory are stored under
`data/runs/external-v2/` and `data/analysis/external-v2-test/`.

## Reporting

Report accuracy, macro-F1, coverage, citation validity, provenance completeness,
and correct abstention for each system. Break results down by author, language,
answerability, question family discovered after authoring, and whether the food
appears in the original generated benchmark. Use paired bootstrap intervals and
exact McNemar tests with Holm correction. Publish the original authoring forms,
adjudicated gold file, exclusions, and checksums.

## Required files

- `data/benchmark/external/question-authoring-form.csv`
- `data/benchmark/external/gold-adjudication-form.csv`
- completed forms from both question authors
- an adjudication manifest binding the frozen graph checksum
