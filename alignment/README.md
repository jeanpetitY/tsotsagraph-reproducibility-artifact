# TSOTSAGraph Alignment

Reproducible pipeline for aligning TSOTSAGraph entities with [FoodOn](https://foodon.org/),
[FoodKG](https://foodkg.github.io/), [USDA FoodData Central](https://fdc.nal.usda.gov/),
[ChEBI](https://www.ebi.ac.uk/chebi/), and the
[NCI Thesaurus](https://ncithesaurus.nci.nih.gov/).

The pipeline separates automatic candidate generation from human semantic
validation. It never modifies the input TSOTSAGraph dump: candidates, review
decisions, validation results, and RDF mappings remain separate artifacts.

> **Research status.** Candidate retrieval uses normalized labels and fuzzy
> string similarity as the lexical baseline. Human review determines whether a
> candidate is accepted or rejected. A separate context-aware reranking layer
> combines this baseline with source and target graph features and can abstain
> when its score or top-candidate margin is insufficient.

## Reproducibility Overview

```text
ORKG source export + target snapshots
                  |
                  v
        lexical candidate generation
                  |
                  v
          human label review
                  |
                  v
       propagation and validation
                  |
                  v
       provenance-aware RDF mappings
                  |
                  v
       context reranking + evaluation
```

| Stage | Input | Output | Automated |
|---|---|---|---|
| Source preparation | External KG or ontology release | `source/` snapshot | Mostly |
| Candidate generation | ORKG source export and target terms | `data/candidates/*.jsonl` | Yes |
| Review preparation | Candidate JSONL | `data/not_reviewed/**/*.csv` | Yes |
| Semantic review | Review CSV | Curated decisions | No |
| Validation | Reviewed CSV | JSON validation report | Yes |
| RDF export | Validated accepted rows | `mappings/*.ttl` | Yes |
| Context reranking | Candidate JSONL and pinned graphs | `data/context/*.jsonl` | Yes |
| Evaluation | Context ranking and reviewed CSV | `data/evaluation/*.json` | Yes |

Only the semantic review is intentionally manual. Given identical source
snapshots, configuration, parameters, and reviewed decisions, all other stages
can be rerun automatically.

## Requirements

- Python 3.14 or later
- [uv](https://docs.astral.sh/uv/)
- An ORKG source export in Turtle, available by default at
  `../download/data/food_graph.ttl`
- Sufficient disk space for the ChEBI and NCIT OWL releases and their compact
  term snapshots

All commands below are run from the `alignment/` directory.

## Quick Start

```bash
uv sync
cp .env.example .env
uv run python main.py config
uv run python main.py stats
```

`config` prints the resolved paths and parameters. `stats` verifies that the
ORKG source export and all available target snapshots can be read.

To inspect all commands and options:

```bash
uv run python main.py --help
uv run python main.py candidates --help
```

## Pinned Source Snapshots

The current alignment artifacts were generated from the following local inputs:

| Source | Version used | Snapshot date |
|---|---|---|
| ORKG source export | Live export used to build TSOTSAGraph `v2.1.0` | 2026-09-10 |
| FoodOn | `2025-12-30` | 2026-08-27 |
| FoodKG | Upstream version not exposed | 2026-08-28 |
| USDA FDC Foundation Foods | `2026-04-30` | 2026-09-10 |
| ChEBI | `255` | 2026-09-10 |
| NCIT | `26.02d` (`2026-03-19` release) | 2026-09-10 |

Exact paths, version IRIs, term counts, provenance notes, and SHA-256 values are
recorded in [`source/manifest.json`](source/manifest.json). Verify the local
files before reproducing an experiment:

```bash
sha256sum --check source/SHA256SUMS
```

## Reproduction Protocol

### 1. Prepare Target Snapshots

FoodOn files are read from `source/foodon/`. FoodKG, FDC, ChEBI, and NCIT can be
prepared with the commands below:

```bash
# FoodKG: paginated SPARQL extraction with a checkpoint after every page
uv run python main.py fetch-foodkg-terms

# USDA FDC: rebuild from the pinned Foundation Foods 2026-04-30 archive
uv run python main.py fetch-fdc-nutrients

# ChEBI and NCIT: download OWL, then build memory-efficient JSONL snapshots
uv run python main.py fetch-chebi
uv run python main.py build-chebi-terms
uv run python main.py fetch-ncit
uv run python main.py build-ncit-terms
```

The compact ChEBI and NCIT snapshots prevent candidate generation from loading
the complete OWL ontologies into memory. FoodKG retrieval writes incrementally;
`--page-size`, `--checkpoint-interval`, and `--quiet` control that process.

Structural context is built separately after candidate generation. These
commands read the existing candidates as a scope and never rewrite the lexical
term snapshots, candidates, or reviews:

```bash
uv run python main.py build-chebi-context \
  --candidates data/candidates/chebi_component_candidates.jsonl

uv run python main.py build-ncit-context \
  --candidates data/candidates/ncit_component_candidates.jsonl

uv run python main.py fetch-foodkg-context \
  --candidates data/candidates/foodkg_food_recipe_candidates.jsonl \
  --candidates data/candidates/foodkg_ingredient_candidates.jsonl
```

ChEBI and NCIT are streamed class by class with bounded memory. Their context
files contain direct superclass labels and definitions for candidate targets
only. FoodKG context retrieval follows recipe `uses`, ingredient `ing_name`,
type, and superclass relations in endpoint batches. It checkpoints to a
`.partial` file and publishes `foodkg_context.jsonl` only after every batch has
completed successfully.

To reproduce the reported results, use the archived source snapshots listed in source/manifest.json. Downloading the sources again may retrieve newer versions and produce different alignment candidates

### 2. Generate Candidates

The general form is:

```bash
uv run python main.py candidates \
  --target TARGET \
  --kind SOURCE_KIND \
  --target-kind TARGET_KIND \
  --min-score THRESHOLD \
  --limit MAX_CANDIDATES \
  --output data/candidates/OUTPUT.jsonl
```

The alignment tasks currently supported by the experimental pipeline are:

| Task | `--target` | `--kind` | `--target-kind` |
|---|---|---|---|
| TSOTSA foods to FoodOn classes | `foodon` | `food` | `class` |
| TSOTSA ingredients to FoodOn classes | `foodon` | `ingredient` | `class` |
| TSOTSA ingredients to FoodKG ingredients | `foodkg` | `ingredient` | `ingredient` |
| TSOTSA foods to FoodKG recipes | `foodkg` | `food` | `recipe` |
| TSOTSA components to FDC nutrients | `fdc` | `component` | `nutrient` |
| TSOTSA components to ChEBI chemicals | `chebi` | `component` | `chemical` |
| TSOTSA components to NCIT concepts | `ncit` | `component` | `biomedical_concept` |

FoodOn targets are OWL classes, whereas TSOTSA foods and ingredients are ORKG
individuals. Their accepted links are therefore exported as `rdf:type`
classification assertions. A contribution container is excluded when it points
to a separate canonical Food resource; standalone food contributions remain
eligible so source records are not lost.

ChEBI and NCIT targets are also OWL classes. Component alignment therefore
classifies the canonical TSOTSA component resources referenced as URI objects
of ORKG property `P62093`, instead of aligning every food-specific quantity
observation. `P62093` literal values have no subject IRI that can receive an
`rdf:type` assertion and are reported separately for later graph normalization.

Example for the ChEBI task:

```bash
uv run python main.py candidates \
  --target chebi \
  --kind component \
  --target-kind chemical \
  --min-score 90 \
  --limit 5 \
  --output data/candidates/chebi_component_candidates.jsonl
```

Candidate generation reports progress every 100 TSOTSA terms. Change this with
`--progress-interval N`, or disable progress with `--quiet`.

Each term is represented by a primary label and the synonyms or aliases
available in its source snapshot. Candidate generation normalizes and compares
every searchable TSOTSA label with the searchable labels of the target terms.
Consequently, the lexical score may come from a synonym-to-label or
synonym-to-synonym comparison even though the JSONL row displays the canonical
source and target labels. TSOTSA common and scientific names, FoodOn synonyms,
FoodKG aliases, and OBO synonyms from ChEBI and NCIT participate when available;
FDC aliases are deterministically derived from official nutrient labels and a
versioned set of established vitamin, mineral, language, and symbol variants.

When several target entities share the same normalized label or synonym, every
distinct target remains eligible for retrieval. Regenerating a detailed or
label-level review merges candidates with the existing editable file by source
and target identity: previous decisions are preserved, new candidates are
marked `pending`, and previous rows are retained even when they fall outside
the new retrieval limit.

The resulting fuzzy score is a retrieval score, not evidence of semantic
equivalence. Thresholds, candidate limits, and the source snapshots must
therefore be reported as experimental parameters.

### 2.1 End-to-End Food Candidate Study

The paper's original benchmark reranks a lexical top-five pool. The separate
end-to-end study measures candidate generation over the complete pinned FoodOn
and FoodKG term snapshots without modifying that historical benchmark.

Freeze a seeded sample of 200 currently unlinked FAO/INFOODS foods and retain
all previously linked FAO foods as positive controls:

```bash
uv run python main.py end-to-end-sample \
  --gold data/gold/foodon/foodon_food_class_reviewed.csv \
  --gold data/gold/foodkg/foodkg_food_recipe_reviewed.csv \
  --sample-size 200 \
  --seed 42
```

The command uses explicit `rdf:type C133000` membership and therefore covers
the complete 1,026-resource FAO population, including dataset members that are
not redundantly typed with the generic ORKG Food class. Sampling is
proportional across explicit food class, preparation-state marker, normalized
label length, and alias availability.

Retrieve lexical and dense top-10 candidates from complete snapshots. Lexical
retrieval has no score cutoff. Dense retrieval streams target batches and
checkpoints its bounded top-k state, so the 685,845 FoodKG recipes do not need a
full in-memory embedding matrix.

```bash
uv run python main.py end-to-end-lexical \
  --target foodon --target-kind class --limit 10 \
  --output data/end_to_end/foodon_lexical_top10.jsonl

uv run python main.py end-to-end-dense \
  --target foodon --target-kind class --limit 10 \
  --output data/end_to_end/foodon_dense_top10.jsonl \
  --device cuda

uv run python main.py end-to-end-lexical \
  --target foodkg --target-kind recipe --limit 10 \
  --output data/end_to_end/foodkg_lexical_top10.jsonl

uv run python main.py end-to-end-dense \
  --target foodkg --target-kind recipe --limit 10 \
  --output data/end_to_end/foodkg_dense_top10.jsonl \
  --device cuda
```

Recall on previously accepted controls is a non-regression diagnostic because
those controls originated in the historical lexical pool; it is not presented
as an independent estimate of full-population candidate recall:

```bash
uv run python main.py end-to-end-recall \
  --input data/end_to_end/foodon_lexical_top10.jsonl \
  --input data/end_to_end/foodon_dense_top10.jsonl \
  --gold data/gold/foodon/foodon_food_class_reviewed.csv \
  --output data/end_to_end/foodon_candidate_recall.json
```

Create method-blind sheets for two independent annotators:

```bash
uv run python main.py end-to-end-review \
  --target foodon \
  --input data/end_to_end/foodon_lexical_top10.jsonl \
  --input data/end_to_end/foodon_dense_top10.jsonl \
  --output-dir data/end_to_end/review/foodon
```

Each sheet follows the original agreement-study structure and contains one
source-target pair per row. The annotator completes `annotator_status`,
`annotator_relation`, and `annotator_note`; repeated source columns make the
candidates directly comparable without parsing multi-value cells. If no target
is suitable, every candidate for that source is rejected. If an independent
snapshot search finds a valid target outside the union, the annotator appends
one accepted row containing its IRI, label, and relation. Retrieval method,
score, rank, and the other annotator's decisions remain hidden. Re-running the
command preserves existing pair decisions and migrates the former source-level
format automatically.

Give each annotator a separate blind CSV together with the
[end-to-end annotation guidelines](docs/END_TO_END_ANNOTATION_GUIDELINES.md).
These guidelines are distinct from the original 500-source agreement protocol
because they require an independent search of the complete pinned target
snapshot and permit one accepted target row outside the candidate union.

After both annotators return complete files, validate them and generate the
pre-adjudication agreement report:

```bash
uv run python main.py end-to-end-evaluate \
  --target foodon \
  --candidate-union data/end_to_end/review/foodon/foodon_candidate_union.jsonl \
  --annotator-a data/end_to_end/review/foodon/foodon_blind_review_annotator_a.csv \
  --annotator-b data/end_to_end/review/foodon/foodon_blind_review_annotator_b.csv \
  --output-dir data/end_to_end/evaluation/foodon \
  --bootstrap-samples 10000 \
  --seed 42
```

The command rejects incomplete or altered sheets and creates a source-level
`disagreements.csv`. Once that file is independently adjudicated, rerun the
same command with `--adjudication` to compute final link yield, missing-target
rate, candidate-union coverage, Recall@1/5/10, MRR, and lexical-versus-dense
discovery overlap. FoodKG uses the same command with its corresponding files.

Primary FoodKG linkage metrics count `skos:exactMatch` and `skos:closeMatch`.
Associative `skos:relatedMatch` and `rdfs:seeAlso` decisions remain reported by
relation but are excluded from primary link yield and candidate recall. The
final report includes source-level bootstrap 95% confidence intervals for
agreement, total accepted-link yield, primary alignment yield,
candidate-union coverage, Recall@1/5/10, and MRR.

### 2.2 Frozen End-to-End Results

The completed two-annotator study evaluates 200 historically unlinked FAO foods
for each target. All disagreements were adjudicated in separate files; neither
annotator sheet was overwritten.

| Target | Binary agreement | Cohen's kappa | Primary links | Link yield (95% CI) | Dense R@10 / MRR | Lexical R@10 / MRR |
|---|---:|---:|---:|---:|---:|---:|
| FoodOn | 0.930 | 0.672 | 173 / 200 | 86.5% (81.5--91.0) | 0.838 / 0.435 | 0.277 / 0.139 |
| FoodKG | 0.665 | 0.387 | 74 / 200 | 37.0% (30.5--43.5) | 0.905 / 0.400 | 0.122 / 0.053 |

The lexical--dense union covers 160 of 173 accepted FoodOn targets (92.5%) and
71 of 74 accepted FoodKG targets (95.9%). Independent snapshot search identified
the remaining 13 FoodOn and 3 FoodKG targets. The lower FoodKG agreement reflects
the difficulty of deciding whether recipes with altered ingredients or
preparation states remain valid close matches; it is reported without
post-hoc modification of either annotator's decisions. Machine-readable results
and completed adjudications are in `data/end_to_end/evaluation/`.

### RQ1 African-Food Coverage

Generate the reproducible RQ1 coverage report from the frozen linked release:

```bash
uv run python main.py rq1-coverage-evaluate \
  --graph ../download/releases/v2.1.0/tsotsa_food_kg_v2.1.0.ttl \
  --mapping foodon=data/gold/foodon/foodon_food_class_reviewed.csv \
  --mapping foodkg=data/gold/foodkg/foodkg_food_recipe_reviewed.csv \
  --output-dir data/evaluation/rq1
```

The command analyzes every resource explicitly typed as an FAO West Africa
food. It reports direct-property coverage, ingredient and nutritional-component
distributions, normalized quantity completeness, input checksums, and a
food-level audit CSV. Historical FoodOn and FoodKG mapping coverage is labelled
as a candidate-constrained lower bound; unmatched foods are not interpreted as
absent from either external resource.

After both end-to-end annotation sheets have been adjudicated, add the final
reports without changing the descriptive analysis:

```bash
uv run python main.py rq1-coverage-evaluate \
  --graph ../download/releases/v2.1.0/tsotsa_food_kg_v2.1.0.ttl \
  --mapping foodon=data/gold/foodon/foodon_food_class_reviewed.csv \
  --mapping foodkg=data/gold/foodkg/foodkg_food_recipe_reviewed.csv \
  --end-to-end-report foodon=data/end_to_end/evaluation/foodon/evaluation.json \
  --end-to-end-report foodkg=data/end_to_end/evaluation/foodkg/evaluation.json \
  --output-dir data/evaluation/rq1
```

Only reports containing completed adjudication metrics are accepted. The
resulting prevalence and 95% confidence intervals describe the adjudicated
historically unlinked sample. They are kept separate from the historical lower
bounds and are not directly projected to the full 1,026-food population.

### Ambiguity-Stratified Context Evaluation

Test the contextual hypothesis without defining subgroups from test outcomes.
By default, a source is ambiguous only when its two highest-scoring frozen
lexical candidates have exactly the same score:

```bash
uv run python main.py ambiguity-evaluate \
  --candidates data/candidates/ncit_component_candidates.jsonl \
  --baseline data/context/ncit_component_llm_qwen3_8b.jsonl \
  --method data/context/ncit_component_llm_context_qwen3_8b_test.jsonl \
  --gold data/gold/ncit/ncit_component_reviewed.csv \
  --split data/splits/ncit_component_split.json \
  --partition test \
  --task-name ncit-components \
  --output-dir data/evaluation/ambiguity/ncit-components \
  --bootstrap-samples 10000 \
  --seed 42
```

The report gives accuracy, precision, recall, F1, coverage, paired corrections
and regressions, exact McNemar tests, bootstrap confidence intervals, and the
interaction between contextual gains in ambiguous and non-ambiguous strata.
The ambiguity definition uses only frozen lexical scores, never gold labels or
contextual predictions. A positive interaction therefore tests whether context
helps where lexical evidence underdetermines the target rather than merely
improving aggregate performance.

After running the same evaluation for every task, build the cross-task table
from the immutable JSON reports:

```bash
uv run python main.py ambiguity-summarize \
  --report data/evaluation/ambiguity/ncit-components/ambiguity-evaluation.json \
  --report data/evaluation/ambiguity/chebi-components/ambiguity-evaluation.json \
  --report data/evaluation/ambiguity/fdc-components/ambiguity-evaluation.json \
  --report data/evaluation/ambiguity/foodon-food/ambiguity-evaluation.json \
  --report data/evaluation/ambiguity/foodon-ingredient/ambiguity-evaluation.json \
  --output-dir data/evaluation/ambiguity
```

This aggregation does not recompute scores. It records the checksum of each
task-level report and exports the same comparison as JSON, CSV, and Markdown.

### Established Matcher Proxy

Conventional ontology matchers expect homogeneous class-to-class tasks, while
the component alignments in this project predict `rdf:type` links from TSOTSA
individuals to external classes. Prepare a reversible experimental proxy before
running these systems:

```bash
uv run python main.py established-proxy-prepare \
  --graph ../download/releases/v2.1.0/tsotsa_food_kg_v2.1.0.ttl \
  --target-terms source/ncit/ncit_terms.jsonl \
  --target-kind biomedical_concept \
  --gold data/gold/ncit/ncit_component_reviewed.csv \
  --split data/splits/ncit_component_split.json \
  --partition test \
  --output-dir data/established_matchers/ncit-components
```

The proxy preserves preferred labels, aliases, original IRIs, and input
checksums. It does not alter the released graph: proxy `owl:Class` declarations
and equivalence references exist only as matcher I/O. The independently locked
OntoAligner runner and its semantic limitations are documented in
[`established_matchers/README.md`](established_matchers/README.md).

### Complete-Vocabulary NCIT Comparison

The candidate-constrained study and established matchers use the same 110 test
sources but different search spaces. The following protocol runs the proposed
pipeline against the complete pinned vocabulary of 209,910 NCIT concepts. It
creates new artifacts under `data/end_to_end/ncit-components/` and does not
modify the frozen lexical candidates or their human reviews.

Materialize the test split and retrieve lexical and dense top-10 candidates:

```bash
uv run python main.py end-to-end-split-sources \
  --split data/splits/ncit_component_split.json \
  --partition test \
  --output data/end_to_end/ncit-components/test-sources.jsonl

uv run python main.py end-to-end-lexical \
  --source data/end_to_end/ncit-components/test-sources.jsonl \
  --target ncit --target-kind biomedical_concept --limit 10 \
  --output data/end_to_end/ncit-components/ncit_lexical_top10.jsonl

uv run python main.py end-to-end-dense \
  --source data/end_to_end/ncit-components/test-sources.jsonl \
  --target ncit --target-kind biomedical_concept --limit 10 --device cuda \
  --output data/end_to_end/ncit-components/ncit_dense_top10.jsonl
```

Fuse both rankings without fitting weights to the gold labels, then report
candidate recall separately from final selection:

```bash
uv run python main.py end-to-end-merge \
  --input data/end_to_end/ncit-components/ncit_lexical_top10.jsonl \
  --input data/end_to_end/ncit-components/ncit_dense_top10.jsonl \
  --limit 20 --rrf-constant 60 \
  --output data/end_to_end/ncit-components/ncit_union_top20.jsonl

uv run python main.py end-to-end-recall \
  --input data/end_to_end/ncit-components/ncit_lexical_top10.jsonl \
  --input data/end_to_end/ncit-components/ncit_dense_top10.jsonl \
  --input data/end_to_end/ncit-components/ncit_union_top20.jsonl \
  --gold data/gold/ncit/ncit_component_reviewed.csv \
  --ranks 1,5,10,20 \
  --output data/end_to_end/ncit-components/candidate_recall.json
```

Build structural context into a study-specific file rather than overwriting
the original candidate-scoped NCIT context snapshot:

```bash
uv run python main.py build-ncit-context \
  --candidates data/end_to_end/ncit-components/ncit_union_top20.jsonl \
  --output data/end_to_end/ncit-components/ncit_context.jsonl
```

The label-only and contextual runs then consume `ncit_union_top20.jsonl`.
Set `ALIGNMENT_NCIT_CONTEXT_FILE` to the study-specific context file for the
contextual run. Full commands and interpretation rules are recorded in
[`experiments/established-matcher-study.md`](experiments/established-matcher-study.md).
That protocol also provides the complete-vocabulary equal-call no-RDF control,
which holds the model, candidates, first-pass decision, second call, and
decoding fixed while removing only the four RDF facets.

### 3. Prepare and Perform Review

Create a detailed review sheet from the generated candidates:

```bash
uv run python main.py review \
  --input data/candidates/chebi_component_candidates.jsonl \
  --output data/not_reviewed/chebi/chebi_component_review.csv
```

This creates two identical files:

- `data/not_reviewed/chebi/chebi_component_review.csv` is the untouched
  generated artifact retained for traceability;
- `data/reviewed/chebi/chebi_component_review.csv` is the editable copy used by
  the reviewer.

If the file under `data/reviewed/` already exists, it is preserved so rerunning
the command cannot erase human decisions. Use `--reviewed-output` only when a
different editable path is required.

Large component alignments can be reviewed once per distinct label instead of
once per TSOTSA resource:

```bash
uv run python main.py review-labels \
  --input data/not_reviewed/chebi/chebi_component_review.csv \
  --output data/not_reviewed/chebi/chebi_component_label_review.csv
```

This command applies the same rule and creates the editable compact sheet at
`data/reviewed/chebi/chebi_component_label_review.csv`.

The reviewer records `status`, `final_relation`, and an optional
`reviewer_note`. Supported statuses are `accepted`, `rejected`, `needs_review`,
and `pending`. The accepted mapping relations are `rdf:type`,
`skos:exactMatch`, `skos:closeMatch`, `skos:relatedMatch`, and `rdfs:seeAlso`.

After label-level review, propagate the decisions to the resource-level file:

```bash
uv run python main.py apply-label-review \
  --input data/not_reviewed/chebi/chebi_component_review.csv \
  --labels data/reviewed/chebi/chebi_component_label_review.csv \
  --output data/reviewed/chebi/chebi_component_review.csv
```

### 4. Validate and Export

```bash
uv run python main.py validate \
  --input data/reviewed/chebi/chebi_component_review.csv

uv run python main.py export \
  --input data/reviewed/chebi/chebi_component_review.csv \
  --output mappings/chebi_component_mappings.ttl
```

Validation fails with a non-zero exit code for invalid statuses or scores,
unsupported relations, missing relations on accepted rows, duplicate accepted
pairs, or conflicting accepted targets. It also warns about suspicious rejected
equivalences and low-scoring `skos:exactMatch` decisions.

Only accepted rows are exported. Each mapping assertion is accompanied by its
review status, lexical score, matching method, and reviewer note when present.
The pipeline deliberately avoids `owl:sameAs`; it is too strong for most
cross-resource food alignments.

### 5. Context-Aware Reranking and Evaluation

The context-aware stage consumes the unchanged lexical candidates. It does not
regenerate or overwrite candidates, reviews, or RDF mappings:

```bash
# Group repeated labels and create deterministic development/test partitions
uv run python main.py context-split \
  --gold data/reviewed/fdc/fdc_component_reviewed.csv \
  --output data/splits/fdc_component_split.json \
  --development-ratio 0.30 \
  --seed 42

# Extract contextual features and produce an initial ranking
uv run python main.py context-rerank \
  --target fdc \
  --input data/candidates/fdc_component_candidates.jsonl \
  --output data/context/fdc_component_context.jsonl

# Select weights and thresholds using development entities only
uv run python main.py context-tune \
  --input data/context/fdc_component_context.jsonl \
  --gold data/reviewed/fdc/fdc_component_reviewed.csv \
  --split data/splits/fdc_component_split.json \
  --output data/evaluation/fdc_component_tuning.json \
  --objective f1

# Apply best_contextual parameters reported by context-tune without reloading RDF
uv run python main.py context-rescore \
  --input data/context/fdc_component_context.jsonl \
  --output data/context/fdc_component_contextual_test.jsonl \
  --lexical-weight 0.9 \
  --alias-weight 0 \
  --context-weight 0.1 \
  --accept-threshold 88 \
  --min-margin 0

# Evaluate once on the held-out test set
uv run python main.py context-evaluate \
  --input data/context/fdc_component_contextual_test.jsonl \
  --gold data/reviewed/fdc/fdc_component_reviewed.csv \
  --split data/splits/fdc_component_split.json \
  --partition test \
  --output data/evaluation/fdc_component_metrics.json
```

The default combined score assigns weights of `0.70`, `0.15`, and `0.15` to
the original lexical score, label/synonym compatibility, and contextual
compatibility. The decision rule is binary: the top candidate is `accepted`
only when its combined score reaches `--accept-threshold` and its separation
from the runner-up reaches `--min-margin`; otherwise the method `abstained`.
All weights and decision parameters are reported in the command output and
must be selected on development data, never on the final test partition.

The split groups entities by normalized source label before assignment. All
resources named `Energy`, for example, remain in the same partition even when
they have different IRIs. Positive and negative-only label groups are shuffled
separately using the recorded seed. This prevents repeated observations from
leaking an identical alignment decision from development into test.

TSOTSA profiles contain explicit types, names, ingredients, food components,
forms, groups, descriptions, geographic areas, and component measurement units
when present. FoodOn profiles add direct parent classes and definitions; FDC
profiles add official units, nutrient groups, and nutrient numbers. Separate
ChEBI and NCIT context snapshots add direct parent classes and definitions
without changing their lexical term snapshots. FoodKG gains recipe ingredients
and ingredient usage context when its endpoint context snapshot is available.
The output records context availability per candidate through
`context_available` and `matched_context_facets`.

`context-evaluate` reports precision, recall, F1, coverage, Hits@1, Hits@5, and
MRR against the detailed human-reviewed CSV. These reviewed candidates form an
evaluation reference for the retrieved candidate pool; they are not evidence
that entities never retrieved by the lexical baseline have no valid match.

Run the same ranking and evaluation with `--lexical-weight 1`,
`--alias-weight 0`, and `--context-weight 0` to obtain a directly comparable
lexical-only baseline under identical thresholds.

`context-tune` reports the best overall configuration, the best configuration
with a non-zero context weight, and the best strict lexical configuration. A
contextual method should only be claimed as an improvement when its held-out
test result exceeds the lexical baseline, not merely because it wins on the
development partition.

When no candidate has structural context, the report sets `context_eligible`
to `false` and `best_contextual` to `null`. This remains the expected FoodKG
result until `fetch-foodkg-context` completes against an available endpoint.

### 6. Reproduce the Paper Benchmark

The fixed experiment manifest lists the seven alignment tasks, their reviewed
references, leakage-safe splits, lexical baselines, and contextual outputs.
Run the complete benchmark with one command:

```bash
uv run python main.py benchmark \
  --config experiments/alignment-benchmark.json \
  --output-dir data/evaluation/benchmark \
  --bootstrap-samples 2000 \
  --seed 42
```

The command produces `benchmark.json` with metrics, provenance hashes,
confidence intervals, and paired comparisons; `results.csv` and `results.md`
with paper-ready tables; and `errors.jsonl` with retrieval, ranking,
false-positive, and abstention errors for qualitative analysis.

Confidence intervals use a percentile bootstrap whose sampling unit is the
source entity. Method comparisons use paired source entities, bootstrap
confidence intervals for metric differences, and two-sided paired
randomization tests. Random seeds, input paths, and SHA-256 hashes are recorded
in the report.

This is a **closed-candidate evaluation**: recall is measured within the
lexically retrieved and human-reviewed candidate pool. It must not be reported
as recall over every entity in an upstream ontology. The complete mappings were
reviewed by one expert. A separate blinded sample is used to measure
inter-annotator agreement.

Prepare the independent review package deterministically:

```bash
uv run python main.py agreement-sample \
  --config experiments/agreement-sample.json \
  --output-dir data/agreement \
  --seed 42
```

The representative sample initially contains 500 source entities stratified by task,
match/no-match outcome, lexical-score band, and candidate count. Every target
candidate for a selected source is retained. Files under `blind/` hide the
first review, lexical scores, suggested relations, and automatic predictions.
The second annotator completes only `annotator_status`, `annotator_relation`,
and `annotator_note`. Remaining no-match sources are written separately under
`negative_challenge/`; they support error analysis but are not pooled into the
primary representative agreement estimate.

Sixteen parser-affected records were resolved by consensus and excluded before
computing independent agreement. The reported agreement therefore uses 484
independently annotated sources. Its post-stratified estimate represents 2,274
of the 2,283 sources in the complete ranking pool; the remaining nine sources
belong to strata left without an independent observation after those
exclusions. Reports must keep these four denominators distinct: 2,283 ranked
sources, 500 sampled records, 484 independent records, and 2,274 represented
population sources.

Give the annotator the immutable files under `data/agreement/blind/` together
with [the annotation guidelines](docs/ANNOTATION_GUIDELINES.md). The annotator
must work on separate copies and return the same seven filenames; the blind
files and their manifest remain unchanged for provenance. Once the completed
files are available, validate them and calculate agreement with:

```bash
uv run python main.py agreement-evaluate \
  --config experiments/agreement-sample.json \
  --sample-dir data/agreement/blind \
  --annotations-dir /path/to/second-annotator-files \
  --output-dir data/agreement/evaluation \
  --bootstrap-samples 2000 \
  --seed 42
```

The command verifies that no candidate data were changed, requires a final
decision for every row, and rejects multiple accepted targets for one source.
It reports exact-target and match/no-match agreement, Cohen's kappa, Gwet's
AC1, relation agreement, stratified bootstrap confidence intervals, and a
separate adjudication sheet. Because sampling is disproportionally stratified,
reported estimates use inverse sampling-fraction weights within each task and
stratum.

An annotator may correct their own decisions before the annotation set is
frozen, provided that the first annotator's decisions remain hidden. Such a
correction is recorded under `data/agreement/revised/`, the replaced draft is
retained under `data/agreement/superseded/`, and the corrected file becomes the
final pre-adjudication input. Corrections made after unblinding remain separate
and cannot replace files used to calculate independent agreement.

When a corrected annotation changes the disagreement set, previously approved
decisions can be transferred only when every disagreement-defining field is
identical:

```bash
uv run python main.py agreement-carry-forward \
  --disagreements data/agreement/evaluation/disagreements.csv \
  --previous data/agreement/superseded/pre-freeze-foodkg-ingredient-draft/evaluation/adjudicated_disagreements.csv \
  --output data/agreement/evaluation/adjudicated_disagreements.csv \
  --manifest data/agreement/evaluation/adjudication-carry-forward.json
```

The command compares task, source, labels, stratum, both decisions, both
relations, and disagreement type. It leaves non-identical or incomplete cases
pending and records input and output checksums in its manifest.

If a corrected parser changes a sampled source's displayed label or candidate
set after annotation, its completed rows are marked with an `annotator_note`
starting with `Consensus post-parser correction`. The evaluator validates
those rows but excludes the entire source from independent-agreement metrics.
The migration policy, hashes, and excluded source counts are recorded in
`data/splits/annotated/annotated_blind_reviewed_annotation/migration_manifest.json`
and `data/agreement/evaluation/agreement.json`.

After an expert completes the three `adjudicated_*` columns in the generated
disagreement sheet, build the final gold standard without modifying either
annotator's original decisions:

```bash
uv run python main.py agreement-build-gold \
  --config experiments/agreement-sample.json \
  --adjudication data/agreement/evaluation/adjudicated_disagreements.csv \
  --approval data/agreement/evaluation/adjudication-approval.json \
  --output-dir data/gold
```

The command validates every adjudicated target and relation, applies the final
source-level decisions to copies of all seven review files, and records input
and output SHA-256 hashes in `data/gold/manifest.json`. When `--approval` is
provided, its recorded adjudication hash must match the completed CSV before
the gold standard can be marked `expert-approved`.

### 7. Embedding and LLM Baselines

Install the optional embedding dependencies only in this module:

```bash
uv sync --group embeddings
```

Generate E5 scores once, tune decisions on development, then apply the selected
parameters without rerunning the model:

```bash
uv run python main.py embedding-rerank \
  --target ncit \
  --input data/candidates/ncit_component_candidates.jsonl \
  --output data/context/ncit_component_embedding.jsonl \
  --device cuda

uv run python main.py embedding-tune \
  --input data/context/ncit_component_embedding.jsonl \
  --gold data/reviewed/ncit/ncit_component_reviewed.csv \
  --split data/splits/ncit_component_split.json \
  --output data/evaluation/ncit_component_embedding_tuning.json

uv run python main.py embedding-rescore \
  --input data/context/ncit_component_embedding.jsonl \
  --output data/context/ncit_component_embedding_test.jsonl \
  --accept-threshold SELECTED_THRESHOLD \
  --min-margin SELECTED_MARGIN
```

The default model is `intfloat/multilingual-e5-large` at the pinned revision
recorded by `--model-revision`. Model downloads are disabled by default; pass
`--allow-download` only while preparing an archived model snapshot.

The LLM baseline works with a local OpenAI-compatible vLLM or Ollama server:

```bash
uv run python main.py llm-rerank \
  --target ncit \
  --input data/candidates/ncit_component_candidates.jsonl \
  --output data/context/ncit_component_llm.jsonl \
  --endpoint http://localhost:8000/v1/chat/completions \
  --model PINNED_MODEL_ID \
  --max-tokens 128 \
  --workers 8
```

Its fixed prompt receives labels and synonyms, selects one candidate or
abstains, and excludes graph context. Every completed subject is checkpointed.
The benchmark manifest pins and compares `Qwen/Qwen3-8B` and
`tiiuae/Falcon3-7B-Instruct` under the same prompt and decoding protocol. A
model choice outside the fixed candidate set is retained as `invalid_output`,
not silently converted into a match, so its failure rate remains auditable.
An interrupted run resumes only when the candidate hash, endpoint, model,
prompt version, temperature, and seed match its metadata sidecar.
Concurrent workers only overlap HTTP requests; checkpoint writes remain atomic
and deterministically ordered by source IRI.

### Context-Aware LLM Method

The proposed method uses the same fixed candidate set and decoding settings as
the label-and-synonym LLM baseline, but adds explicit RDF-derived context for
both sides. TSOTSA facets can include type, ingredients, food components,
measurement units, form, food group, geography, descriptions, and usage by
foods. Target facets can include ontology definitions and hierarchy, or
source-specific units and nutrient groups. Missing context is represented as
unknown rather than as contradictory evidence.

Run the raw context-aware inference without reading test labels:

```bash
uv run python main.py llm-context-rerank \
  --target ncit \
  --input data/candidates/ncit_component_candidates.jsonl \
  --baseline-ranking data/context/ncit_component_llm_qwen3_8b.jsonl \
  --output data/context/ncit_component_llm_context_qwen3_8b_raw.jsonl \
  --endpoint http://localhost:8765/v1/chat/completions \
  --model PINNED_MODEL_ID \
  --temperature 0 \
  --seed 42 \
  --max-tokens 256 \
  --workers 8
```

The model returns one explicit action: `keep` preserves the complete baseline
decision, `override` selects a context-supported alternative from the fixed
candidate set, and `abstain` rejects the available candidates. An unavailable
action abstains; a parsable `keep` remains safe even if another response field
is malformed because it reuses the validated baseline target. This fixed
policy does not tune a threshold on test data.
Prompts are bounded deterministically to twelve values per facet and 240
characters per value. These limits, excluded facets, prompt version, input and
baseline checksums, model, endpoint, and decoding parameters are recorded in
the metadata sidecar.

Apply the fixed policy and evaluate only on the held-out test partition:

```bash
uv run python main.py llm-context-rescore \
  --input data/context/ncit_component_llm_context_qwen3_8b_raw.jsonl \
  --output data/context/ncit_component_llm_context_qwen3_8b_test.jsonl

uv run python main.py context-evaluate \
  --input data/context/ncit_component_llm_context_qwen3_8b_test.jsonl \
  --gold data/gold/ncit/ncit_component_reviewed.csv \
  --split data/splits/ncit_component_split.json \
  --partition test \
  --output data/evaluation/ncit_component_llm_context_qwen3_8b_test.json
```

For ablations, repeat inference with `--exclude-facets`, for example
`--exclude-facets unit,component` or
`--exclude-facets ingredient,geography,food_group`. Each ablation must use a
new output path; resumable outputs reject any prompt or facet mismatch.

The `no graph context` control is a second-call refinement with the same Qwen
model, union candidate pool, baseline prior, output contract, and decoding
settings as the proposed method; only source and target graph facets are
withheld. The complete-vocabulary adjudicated comparison additionally evaluates
the original label-only Qwen output on the same 110-source test partition. It
obtains F1 `0.654`, versus `0.810` with graph context (17 corrections, no
regressions on 105 gold-positive sources; exact McNemar `p=1.53e-5`). Two
previously unjudged label-only collisions were separately adjudicated and are
identified as such in the derived extended gold.

FoodKG is excluded from the final context-aware comparison until its pinned
target-context snapshot can be constructed. Its public endpoint returned HTTP
502 during the experiment; source-only context is not reported as a symmetric
context-aware evaluation.

The frozen held-out results are generated in
`data/evaluation/benchmark/results.md`. Against the label-and-alias Qwen
baseline, the final method preserves F1 on FoodOn foods (`0.9963`), FoodOn
ingredients (`0.9971`), and FDC components (`0.9959`), improves ChEBI from
`0.8763` to `0.8821`, and improves NCIT from `0.6631` to `0.8187`. The NCIT
gain is significant under the paired randomization test (`p = 0.0005`, 2,000
samples); the smaller ChEBI gain is not significant.

The cross-model robustness study uses the identical prompt and decision policy.
With `gpt-4o-mini-2024-07-18`, context preserves FDC F1 at `0.9451`, improves
ChEBI from `0.8216` to `0.8541` (`p = 0.2589`), and improves NCIT from
`0.6243` to `0.8432` (`Delta F1 = 0.2189`, 95% CI `[0.1460, 0.3055]`,
`p = 0.0005`). The NCIT improvement contains 19 corrected test entities and
no regressions. Falcon3-7B does not reproduce these gains because it frequently
returns action labels in the decision field; the fixed parser and policy retain
these failures as abstentions rather than silently repairing model output.
OpenAI runs record the requested and served model identifiers, response IDs,
backend fingerprints when provided, service tier, execution date, and token
usage without storing the API key.

### NCIT ablation study

The ablation study uses Qwen3-8B, the frozen NCIT test partition, the same
candidate pool, prompt, decoding parameters, and decision policy as the full
context-aware method. Each variant removes only the stated RDF facets. The
reported difference is relative to the full method (`F1 = 0.8187`); confidence
intervals and `p` values use 2,000 source-level paired samples.

| Variant | Retained graph context | F1 | Delta F1 | 95% CI | p |
|---|---|---:|---:|---:|---:|
| Full context | type, unit, definition, hierarchy | 0.8187 | - | - | - |
| No type | unit, definition, hierarchy | 0.7812 | -0.0374 | [-0.0974, 0.0183] | 0.2609 |
| No unit | type, definition, hierarchy | 0.7895 | -0.0292 | [-0.0907, 0.0276] | 0.3258 |
| No definition | type, unit, hierarchy | 0.7917 | -0.0270 | [-0.0829, 0.0251] | 0.4298 |
| No hierarchy | type, unit, definition | 0.7396 | -0.0791 | [-0.1442, -0.0219] | 0.0165 |
| Source only | type, unit | 0.6911 | -0.1276 | [-0.2048, -0.0591] | 0.0015 |
| Target only | definition, hierarchy | 0.7749 | -0.0438 | [-0.0986, 0.0084] | 0.1249 |
| No graph context | none | 0.6809 | -0.1378 | [-0.2164, -0.0610] | 0.0005 |

The largest individual loss comes from removing the NCIT hierarchy. Removing
all graph context significantly reduces F1, while source-only context performs
worse than target-only context. The single-facet type, unit, and definition
effects point in the expected direction but are not individually significant
on this test sample.

### Paired error analysis

Compare the final context-aware ranking with its label-and-alias LLM baseline:

```bash
uv run python main.py error-analyze \
  --baseline data/context/ncit_component_llm_qwen3_8b.jsonl \
  --method data/context/ncit_component_llm_context_qwen3_8b_test.jsonl \
  --gold data/gold/ncit/ncit_component_reviewed.csv \
  --split data/splits/ncit_component_split.json \
  --partition test \
  --task-name "NCIT components" \
  --baseline-name llm-qwen3-8b \
  --method-name llm-context-qwen3-8b \
  --output-dir data/evaluation/error-analysis/ncit-qwen3-8b
```

The command writes a provenance-aware JSON summary, a complete subject-level
transition CSV, and a Markdown report. A correction includes either recovery
of an accepted gold target or correct abstention on a gold-negative source; a
regression is the reverse transition. The report retains the LLM action,
confidence, evidence facets, and rationale for qualitative inspection.

On NCIT, the context-aware Qwen method produces 18 corrections, 5 regressions,
71 preserved correct decisions, and 16 preserved errors over 110 test source
entities. Every changed outcome is an explicit `override`: 18 of 23 overrides
correct the baseline and 5 regress. Most corrections replace a generic chemical
element with the corresponding dietary concept; the remaining corrections
resolve spelling or synonym variation such as `Thiamin`/`Thiamine`. The main
residual failures are generic-versus-dietary granularity mismatches and short
ambiguous labels (`Mg`, `Ca`, `Na`, `Cr`, `V`, and `Fer`). The Vitamin D
regression is an over-specific selection of ergocalciferol (vitamin D2) for a
generic vitamin D source. Repeated display labels in the report correspond to
distinct ORKG source IRIs and remain separate evaluation units.

### Freeze the results

Create an immutable result-only package after the benchmark, agreement, and
error analyses are complete:

```bash
uv run python main.py results-freeze --version 2.1.0
uv run python main.py results-verify --release-dir results/v2.1.0
```

The package contains evaluation reports, agreement reports, experiment
manifests, a release manifest, and `SHA256SUMS`. It records checksums for the
method implementation but deliberately does not duplicate source ontologies,
candidate pools, gold files, or ranked JSONL artifacts. Existing result
releases are never overwritten.

## Data Organization

```text
alignment/
|-- alignment/              Python package
|   |-- context/            context profiles, reranking, and evaluation
|   |-- core/               configuration
|   |-- kg/                 source-specific adapters
|   |-- services/           candidate and review workflows
|   `-- utils/              shared term and text utilities
|-- source/                 local experimental inputs
|   |-- chebi/
|   |-- fdc/
|   |-- foodkg/
|   |-- foodon/
|   `-- ncit/
|-- data/
|   |-- candidates/         automatically generated JSONL files
|   |-- context/            context-aware rankings
|   |-- evaluation/         machine-readable metric reports
|   |-- splits/             deterministic development/test manifests
|   |-- not_reviewed/       generated CSV review sheets
|   `-- reviewed/           human-reviewed CSV files
|-- experiments/            fixed benchmark manifests
|-- mappings/               exported RDF mapping graphs
|-- .env.example
|-- main.py
`-- pyproject.toml
```

Generated candidates must not be edited manually. Human decisions belong only
in `data/reviewed/`; RDF files in `mappings/` are derived artifacts.

## Source-Specific Notes

- **FoodOn:** labels and synonyms are extracted from the local OWL and TSV
  files. FoodOn targets are ontology classes, while TSOTSA foods are generally
  individuals; accepted mappings classify the TSOTSA individuals with
  `rdf:type`. Contribution wrappers with a separate canonical Food resource are
  not alignment subjects.
- **FoodKG:** terms are fetched from its SPARQL endpoint using paginated requests
  and incremental checkpoints. Recipe and ingredient targets are evaluated as
  separate tasks. Structural context is kept in `foodkg_context.jsonl`; endpoint
  failure cannot replace it with a partial snapshot.
- **FDC:** `fetch-fdc-nutrients` reads every official nutrient ID, name, number,
  and unit from the pinned USDA Foundation Foods `2026-04-30` archive. Candidate
  generation derives base names and chemical symbols from these official labels
  and adds the versioned aliases declared in `alignment/kg/fdc.py`; no separate
  manually maintained alias file is required.
  `--selection PATH` may be used only for an explicitly scoped experiment; it
  is never applied by default.
  Mappings use TSOTSA-managed identifiers of the form
  `https://tsotsa.org/usda/fdc/nutrient/{id}`.
- **ChEBI:** intended for chemically precise components such as vitamins, fatty
  acids, amino acids, sugars, and minerals. `chebi_context.jsonl` is separate
  from the lexical snapshot that produced the reviewed candidates.
- **NCIT:** provides broader biomedical concepts. `ncit_context.jsonl` is also
  a separate candidate-scoped structural snapshot. SNOMED CT is not included
  because it requires a separately licensed release and workflow.

## Configuration

Runtime settings are loaded from `.env`. The complete documented template is
available in [`.env.example`](.env.example); the principal variables are:

| Variable | Purpose |
|---|---|
| `ALIGNMENT_TSOTSA_GRAPH_FILE` | TSOTSAGraph RDF input |
| `ALIGNMENT_FOODON_ONTOLOGY_FILE` | FoodOn OWL snapshot |
| `ALIGNMENT_FOODKG_TERMS_FILE` | FoodKG JSONL snapshot |
| `ALIGNMENT_FOODKG_CONTEXT_FILE` | Separate FoodKG structural context |
| `ALIGNMENT_FDC_NUTRIENTS_FILE` | FDC nutrient CSV |
| `ALIGNMENT_CHEBI_TERMS_FILE` | Compact ChEBI JSONL snapshot |
| `ALIGNMENT_CHEBI_CONTEXT_FILE` | Candidate-scoped ChEBI context |
| `ALIGNMENT_NCIT_TERMS_FILE` | Compact NCIT JSONL snapshot |
| `ALIGNMENT_NCIT_CONTEXT_FILE` | Candidate-scoped NCIT context |
| `ALIGNMENT_MIN_LEXICAL_SCORE` | Default candidate threshold |
| `ALIGNMENT_CANDIDATE_LIMIT` | Default candidates per source term |

Command-line options override the matching defaults. Paths are resolved from
the module directory, making commands independent of the caller's shell path
once executed from `alignment/`.

## Reproducibility Checklist

Before publishing an experimental release, record or archive:

- the ORKG source export date and checksum;
- the resulting TSOTSAGraph release identifier;
- exact FoodOn, FoodKG, FDC, ChEBI, and NCIT source snapshots;
- the Git commit and `uv.lock` file used for execution;
- candidate thresholds, candidate limits, and selected term kinds;
- unmodified candidate JSONL files;
- reviewed CSV files and the review protocol;
- validation output and exported Turtle mappings.

This separation makes automatic retrieval results auditable while preserving
the human judgments required for semantic alignment evaluation.
