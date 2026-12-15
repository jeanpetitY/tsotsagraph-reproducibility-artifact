# TSOTSAGraph Intrinsic Quality Evaluation

This standalone UV module evaluates immutable TSOTSAGraph RDF artifacts for
RQ2. It does not import the `download` or `alignment` modules and does not
modify the evaluated graph.

## Setup

```bash
cd quality_evaluation
uv sync
```

## Core Graph

During development, evaluate the current local snapshot with:

```bash
uv run tsotsa-quality-evaluation \
  --graph ../download/data/food_graph.ttl \
  --profile core \
  --output-dir data/core
```

For paper results, use the immutable core artifact and manifest from the final
release:

```bash
uv run tsotsa-quality-evaluation \
  --graph ../download/releases/v2.1.0/tsotsa_food_kg_v2.1.0.ttl \
  --manifest ../download/releases/v2.1.0/manifest.json \
  --profile core \
  --output-dir data/v2.1.0/core
```

## Linked Graph

After independent annotation and adjudication, evaluate the graph containing
the frozen mappings separately:

```bash
uv run tsotsa-quality-evaluation \
  --graph ../download/releases/v2.1.0/tsotsa_food_kg_v2.1.0.ttl \
  --manifest ../download/releases/v2.1.0/manifest.json \
  --profile linked \
  --output-dir data/v2.1.0/linked
```

Use `--skip-shacl` only for quick exploratory runs. Paper-facing reports must
include normative SHACL validation.

## Snapshot Compatibility

Keep the RDF snapshot used for alignment immutable. Compare it with a newly
downloaded, curated ORKG snapshot before building the linked release:

```bash
uv run tsotsa-snapshot-diff \
  --baseline ../download/data/food_graph.ttl \
  --candidate ../download/data/food_graph_2026-09-15.source.orkg.ttl \
  --mappings-dir ../alignment/mappings \
  --curation-review curation/orkg_food_provenance_review.csv \
  --output-dir data/snapshot-diff-2026-09-15
```

The comparison preserves the baseline checksum and reports added and removed
foods, expected curation deletions, dangling mapping sources, and changed
source context for surviving mapped entities. Existing reviews are not rerun;
only added or materially changed entities form an alignment delta.

## Source-to-Release Capabilities

Compare the frozen ORKG source with the enriched release using executable graph
patterns rather than only their total triple counts:

```bash
uv run tsotsa-source-release-audit \
  --source ../download/releases/v2.1.0/tsotsa_food_kg_v2.1.0.source.orkg.ttl \
  --release ../download/releases/v2.1.0/tsotsa_food_kg_v2.1.0.ttl \
  --output-dir data/v2.1.0/source-release
```

The reports cover normalized numeric value--unit pairs, standard provenance,
reviewed external links, SHACL shapes, and OWL declarations. The accompanying
CSV lists every labeled ORKG contribution or dataset source and its exported
food-link count; the JSON report separates scientific-contribution links,
dataset-source links, other source relations, and their total.

## Outputs

- `quality-report.json`: complete metrics, exact denominators, input checksum,
  interpretation notices, and optional release provenance;
- `quality-report.md`: concise paper-oriented summary;
- `quality-issues.csv`: auditable issue-level output;
- `curation-review.csv`: non-destructive review sheet for provenance gaps,
  including sourced duplicate candidates and suggested curation actions;
- `shacl-results.ttl`: complete PySHACL validation graph.

The initial evaluation covers:

- graph size and RDF term structure;
- class and property declarations;
- illegal object/datatype property punning;
- object properties used with literals and datatype properties used with
  resources;
- explicit domain and range typing coverage;
- explicit membership in disjoint classes;
- property presence and cardinality according to embedded SHACL shapes;
- RDFS-label coverage for ORKG resources;
- graph-level and direct entity-level `dcterms:source` and
  `prov:wasDerivedFrom` coverage;
- ORKG `Contribution` typing and explicit FAO/legacy-`USDA` grouping coverage,
  reported separately from standard provenance (the latter represents
  FruitVeg81, Food-101, and UEC FOOD 256, not FoodData Central);
- incoming ORKG article/dataset coverage and generated image-dataset
  provenance coverage;
- normative embedded-shape validation with PySHACL.

Property availability is reported with two explicit food denominators:

- `class_closure` contains every ORKG resource typed as `Food` or one of its
  transitive subclasses, including food ingredients;
- `selected_food_resources` contains the primary food records selected by the
  release policy and is the denominator used for paper-facing food coverage.

SHACL constraints inherited from the ORKG templates retain their original
cardinalities. A property with `minCount 0` is optional: its absence lowers the
reported availability coverage but does not create a SHACL violation. Domain
and range coverage similarly reports explicit typing and must not be interpreted
as an inconsistency under the Open World Assumption.

Missing explicit domain or range types are reported as Open World coverage
indicators rather than logical errors. Automated validation does not establish
the factual correctness of nutrient values. Generate the independent,
stratified factual audit with:

```bash
uv run tsotsa-factual-audit sample \
  --graph ../download/releases/v2.1.0/tsotsa_food_kg_v2.1.0.ttl \
  --fao-source-dir ../importer_tool/data/food_group \
  --output-dir data/v2.1.0/factual-audit \
  --per-stratum 100 \
  --overlap-per-stratum 20 \
  --seed 42
```

The protocol, decision vocabulary, and evaluation command are documented in
`experiments/nutrient-value-audit.md` and
`curation/FACTUAL_AUDIT_GUIDELINES.md`.

Evaluate the completed sheets and adjudications with:

```bash
uv run tsotsa-factual-audit evaluate \
  --annotator-a data/v2.1.0/factual-audit/annotator-a.csv \
  --annotator-b data/v2.1.0/factual-audit/annotator-b.csv \
  --adjudications data/v2.1.0/factual-audit/evaluation/factual-audit-disagreements.csv \
  --output-dir data/v2.1.0/factual-audit/evaluation
```

In addition to the JSON, Markdown, and disagreement reports, evaluation writes
`factual-audit-errata.csv`. This file identifies every adjudicated error by
observation, food, and component IRI; records the published value and unit;
preserves the final source-evidence note; and recommends a correction action.
It is an erratum for immutable `v2.1.0`, not a silent modification of that
release.

## ORKG Curation Review

The current upstream-correction sheet is stored at
`curation/orkg_food_provenance_review.csv`. Its suggestions are diagnostic:
they never delete or rewrite graph resources. Complete `semantic_decision`,
`orkg_action`, `reviewer`, and `notes` after checking the source paper, the
proposed target, and the upstream change.

Use `accepted` or `rejected` only for `semantic_decision`. Record the operation
performed in ORKG separately, for example `deleted`. Verify that upstream
deletions have propagated to the public triplestore before freezing a new
source snapshot.

Use the actions as follows:

- `merge_exact_duplicate`: retain the sourced target and redirect or remove the duplicate in ORKG;
- `review_possible_duplicate`: compare both resources and their source papers before merging;
- `retype_food_group`: remove the incorrect `Food` typing and apply the appropriate group class;
- `retype_food_component`: represent the row as a component of its food rather than a food;
- `delete_test_resource`: remove the accidental test contribution;
- `inspect_placeholder_resource`: recover the intended entity from its paper or remove the placeholder;
- `manual_review`: inspect the paper because lexical evidence is insufficient.

An exclusion from a release must reference a reviewed row, state its rationale,
and, for duplicates, identify the retained ORKG resource. Upstream correction in
ORKG remains preferable to a local exclusion.

Predicates that legitimately occur with both resource and literal values are
reported as mixed RDF properties. A declaration as `rdf:Property` is accepted
for this case and is kept distinct from illegal simultaneous declarations as
`owl:ObjectProperty` and `owl:DatatypeProperty`.
