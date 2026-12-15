# End-to-End Food Alignment Annotation Guidelines

Version: 1.0

## Purpose

These guidelines define the independent annotation of the TSOTSAGraph
end-to-end food-linking study. The study evaluates both candidate generation
and semantic alignment for West African foods. Unlike the original agreement
study, the annotator must determine whether a valid target exists outside the
provided candidate union.

The task is performed independently by two annotators. Before their files are
frozen, annotators must not access retrieval methods, ranks, scores, current
TSOTSAGraph mappings, the other annotator's decisions, or adjudication results.

## Evaluation Tasks

Two files are annotated independently:

- TSOTSAGraph foods to FoodOn classes;
- TSOTSAGraph foods to FoodKG recipe resources.

Each file contains one source-target pair per row. Rows sharing the same
`subject_iri` form one source choice set. Candidate order is randomized and
does not indicate relevance.

## Columns to Complete

For existing candidate rows, edit only:

- `annotator_status`: `accepted` or `rejected`;
- `annotator_relation`: required only on an accepted row;
- `annotator_note`: a concise semantic justification when useful.

Do not change or reorder existing rows, labels, IRIs, task names, or item
identifiers. Every existing row must receive a final status.

## Decision Procedure

For each `subject_iri`:

1. Read the full TSOTSAGraph food label and compare every proposed target.
2. Inspect authoritative target labels, synonyms, definitions, and hierarchy
   when labels alone are insufficient. Use the pinned ontology or target
   snapshot supplied with the study.
3. Check species, food part, preparation, processing, ingredients, geographic
   origin, and culturally meaningful distinctions.
4. Search the complete pinned target snapshot independently, even when a
   proposed candidate appears plausible.
5. Record exactly one of the three outcomes described below.

Lexical or embedding similarity retrieves candidates; it does not establish a
semantic match. Never accept a target solely because of spelling similarity or
its position in the file.

## Outcomes Represented in the Pair-Level CSV

The outcome is derived from the candidate-row decisions; it is not entered in
a separate outcome column.

### Candidate accepted

When one candidate in the provided choice set is the best valid target:

- mark that row `accepted`;
- assign the appropriate relation;
- mark every other row for the source `rejected`.

### No suitable target

When neither the candidate union nor the complete pinned target snapshot
contains an adequate target:

- mark every provided candidate `rejected`;
- do not add a row;
- briefly state `No suitable target in the pinned snapshot` in one note when
  the reason is not self-evident.

The evaluation derives the outcome `no_suitable_target`.

### Valid target missing from the candidate union

When the complete pinned snapshot contains a valid target that is absent from
the provided candidates:

- mark every provided candidate for the source `rejected`;
- append one new row for the valid external target;
- copy `task`, `subject_iri`, `subject_label`, and `subject_kind` exactly from
  the source choice set;
- enter the authoritative `target_iri` and `target_label`;
- mark the new row `accepted` and assign its relation;
- leave `item_id` empty; the processing pipeline assigns its deterministic
  identifier;
- explain briefly how the target was verified in `annotator_note`.

The evaluation derives the outcome `missing_candidate` by comparing the added
pair with the frozen candidate union. Add at most one external target per
source.

## Relation Policy

### FoodOn

FoodOn targets are ontology classes, whereas TSOTSAGraph foods are
individuals. Use `rdf:type` when the source is legitimately an instance of the
target class. A broader FoodOn class may be accepted when it truthfully
classifies the food, but a shared ingredient, plant, or lexical fragment is
insufficient.

Do not replace a culturally specific TSOTSAGraph identity with a generic
equivalence assertion. Classification preserves the source label, preparation,
geographic context, and provenance.

### FoodKG

FoodKG food targets are recipe resources. Use `skos:closeMatch` when a recipe
represents the same dish or a strongly compatible preparation but the two
resources are not safely interchangeable. This is the normal relation for
food-to-recipe mappings.

Use `skos:exactMatch` only when both records clearly denote the same food or
database referent at equivalent granularity. Reject candidates that share only
an ingredient, a generic food term, or an incompatible preparation.

Do not use `owl:sameAs`. Use `skos:relatedMatch` or `rdfs:seeAlso` only for a
rare, defensible associative link and explain the decision. Such associative
links do not count as an equivalent target unless the evaluation protocol
explicitly reports them separately.

## Independent Snapshot Search

The independent search is required to distinguish failure of candidate
generation from genuine absence in the target resource.

- Search labels and synonyms, including normalized punctuation and word order.
- Inspect broader and narrower FoodOn classes when the exact surface form is
  absent.
- For FoodKG, inspect recipe meaning rather than relying on a broken
  dereferenceable Web page; use the pinned snapshot or SPARQL endpoint.
- Search the supplied frozen snapshot only. Do not use a newer upstream
  release, because its contents may differ from the evaluated candidate space.
- Record the authoritative IRI, not a search-result or documentation URL.

## Cultural-Specificity Rule

Do not reject a valid FoodOn classification merely because the TSOTSAGraph
food has a more specific African or local name. Conversely, do not select a
generic FoodKG recipe when doing so would erase ingredients, preparation, or
cultural identity essential to the dish. Prefer a justified weaker relation or
no suitable target over an unsupported equivalence.

## Prohibited Practices

- Do not inspect generator names, ranks, scores, or current mapping status.
- Do not accept multiple targets for one source.
- Do not force a match when the pinned snapshot contains no adequate target.
- Do not alter or remove existing candidate rows.
- Do not search a different version of FoodOn or FoodKG.
- Do not consult the other annotator or primary review before files are frozen.
- Do not resolve disagreements during independent annotation.

## Completion Checklist

Before returning each file, verify that:

- every original candidate row is `accepted` or `rejected`;
- each source has at most one accepted row, including appended rows;
- every accepted FoodOn row uses `rdf:type`;
- every accepted FoodKG row has a justified SKOS relation;
- rejected rows have an empty relation;
- an appended target contains an authoritative IRI and label;
- no original identifier, label, filename, or row order has changed.

After both annotation files are frozen, agreement and candidate-generation
metrics are computed before adjudication. Disagreements are then resolved in a
separate artifact without overwriting either independent annotation.
