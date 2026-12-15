# Independent Alignment Annotation Guidelines

Version: 1.0

## Purpose

These guidelines define the independent second annotation of TSOTSAGraph
alignment candidates. The goal is to estimate annotation reliability and to
identify disagreements requiring expert adjudication. The task is not to
maximize agreement with the first reviewer.

The annotator must not access the first review, lexical scores, suggested
relations, or automatic model predictions before completing the annotation.

## Annotation Unit

The annotation unit is one TSOTSAGraph source entity together with all target
candidates shown for that source. Candidate rows for the same `subject_iri`
form one choice set.

For every source, select exactly one of these outcomes:

1. **One valid target:** mark exactly one candidate `accepted` and every other
   candidate for the source `rejected`.
2. **No valid target:** mark every candidate for the source `rejected`.

Every row must receive a final `accepted` or `rejected` status. Do not add,
delete, reorder, or edit identifiers, labels, or any other immutable column.

## Columns to Complete

- `annotator_status`: `accepted` or `rejected`.
- `annotator_relation`: required only on the accepted row; leave it empty on
  rejected rows.
- `annotator_note`: optional justification. Add a concise note for ambiguous
  cases, culturally important distinctions, and decisions requiring external
  evidence.

## Decision Procedure

For each source choice set:

1. Read the complete TSOTSAGraph source label and its entity kind.
2. Compare every candidate rather than accepting the first plausible label.
3. Inspect the authoritative target definition, synonyms, and hierarchy when
   labels alone are insufficient. Use the ontology or SPARQL endpoint rather
   than relying on a broken dereferenceable Web page.
4. Determine whether the source is an instance of a target class or whether
   both sides denote alignable resources or concepts.
5. Check meaningful qualifiers such as species, anatomical part, preparation,
   processing, nutrient form, unit, geographic origin, and cultural identity.
6. Accept only the best semantically justified candidate. If none is
   sufficiently justified, reject all candidates.
7. Assign the relation according to the policy below.

Lexical similarity is evidence for candidate retrieval, not proof of semantic
equivalence. A synonym may justify a match, while an identical short label may
still be ambiguous or incorrect.

## Relation Policy

### `rdf:type`

Use `rdf:type` when the TSOTSAGraph source resource is an instance of an
external ontology class.

- FoodOn food and ingredient classes
- ChEBI chemical classes
- NCIT biomedical concept classes

A broader class may be accepted when it truthfully classifies the source. For
example, a specific raw food can be typed by the corresponding FoodOn raw-food
class. Do not use `skos:exactMatch` merely because the labels are identical when
the source is an individual and the target is a class.

### `skos:exactMatch`

Use `skos:exactMatch` when TSOTSAGraph and the target denote the same concept or
database referent and the mapping can be used interchangeably for the study's
scope. Spelling, language, punctuation, or a genuine synonym do not prevent an
exact match.

This relation is primarily applicable to:

- FoodKG ingredient resources
- USDA FoodData Central nutrient identifiers

Do not use `skos:exactMatch` when one side adds or loses a meaningful
preparation, chemical form, food part, species, or cultural distinction.

### `skos:closeMatch`

Use `skos:closeMatch` when the concepts are strongly related and suitable for
alignment but are not safely interchangeable.

Typical cases include:

- a TSOTSAGraph food aligned with a FoodKG recipe representation;
- a generic ingredient aligned with a preparation-specific ingredient;
- a nutrient family aligned with a particular measurement or chemical form;
- a match that differs by a meaningful level of granularity.

FoodKG food targets are recipe resources and should normally use
`skos:closeMatch`, even when their labels match a TSOTSAGraph food or dish.

### `skos:relatedMatch` and `rdfs:seeAlso`

Use these only when there is a defensible associative link but neither typing
nor close conceptual equivalence holds. They should be rare in the evaluated
alignment set. Explain the decision in `annotator_note`.

## Source-Specific Guidance

### FoodOn

FoodOn candidates are ontology classes. Accept a candidate when the
TSOTSAGraph food or ingredient is legitimately an instance of that class and
use `rdf:type`. Preserve culturally specific TSOTSAGraph names and properties;
typing must not replace them.

### FoodKG

FoodKG distinguishes recipes and ingredient-name resources. Use
`skos:closeMatch` for food-to-recipe mappings. For ingredient resources, use
`skos:exactMatch` only for interchangeable concepts and `skos:closeMatch` for
meaningful granularity or preparation differences.

### USDA FoodData Central

FDC nutrient IDs are external database records rather than ontology classes.
Use SKOS mappings, not `rdf:type`. Distinguish nutrients whose names differ by
measurement basis, energy unit, chemical form, or calculation method. For
example, energy in kcal and energy in kJ must not be treated as automatically
interchangeable without the relevant TSOTSAGraph context.

### ChEBI

Use `rdf:type` only when the TSOTSAGraph component denotes an instance of the
selected chemical class. Distinguish atoms, ions, molecular entities, chemical
roles, and broad groups. A matching synonym attached to an unrelated ChEBI
entity is insufficient.

### NCIT

Use `rdf:type` for a valid biomedical concept class. Acronyms and one-letter
labels are highly ambiguous and require definition-level evidence. Reject
genes, procedures, diseases, units, or administrative concepts that merely
share a label with a nutrient.

## Cultural-Specificity Rule

Do not reject a valid broader classification solely because TSOTSAGraph
contains a more culturally specific label. The mapping may classify the source
while TSOTSAGraph retains its local name, ingredients, preparation, geographic
origin, and provenance.

However, do not assert conceptual equivalence when the external target would
erase a distinction essential to the food's identity. In such cases, select a
weaker relation when supported or reject all candidates and explain the missing
target in the note.

## Prohibited Practices

- Do not infer correctness from lexical score or candidate order.
- Do not accept multiple targets for one source.
- Do not force a match when no candidate is adequate.
- Do not use `owl:sameAs`.
- Do not change source or target identifiers and labels.
- Do not consult the first review or model predictions before completion.
- Do not resolve disagreements jointly before independent annotation is frozen.

## Completion and Adjudication

The independent annotation is complete only when every row has a final status,
every accepted row has one supported relation, rejected rows have no relation,
and every source has at most one accepted target.

After agreement statistics are generated, the annotators may inspect
`disagreements.csv`. A separate expert adjudication records the final target,
relation, and rationale without overwriting either independent annotation.
