# Blind NCIT Matcher-Output Audit Guidelines

Version: 1.0

## Purpose

This audit evaluates only top-ranked source-target pairs that were produced by
the complete-vocabulary systems but were absent from the original reviewed
candidate pool. Existing gold decisions are reused and must not be annotated
again. The annotator must remain blind to system names, scores, ranks, model
decisions, and the other annotator's file.

## Annotation Unit

Each CSV row is one independent TSOTSAGraph food-component to NCIT-class pair.
Unlike the original candidate-choice annotation, this is a pooled-output audit:
more than one NCIT class for the same source may be semantically valid. Judge
each pair independently rather than selecting exactly one row per source.

## Decision

- Set `annotator_status` to `accepted` only when the TSOTSAGraph component can
  legitimately instantiate the NCIT target class.
- Set `annotator_relation` to `rdf:type` for every accepted row.
- Set `annotator_status` to `rejected` and leave `annotator_relation` empty
  when the target is incompatible, overly specific, a measurement procedure,
  a questionnaire, a disease, an organism, a tissue, a unit, or an unrelated
  concept sharing the label.
- Use `annotator_note` for difficult or definition-dependent decisions.

Every row must receive either `accepted` or `rejected`. Do not add, remove,
reorder, or alter immutable columns.

## Evidence

Start with the source and target labels in the CSV. When those are
insufficient, use `novel-output-context.jsonl`, keyed by the same `item_id`, to
inspect target aliases, definitions, and direct hierarchy. The NCIT browser may
be consulted for confirmation. Do not inspect `novel-output-pool.jsonl`, which
contains the hidden system provenance.

For nutritional components, prefer nutrient, dietary constituent, molecule,
ion, or chemical classes as appropriate. Distinguish a nutrient from its assay
or measurement, a dietary mineral from an unrelated use of the same chemical
symbol, and numbered vitamins from one another. Missing context is not proof of
incompatibility, but lexical similarity alone is not proof of a valid type.

## Independence and Adjudication

Annotators A and B complete their files independently. Agreement and
disagreement files are generated only after both versions are frozen. An
expert then adjudicates disagreements without altering either original file.
