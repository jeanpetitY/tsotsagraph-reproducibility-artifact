# Independent Annotation Expansion

## Objective

Increase independent validation where the first agreement study found the most
ambiguity, without replacing or modifying the original blinded sample.

## Additional sample

- FoodKG foods: annotate every source not present in the first blinded sample.
- FoodKG ingredients: sample 250 additional sources, stratified by accepted
  outcome, lexical-score band, and number of homonymous candidates.
- NCIt components: annotate every source not present in the first blinded
  sample.
- Include every source whose first review selected `skos:closeMatch` or whose
  top two candidates have the same normalized label.

The second annotator must receive all candidates for a source, but no primary
decision, reviewer note, adjudication, model prediction, or retrieval-method
identifier. Previously annotated sources are excluded by IRI.

## Reporting

Report exact-target, match/no-match, and relation agreement per task with
source-level bootstrap intervals. Keep the original study and expansion
separate, then report a combined estimate using the known task and stratum
sampling probabilities. Adjudicate disagreements only after computing
pre-adjudication agreement.

