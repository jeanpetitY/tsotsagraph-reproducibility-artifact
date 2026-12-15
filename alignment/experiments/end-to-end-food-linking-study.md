# End-to-End Food Linking Study

## Objective

Measure candidate-generation recall and new linkage yield beyond the frozen
token-sort candidate pool for explicitly sourced West African foods.

## Evaluation population

Use a seeded, stratified sample of 200 FAO/INFOODS foods that currently have no
accepted FoodOn or FoodKG mapping. Stratify by food class, preparation state,
label length, and availability of aliases. Keep all previously linked FAO foods
as known-positive controls.

## Candidate generators

Run each method against the complete pinned target term snapshots:

1. token-sort retrieval without the score-90 cutoff, top 10;
2. multilingual E5 dense retrieval, top 10;
3. the union of lexical and dense candidates, deduplicated by target IRI;
4. optional hierarchy and alias expansion applied only after retrieval.

Candidate generation must not use review decisions. Record target snapshot,
model revision, rank, raw score, and method for every pair.

## Human evaluation

Blind two annotators to retrieval method and current mapping status. Review
files contain one source-target pair per row, using the same structure as the
original agreement study. Annotators assign `accepted` or `rejected`, followed
by `rdf:type`, `skos:exactMatch`, or `skos:closeMatch` where applicable. All
rows rejected for one source represent `no_suitable_target`. If an independent
snapshot search finds a valid target outside the union, the annotator appends
one accepted row with that target IRI and label; evaluation derives the
`missing_candidate` outcome by comparing it with the frozen union. Adjudicate
all disagreements and retain rejected candidates.

## Metrics

- Recall@1/5/10 on known-positive controls.
- New accepted-link yield among the 200 previously unlinked foods.
- End-to-end precision and coverage after adjudication.
- Results separately for FoodOn and FoodKG.
- Overlap and unique discoveries of lexical and dense retrieval.
- Agreement by target and relation.

The existing candidate-constrained alignment results remain a reranking
experiment. This study is reported separately as the end-to-end evaluation.

## Frozen results

Two annotators independently reviewed 200 historically unlinked FAO foods per
target snapshot, followed by expert adjudication of every disagreement. FoodOn
obtained 93.0% binary agreement (Cohen's $\kappa=0.672$) and 173 primary links,
for an adjudicated yield of 86.5% (95% CI: 81.5--91.0%). FoodKG obtained 66.5%
binary agreement ($\kappa=0.387$) and 74 primary links, for a yield of 37.0%
(95% CI: 30.5--43.5%). The lower FoodKG agreement is retained as an empirical
result of recipe-level semantic ambiguity rather than resolved by altering an
annotator's blind decisions.

Dense retrieval recovered substantially more adjudicated targets than lexical
retrieval. For FoodOn, dense Recall@10 was 0.838 and MRR was 0.435, compared
with 0.277 and 0.139 for lexical retrieval. For FoodKG, dense Recall@10 was
0.905 and MRR was 0.400, compared with 0.122 and 0.053. The lexical--dense union
covered 92.5% of accepted FoodOn links and 95.9% of accepted FoodKG links; the
remaining 13 and 3 targets, respectively, were found through the annotators'
independent searches of the pinned snapshots.

The immutable annotation sheets, adjudications, disagreement reports, bootstrap
intervals, and retrieval metrics are stored under
`data/end_to_end/{review,evaluation}/`. All intervals use 10,000 source-level
bootstrap samples with seed 42.
