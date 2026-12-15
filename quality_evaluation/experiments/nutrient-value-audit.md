# Stratified Nutrient-Value Audit

## Objective

Estimate factual transcription accuracy for food-composition observations by
comparing a frozen sample with the cited source tables. This is separate from
SHACL, schema, and provenance validation.

## Sampling

The implemented protocol draws 200 observations with seed 42: 100 from the
automatic FAO/INFOODS import and 100 from manually curated scholarly records.
It selects at most one observation per food and balances each source stratum
across 25 macronutrients, 25 minerals, 25 vitamins, and 25 other components.
The broader design also records:

- source family (FAO/INFOODS and scholarly publications);
- raw, processed, beverage, and composite food classes;
- macro- and micronutrients;
- common and rare units;
- raw, cooked, dried, and otherwise prepared states; and
- presence or absence of an explicit 100 g basis.

Use a fixed seed and publish the sampled observation IRIs before auditing. If
the source document cannot be accessed or the table cell is ambiguous, retain
the item with an `unverifiable` decision rather than replacing it.

## Annotation fields

For each observation, independently verify food identity, component identity,
numeric value, unit, basis, preparation state, and source/table location. Record
`correct`, `incorrect`, `not_applicable`, or `unverifiable` for each field, with
the source evidence needed for adjudication. The overall decision additionally
allows `correct_after_normalization` for harmless formatting differences.

Exactly 40 observations (20 per source stratum) receive a second blind audit.
Resolve disagreements only after computing raw agreement, Cohen's kappa, and
Gwet's AC1. Any errors discovered outside the overlap may subsequently receive
a second adjudication, but must not alter the frozen agreement sample.

## Reporting

Report exact field-level accuracy with Wilson intervals, complete-observation
accuracy among verifiable items, verifiability rate, errors by source and
field, and inter-auditor agreement. Publish the frozen sample, both audit
sheets, disagreement/adjudication log, manifest, and checksums.

## Commands

Generate the immutable audit package:

```bash
uv run tsotsa-factual-audit sample \
  --graph ../download/releases/v2.1.0/tsotsa_food_kg_v2.1.0.ttl \
  --fao-source-dir ../importer_tool/data/food_group \
  --output-dir data/v2.1.0/factual-audit \
  --per-stratum 100 \
  --overlap-per-stratum 20 \
  --seed 42
```

After independent annotation, evaluate the completed sheets:

```bash
uv run tsotsa-factual-audit evaluate \
  --annotator-a data/v2.1.0/factual-audit/annotator-a.csv \
  --annotator-b data/v2.1.0/factual-audit/annotator-b.csv \
  --output-dir data/v2.1.0/factual-audit/evaluation
```

After recording every disagreement in the generated CSV, rerun evaluation
without changing either annotation sheet:

```bash
uv run tsotsa-factual-audit evaluate \
  --annotator-a data/v2.1.0/factual-audit/annotator-a.csv \
  --annotator-b data/v2.1.0/factual-audit/annotator-b.csv \
  --adjudications data/v2.1.0/factual-audit/evaluation/factual-audit-disagreements.csv \
  --output-dir data/v2.1.0/factual-audit/evaluation
```

The report retains the raw independent agreement and reports adjudicated
correctness separately.

The country-specific fortified-flour collision is exported separately to
`merged-fortified-flour-audit.csv`; it is excluded from the random estimate.
Consequently, the manifest distinguishes the 1,026 FAO food resources in the
release from the 1,025 foods eligible for random sampling.
