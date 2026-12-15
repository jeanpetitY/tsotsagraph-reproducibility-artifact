# TSOTSAGraph Intrinsic Quality Report

- Profile: `linked`
- Input SHA-256: `23a0af9ba8a849a4349e417aa64e3a4f781b7babeb4831bd15d36ec8dd4ea0d8`
- Triples: 994,965
- ORKG predicates: 40
- Object/datatype property punning: 0
- Explicit disjoint-class conflicts: 0
- ORKG-resource label coverage: 78,213 / 78,214 (99.999%)
- SHACL conforms: True
- SHACL results: 0
- Recorded issues: 0

## Provenance Coverage

Direct entity provenance counts only dcterms:source and prov:wasDerivedFrom assertions. ORKG Contribution typing and dataset-source classes are reported separately and are not treated as equivalent to standard provenance links.

| Population | Resources | With standard provenance | Coverage |
|---|---:|---:|---:|
| food | 1834 | 1834 | 100.000% |
| food_component | 66123 | 65943 | 99.728% |
| food_ingredient | 2236 | 2189 | 97.898% |
| all_orkg_subject_resources | 78213 | 69965 | 89.454% |

- Ontology artifact provenance coverage: 100.000%
- Foods typed as ORKG contributions: 1642 / 1834 (89.531%)
- Foods with an incoming ORKG article/dataset source: 1833 / 1834 (99.945%)
- Generated image-dataset source resources: 3
- Foods without source provenance: 0
- `usda_food`: 194 foods (10.578%)
- `fao_west_africa_food`: 1026 foods (55.943%)

## Property Coverage

`class_closure` follows the SHACL target class and all its subclasses. `selected_food_resources` reports the release's primary food population separately.

| Scope | Target class | Property path | Present | Population | Coverage |
|---|---|---|---:|---:|---:|
| class_closure | http://orkg.org/orkg/class/C34009 | http://orkg.org/orkg/predicate/METHOD | 0 | 66123 | 0.000% |
| class_closure | http://orkg.org/orkg/class/C34009 | http://orkg.org/orkg/predicate/P20080 | 125 | 66123 | 0.189% |
| class_closure | http://orkg.org/orkg/class/C34009 | http://orkg.org/orkg/predicate/P5086 | 63914 | 66123 | 96.659% |
| class_closure | http://orkg.org/orkg/class/C34009 | http://orkg.org/orkg/predicate/P62073 | 1 | 66123 | 0.002% |
| class_closure | http://orkg.org/orkg/class/C34009 | http://orkg.org/orkg/predicate/Tool | 0 | 66123 | 0.000% |
| class_closure | http://orkg.org/orkg/class/C34019 | http://orkg.org/orkg/predicate/P135009 | 1635 | 4989 | 32.772% |
| class_closure | http://orkg.org/orkg/class/C34019 | http://orkg.org/orkg/predicate/P142020 | 499 | 4989 | 10.002% |
| class_closure | http://orkg.org/orkg/class/C34019 | http://orkg.org/orkg/predicate/P142021 | 27 | 4989 | 0.541% |
| class_closure | http://orkg.org/orkg/class/C34019 | http://orkg.org/orkg/predicate/P142022 | 172 | 4989 | 3.448% |
| class_closure | http://orkg.org/orkg/class/C34019 | http://orkg.org/orkg/predicate/P142023 | 1165 | 4989 | 23.351% |
| class_closure | http://orkg.org/orkg/class/C34019 | http://orkg.org/orkg/predicate/P142024 | 3396 | 4989 | 68.070% |
| class_closure | http://orkg.org/orkg/class/C34019 | http://orkg.org/orkg/predicate/P142026 | 244 | 4989 | 4.891% |
| class_closure | http://orkg.org/orkg/class/C34019 | http://orkg.org/orkg/predicate/P151019 | 45 | 4989 | 0.902% |
| class_closure | http://orkg.org/orkg/class/C34019 | http://orkg.org/orkg/predicate/P20098 | 43 | 4989 | 0.862% |
| class_closure | http://orkg.org/orkg/class/C34019 | http://orkg.org/orkg/predicate/P6003 | 1247 | 4989 | 24.995% |
| class_closure | http://orkg.org/orkg/class/C34019 | http://orkg.org/orkg/predicate/P62002 | 1407 | 4989 | 28.202% |
| class_closure | http://orkg.org/orkg/class/C34019 | http://orkg.org/orkg/predicate/P62073 | 1769 | 4989 | 35.458% |
| selected_food_resources | http://orkg.org/orkg/class/C34019 | http://orkg.org/orkg/predicate/P135009 | 1635 | 1834 | 89.149% |
| selected_food_resources | http://orkg.org/orkg/class/C34019 | http://orkg.org/orkg/predicate/P142020 | 499 | 1834 | 27.208% |
| selected_food_resources | http://orkg.org/orkg/class/C34019 | http://orkg.org/orkg/predicate/P142021 | 27 | 1834 | 1.472% |
| selected_food_resources | http://orkg.org/orkg/class/C34019 | http://orkg.org/orkg/predicate/P142022 | 172 | 1834 | 9.378% |
| selected_food_resources | http://orkg.org/orkg/class/C34019 | http://orkg.org/orkg/predicate/P142023 | 890 | 1834 | 48.528% |
| selected_food_resources | http://orkg.org/orkg/class/C34019 | http://orkg.org/orkg/predicate/P142024 | 1439 | 1834 | 78.462% |
| selected_food_resources | http://orkg.org/orkg/class/C34019 | http://orkg.org/orkg/predicate/P142026 | 234 | 1834 | 12.759% |
| selected_food_resources | http://orkg.org/orkg/class/C34019 | http://orkg.org/orkg/predicate/P151019 | 45 | 1834 | 2.454% |
| selected_food_resources | http://orkg.org/orkg/class/C34019 | http://orkg.org/orkg/predicate/P20098 | 43 | 1834 | 2.345% |
| selected_food_resources | http://orkg.org/orkg/class/C34019 | http://orkg.org/orkg/predicate/P6003 | 1247 | 1834 | 67.993% |
| selected_food_resources | http://orkg.org/orkg/class/C34019 | http://orkg.org/orkg/predicate/P62002 | 1407 | 1834 | 76.718% |
| selected_food_resources | http://orkg.org/orkg/class/C34019 | http://orkg.org/orkg/predicate/P62073 | 1769 | 1834 | 96.456% |

## Explicit Schema-Typing Coverage Gaps

These are Open World coverage indicators, not logical violations.

| Predicate | Axiom | Expected type | Conforming | Occurrences | Coverage |
|---|---|---|---:|---:|---:|
| http://orkg.org/orkg/predicate/METHOD | domain | http://orkg.org/orkg/class/C34009 | 0 | 167 | 0.000% |
| http://orkg.org/orkg/predicate/P135009 | domain | http://orkg.org/orkg/class/C34019 | 1686 | 2031 | 83.013% |
| http://orkg.org/orkg/predicate/P142020 | domain | http://orkg.org/orkg/class/C34019 | 503 | 513 | 98.051% |
| http://orkg.org/orkg/predicate/P142023 | domain | http://orkg.org/orkg/class/C34019 | 585 | 1165 | 50.215% |
| http://orkg.org/orkg/predicate/P142026 | domain | http://orkg.org/orkg/class/C34019 | 239 | 292 | 81.849% |
| http://orkg.org/orkg/predicate/P6003 | domain | http://orkg.org/orkg/class/C34019 | 3571 | 4884 | 73.116% |
| http://orkg.org/orkg/predicate/P62002 | domain | http://orkg.org/orkg/class/C34019 | 1062 | 1407 | 75.480% |
| http://orkg.org/orkg/predicate/P62073 | domain | http://orkg.org/orkg/class/C34019 | 45561 | 66018 | 69.013% |

## SHACL Findings

| Property path | Constraint | Results |
|---|---|---:|

## Interpretation

- Missing explicit domain or range types are coverage indicators, not OWL inconsistency claims.
- SHACL conformance verifies the declared constraints. Properties with minCount 0 remain optional, so their absence is reported as coverage rather than a validation violation.
- Automated conformance does not establish factual correctness; correctness evidence is documented separately through the upstream ORKG curation protocol.
