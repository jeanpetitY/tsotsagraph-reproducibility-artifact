# Error Analysis: NCIT components

Partition: `test`; subjects: 110.

| Transition | Count |
|---|---:|
| correction | 18 |
| regression | 5 |
| preserved_correct | 71 |
| preserved_error | 16 |
| changed_error | 0 |

## LLM Actions

| Action | Corrections | Regressions | Preserved correct | Other |
|---|---:|---:|---:|---:|
| abstain | 0 | 0 | 8 | 0 |
| keep | 0 | 0 | 63 | 16 |
| override | 18 | 5 | 0 | 0 |

## Corrections

| Source | Baseline | Context-aware | Gold | Action |
|---|---|---|---|---|
| phosphorus | Phosphorus (`wrong_target`) | Dietary Phosphorus (`correct_match`) | http://purl.obolibrary.org/obo/NCIT_C68277 | override |
| manganese | Manganese (`wrong_target`) | Dietary Manganese (`correct_match`) | http://purl.obolibrary.org/obo/NCIT_C68266 | override |
| Magnesium | Magnesium (`wrong_target`) | Dietary Magnesium (`correct_match`) | http://purl.obolibrary.org/obo/NCIT_C68264 | override |
| Iron | Iron (`abstained_positive`) | Dietary Iron (`correct_match`) | http://purl.obolibrary.org/obo/NCIT_C68256 | override |
| Calcium | Calcium (`wrong_target`) | Dietary Calcium (`correct_match`) | http://purl.obolibrary.org/obo/NCIT_C68241 | override |
| Iron | Iron (`abstained_positive`) | Dietary Iron (`correct_match`) | http://purl.obolibrary.org/obo/NCIT_C68256 | override |
| Magnesium | Magnesium (`wrong_target`) | Dietary Magnesium (`correct_match`) | http://purl.obolibrary.org/obo/NCIT_C68264 | override |
| Manganese | Manganese (`wrong_target`) | Dietary Manganese (`correct_match`) | http://purl.obolibrary.org/obo/NCIT_C68266 | override |
| Phosphorus | Phosphorus (`wrong_target`) | Dietary Phosphorus (`correct_match`) | http://purl.obolibrary.org/obo/NCIT_C68277 | override |
| Thiamin | Thiamin (`wrong_target`) | Thiamine (`correct_match`) | http://purl.obolibrary.org/obo/NCIT_C874 | override |
| Thiamin | Thiamin (`wrong_target`) | Thiamine (`correct_match`) | http://purl.obolibrary.org/obo/NCIT_C874 | override |
| Phophorus | Phosphorus (`wrong_target`) | Dietary Phosphorus (`correct_match`) | http://purl.obolibrary.org/obo/NCIT_C68277 | override |
| Ni | Nickel (`wrong_target`) | Dietary Nickel (`correct_match`) | http://purl.obolibrary.org/obo/NCIT_C68275 | override |
| Cobalt | Cobalt (`wrong_target`) | Dietary Cobalt (`correct_match`) | http://purl.obolibrary.org/obo/NCIT_C68247 | override |
| Chromium | Chromium (`wrong_target`) | Dietary Chromium (`correct_match`) | http://purl.obolibrary.org/obo/NCIT_C68245 | override |
| Molybdenum | Molybdenum (`wrong_target`) | Dietary Molybdenum (`correct_match`) | http://purl.obolibrary.org/obo/NCIT_C68272 | override |
| Ni | Nickel (`wrong_target`) | Dietary Nickel (`correct_match`) | http://purl.obolibrary.org/obo/NCIT_C68275 | override |
| Phosphorus | Phosphorus (`wrong_target`) | Dietary Phosphorus (`correct_match`) | http://purl.obolibrary.org/obo/NCIT_C68277 | override |

## Regressions

| Source | Baseline | Context-aware | Gold | Action |
|---|---|---|---|---|
| ash | American Society of Hematology (`correct_abstention`) | GRB2 wt Allele (`false_positive`) | none | override |
| MFP_Protein | Transcription Factor Maf (`correct_abstention`) | M Protein (`false_positive`) | none | override |
| Vitamin_D | D Vitamin (`correct_match`) | Ergocalciferol (`wrong_target`) | http://purl.obolibrary.org/obo/NCIT_C941 | override |
| Na | Doxorubicin/Vinorelbine Regimen (`correct_abstention`) | XK wt Allele (`false_positive`) | none | override |
| Cr | CR2 wt Allele (`correct_abstention`) | Calretinin (`false_positive`) | none | override |
