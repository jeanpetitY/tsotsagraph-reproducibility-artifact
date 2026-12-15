# Frozen Upstream Snapshot

This module is a vendored snapshot of the WAFCT extraction pipeline originally
maintained in the `data-extraction` repository.

| Field | Value |
|---|---|
| Upstream tag | `v1.0.1` |
| Upstream commit | `44d1edd` |
| Imported module path | `data_extraction/` |
| Source workbook | `data/xlsx/WAFCT_2019.xlsx` |
| Source SHA-256 | `bca8e44f7a41fdd538998d9e31849ed26af4703ddb5a451803d73a2d9532cc85` |

The separate 2012 WAFCT workbook present in the upstream repository was not an
input to this automatic extraction pipeline and is intentionally excluded from
this module snapshot. This does not remove historical contributions already
curated in ORKG and retained by the graph-export policy.
The CSV sheet named `11 2012 vs 2019 names and codes.csv` is part of the 2019
workbook itself; it is exported with the other sheets but is not consumed by
the structured-food extraction step.

The reproducible path used for the FAO records is:

```text
WAFCT 2019 workbook -> CSV sheets -> structured JSON -> grouped JSON
-> importer_tool -> ORKG
```

The TSOTSAGraph release builder does not read the workbook or generated JSON
directly. It starts from a frozen export of the resulting ORKG subgraph.

`make reproduce` deterministically emits 1,028 structured rows. Three rows
(`01_086`, `01_088`, and `01_090`) normalize to the same importer identifier:
`wheat_flour_white_fortified_with_iron_zinc_folic_acid_and_vitamins_b1_b2_b3_b12_fao`.
The importer therefore reuses one ORKG resource, producing 1,026 distinct food
resources. The merged resource preserves three geographic assertions and
multiple nutrient values, but the frozen model does not explicitly pair each
value with its row-level geography.
