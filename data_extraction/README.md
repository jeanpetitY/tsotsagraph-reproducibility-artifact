# WAFCT 2019 Data Extraction

This repository contains a reproducible pipeline for extracting structured food
composition data from the *FAO/INFOODS Food Composition Table for Western
Africa (2019)* workbook.

Within TSOTSAGraph, this is an upstream construction module. It transforms the
2019 workbook into structured and food-grouped JSON consumed by
[`importer_tool`](../importer_tool/README.md), which writes the records to ORKG.
The immutable graph release is subsequently built from a frozen ORKG export;
the release builder does not read the FAO workbook directly.

Only `data/xlsx/WAFCT_2019.xlsx` was used. The separate 2012 WAFCT workbook is
not an input to this pipeline and is not included in this module. See
[`UPSTREAM.md`](UPSTREAM.md) for the frozen upstream revision and checksum.

## Requirements

- Python 3.14
- uv

Install the locked environment:

```bash
uv sync
```

## Reproduce the Default Pipeline

The default reproducible run uses heuristic enrichment, so it does not require
an API key or network access to an external model provider.

```bash
make reproduce
```

This runs:

1. `scripts/01_export_excel_to_csv.py`
2. `scripts/02_extract_structured_food_data.py --enrichment heuristic`
3. `scripts/03_split_by_food_group.py`

The grouped JSON files are the data inputs subsequently submitted to ORKG by
`importer_tool`.

The frozen extraction produces 1,028 structured rows but 1,026 distinct ORKG
food identifiers. Rows `01_086`, `01_088`, and `01_090` describe the same
fortified white wheat flour for different countries. Their cleaned `food_name`
is identical, so `importer_tool` reuses one ORKG resource for all three rows.
The resulting resource retains the geographic assertions and multiple nutrient
values. The paper reports the 1,026-resource population when describing release
coverage.

## Optional OpenAI Enrichment

For OpenAI-assisted ingredient and geographical-area extraction:

```bash
cp .env.example .env
# edit .env and set OPENAI_API_KEY
uv run python scripts/02_extract_structured_food_data.py --enrichment openai
```

The heuristic mode should be used for reproducibility checks that must not
depend on private credentials or external API availability.

## Generic Template-Based Extraction

The pipeline can also run with a user-provided template. The template can be a
CSV or JSON file and must define `prop_name` values. For CSV templates, the
required columns are:

```csv
prop_id,prop_name
P001,food_name
P002,geographical_area
```

`prop_id` is kept for user flexibility, but the extraction pipeline uses
`prop_name`.

Run generic extraction without an LLM:

```bash
uv run data-extraction \
  --csv data.csv \
  --template templates/example_template.csv \
  --output output.json \
  --generic-enrichment none
```

Run generic extraction with dynamic OpenAI enrichment for missing properties:

```bash
uv run data-extraction \
  --csv data.csv \
  --template templates/example_template.csv \
  --output output.json \
  --generic-enrichment openai
```

## Repository Structure

```text
.
├── data/                  # Source and generated data files
├── docs/                  # Pipeline and reproducibility notes
├── scripts/               # Reproducible command-line steps
├── src/data_extraction/   # Importable Python package
│   ├── enrichment/        # Heuristic and OpenAI metadata enrichment
│   ├── io/                # Excel and JSON input/output helpers
│   ├── parsing/           # WAFCT CSV parsing and component extraction
│   ├── resources/         # Static resources
│   ├── cli.py             # Command-line interface
│   ├── config.py          # Defaults and environment loading
│   ├── generic_pipeline.py # Template-based generic extraction
│   └── pipeline.py        # End-to-end extraction orchestration
├── templates/             # Example user templates
├── extract.py             # Backward-compatible CLI wrapper
├── main.py                # Excel-to-CSV wrapper
├── Makefile
├── pyproject.toml
└── uv.lock
```

## Useful Commands

```bash
make test
uv run python extract.py --enrichment heuristic --max-rows 10 --output /tmp/sample.json
uv run data-extraction --enrichment heuristic
```
