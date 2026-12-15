# Established Matcher Baselines

This isolated `uv` project runs third-party ontology-matching systems without
adding their machine-learning dependencies to the main `alignment` module.
The environment is locked separately and uses Python 3.12.

The input under `../data/established_matchers/` is an experimental class proxy.
TSOTSA food components remain individuals in the released knowledge graph. The
proxy declaration exists only because conventional ontology matchers expect
homogeneous class-to-class inputs. Every proxy IRI is connected to its original
IRI in the OWL file and in `entity-map.csv`; matcher equivalence predictions are
converted back to `rdf:type` only during evaluation.

Prepare the NCIt test task from frozen inputs:

```bash
cd ..
uv run python main.py established-proxy-prepare \
  --graph ../download/releases/v2.1.0/tsotsa_food_kg_v2.1.0.ttl \
  --target-terms source/ncit/ncit_terms.jsonl \
  --target-kind biomedical_concept \
  --gold data/gold/ncit/ncit_component_reviewed.csv \
  --split data/splits/ncit_component_split.json \
  --partition test \
  --output-dir data/established_matchers/ncit-components
```

Install the independently locked matcher environment:

```bash
cd established_matchers
uv sync --python 3.12
```

The reference alignment is supplied to evaluation only. It must not be used to
train, tune, or constrain matcher candidate generation.

Run OntoAligner's documented lightweight fuzzy matcher with its default
threshold on the complete proxy target vocabulary:

```bash
uv run python run_ontoaligner.py \
  --task-dir ../data/established_matchers/ncit-components \
  --output-dir ../data/established_matchers/results/ncit-components/ontoaligner-fuzzy \
  --threshold 0.5
```

The runner maps every prediction back to the original IRIs before computing
precision, recall, F1, top-one accuracy, and coverage. Runtime, peak memory,
tool version, parameters, and all input checksums are included in the report.

## LogMap 4.0

Install the official July 2021 standalone distribution. The installer verifies
the release archive against the pinned SHA-256 before extracting it to the
ignored `tools/` directory:

```bash
uv run python fetch_logmap.py
```

Run LogMap with the parameters distributed by its authors:

```bash
uv run python run_logmap.py \
  --task-dir ../data/established_matchers/ncit-components \
  --output-dir ../data/established_matchers/results/ncit-components/logmap-4.0 \
  --max-memory 25G
```

The runner invokes LogMap's official `MATCHER` mode, preserves its native RDF
alignment and execution log, and maps class-proxy correspondences back to the
original TSOTSA and NCIt IRIs. The gold reference is never passed to LogMap.

## BERTMap family

The maintained DeepOnto implementation has a separate locked environment under
`bertmap/`. See [bertmap/README.md](bertmap/README.md) for the BERTMapLt command.
The lightweight run is used first to validate the integration before attempting
the substantially more expensive unsupervised BERTMap fine-tuning stage.

## Common comparison

After all runs are available, generate the common table and paired exact tests:

```bash
uv run python summarize_results.py
```

The summary keeps candidate-constrained internal methods distinct from external
matchers that search the complete 209,910-concept NCIt proxy vocabulary.
