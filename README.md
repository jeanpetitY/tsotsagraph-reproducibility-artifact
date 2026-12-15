# Anonymous Review Artifact

This archive accompanies the anonymous submission. It contains the immutable
TSOTSAGraph v2.1.0 release, reviewed alignment data, frozen candidate and model
outputs, the nutrition-QA benchmark, predictions, statistical reports, and the
code and configurations needed to verify the reported results.

## Prerequisites

- **Python 3.14+** — the project includes a `.python-version` file for tool compatibility
- **[uv](https://docs.astral.sh/uv/)** — used as the package manager, build system, and script runner

## Quick verification

From the extracted artifact root, first verify the paper-facing claim registry:

```bash
python tools/verify_paper_claims.py
python tools/verify_artifact_dependencies.py
python -m unittest discover tools/tests
```

Every registered claim and test must pass. Then verify archive integrity:

```bash
sha256sum --check SHA256SUMS
```

The immutable release used throughout the paper is
`download/releases/v2.1.0/tsotsa_food_kg_v2.1.0.ttl`. Its expected SHA-256 is
recorded in the release manifest and the claim registry.

## Reproduction map

| Paper evidence | Archived material | Starting point |
|---|---|---|
| WAFCT 2019 extraction | frozen workbook, intermediate CSV/JSON, scripts | `data_extraction/README.md` |
| ORKG population | frozen grouped JSON and importer implementation | `importer_tool/README.md` |
| immutable KG release | source export, release graph, manifest, checksums | `download/README.md` |
| alignment evaluation | candidates, gold data, predictions, agreement and statistical reports | `alignment/README.md` |
| intrinsic KG quality | SHACL, structural metrics, factual audit and erratum | `quality_evaluation/README.md` |
| grounded QA evaluation | benchmark, frozen predictions and analyses | `assistant/README.md` |
| semantic index | index manifest and implementation | `indexation/README.md` |
| paper figures | plotting code and generated figures | `plot_curve/README.md` |

Each module has a locked `uv.lock` environment and documents its exact
commands. Expensive GPU/API generations are provided as frozen outputs so the
reported metrics can be checked without rerunning inference. These outputs may
also be regenerated with the documented model and decoding configurations.

The complete upstream WAFCT transformation can be checked independently:

```bash
cd data_extraction
uv sync --frozen
make test
make reproduce
cd ..
sha256sum --check SHA256SUMS
```

The expected extraction is 1,028 structured rows and 16 food-group files. The
final checksum command must still pass, demonstrating that the regenerated
CSV/JSON outputs are byte-identical to the frozen artifact.

`SHA256SUMS` binds every archived file after review-time redaction. Author
identities, local paths, repository URLs, and the public DOI are withheld only
for double-blind review and will be restored in the camera-ready artifact.

Run `python tools/verify_paper_claims.py` from the artifact root to check every
paper-facing headline value against its frozen report and release checksum.

The TSOTSAGraph contributions are distributed under CC BY 4.0. Third-party
ontologies, databases, and source material retain their original licenses and
attribution requirements.
