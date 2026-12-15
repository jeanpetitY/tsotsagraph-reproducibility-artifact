# TSOTSAGraph Publication Figures

This standalone UV module generates paper-facing figures directly from frozen
TSOTSAGraph alignment and question-answering results. It never recomputes or
modifies experimental outputs.

## Setup

```bash
cd plot_curve
uv sync
```

## Generate all figures

From `plot_curve`:

```bash
uv run tsotsa-plot \
  --repo-root .. \
  --output-dir figures
```

The command writes both vector PDF and 300 dpi PNG versions of:

- `alignment_f1_heatmap`: test F1 by alignment task and method;
- `alignment_ncit_ablation`: NCIt context-facet ablation;
- `qa_results`: principal QA conditions and hybrid ablations.

The source files are fixed by default to:

- `alignment/results/v2.1.0/evaluation/benchmark/results.csv`;
- `assistant/data/runs/*/test.summary.json`.

Alternative frozen result roots can be supplied through the command-line
arguments shown by `uv run tsotsa-plot --help`.

## Design choices

Figures use a colorblind-safe palette, vector fonts, consistent metric scales,
and explicit values. Missing alignment experiments are shown as `n/a` rather
than silently interpreted as zero. PDF is the paper artifact; PNG is intended
for visual inspection and presentations.

