# BERTMap Baseline

This isolated environment pins DeepOnto 0.9.3, the maintained implementation
of BERTMap and BERTMapLt. The run uses only `rdfs:label` and `skos:altLabel`
from the frozen class proxy. It does not pass known mappings, auxiliary
ontologies, or the gold reference to the matching pipeline.

Install the locked environment:

```bash
uv sync --python 3.11
```

Validate the integration with the official lightweight method:

```bash
uv run python run_bertmap.py \
  --method bertmaplt \
  --task-dir ../../data/established_matchers/ncit-components \
  --output-dir ../../data/established_matchers/results/ncit-components/bertmaplt-0.9.3 \
  --jvm-memory 25g
```

The runner preserves DeepOnto's native output, maps predictions back to the
original IRIs, and records the exact software version, configuration, input
checksums, runtime, peak memory, and common top-one metrics.
