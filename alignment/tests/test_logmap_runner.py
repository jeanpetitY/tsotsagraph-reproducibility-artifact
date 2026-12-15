"""Tests for the reproducible LogMap adapter."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


RUNNER = (
    Path(__file__).parents[1] / "established_matchers" / "run_logmap.py"
)


def _load_runner():
    """Load the standalone runner without installing it as a package."""
    sys.path.insert(0, str(RUNNER.parent))
    spec = importlib.util.spec_from_file_location("run_logmap", RUNNER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_read_alignment_maps_proxy_iris_and_ranks_scores(tmp_path: Path) -> None:
    """LogMap RDF output is mapped and ranked without using the gold file."""
    runner = _load_runner()
    alignment = tmp_path / "alignment.rdf"
    alignment.write_text(
        """<?xml version="1.0" encoding="utf-8"?>
<rdf:RDF xmlns="http://knowledgeweb.semanticweb.org/heterogeneity/alignment#"
 xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
 <Alignment>
  <map><Cell><entity1 rdf:resource="proxy:s1"/><entity2 rdf:resource="proxy:t1"/>
   <measure>0.7</measure><relation>=</relation></Cell></map>
  <map><Cell><entity1 rdf:resource="proxy:s1"/><entity2 rdf:resource="proxy:t2"/>
   <measure>0.9</measure><relation>=</relation></Cell></map>
 </Alignment>
</rdf:RDF>
""",
        encoding="utf-8",
    )
    rows = runner._read_alignment(
        alignment,
        {"proxy:s1": "source:1", "proxy:t1": "target:1", "proxy:t2": "target:2"},
    )
    assert [(row["target_iri"], row["rank"]) for row in rows] == [
        ("target:2", 1),
        ("target:1", 2),
    ]
    assert rows[0]["decision"] == "accepted"
    assert rows[1]["decision"] == "candidate"


def test_native_metrics_keep_all_emitted_mappings(tmp_path: Path) -> None:
    """Native metrics include all mappings rather than only the top rank."""
    runner = _load_runner()
    entity_map = tmp_path / "entity-map.csv"
    entity_map.write_text(
        "side,proxy_iri,original_iri,label,kind\n"
        "source,ps,source:1,S,component\n"
        "target,pt1,target:1,T1,concept\n"
        "target,pt2,target:2,T2,concept\n",
        encoding="utf-8",
    )
    reference = tmp_path / "reference.tsv"
    reference.write_text(
        "source_proxy_iri\ttarget_proxy_iri\trelation\nps\tpt1\t=\n",
        encoding="utf-8",
    )
    metrics = runner._native_alignment_metrics(
        [
            {"source_iri": "source:1", "target_iri": "target:1"},
            {"source_iri": "source:1", "target_iri": "target:2"},
        ],
        reference,
        entity_map,
    )
    assert metrics["native_alignment_predicted_count"] == 2
    assert metrics["native_alignment_precision"] == 0.5
    assert metrics["native_alignment_recall"] == 1.0
