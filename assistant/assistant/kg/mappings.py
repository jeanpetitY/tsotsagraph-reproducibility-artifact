"""Load external terminology reachable through accepted release mappings."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable

from rdflib import RDF, Graph, URIRef
from rdflib.namespace import SKOS


FDC_IRI_PREFIX = "https://tsotsa.org/usda/fdc/nutrient/"


def load_component_mapping_aliases(
    graph: Graph,
    term_files: Iterable[Path],
) -> dict[str, tuple[str, ...]]:
    """Index pinned external labels reachable through accepted RDF mappings.

    Args:
        graph: Frozen linked TSOTSAGraph release containing mapping triples.
        term_files: Pinned NCIt/ChEBI JSONL or FDC nutrient CSV snapshots.

    Returns:
        External labels and synonyms keyed by the mapped TSOTSA component IRI.
        Terms not connected by ``rdf:type`` or a SKOS mapping are excluded.
    """
    terms: dict[str, set[str]] = defaultdict(set)
    for path in term_files:
        if path.suffix.casefold() == ".csv":
            _load_fdc_terms(path, terms)
        else:
            _load_jsonl_terms(path, terms)

    aliases: dict[str, set[str]] = defaultdict(set)
    predicates = (RDF.type, SKOS.exactMatch, SKOS.closeMatch)
    for predicate in predicates:
        for source, target in graph.subject_objects(predicate):
            if not isinstance(source, URIRef) or not isinstance(target, URIRef):
                continue
            aliases[str(source)].update(terms.get(str(target), set()))
    return {
        source: tuple(sorted(values, key=str.casefold))
        for source, values in aliases.items()
        if values
    }


def _load_jsonl_terms(path: Path, terms: dict[str, set[str]]) -> None:
    """Read one pinned external JSONL terminology snapshot.

    Args:
        path: JSONL file containing ``iri``, ``label``, and ``aliases`` fields.
        terms: Mutable target-IRI term index populated in place.
    """
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from error
            iri = str(row.get("iri") or "").strip()
            if not iri:
                continue
            values = [str(row.get("label") or "").strip()]
            values.extend(str(value).strip() for value in row.get("aliases", []))
            terms[iri].update(value for value in values if value)


def _load_fdc_terms(path: Path, terms: dict[str, set[str]]) -> None:
    """Read the pinned FoodData Central nutrient vocabulary.

    Args:
        path: FDC nutrient CSV containing nutrient identifiers and names.
        terms: Mutable target-IRI term index populated in place.
    """
    with path.open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            identifier = str(row.get("fdc_nutrient_id") or "").strip()
            name = str(row.get("name") or "").strip()
            if identifier and name:
                terms[f"{FDC_IRI_PREFIX}{identifier}"].add(name)
