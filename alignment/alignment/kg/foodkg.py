from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import time
from typing import Callable
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from rdflib import Graph, RDF, RDFS, URIRef
from rdflib.namespace import OWL

from alignment.utils.terms import Term


FOODKG_FOOD_PREFIX = "http://purl.org/heals/food/"
FOODKG_INGREDIENT_PREFIX = "http://purl.org/heals/ingredient/"
FOODKG_ONTOLOGY_FILES = (
    "ontologies/WhatToMake.rdf",
    "ontologies/WhatToMake_FoodOn.rdf",
    "ontologies/WhatToMake_Individuals.rdf",
)
FOODKG_INGREDIENT_CLASS = URIRef(f"{FOODKG_FOOD_PREFIX}Ingredient")
FOODKG_RECIPE_CLASS = URIRef(f"{FOODKG_FOOD_PREFIX}Recipe")
FOODKG_TERM_QUERY = """
PREFIX food: <http://purl.org/heals/food/>
PREFIX owl: <http://www.w3.org/2002/07/owl#>
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

SELECT DISTINCT ?iri ?label ?type
WHERE {
  ?iri rdfs:label ?label .
  FILTER(isIRI(?iri))
  FILTER(
    STRSTARTS(STR(?iri), "http://purl.org/heals/food/") ||
    STRSTARTS(STR(?iri), "http://purl.org/heals/ingredient/") ||
    STRSTARTS(STR(?iri), "http://idea.rpi.edu/heals/kb/")
  )
  OPTIONAL { ?iri rdf:type ?type . }
}
LIMIT __LIMIT__
OFFSET __OFFSET__
"""
FOODKG_CONTEXT_QUERY = """
PREFIX kb: <http://idea.rpi.edu/heals/kb/>
PREFIX owl: <http://www.w3.org/2002/07/owl#>
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

SELECT DISTINCT ?entity ?facet ?value
WHERE {
  VALUES ?entity { __VALUES__ }
  {
    ?entity kb:uses ?ingredientUse .
    ?ingredientUse kb:ing_name ?ingredientName .
    ?ingredientName rdfs:label ?value .
    BIND("ingredient" AS ?facet)
  }
  UNION
  {
    ?ingredientUse kb:ing_name ?entity .
    ?recipe kb:uses ?ingredientUse ; rdfs:label ?value .
    BIND("used_by" AS ?facet)
  }
  UNION
  {
    ?ingredientName owl:equivalentClass ?entity .
    ?ingredientUse kb:ing_name ?ingredientName .
    ?recipe kb:uses ?ingredientUse ; rdfs:label ?value .
    BIND("used_by" AS ?facet)
  }
  UNION
  {
    ?entity rdf:type ?type .
    OPTIONAL { ?type rdfs:label ?typeLabel }
    BIND(COALESCE(?typeLabel, STR(?type)) AS ?value)
    BIND("type" AS ?facet)
  }
  UNION
  {
    ?entity rdfs:subClassOf ?parent .
    OPTIONAL { ?parent rdfs:label ?parentLabel }
    BIND(COALESCE(?parentLabel, STR(?parent)) AS ?value)
    BIND("hierarchy" AS ?facet)
  }
}
"""


def load_foodkg_graph(foodkg_repo: Path) -> Graph:
    """Load local FoodKG ontology files.

    Role:
        Parse the WhatToMake RDF files from a local FoodKG repository when no
        endpoint snapshot is available.

    Args:
        foodkg_repo: Root path of the local FoodKG repository.

    Returns:
        RDFLib graph containing the FoodKG ontology files that exist locally.
    """
    graph = Graph()
    for relative_file in FOODKG_ONTOLOGY_FILES:
        ontology_file = foodkg_repo / relative_file
        if ontology_file.exists():
            graph.parse(ontology_file)
    return graph


def inspect_foodkg_repo(foodkg_repo: Path) -> dict[str, object]:
    """Inspect a local FoodKG repository.

    Role:
        Count classes, individuals, predicates, and extracted alignment terms to
        help verify that FoodKG is available before candidate generation.

    Args:
        foodkg_repo: Root path of the local FoodKG repository.

    Returns:
        Statistics dictionary with graph counts and sample extracted terms.
    """
    graph = load_foodkg_graph(foodkg_repo)
    classes = {
        resource
        for resource in graph.subjects(RDF.type, OWL.Class)
        if isinstance(resource, URIRef)
    }
    named_individuals = {
        resource
        for resource in graph.subjects(RDF.type, OWL.NamedIndividual)
        if isinstance(resource, URIRef)
    }
    predicates = Counter(str(predicate) for _, predicate, _ in graph)
    terms = extract_foodkg_terms(foodkg_repo)

    return {
        "foodkg_repo": str(foodkg_repo),
        "triples": len(graph),
        "classes": len(classes),
        "named_individuals": len(named_individuals),
        "terms": len(terms),
        "terms_by_kind": dict(sorted(Counter(term.kind for term in terms).items())),
        "top_predicates": predicates.most_common(15),
        "sample_terms": [
            {
                "iri": term.iri,
                "label": term.label,
                "kind": term.kind,
            }
            for term in terms[:15]
        ],
    }


def extract_foodkg_terms(foodkg_repo: Path, terms_file: Path | None = None) -> list[Term]:
    """Extract FoodKG terms for candidate alignment.

    Role:
        Prefer a compact endpoint snapshot when present and otherwise extract
        labels from the local FoodKG RDF files.

    Args:
        foodkg_repo: Root path of the local FoodKG repository.
        terms_file: Optional JSONL snapshot produced from the FoodKG SPARQL
            endpoint.

    Returns:
        List of FoodKG terms with labels, aliases, source, and kind.
    """
    if terms_file and terms_file.exists():
        return load_foodkg_terms_snapshot(terms_file)

    graph = load_foodkg_graph(foodkg_repo)
    terms: list[Term] = []

    for resource in sorted(_foodkg_named_resources(graph), key=str):
        label = _resource_label(graph, resource)
        if not label:
            continue
        kind = _resource_kind(graph, resource)
        aliases = _aliases_for_resource(graph, resource, label)
        terms.append(
            Term(
                iri=str(resource),
                label=label,
                source="foodkg",
                kind=kind,
                aliases=aliases,
            )
        )

    return terms


def fetch_foodkg_terms_snapshot(
    endpoint: str,
    output_file: Path,
    page_size: int = 1000,
    max_terms: int = 0,
    timeout: int = 60,
    checkpoint_interval: int = 1,
    progress: Callable[[dict[str, object]], None] | None = None,
) -> dict[str, object]:
    """Fetch FoodKG terms from a SPARQL endpoint.

    Role:
        Page through the FoodKG endpoint, group labels/types by IRI, and write a
        compact JSONL snapshot for reproducible matching.

    Args:
        endpoint: FoodKG SPARQL endpoint URL.
        output_file: Destination JSONL snapshot path.
        page_size: Number of endpoint rows requested per page.
        max_terms: Optional maximum number of distinct terms to keep; ``0``
            means no limit.
        timeout: HTTP timeout in seconds for each SPARQL request.
        checkpoint_interval: Number of pages between snapshot writes; ``0``
            writes only at the end.
        progress: Optional callback receiving fetch progress events.

    Returns:
        Summary dictionary with row counts, term counts, and terms by kind.
    """
    records: dict[str, dict[str, object]] = {}
    offset = 0
    rows_read = 0
    page_number = 1

    _emit_progress(
        progress,
        {
            "event": "start",
            "endpoint": endpoint,
            "output_file": str(output_file),
            "page_size": page_size,
            "max_terms": max_terms,
        },
    )

    while True:
        _emit_progress(
            progress,
            {
                "event": "page-start",
                "page": page_number,
                "offset": offset,
                "known_terms": len(records),
            },
        )
        query = (
            FOODKG_TERM_QUERY
            .replace("__LIMIT__", str(page_size))
            .replace("__OFFSET__", str(offset))
        )
        bindings = _sparql_select(endpoint, query, timeout)
        if not bindings:
            _emit_progress(
                progress,
                {
                    "event": "page-end",
                    "page": page_number,
                    "offset": offset,
                    "rows": 0,
                    "rows_read": rows_read,
                    "known_terms": len(records),
                },
            )
            break

        rows_read += len(bindings)
        for binding in bindings:
            iri = _binding_value(binding, "iri")
            label = _binding_value(binding, "label")
            type_iri = _binding_value(binding, "type")
            if not iri or not label:
                continue
            record = records.setdefault(
                iri,
                {
                    "iri": iri,
                    "labels": set(),
                    "types": set(),
                },
            )
            record["labels"].add(label)
            if type_iri:
                record["types"].add(type_iri)
        _emit_progress(
            progress,
            {
                "event": "page-end",
                "page": page_number,
                "offset": offset,
                "rows": len(bindings),
                "rows_read": rows_read,
                "known_terms": len(records),
            },
        )

        offset += page_size
        page_number += 1
        if checkpoint_interval and (page_number - 1) % checkpoint_interval == 0:
            terms = _terms_for_snapshot(records, max_terms)
            write_foodkg_terms_snapshot(terms, output_file)
            _emit_progress(
                progress,
                {
                    "event": "checkpoint",
                    "output_file": str(output_file),
                    "term_count": len(terms),
                    "page": page_number - 1,
                },
            )
        if max_terms and len(records) >= max_terms:
            break

    terms = _terms_for_snapshot(records, max_terms)
    _emit_progress(
        progress,
        {
            "event": "write",
            "output_file": str(output_file),
            "term_count": len(terms),
        },
    )
    write_foodkg_terms_snapshot(terms, output_file)
    _emit_progress(progress, {"event": "done", "term_count": len(terms)})

    return {
        "endpoint": endpoint,
        "output_file": str(output_file),
        "rows_read": rows_read,
        "term_count": len(terms),
        "terms_by_kind": dict(sorted(Counter(term.kind for term in terms).items())),
    }


def fetch_foodkg_context_snapshot(
    endpoint: str,
    candidate_files: tuple[Path, ...],
    output_file: Path,
    batch_size: int = 25,
    timeout: int = 60,
    retries: int = 3,
    progress: Callable[[dict[str, object]], None] | None = None,
) -> dict[str, object]:
    """Fetch structural FoodKG context for existing candidate targets.

    Args:
        endpoint: FoodKG SPARQL endpoint.
        candidate_files: Unchanged candidate JSONL files selecting target IRIs.
        output_file: Separate context JSONL destination.
        batch_size: Number of target IRIs submitted in each SPARQL query.
        timeout: HTTP timeout in seconds per endpoint request.
        retries: Number of retries after transient endpoint failures.
        progress: Optional callback receiving batch progress events.

    Returns:
        Summary with input checksums, fetched context counts, and output digest.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    target_iris = sorted(_foodkg_candidate_target_iris(candidate_files))
    checkpoint_file = output_file.with_name(f"{output_file.name}.partial")
    records: dict[str, dict[str, set[str]]] = {
        iri: defaultdict(set)
        for iri in target_iris
    }
    if progress:
        progress(
            {
                "event": "context-start",
                "target_count": len(target_iris),
                "batch_size": batch_size,
            }
        )

    for batch_index, start in enumerate(range(0, len(target_iris), batch_size), start=1):
        batch = target_iris[start:start + batch_size]
        query = FOODKG_CONTEXT_QUERY.replace(
            "__VALUES__",
            " ".join(f"<{iri}>" for iri in batch),
        )
        bindings = _sparql_select_with_retries(endpoint, query, timeout, retries)
        for binding in bindings:
            iri = _binding_value(binding, "entity")
            facet = _binding_value(binding, "facet")
            value = _binding_value(binding, "value")
            if iri in records and facet and value:
                records[iri][facet].add(value)
        _write_foodkg_context_records(records, checkpoint_file)
        if progress:
            progress(
                {
                    "event": "context-batch",
                    "batch": batch_index,
                    "batch_count": (len(target_iris) + batch_size - 1) // batch_size,
                    "targets_processed": min(start + batch_size, len(target_iris)),
                    "bindings": len(bindings),
                }
            )

    checkpoint_file.replace(output_file)
    summary = {
        "endpoint": endpoint,
        "candidate_files": [str(path) for path in candidate_files],
        "candidate_sha256": {
            str(path): _foodkg_sha256(path)
            for path in candidate_files
        },
        "output_file": str(output_file),
        "output_sha256": _foodkg_sha256(output_file),
        "target_count": len(target_iris),
        "records_with_context": sum(bool(facets) for facets in records.values()),
    }
    if progress:
        progress({"event": "context-done", **summary})
    return summary


def _sparql_select_with_retries(
    endpoint: str,
    query: str,
    timeout: int,
    retries: int,
) -> list[dict[str, object]]:
    """Execute a SPARQL query with bounded retries for transient failures.

    Args:
        endpoint: SPARQL endpoint URL.
        query: SELECT query.
        timeout: Request timeout in seconds.
        retries: Number of retries after the first request.

    Returns:
        SPARQL JSON bindings.
    """
    for attempt in range(retries + 1):
        try:
            return _sparql_select(endpoint, query, timeout)
        except (HTTPError, URLError, TimeoutError):
            if attempt == retries:
                raise
            time.sleep(2 ** attempt)
    return []


def _foodkg_candidate_target_iris(candidate_files: tuple[Path, ...]) -> set[str]:
    """Read distinct FoodKG targets from immutable candidate files.

    Args:
        candidate_files: Candidate JSONL files.

    Returns:
        Distinct external target IRIs.
    """
    iris = set()
    for path in candidate_files:
        with path.open("r", encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    iris.add(str(json.loads(line)["target_iri"]))
    return iris


def _write_foodkg_context_records(
    records: dict[str, dict[str, set[str]]],
    output_file: Path,
) -> None:
    """Atomically checkpoint FoodKG context records.

    Args:
        records: Context facets keyed by target IRI.
        output_file: JSONL checkpoint destination.

    Returns:
        None.
    """
    output_file.parent.mkdir(parents=True, exist_ok=True)
    temporary_file = output_file.with_name(f"{output_file.name}.tmp")
    with temporary_file.open("w", encoding="utf-8") as stream:
        for iri, facets in sorted(records.items()):
            stream.write(
                json.dumps(
                    {
                        "iri": iri,
                        "source": "foodkg",
                        "facets": {
                            facet: sorted(values)
                            for facet, values in sorted(facets.items())
                            if values
                        },
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            )
    temporary_file.replace(output_file)


def _foodkg_sha256(path: Path) -> str:
    """Calculate a SHA-256 digest for FoodKG snapshot provenance.

    Args:
        path: File to hash.

    Returns:
        Lowercase hexadecimal digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _emit_progress(
    progress: Callable[[dict[str, object]], None] | None,
    event: dict[str, object],
) -> None:
    """Forward a FoodKG progress event to the configured callback.

    Role:
        Keep endpoint progress reporting optional for CLI and programmatic use.

    Args:
        progress: Optional callback that accepts an event dictionary.
        event: Progress payload to send.
    """
    if progress:
        progress(event)


def load_foodkg_terms_snapshot(terms_file: Path) -> list[Term]:
    """Load FoodKG terms from a JSONL snapshot.

    Role:
        Reuse a previously fetched endpoint snapshot instead of querying FoodKG
        or parsing local RDF files repeatedly.

    Args:
        terms_file: JSONL snapshot path.

    Returns:
        List of FoodKG terms.
    """
    terms = []
    with terms_file.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            terms.append(
                Term(
                    iri=record["iri"],
                    label=record["label"],
                    source=record.get("source", "foodkg"),
                    kind=record.get("kind", "resource"),
                    aliases=tuple(record.get("aliases", [])),
                )
            )
    return terms


def write_foodkg_terms_snapshot(terms: list[Term], output_file: Path) -> Path:
    """Write FoodKG terms as a JSONL snapshot.

    Role:
        Persist compact FoodKG labels and aliases with atomic replacement so
        interrupted fetches do not leave corrupt output.

    Args:
        terms: FoodKG terms to serialize.
        output_file: Destination JSONL snapshot path.

    Returns:
        Destination path after writing.
    """
    output_file.parent.mkdir(parents=True, exist_ok=True)
    temporary_file = output_file.with_name(f"{output_file.name}.tmp")
    with temporary_file.open("w", encoding="utf-8") as stream:
        for term in terms:
            stream.write(
                json.dumps(
                    {
                        "iri": term.iri,
                        "label": term.label,
                        "source": term.source,
                        "kind": term.kind,
                        "aliases": list(term.aliases),
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            )
    temporary_file.replace(output_file)
    return output_file


def _terms_for_snapshot(
    records: dict[str, dict[str, object]],
    max_terms: int,
) -> list[Term]:
    """Convert grouped endpoint records into snapshot terms.

    Role:
        Build sorted ``Term`` objects and apply an optional maximum term limit.

    Args:
        records: Grouped endpoint rows keyed by IRI.
        max_terms: Optional maximum number of terms to return; ``0`` means no
            limit.

    Returns:
        List of terms ready to be written to JSONL.
    """
    terms = _records_to_terms(records)
    if max_terms:
        return terms[:max_terms]
    return terms


def _sparql_select(endpoint: str, query: str, timeout: int) -> list[dict[str, object]]:
    """Run a SPARQL SELECT query.

    Role:
        Submit a URL-encoded POST request to a SPARQL endpoint and decode the
        JSON results.

    Args:
        endpoint: SPARQL endpoint URL.
        query: SPARQL SELECT query string.
        timeout: HTTP timeout in seconds.

    Returns:
        SPARQL result bindings as dictionaries.
    """
    request_body = urlencode({"query": query, "format": "json"}).encode("utf-8")
    request = Request(
        endpoint,
        data=request_body,
        headers={
            "Accept": "application/sparql-results+json",
            "Content-Type": "application/x-www-form-urlencoded",
        },
        method="POST",
    )
    with urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return payload.get("results", {}).get("bindings", [])


def _binding_value(binding: dict[str, object], name: str) -> str | None:
    """Extract a string value from a SPARQL JSON binding.

    Role:
        Normalize optional SPARQL binding cells before grouping endpoint rows.

    Args:
        binding: One SPARQL JSON binding dictionary.
        name: Variable name to read.

    Returns:
        Stripped string value, or ``None`` when the binding is missing or empty.
    """
    value = binding.get(name)
    if not isinstance(value, dict):
        return None
    raw_value = value.get("value")
    if not isinstance(raw_value, str):
        return None
    text = raw_value.strip()
    return text or None


def _records_to_terms(records: dict[str, dict[str, object]]) -> list[Term]:
    """Convert grouped endpoint rows into alignment terms.

    Role:
        Select primary labels, preserve aliases, classify FoodKG resources, and
        create canonical ``Term`` objects.

    Args:
        records: Grouped endpoint rows keyed by IRI.

    Returns:
        Sorted list of FoodKG terms.
    """
    terms = []
    for iri, record in sorted(records.items()):
        labels = sorted(record["labels"], key=lambda item: (len(item), item))
        if not labels:
            continue
        primary_label = labels[0]
        aliases = tuple(label for label in labels if label != primary_label)
        terms.append(
            Term(
                iri=iri,
                label=primary_label,
                source="foodkg",
                kind=_kind_from_types(iri, record["types"]),
                aliases=aliases,
            )
        )
    return terms


def _kind_from_types(iri: str, types: set[str]) -> str:
    """Classify a FoodKG endpoint resource.

    Role:
        Infer whether a resource is a recipe, ingredient, class, or generic
        resource from RDF types and namespace hints.

    Args:
        iri: Resource IRI.
        types: RDF type IRIs observed for the resource.

    Returns:
        FoodKG term kind string.
    """
    if str(FOODKG_RECIPE_CLASS) in types:
        return "recipe"
    if str(FOODKG_INGREDIENT_CLASS) in types:
        return "ingredient"
    if str(OWL.Class) in types:
        return "class"
    lowered_iri = iri.lower()
    if iri.startswith(FOODKG_INGREDIENT_PREFIX) or "ingredient" in lowered_iri:
        return "ingredient"
    if "recipe" in lowered_iri:
        return "recipe"
    return "resource"


def _foodkg_named_resources(graph: Graph) -> set[URIRef]:
    """Return labeled FoodKG URI resources useful for matching.

    Role:
        Select local FoodKG resources from known FoodKG namespaces that have at
        least one ``rdfs:label``.

    Args:
        graph: Parsed FoodKG RDF graph.

    Returns:
        Set of candidate resource IRIs.
    """
    resources = set()
    for resource in graph.subjects(RDFS.label, None):
        if not isinstance(resource, URIRef):
            continue
        iri = str(resource)
        if iri.startswith((FOODKG_FOOD_PREFIX, FOODKG_INGREDIENT_PREFIX)):
            resources.add(resource)
    return resources


def _resource_label(graph: Graph, resource: URIRef) -> str | None:
    """Return a stable label for a FoodKG resource.

    Role:
        Choose the first sorted non-empty ``rdfs:label`` value as primary label.

    Args:
        graph: Parsed FoodKG RDF graph.
        resource: FoodKG resource IRI.

    Returns:
        Primary label text, or ``None`` when no label exists.
    """
    labels = sorted(
        str(label).strip()
        for label in graph.objects(resource, RDFS.label)
        if str(label).strip()
    )
    return labels[0] if labels else None


def _resource_kind(graph: Graph, resource: URIRef) -> str:
    """Classify a local FoodKG resource.

    Role:
        Use RDF types from local FoodKG files to label a term as recipe,
        ingredient, class, or resource.

    Args:
        graph: Parsed FoodKG RDF graph.
        resource: FoodKG resource IRI.

    Returns:
        FoodKG term kind string.
    """
    types = set(graph.objects(resource, RDF.type))
    if FOODKG_RECIPE_CLASS in types:
        return "recipe"
    if FOODKG_INGREDIENT_CLASS in types:
        return "ingredient"
    if (resource, RDF.type, OWL.Class) in graph:
        return "class"
    return "resource"


def _aliases_for_resource(graph: Graph, resource: URIRef, primary_label: str) -> tuple[str, ...]:
    """Collect alternate labels for a FoodKG resource.

    Role:
        Preserve additional ``rdfs:label`` values as aliases for lexical
        matching.

    Args:
        graph: Parsed FoodKG RDF graph.
        resource: FoodKG resource IRI.
        primary_label: Label already selected as the primary label.

    Returns:
        Sorted tuple of alias labels.
    """
    aliases = {
        str(label).strip()
        for label in graph.objects(resource, RDFS.label)
        if str(label).strip() and str(label).strip() != primary_label
    }
    return tuple(sorted(aliases))
