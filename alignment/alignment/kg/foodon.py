import csv
from collections import defaultdict
from pathlib import Path

from rdflib import Graph, RDF, RDFS, URIRef
from rdflib.namespace import OWL, SKOS

from alignment.utils.terms import Term
from alignment.utils.text import strip_tsv_value


FOODON_PREFIX = "http://purl.obolibrary.org/obo/FOODON_"


def _literal_text(value) -> str | None:
    """Convert an RDF literal-like value into non-empty text.

    Role:
        Normalize optional RDFLib values before using them as FoodOn labels or
        synonyms.

    Args:
        value: RDFLib value or ``None``.

    Returns:
        Stripped text, or ``None`` when the value is empty.
    """
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def load_foodon_graph(ontology_file: Path) -> Graph:
    """Load the local FoodOn OWL ontology.

    Role:
        Parse the vendored FoodOn ontology so class IRIs and labels can be used
        as alignment targets.

    Args:
        ontology_file: Path to the local FoodOn OWL file.

    Returns:
        Parsed RDFLib graph.
    """
    graph = Graph()
    graph.parse(ontology_file)
    return graph


def load_foodon_synonyms(synonyms_file: Path) -> dict[str, set[str]]:
    """Load FoodOn labels and synonyms from the local TSV export.

    Role:
        Read the optional FoodOn synonym table and group usable labels by class
        IRI.

    Args:
        synonyms_file: TSV file exported from FoodOn/OBO tooling.

    Returns:
        Mapping from FoodOn class IRI to a set of labels and synonyms.
    """
    synonyms: dict[str, set[str]] = defaultdict(set)
    if not synonyms_file.exists():
        return synonyms

    with synonyms_file.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        for row in reader:
            iri = strip_tsv_value(row.get("?class", ""))
            label = strip_tsv_value(row.get("?label", ""))
            value_type = strip_tsv_value(row.get("?type", ""))
            if not iri or not label:
                continue
            if value_type in {"label", "hasExactSynonym", "hasRelatedSynonym", "hasBroadSynonym"}:
                synonyms[iri].add(label)

    return synonyms


def extract_foodon_terms(ontology_file: Path, synonyms_file: Path) -> list[Term]:
    """Extract FoodOn class terms for candidate generation.

    Role:
        Build canonical ``Term`` objects for every ``FOODON_*`` class with at
        least one label, prefLabel, or synonym.

    Args:
        ontology_file: Path to the FoodOn OWL ontology.
        synonyms_file: Path to the FoodOn synonym TSV file.

    Returns:
        List of FoodOn class terms with primary labels and aliases.
    """
    graph = load_foodon_graph(ontology_file)
    synonym_map = load_foodon_synonyms(synonyms_file)
    terms: list[Term] = []

    for class_iri in sorted(set(graph.subjects(RDF.type, OWL.Class)), key=str):
        if not isinstance(class_iri, URIRef):
            continue
        if not str(class_iri).startswith(FOODON_PREFIX):
            continue

        labels = {
            text
            for value in graph.objects(class_iri, RDFS.label)
            if (text := _literal_text(value))
        }
        labels.update(
            text
            for value in graph.objects(class_iri, SKOS.prefLabel)
            if (text := _literal_text(value))
        )
        labels.update(synonym_map.get(str(class_iri), set()))
        if not labels:
            continue

        primary_label = sorted(labels, key=lambda item: (len(item), item))[0]
        aliases = tuple(sorted(label for label in labels if label != primary_label))
        terms.append(
            Term(
                iri=str(class_iri),
                label=primary_label,
                aliases=aliases,
                source="foodon",
                kind="class",
            )
        )

    return terms
