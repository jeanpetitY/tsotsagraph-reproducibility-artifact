import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Callable, Iterable
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from rdflib import Graph, Namespace, RDF, RDFS, URIRef
from rdflib.namespace import OWL, SKOS

from alignment.utils.terms import Term


CHEBI_PREFIX = "http://purl.obolibrary.org/obo/CHEBI_"
OBO_IN_OWL = Namespace("http://www.geneontology.org/formats/oboInOwl#")
CHUNK_SIZE = 1024 * 1024
PROGRESS_INTERVAL_BYTES = 25 * CHUNK_SIZE
RDF_NS = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
RDFS_NS = "http://www.w3.org/2000/01/rdf-schema#"
OWL_NS = "http://www.w3.org/2002/07/owl#"
SKOS_NS = "http://www.w3.org/2004/02/skos/core#"
OBO_IN_OWL_NS = "http://www.geneontology.org/formats/oboInOwl#"

RDF_ABOUT = f"{{{RDF_NS}}}about"
OWL_CLASS_TAG = f"{{{OWL_NS}}}Class"
PRIMARY_LABEL_TAGS = (
    f"{{{RDFS_NS}}}label",
    f"{{{SKOS_NS}}}prefLabel",
)
SYNONYM_TAGS = (
    f"{{{OBO_IN_OWL_NS}}}hasExactSynonym",
    f"{{{OBO_IN_OWL_NS}}}hasRelatedSynonym",
    f"{{{OBO_IN_OWL_NS}}}hasBroadSynonym",
    f"{{{OBO_IN_OWL_NS}}}hasNarrowSynonym",
    f"{{{SKOS_NS}}}altLabel",
)

SYNONYM_PREDICATES = (
    OBO_IN_OWL.hasExactSynonym,
    OBO_IN_OWL.hasRelatedSynonym,
    OBO_IN_OWL.hasBroadSynonym,
    OBO_IN_OWL.hasNarrowSynonym,
    SKOS.altLabel,
)


def fetch_chebi_ontology(
    source: str,
    output_file: Path,
    timeout: int = 60,
    progress: Callable[[dict[str, object]], None] | None = None,
) -> dict[str, object]:
    """Copy or download the ChEBI OWL ontology.

    Role:
        Provide a ChEBI-specific wrapper around the generic ontology fetcher so
        the CLI can keep target-specific command names.

    Args:
        source: HTTP(S) URL or local OWL file path.
        output_file: Destination path for the local ChEBI OWL file.
        timeout: HTTP timeout in seconds when ``source`` is a URL.
        progress: Optional callback receiving download progress events.

    Returns:
        Summary dictionary containing source, destination, and byte count.
    """
    return fetch_ontology_file(source, output_file, timeout=timeout, progress=progress)


def fetch_ontology_file(
    source: str,
    output_file: Path,
    timeout: int = 60,
    progress: Callable[[dict[str, object]], None] | None = None,
) -> dict[str, object]:
    """Copy or download an ontology file into a local cache.

    Role:
        Materialize an ontology source through an atomic temporary file so a
        partially downloaded OWL file is not published as complete.

    Args:
        source: HTTP(S) URL or local ontology file path.
        output_file: Destination ontology file.
        timeout: HTTP timeout in seconds for URL sources.
        progress: Optional callback receiving ``start``, ``download``, and
            ``done`` events.

    Returns:
        Summary dictionary containing source, destination, and byte count.
    """
    output_file.parent.mkdir(parents=True, exist_ok=True)
    temporary_file = output_file.with_suffix(f"{output_file.suffix}.tmp")

    if progress:
        progress({"event": "start", "source": source, "output_file": str(output_file)})

    if _is_url(source):
        bytes_written = _download_url(
            source=source,
            output_file=temporary_file,
            timeout=timeout,
            progress=progress,
        )
    else:
        source_path = Path(source)
        if not source_path.exists():
            raise FileNotFoundError(f"ChEBI source file does not exist: {source_path}")
        shutil.copyfile(source_path, temporary_file)
        bytes_written = temporary_file.stat().st_size

    temporary_file.replace(output_file)

    summary = {
        "source": source,
        "output_file": str(output_file),
        "bytes": bytes_written,
    }
    if progress:
        progress({"event": "done", **summary})
    return summary


def inspect_chebi_ontology(ontology_file: Path) -> dict[str, object]:
    """Inspect the local ChEBI ontology.

    Role:
        Report whether ChEBI can be parsed and how many candidate chemical
        terms can be extracted from it.

    Args:
        ontology_file: Path to the local ChEBI OWL file.

    Returns:
        Statistics dictionary with term count and sample terms. ``triple_count``
        is kept as ``None`` because the streaming path intentionally does not
        materialize the full RDF graph.
    """
    return inspect_obo_ontology(
        ontology_file=ontology_file,
        iri_prefix=CHEBI_PREFIX,
        source="chebi",
        kind="chemical",
    )


def build_chebi_terms_snapshot(ontology_file: Path, output_file: Path) -> dict[str, object]:
    """Build a compact ChEBI term snapshot.

    Role:
        Parse the large ChEBI OWL file once and write only the labels, aliases,
        IRIs, source, and kind needed for candidate generation.

    Args:
        ontology_file: Source ChEBI OWL file.
        output_file: Destination JSONL snapshot.

    Returns:
        Summary dictionary with input path, output path, and term count.
    """
    return build_obo_terms_snapshot(
        ontology_file=ontology_file,
        output_file=output_file,
        iri_prefix=CHEBI_PREFIX,
        source="chebi",
        kind="chemical",
    )


def build_obo_terms_snapshot(
    ontology_file: Path,
    output_file: Path,
    iri_prefix: str,
    source: str,
    kind: str,
) -> dict[str, object]:
    """Build a compact term snapshot from an OBO-style OWL ontology.

    Role:
        Reuse the same extraction and JSONL snapshot logic for ChEBI, NCIT, and
        other OBO-style ontologies.

    Args:
        ontology_file: Source OWL ontology file.
        output_file: Destination JSONL snapshot.
        iri_prefix: IRI prefix used to select ontology classes.
        source: Source identifier stored in each term.
        kind: Target kind stored in each term.

    Returns:
        Summary dictionary with input path, output path, and term count.
    """
    terms = extract_obo_terms(
        ontology_file=ontology_file,
        iri_prefix=iri_prefix,
        source=source,
        kind=kind,
    )
    write_terms_snapshot(terms, output_file)
    return {
        "ontology_file": str(ontology_file),
        "output_file": str(output_file),
        "term_count": len(terms),
    }


def inspect_obo_ontology(
    ontology_file: Path,
    iri_prefix: str,
    source: str,
    kind: str,
) -> dict[str, object]:
    """Inspect a local OBO-style OWL ontology.

    Role:
        Stream an ontology, extract alignable terms by prefix, and report basic
        statistics for CLI sanity checks without loading the whole OWL file in
        memory.

    Args:
        ontology_file: Source OWL ontology file.
        iri_prefix: IRI prefix used to select ontology classes.
        source: Source identifier assigned to extracted terms.
        kind: Target kind assigned to extracted terms.

    Returns:
        Statistics dictionary with triple count, term count, and sample terms.
    """
    terms = extract_obo_terms(ontology_file, iri_prefix, source, kind)
    return {
        "ontology_file": str(ontology_file),
        "triple_count": None,
        "term_count": len(terms),
        "sample_terms": [
            {
                "iri": term.iri,
                "label": term.label,
                "alias_count": len(term.aliases),
            }
            for term in terms[:10]
        ],
    }


def load_terms_snapshot(terms_file: Path) -> list[Term]:
    """Load compact ontology terms from a JSONL snapshot.

    Role:
        Avoid reparsing large OWL files during candidate generation by reading a
        lightweight precomputed term file.

    Args:
        terms_file: JSONL snapshot produced by a ``build-*-terms`` command.

    Returns:
        List of ontology terms ready for lexical matching.
    """
    terms: list[Term] = []
    with terms_file.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            terms.append(
                Term(
                    iri=record["iri"],
                    label=record["label"],
                    source=record["source"],
                    kind=record["kind"],
                    aliases=tuple(record.get("aliases", [])),
                )
            )
    return terms


def write_terms_snapshot(terms: list[Term], output_file: Path) -> Path:
    """Write compact ontology terms as JSON Lines.

    Role:
        Persist precomputed target labels and aliases with atomic replacement so
        interrupted snapshot builds do not leave corrupt output.

    Args:
        terms: Terms to serialize.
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


def load_chebi_graph(ontology_file: Path) -> Graph:
    """Load the local ChEBI graph.

    Role:
        Keep a ChEBI-specific graph loader for callers that need to inspect the
        full ontology.

    Args:
        ontology_file: Path to the ChEBI OWL file.

    Returns:
        Parsed RDFLib graph.
    """
    return load_ontology_graph(ontology_file)


def load_ontology_graph(ontology_file: Path) -> Graph:
    """Load a local OWL ontology file.

    Role:
        Parse a downloaded or copied ontology before extracting labels and
        synonyms.

    Args:
        ontology_file: Path to the OWL ontology file.

    Returns:
        Parsed RDFLib graph.
    """
    if not ontology_file.exists():
        raise FileNotFoundError(
            f"Ontology file does not exist: {ontology_file}. "
            "Run the matching fetch command first."
        )

    graph = Graph()
    graph.parse(ontology_file)
    return graph


def extract_chebi_terms(ontology_file: Path, terms_file: Path | None = None) -> list[Term]:
    """Extract ChEBI terms for component alignment.

    Role:
        Prefer the compact ChEBI JSONL snapshot when available and fall back to
        parsing the OWL ontology when no snapshot exists.

    Args:
        ontology_file: Path to the ChEBI OWL file used as fallback.
        terms_file: Optional compact JSONL snapshot path.

    Returns:
        List of ChEBI chemical terms.
    """
    if terms_file and terms_file.exists():
        return load_terms_snapshot(terms_file)

    return extract_obo_terms(
        ontology_file=ontology_file,
        iri_prefix=CHEBI_PREFIX,
        source="chebi",
        kind="chemical",
    )


def extract_obo_terms(
    ontology_file: Path,
    iri_prefix: str,
    source: str,
    kind: str,
) -> list[Term]:
    """Extract terms from an OBO-style OWL ontology.

    Role:
        Stream ontology classes by IRI prefix, collect primary labels and OBO
        synonyms, and convert them into canonical alignment terms without
        loading large OWL files into an RDFLib graph.

    Args:
        ontology_file: Source OWL ontology file.
        iri_prefix: IRI prefix used to keep target classes.
        source: Source identifier stored in each term.
        kind: Target kind stored in each term.

    Returns:
        List of extracted ontology terms.
    """
    if not ontology_file.exists():
        raise FileNotFoundError(
            f"Ontology file does not exist: {ontology_file}. "
            "Run the matching fetch command first."
        )

    return sorted(
        _iter_obo_terms_from_rdf_xml(
            ontology_file=ontology_file,
            iri_prefix=iri_prefix,
            source=source,
            kind=kind,
        ),
        key=lambda term: term.iri,
    )


def _iter_obo_terms_from_rdf_xml(
    ontology_file: Path,
    iri_prefix: str,
    source: str,
    kind: str,
) -> Iterable[Term]:
    """Yield terms from an OBO RDF/XML ontology.

    Role:
        Iterate over ``owl:Class`` elements one at a time, extract only direct
        label and synonym annotations, and clear parsed XML nodes immediately
        so ChEBI and NCIT snapshots can be built with bounded memory.

    Args:
        ontology_file: Source RDF/XML OWL ontology file.
        iri_prefix: IRI prefix used to keep target classes.
        source: Source identifier stored in each term.
        kind: Target kind stored in each term.

    Returns:
        Iterator of extracted ontology terms.
    """
    context = ET.iterparse(ontology_file, events=("start", "end"))
    class_depth = 0
    class_iri: str | None = None
    primary_labels: set[str] = set()
    synonym_labels: set[str] = set()

    for event, element in context:
        if event == "start":
            if class_depth == 0 and element.tag == OWL_CLASS_TAG:
                candidate_iri = element.attrib.get(RDF_ABOUT)
                class_depth = 1
                if candidate_iri and candidate_iri.startswith(iri_prefix):
                    class_iri = candidate_iri
                    primary_labels = set()
                    synonym_labels = set()
                continue

            if class_depth:
                class_depth += 1
            continue

        if not class_depth:
            element.clear()
            continue

        if class_iri and class_depth == 2:
            text = _literal_text(element.text)
            if text and element.tag in PRIMARY_LABEL_TAGS:
                primary_labels.add(text)
            elif text and element.tag in SYNONYM_TAGS:
                synonym_labels.add(text)

        if class_depth == 1 and element.tag == OWL_CLASS_TAG:
            if class_iri:
                aliases = set(primary_labels)
                aliases.update(synonym_labels)
                if aliases:
                    primary_label = _select_primary_label(primary_labels or aliases)
                    ordered_aliases = tuple(
                        sorted(label for label in aliases if label != primary_label)
                    )
                    yield Term(
                        iri=class_iri,
                        label=primary_label,
                        aliases=ordered_aliases,
                        source=source,
                        kind=kind,
                    )

            class_depth = 0
            class_iri = None
            primary_labels = set()
            synonym_labels = set()
        else:
            class_depth -= 1

        element.clear()


def _extract_obo_terms_from_graph(
    ontology_file: Path,
    iri_prefix: str,
    source: str,
    kind: str,
) -> list[Term]:
    """Extract terms from an OBO ontology with RDFLib.

    Role:
        Keep the original graph-based extractor available for small ontologies
        or debugging situations where full RDF graph semantics are required.

    Args:
        ontology_file: Source OWL ontology file.
        iri_prefix: IRI prefix used to keep target classes.
        source: Source identifier stored in each term.
        kind: Target kind stored in each term.

    Returns:
        List of extracted ontology terms.
    """
    graph = load_ontology_graph(ontology_file)
    terms: list[Term] = []

    for class_iri in sorted(set(graph.subjects(RDF.type, OWL.Class)), key=str):
        if not isinstance(class_iri, URIRef):
            continue
        if not str(class_iri).startswith(iri_prefix):
            continue

        primary_labels = _labels_for(graph, class_iri, (RDFS.label, SKOS.prefLabel))
        aliases = set(primary_labels)
        aliases.update(_labels_for(graph, class_iri, SYNONYM_PREDICATES))
        if not aliases:
            continue

        primary_label = _select_primary_label(primary_labels or aliases)
        ordered_aliases = tuple(sorted(label for label in aliases if label != primary_label))
        terms.append(
            Term(
                iri=str(class_iri),
                label=primary_label,
                aliases=ordered_aliases,
                source=source,
                kind=kind,
            )
        )

    return terms


def _child_texts(element: ET.Element, tags: tuple[str, ...]) -> set[str]:
    """Collect text from selected direct child elements.

    Role:
        Extract direct RDF/XML annotation values from an ``owl:Class`` element
        while ignoring nested restriction and axiom structures.

    Args:
        element: Parsed XML element representing one class.
        tags: XML qualified names to collect from direct children.

    Returns:
        Set of stripped non-empty text values.
    """
    wanted_tags = set(tags)
    return {
        text
        for child in element
        if child.tag in wanted_tags
        if (text := _literal_text(child.text))
    }


def _download_url(
    source: str,
    output_file: Path,
    timeout: int,
    progress: Callable[[dict[str, object]], None] | None,
) -> int:
    """Download a URL to disk.

    Role:
        Stream an ontology file in chunks and optionally report byte-level
        progress.

    Args:
        source: HTTP(S) URL to download.
        output_file: Temporary destination file.
        timeout: HTTP timeout in seconds.
        progress: Optional callback receiving download progress events.

    Returns:
        Number of bytes written.
    """
    request = Request(source, headers={"User-Agent": "tsotsa-alignment/0.1"})
    bytes_written = 0
    last_report = 0

    with urlopen(request, timeout=timeout) as response:
        content_length = int(response.headers.get("Content-Length") or 0)
        with output_file.open("wb") as stream:
            while chunk := response.read(CHUNK_SIZE):
                stream.write(chunk)
                bytes_written += len(chunk)

                if (
                    progress
                    and bytes_written - last_report >= PROGRESS_INTERVAL_BYTES
                ):
                    last_report = bytes_written
                    progress(
                        {
                            "event": "download",
                            "bytes": bytes_written,
                            "content_length": content_length,
                        }
                    )

    return bytes_written


def _labels_for(
    graph: Graph,
    resource: URIRef,
    predicates: tuple[URIRef, ...],
) -> set[str]:
    """Collect literal labels for a resource.

    Role:
        Gather labels or synonyms from the configured RDF predicates.

    Args:
        graph: Parsed ontology graph.
        resource: Class IRI whose labels should be collected.
        predicates: RDF predicates to read from the resource.

    Returns:
        Set of non-empty text labels.
    """
    labels: set[str] = set()
    for predicate in predicates:
        labels.update(
            text
            for value in graph.objects(resource, predicate)
            if (text := _literal_text(value))
        )
    return labels


def _literal_text(value) -> str | None:
    """Convert an optional RDF value into stripped text.

    Role:
        Normalize RDFLib literal values before they are used as labels.

    Args:
        value: RDFLib value or ``None``.

    Returns:
        Stripped text, or ``None`` when empty.
    """
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _select_primary_label(labels: set[str]) -> str:
    """Choose a deterministic primary label.

    Role:
        Pick the shortest label with deterministic tie-breaking when an
        ontology class has multiple labels.

    Args:
        labels: Candidate label values for one ontology class.

    Returns:
        Selected primary label.
    """
    return sorted(labels, key=lambda item: (len(item), item.casefold(), item))[0]


def _is_url(value: str) -> bool:
    """Check whether a string is an HTTP(S) URL.

    Role:
        Decide whether an ontology source should be downloaded or copied from a
        local file.

    Args:
        value: Source string to classify.

    Returns:
        ``True`` for HTTP(S) URLs; otherwise ``False``.
    """
    return urlparse(value).scheme in {"http", "https"}
