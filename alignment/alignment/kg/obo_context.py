import hashlib
import json
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import Callable


RDF_NS = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
RDFS_NS = "http://www.w3.org/2000/01/rdf-schema#"
OWL_NS = "http://www.w3.org/2002/07/owl#"
OBO_NS = "http://purl.obolibrary.org/obo/"
RDF_ABOUT = f"{{{RDF_NS}}}about"
RDF_RESOURCE = f"{{{RDF_NS}}}resource"
OWL_CLASS_TAG = f"{{{OWL_NS}}}Class"
RDFS_SUBCLASS_TAG = f"{{{RDFS_NS}}}subClassOf"
DEFINITION_TAGS = {
    f"{{{OBO_NS}}}IAO_0000115",
    "{http://purl.obolibrary.org/obo/ncit.owl#}P97",
}


def build_obo_context_snapshot(
    ontology_file: Path,
    terms_file: Path,
    candidate_files: tuple[Path, ...],
    output_file: Path,
    source: str,
    progress: Callable[[dict[str, object]], None] | None = None,
) -> dict[str, object]:
    """Extract structural context for reviewed candidate targets only.

    Args:
        ontology_file: Pinned OBO-style RDF/XML ontology snapshot.
        terms_file: Unchanged lexical term snapshot used to resolve parent
            class labels.
        candidate_files: Candidate JSONL files defining the target IRIs whose
            context must be extracted.
        output_file: Separate structural context JSONL destination.
        source: Target identifier, such as ``chebi`` or ``ncit``.
        progress: Optional callback receiving streaming extraction events.

    Returns:
        Summary containing counts and checksums for all immutable inputs and
        the generated context snapshot.
    """
    target_iris = _candidate_target_iris(candidate_files)
    if progress:
        progress({"event": "start", "target_count": len(target_iris), "source": source})
    raw_context, class_count = _stream_selected_context(
        ontology_file,
        target_iris,
        progress,
    )
    parent_iris = {
        parent
        for record in raw_context.values()
        for parent in record["parent_iris"]
    }
    parent_labels = _load_selected_term_labels(terms_file, parent_iris)
    records = []
    for iri in sorted(target_iris):
        raw = raw_context.get(iri, {"parent_iris": set(), "definitions": set()})
        hierarchy = sorted(
            parent_labels.get(parent, parent.rsplit("/", 1)[-1])
            for parent in raw["parent_iris"]
        )
        facets = {}
        if hierarchy:
            facets["hierarchy"] = hierarchy
        if raw["definitions"]:
            facets["definition"] = sorted(raw["definitions"])
        records.append({"iri": iri, "source": source, "facets": facets})

    _write_context_records(records, output_file)
    summary = {
        "source": source,
        "ontology_file": str(ontology_file),
        "ontology_sha256": _sha256(ontology_file),
        "terms_file": str(terms_file),
        "terms_sha256": _sha256(terms_file),
        "candidate_files": [str(path) for path in candidate_files],
        "candidate_sha256": {str(path): _sha256(path) for path in candidate_files},
        "output_file": str(output_file),
        "output_sha256": _sha256(output_file),
        "classes_scanned": class_count,
        "target_count": len(target_iris),
        "context_record_count": len(records),
        "records_with_context": sum(bool(record["facets"]) for record in records),
    }
    if progress:
        progress({"event": "done", **summary})
    return summary


def load_context_snapshot(context_file: Path) -> dict[str, dict[str, tuple[str, ...]]]:
    """Load a separate structural context snapshot.

    Args:
        context_file: JSONL file produced by an OBO or FoodKG context builder.

    Returns:
        Facets keyed by target entity IRI.
    """
    contexts = {}
    if not context_file.exists():
        return contexts
    with context_file.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            contexts[record["iri"]] = {
                facet: tuple(values)
                for facet, values in record.get("facets", {}).items()
                if values
            }
    return contexts


def _candidate_target_iris(candidate_files: tuple[Path, ...]) -> set[str]:
    """Collect distinct target IRIs without changing candidate artifacts.

    Args:
        candidate_files: Existing lexical candidate JSONL files.

    Returns:
        Distinct target IRIs referenced by those files.
    """
    iris = set()
    for candidate_file in candidate_files:
        with candidate_file.open("r", encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    iris.add(str(json.loads(line)["target_iri"]))
    return iris


def _stream_selected_context(
    ontology_file: Path,
    target_iris: set[str],
    progress: Callable[[dict[str, object]], None] | None,
) -> tuple[dict[str, dict[str, set[str]]], int]:
    """Stream direct parents and definitions for selected OWL classes.

    Args:
        ontology_file: Large RDF/XML ontology processed with bounded memory.
        target_iris: OWL class IRIs retained for the context snapshot.
        progress: Optional callback receiving class-count events.

    Returns:
        Raw context by class IRI and the total number of classes scanned.
    """
    records: dict[str, dict[str, set[str]]] = defaultdict(
        lambda: {"parent_iris": set(), "definitions": set()}
    )
    context = ET.iterparse(ontology_file, events=("start", "end"))
    class_depth = 0
    class_iri = None
    class_count = 0
    for event, element in context:
        if event == "start":
            if class_depth == 0 and element.tag == OWL_CLASS_TAG:
                class_depth = 1
                class_iri = element.attrib.get(RDF_ABOUT)
                continue
            if class_depth:
                class_depth += 1
            continue

        if not class_depth:
            element.clear()
            continue
        if class_iri in target_iris and class_depth == 2:
            if element.tag == RDFS_SUBCLASS_TAG:
                parent = element.attrib.get(RDF_RESOURCE)
                if parent:
                    records[class_iri]["parent_iris"].add(parent)
            elif element.tag in DEFINITION_TAGS:
                text = (element.text or "").strip()
                if text:
                    records[class_iri]["definitions"].add(text)

        if class_depth == 1 and element.tag == OWL_CLASS_TAG:
            class_count += 1
            if progress and class_count % 25000 == 0:
                progress(
                    {
                        "event": "scan",
                        "classes_scanned": class_count,
                        "contexts_found": len(records),
                    }
                )
            class_depth = 0
            class_iri = None
        else:
            class_depth -= 1
        element.clear()
    return dict(records), class_count


def _load_selected_term_labels(terms_file: Path, iris: set[str]) -> dict[str, str]:
    """Resolve selected parent IRIs from the immutable lexical snapshot.

    Args:
        terms_file: Existing compact term JSONL snapshot.
        iris: Parent class IRIs whose labels are needed.

    Returns:
        Preferred labels keyed by parent IRI.
    """
    labels = {}
    with terms_file.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            if record["iri"] in iris:
                labels[record["iri"]] = record["label"]
    return labels


def _write_context_records(records: list[dict[str, object]], output_file: Path) -> None:
    """Atomically write structural context records as JSON Lines.

    Args:
        records: Context dictionaries sorted by entity IRI.
        output_file: Destination structural snapshot.

    Returns:
        None.
    """
    output_file.parent.mkdir(parents=True, exist_ok=True)
    temporary_file = output_file.with_name(f"{output_file.name}.tmp")
    with temporary_file.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    temporary_file.replace(output_file)


def _sha256(path: Path) -> str:
    """Calculate a file's SHA-256 digest with bounded memory.

    Args:
        path: File whose digest is required.

    Returns:
        Lowercase hexadecimal SHA-256 digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()
