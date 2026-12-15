from pathlib import Path
from typing import Callable

from alignment.kg.chebi import (
    build_obo_terms_snapshot,
    fetch_ontology_file,
    extract_obo_terms,
    inspect_obo_ontology,
    load_terms_snapshot,
)
from alignment.utils.terms import Term


NCIT_PREFIX = "http://purl.obolibrary.org/obo/NCIT_C"


def fetch_ncit_ontology(
    source: str,
    output_file: Path,
    timeout: int = 60,
    progress: Callable[[dict[str, object]], None] | None = None,
) -> dict[str, object]:
    """Copy or download the NCIT OWL ontology.

    Role:
        Provide a NCIT-specific wrapper around the generic ontology fetcher used
        by the command-line interface.

    Args:
        source: HTTP(S) URL or local OWL file path.
        output_file: Destination path for the local NCIT OWL file.
        timeout: HTTP timeout in seconds when ``source`` is a URL.
        progress: Optional callback receiving download progress events.

    Returns:
        Summary dictionary containing source, destination, and byte count.
    """
    return fetch_ontology_file(source, output_file, timeout=timeout, progress=progress)


def inspect_ncit_ontology(ontology_file: Path) -> dict[str, object]:
    """Inspect the local NCIT ontology.

    Role:
        Report whether NCIT can be parsed and how many biomedical concept terms
        can be extracted from it.

    Args:
        ontology_file: Path to the local NCIT OWL file.

    Returns:
        Statistics dictionary with triple count, term count, and sample terms.
    """
    return inspect_obo_ontology(
        ontology_file=ontology_file,
        iri_prefix=NCIT_PREFIX,
        source="ncit",
        kind="biomedical_concept",
    )


def build_ncit_terms_snapshot(ontology_file: Path, output_file: Path) -> dict[str, object]:
    """Build a compact NCIT term snapshot.

    Role:
        Parse the NCIT OWL file once and write a JSONL file containing only
        labels, aliases, IRIs, source, and kind for matching.

    Args:
        ontology_file: Source NCIT OWL file.
        output_file: Destination JSONL snapshot.

    Returns:
        Summary dictionary with input path, output path, and term count.
    """
    return build_obo_terms_snapshot(
        ontology_file=ontology_file,
        output_file=output_file,
        iri_prefix=NCIT_PREFIX,
        source="ncit",
        kind="biomedical_concept",
    )


def extract_ncit_terms(ontology_file: Path, terms_file: Path | None = None) -> list[Term]:
    """Extract NCIT terms for component alignment.

    Role:
        Prefer the compact NCIT JSONL snapshot when available and fall back to
        parsing the OWL ontology when no snapshot exists.

    Args:
        ontology_file: Path to the NCIT OWL file used as fallback.
        terms_file: Optional compact JSONL snapshot path.

    Returns:
        List of NCIT biomedical concept terms.
    """
    if terms_file and terms_file.exists():
        return load_terms_snapshot(terms_file)

    return extract_obo_terms(
        ontology_file=ontology_file,
        iri_prefix=NCIT_PREFIX,
        source="ncit",
        kind="biomedical_concept",
    )
