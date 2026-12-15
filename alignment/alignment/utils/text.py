import re
import unicodedata


LANG_TAG_PATTERN = re.compile(r"@[a-zA-Z-]+$")
IRI_PATTERN = re.compile(r"^<(?P<iri>[^>]+)>$")
QUOTED_LITERAL_PATTERN = re.compile(r'^"(?P<value>.*)"(?:@[a-zA-Z-]+|\\^\\^.+)?$')


def strip_tsv_value(value: str) -> str:
    """Normalize a TSV cell emitted by OBO tooling.

    Role:
        Remove angle brackets, quoted literal wrappers, datatype suffixes, and
        language tags from values produced by ontology export tools.

    Args:
        value: Raw TSV cell value.

    Returns:
        Clean string value suitable for labels, IRIs, or synonym fields.
    """
    value = value.strip()
    iri_match = IRI_PATTERN.match(value)
    if iri_match:
        return iri_match.group("iri")

    literal_match = QUOTED_LITERAL_PATTERN.match(value)
    if literal_match:
        return literal_match.group("value")

    return LANG_TAG_PATTERN.sub("", value).strip('"')


def normalize_label(value: str) -> str:
    """Normalize a label before lexical matching.

    Role:
        Convert labels from TSOTSA and external resources into comparable
        strings by removing punctuation, accents, repeated whitespace, and case
        differences.

    Args:
        value: Raw label or alias to normalize.

    Returns:
        Lowercase normalized label used as a fuzzy matching query or target.
    """
    value = value.replace("_", " ").replace("-", " ")
    value = unicodedata.normalize("NFKD", value)
    value = "".join(character for character in value if not unicodedata.combining(character))
    value = re.sub(r"[^\w\s]", " ", value, flags=re.UNICODE)
    value = re.sub(r"\s+", " ", value).strip().casefold()
    return value
