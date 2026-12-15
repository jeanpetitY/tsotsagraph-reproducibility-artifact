import csv
import io
import re
import shutil
import urllib.request
import zipfile
from pathlib import Path
from urllib.parse import unquote, urlparse

from alignment.utils.terms import Term


FDC_NUTRIENT_PREFIX = "https://tsotsa.org/usda/fdc/nutrient/"
FDC_NUTRIENT_TABLE = "nutrient.csv"
FDC_NUTRIENT_COLUMNS = (
    "fdc_nutrient_id",
    "nutrient_number",
    "name",
    "unit_name",
    "group",
)
FDC_NUTRIENT_ALIASES = {
    "1004": ("Fat", "fats", "Total fat"),
    "1007": ("Ashes",),
    "1042": ("Phytate",),
    "1051": ("Moisture",),
    "1079": ("Dietary fiber", "Fibre", "Fibres", "DF"),
    "1089": ("Fer", "MFP iron", "MFP-iron"),
    "1091": ("Phosphore",),
    "1096": ("Cronium",),
    "1098": ("Cuivre",),
    "1106": ("Vit A-RAE", "Vitamine A-RAE"),
    "1107": (
        "Beta-carotene",
        "ß-carotene",
        "Beta-carotene equivalent",
        "ß-carotene equivalent",
        "B-carotene equivalent",
        "B-corotene equivalent",
    ),
    "1114": ("Vitamin D", "Vitamine D", "D"),
    "1162": ("Vitamin C", "C"),
    "1165": ("Vitamin B1", "Vitamin B 1", "Vitamin B-1", "Thiamine"),
    "1166": ("Vitamin B2", "Vitamin B 2", "Vitamin B-2"),
    "1175": ("Vitamin B6", "Vitamin B 6", "B6"),
    "1178": ("Vitamin B12", "Vitamin B 12", "B12"),
    "1258": ("Saturated fat",),
    "1292": ("Monounsaturated fat",),
    "1293": ("Polyunsaturated fat",),
    "2039": ("Carbohydrate available",),
    "2067": ("A",),
    "2068": ("E",),
}
CHEMICAL_SYMBOL_RE = re.compile(r"^[A-Z][a-z]?$", re.ASCII)


def extract_fdc_nutrient_terms(nutrients_file: Path) -> list[Term]:
    """Load local USDA FoodData Central nutrient terms.

    Role:
        Convert the normalized local FDC nutrient CSV into ``Term`` objects used
        to align TSOTSA food components.

    Args:
        nutrients_file: Local CSV file with FDC nutrient identifiers, labels,
            units, and optional groups.

    Returns:
        List of FDC nutrient terms whose IRIs are minted from nutrient IDs.
    """
    terms = []
    with nutrients_file.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            nutrient_id = row["fdc_nutrient_id"].strip()
            name = row["name"].strip()
            terms.append(
                Term(
                    iri=f"{FDC_NUTRIENT_PREFIX}{nutrient_id}",
                    label=name,
                    source="fdc",
                    kind="nutrient",
                    aliases=_fdc_nutrient_aliases(nutrient_id, name),
                )
            )
    return terms


def _fdc_nutrient_aliases(nutrient_id: str, name: str) -> tuple[str, ...]:
    """Derive searchable aliases from an official USDA nutrient label.

    Role:
        Expose the base name, chemical symbol, and established vitamin names
        already encoded by an official FDC nutrient record. This allows labels
        such as ``Calcium`` or ``Mg`` to match ``Calcium, Ca`` and
        ``Magnesium, Mg`` without maintaining a separate alias dataset.

    Args:
        nutrient_id: Official FoodData Central nutrient identifier.
        name: Official FoodData Central nutrient name.

    Returns:
        Ordered tuple of unique aliases excluding the unchanged primary label.
    """
    aliases = list(FDC_NUTRIENT_ALIASES.get(nutrient_id, ()))
    comma_parts = [part.strip() for part in name.split(",")]
    if len(comma_parts) > 1:
        aliases.append(comma_parts[0])
        if CHEMICAL_SYMBOL_RE.fullmatch(comma_parts[1]):
            aliases.append(comma_parts[1])

    parenthetical_base = re.sub(r"\s*\([^)]*\).*$", "", name).strip()
    if parenthetical_base and parenthetical_base != name:
        aliases.append(parenthetical_base)

    return tuple(
        alias
        for alias in dict.fromkeys(aliases)
        if alias and alias.casefold() != name.casefold()
    )


def build_fdc_nutrients_csv(
    source: str,
    output_file: Path,
    selection_file: Path | None = None,
    download_dir: Path | None = None,
) -> dict[str, str | int]:
    """Create the local FDC nutrient vocabulary CSV.

    Role:
        Materialize an official FoodData Central source, extract ``nutrient.csv``,
        normalize its columns, apply an optional explicit nutrient selection,
        and write the compact CSV used by the alignment pipeline.

    Args:
        source: Local CSV file, local ZIP archive, extracted CSV directory, or
            HTTP(S) URL to a FoodData Central CSV ZIP archive.
        output_file: Destination CSV file for normalized nutrient records.
        selection_file: Optional CSV containing the selected official nutrient
            IDs and their local TSOTSA groups.
        download_dir: Directory used to store downloaded ZIP files when
            ``source`` is an HTTP(S) URL.

    Returns:
        Summary dictionary with source paths and the number of nutrient rows
        written.
    """
    source_path = _materialize_source(source, download_dir or output_file.parent)
    selection = load_fdc_nutrient_selection(selection_file)
    rows = normalize_fdc_nutrient_rows(source_path, selection)

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FDC_NUTRIENT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    return {
        "source": source,
        "resolved_source": str(source_path),
        "output_file": str(output_file),
        "selection_file": str(selection_file) if selection_file else "",
        "nutrient_count": len(rows),
    }


def load_fdc_nutrient_selection(selection_file: Path | None) -> dict[str, str] | None:
    """Read the reproducible local selection of official FDC nutrients.

    Role:
        Load the explicit list of nutrient IDs retained for alignment and the
        TSOTSA grouping assigned to each selected nutrient.

    Args:
        selection_file: Optional CSV with ``fdc_nutrient_id`` and ``group``
            columns. When omitted, every official nutrient row is retained.

    Returns:
        Mapping from selected FDC nutrient IDs to local group names, or
        ``None`` when no filtering policy was supplied.

    Raises:
        ValueError: If a row has no nutrient ID or repeats an existing ID.
    """
    if selection_file is None:
        return None
    if not selection_file.exists():
        raise FileNotFoundError(f"FDC nutrient selection not found: {selection_file}")

    selection = {}
    with selection_file.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        for line_number, row in enumerate(reader, start=2):
            nutrient_id = _first_present(row, "fdc_nutrient_id", "id", "nutrient_id")
            if not nutrient_id:
                raise ValueError(
                    f"Missing FDC nutrient ID in {selection_file} at line {line_number}."
                )
            if nutrient_id in selection:
                raise ValueError(
                    f"Duplicate FDC nutrient ID {nutrient_id} in {selection_file}."
                )
            selection[nutrient_id] = _first_present(row, "group", "nutrient_group")
    return selection


def normalize_fdc_nutrient_rows(
    source_path: Path,
    selection: dict[str, str] | None = None,
) -> list[dict[str, str]]:
    """Normalize FDC nutrient rows into the local alignment schema.

    Role:
        Read nutrient rows from any supported FDC source, retain only explicitly
        selected IDs when requested, and produce the stable columns consumed by
        ``extract_fdc_nutrient_terms``.

    Args:
        source_path: Local CSV file, ZIP archive, or extracted CSV directory.
        selection: Optional mapping from selected official nutrient IDs to
            local TSOTSA groups.

    Returns:
        Sorted list of normalized nutrient dictionaries.

    Raises:
        ValueError: If one or more selected nutrient IDs are absent from the
            official source.
    """
    rows = []
    found_ids = set()
    for row in _iter_fdc_nutrient_rows(source_path):
        nutrient_id = _first_present(row, "id", "fdc_nutrient_id", "nutrient_id")
        name = _first_present(row, "name", "nutrient_name")
        if not nutrient_id or not name:
            continue
        if selection is not None and nutrient_id not in selection:
            continue
        found_ids.add(nutrient_id)
        rows.append(
            {
                "fdc_nutrient_id": nutrient_id,
                "nutrient_number": _first_present(
                    row,
                    "nutrient_nbr",
                    "nutrient_number",
                    "number",
                ),
                "name": name,
                "unit_name": _first_present(row, "unit_name", "unit"),
                "group": (
                    selection[nutrient_id]
                    if selection is not None
                    else _first_present(row, "nutrient_group", "group")
                ),
            }
        )

    if selection is not None:
        missing_ids = sorted(set(selection) - found_ids, key=int)
        if missing_ids:
            raise ValueError(
                "Selected FDC nutrient IDs are missing from the official source: "
                + ", ".join(missing_ids)
            )

    return sorted(rows, key=lambda item: int(item["fdc_nutrient_id"]))


def _materialize_source(source: str, download_dir: Path) -> Path:
    """Resolve a FDC source into a local file or directory.

    Role:
        Download HTTP(S) sources into a local cache directory and resolve local
        paths to absolute paths.

    Args:
        source: HTTP(S) URL or local filesystem path.
        download_dir: Directory used for downloaded files.

    Returns:
        Local path to the downloaded or existing source.
    """
    parsed = urlparse(source)
    if parsed.scheme in {"http", "https"}:
        download_dir.mkdir(parents=True, exist_ok=True)
        filename = Path(unquote(parsed.path)).name or "fooddata-central.zip"
        target = download_dir / filename
        with urllib.request.urlopen(source) as response:
            with target.open("wb") as stream:
                shutil.copyfileobj(response, stream)
        return target

    return Path(source).expanduser().resolve()


def _iter_fdc_nutrient_rows(source_path: Path) -> list[dict[str, str]]:
    """Read raw FDC nutrient rows from supported source formats.

    Role:
        Hide whether the FDC source is a direct CSV, ZIP archive, or extracted
        directory.

    Args:
        source_path: Local path to inspect.

    Returns:
        List of raw CSV rows as dictionaries.
    """
    if source_path.is_dir():
        nutrient_file = _find_nutrient_csv(source_path)
        return _read_csv_rows(nutrient_file)

    if zipfile.is_zipfile(source_path):
        with zipfile.ZipFile(source_path) as archive:
            member = _find_nutrient_csv_in_zip(archive)
            with archive.open(member) as raw_stream:
                text_stream = io.TextIOWrapper(raw_stream, encoding="utf-8-sig")
                return list(csv.DictReader(text_stream))

    return _read_csv_rows(source_path)


def _find_nutrient_csv(directory: Path) -> Path:
    """Find ``nutrient.csv`` inside an extracted FDC directory.

    Role:
        Locate the nutrient table when FoodData Central has been unpacked into
        a directory tree.

    Args:
        directory: Root directory to search recursively.

    Returns:
        Path to the first matching nutrient CSV file.
    """
    matches = [
        path for path in directory.rglob("*")
        if path.is_file() and path.name.lower() == FDC_NUTRIENT_TABLE
    ]
    if not matches:
        raise FileNotFoundError(f"No {FDC_NUTRIENT_TABLE} found under {directory}")
    return matches[0]


def _find_nutrient_csv_in_zip(archive: zipfile.ZipFile) -> str:
    """Find ``nutrient.csv`` inside a FoodData Central ZIP archive.

    Role:
        Locate the nutrient table member without assuming a fixed internal ZIP
        directory structure.

    Args:
        archive: Open ZIP archive.

    Returns:
        Archive member name for the nutrient CSV file.
    """
    matches = [
        name for name in archive.namelist()
        if Path(name).name.lower() == FDC_NUTRIENT_TABLE
    ]
    if not matches:
        raise FileNotFoundError(f"No {FDC_NUTRIENT_TABLE} found in {archive.filename}")
    return matches[0]


def _read_csv_rows(csv_file: Path) -> list[dict[str, str]]:
    """Read a CSV file as dictionaries.

    Role:
        Open CSV files with UTF-8 BOM support, which is common in downloaded
        data exports.

    Args:
        csv_file: CSV file to read.

    Returns:
        List of rows keyed by column name.
    """
    with csv_file.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _first_present(row: dict[str, str], *field_names: str) -> str:
    """Return the first non-empty cell from candidate column names.

    Role:
        Support small naming differences between FDC releases and local alias
        files.

    Args:
        row: CSV row keyed by column name.
        *field_names: Candidate column names in priority order.

    Returns:
        Stripped cell value, or an empty string when no candidate field is
        present.
    """
    by_lower_name = {
        key.lower(): value
        for key, value in row.items()
        if key is not None
    }
    for field_name in field_names:
        value = by_lower_name.get(field_name.lower())
        if value is not None and value.strip():
            return value.strip()
    return ""
