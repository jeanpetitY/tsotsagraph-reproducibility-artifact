"""Prepare and finalize a fact-conditioned human-authored QA benchmark."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import zipfile
from collections import Counter
from pathlib import Path
from typing import Iterable

from rdflib import Graph, Literal, RDFS, URIRef

from assistant.benchmark.generator import food_display_label
from assistant.benchmark.integrity import sha256_file
from assistant.benchmark.validation import read_benchmark_questions
from assistant.kg.vocabulary import (
    FOOD_COMPONENT_NAME_PREDICATE,
    FOOD_COMPONENT_PREDICATE,
    FOOD_COMPONENT_VALUE_PREDICATE,
    QUANTITY_UNIT_PREDICATE,
    QUANTITY_VALUE_PREDICATE,
    SAMPLE_PREDICATE,
)
from assistant.models.schemas import BenchmarkQuestion, QuestionCategory


SUPPORTED_CATEGORIES = (
    QuestionCategory.INGREDIENT_RELATION,
    QuestionCategory.GEOGRAPHIC_PROVENANCE,
    QuestionCategory.FOOD_COMPOSITION,
    QuestionCategory.NUTRIENT_LOOKUP,
    QuestionCategory.NUTRIENT_COMPARISON,
)

PACKET_COLUMNS = (
    "card_id",
    "question_type",
    "verified_fact",
    "question",
    "author_note",
)


def _sha256_text(value: str) -> str:
    """Return a hexadecimal SHA-256 digest for UTF-8 text.

    Args:
        value: Text whose stable digest is required.

    Returns:
        Lowercase hexadecimal SHA-256 digest.
    """
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _normalize_text(value: str) -> str:
    """Normalize human text for conservative protocol validation.

    Args:
        value: Human-authored or reference text.

    Returns:
        Case-folded alphanumeric tokens separated by single spaces.
    """
    return " ".join(re.findall(r"[^\W_]+", value.casefold(), flags=re.UNICODE))


def _readable(graph: Graph, value: object) -> str:
    """Render an RDF term as a human-readable label.

    Args:
        graph: Frozen release used for label resolution.
        value: Literal or resource to render.

    Returns:
        Literal text, RDF label, or final IRI segment.
    """
    if isinstance(value, Literal):
        return str(value).replace("_", " ")
    if isinstance(value, URIRef):
        label = graph.value(value, RDFS.label)
        if isinstance(label, Literal):
            return str(label).replace("_", " ")
        return str(value).rstrip("/").rsplit("/", 1)[-1]
    return str(value)


def _food_names(graph: Graph, question: BenchmarkQuestion) -> list[str]:
    """Resolve the natural food names used by one benchmark item.

    Args:
        graph: Frozen release containing food labels.
        question: Source benchmark item.

    Returns:
        Food display names in the source item's order.
    """
    return [food_display_label(graph, URIRef(iri)) for iri in question.food_iris]


def _numeric_fact(
    graph: Graph,
    food_iri: str,
    component_iri: str,
) -> tuple[str, str, str, str]:
    """Read one numeric component assertion from the frozen graph.

    Args:
        graph: Frozen release containing the assertion.
        food_iri: Food resource IRI.
        component_iri: Food-component observation IRI.

    Returns:
        Component label, value, unit, and measurement basis.

    Raises:
        ValueError: If the assertion is incomplete or ambiguous.
    """
    food = URIRef(food_iri)
    component = URIRef(component_iri)
    name_term = graph.value(component, FOOD_COMPONENT_NAME_PREDICATE)
    quantities = list(graph.objects(component, FOOD_COMPONENT_VALUE_PREDICATE))
    bases = list(graph.objects(food, SAMPLE_PREDICATE))
    if name_term is None or len(quantities) != 1 or len(bases) != 1:
        raise ValueError(f"Incomplete numeric assertion for {component_iri}.")
    quantity = quantities[0]
    value = graph.value(quantity, QUANTITY_VALUE_PREDICATE)
    unit = graph.value(quantity, QUANTITY_UNIT_PREDICATE)
    if value is None or unit is None:
        raise ValueError(f"Missing value or unit for {component_iri}.")
    return (
        _readable(graph, name_term),
        _readable(graph, value),
        _readable(graph, unit),
        _readable(graph, bases[0]),
    )


def _comparison_facts(
    graph: Graph,
    question: BenchmarkQuestion,
) -> list[tuple[str, str, str, str]]:
    """Recover the two numeric observations behind a comparison item.

    Args:
        graph: Frozen release containing the observations.
        question: Nutrient-comparison benchmark item.

    Returns:
        One component-label, value, unit, and basis tuple per food.

    Raises:
        ValueError: If the stored evidence does not identify one component per food.
    """
    evidence = Graph()
    evidence.parse(data="\n".join(question.supporting_triples), format="nt")
    facts: list[tuple[str, str, str, str]] = []
    for food_iri in question.food_iris:
        components = list(evidence.objects(URIRef(food_iri), FOOD_COMPONENT_PREDICATE))
        if len(components) != 1:
            raise ValueError(f"Ambiguous comparison evidence for {question.id}.")
        facts.append(_numeric_fact(graph, food_iri, str(components[0])))
    return facts


def _fact_card(graph: Graph, question: BenchmarkQuestion) -> str:
    """Create a readable fact card without exposing RDF or stored wording.

    Args:
        graph: Frozen release used to resolve labels and numeric assertions.
        question: Source item supplying hidden gold and evidence.

    Returns:
        Compact verified fact from which a human can write one natural question.
    """
    foods = _food_names(graph, question)
    answer = question.answer.canonical
    if question.category == QuestionCategory.NUTRIENT_LOOKUP:
        component_iri = question.answer.entity_iris[0]
        component, value, unit, basis = _numeric_fact(
            graph, question.food_iris[0], component_iri
        )
        return (
            f"Food: {foods[0]} | Nutrient: {component} | "
            f"Reported amount: {value} {unit} | Basis: {basis}"
        )
    if question.category == QuestionCategory.NUTRIENT_COMPARISON:
        left, right = _comparison_facts(graph, question)
        if left[0].casefold() != right[0].casefold():
            raise ValueError(f"Comparison components differ for {question.id}.")
        return (
            f"Food A: {foods[0]} | Food B: {foods[1]} | Nutrient: {left[0]} | "
            f"Food A amount: {left[1]} {left[2]} | "
            f"Food B amount: {right[1]} {right[2]} | Basis: {left[3]}"
        )
    values = answer if isinstance(answer, list) else [str(answer)]
    labels = "; ".join(str(value) for value in values)
    if question.category == QuestionCategory.FOOD_COMPOSITION:
        return f"Food: {foods[0]} | Reported nutritional components: {labels}"
    if question.category == QuestionCategory.INGREDIENT_RELATION:
        return f"Food: {foods[0]} | Reported ingredients: {labels}"
    if question.category == QuestionCategory.GEOGRAPHIC_PROVENANCE:
        return f"Food: {foods[0]} | Associated country or countries: {labels}"
    raise ValueError(f"Unsupported category: {question.category}.")


def _known_error_iris(errata_file: Path | None) -> set[str]:
    """Read food and observation IRIs known to be wrong in the immutable release.

    Args:
        errata_file: Optional factual-audit errata CSV.

    Returns:
        IRIs that must not enter the supported benchmark.
    """
    if errata_file is None:
        return set()
    blocked: set[str] = set()
    with errata_file.open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            for field in ("food_iri", "component_iri", "observation_iri"):
                value = (row.get(field) or "").strip()
                if value:
                    blocked.add(value)
    return blocked


def _select_questions(
    questions: Iterable[BenchmarkQuestion],
    per_category: int,
    seed: int,
    blocked_iris: set[str],
) -> list[BenchmarkQuestion]:
    """Select an entity-disjoint, category-balanced test sample.

    Args:
        questions: Frozen source benchmark items.
        per_category: Number of cards required for every supported category.
        seed: Deterministic hash-ranking seed.
        blocked_iris: Known erroneous foods or observations to exclude.

    Returns:
        Selected items ordered by category and deterministic rank.

    Raises:
        ValueError: If a category cannot satisfy the requested disjoint quota.
    """
    population = list(questions)
    selected: list[BenchmarkQuestion] = []
    used_foods: set[str] = set()
    for category in SUPPORTED_CATEGORIES:
        ranked = sorted(
            (
                item
                for item in population
                if item.split == "test"
                and item.category == category
                and not (
                    set(item.food_iris)
                    | set(item.answer.entity_iris)
                )
                & blocked_iris
            ),
            key=lambda item: _sha256_text(f"{seed}:{item.id}"),
        )
        chosen: list[BenchmarkQuestion] = []
        for item in ranked:
            foods = set(item.food_iris)
            if foods & used_foods:
                continue
            chosen.append(item)
            used_foods.update(foods)
            if len(chosen) == per_category:
                break
        if len(chosen) != per_category:
            raise ValueError(
                f"Only {len(chosen)} entity-disjoint {category.value} items are "
                f"available; {per_category} were requested."
            )
        selected.extend(chosen)
    return selected


def _write_packet(path: Path, rows: list[dict[str, str]]) -> None:
    """Write one author packet with stable columns and blank response cells.

    Args:
        path: CSV packet path.
        rows: Visible fact-card rows assigned to one author.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=PACKET_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def _write_author_archive(
    path: Path,
    packet_file: Path,
    guidelines_file: Path,
) -> None:
    """Create a deterministic author archive without the private gold key.

    Args:
        path: ZIP archive path to create.
        packet_file: Author-specific CSV fact cards.
        guidelines_file: Common human-authoring instructions.
    """
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for source in (packet_file, guidelines_file):
            info = zipfile.ZipInfo(source.name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, source.read_bytes())


def prepare_supported_authoring(
    graph: Graph,
    benchmark_file: Path,
    output_dir: Path,
    release: dict[str, object],
    errata_file: Path | None = None,
    per_category: int = 20,
    seed: int = 42,
) -> dict[str, object]:
    """Prepare two balanced fact-card packets and a private gold key.

    Args:
        graph: Parsed immutable TSOTSAGraph release.
        benchmark_file: Frozen graph-derived test benchmark JSONL.
        output_dir: Directory receiving packets, key, guidelines, and manifest.
        release: Verified release integrity metadata.
        errata_file: Optional factual-audit errata CSV to exclude.
        per_category: Total cards selected for each question family; must be even.
        seed: Deterministic selection and assignment seed.

    Returns:
        Preparation counts, checksums, and output paths.

    Raises:
        ValueError: If quotas are invalid or cannot be satisfied.
    """
    if per_category < 2 or per_category % 2:
        raise ValueError("per_category must be an even integer of at least 2.")
    questions = read_benchmark_questions(benchmark_file)
    selected = _select_questions(
        questions,
        per_category=per_category,
        seed=seed,
        blocked_iris=_known_error_iris(errata_file),
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    packet_rows: dict[str, list[dict[str, str]]] = {"author-a": [], "author-b": []}
    key_rows: list[dict[str, object]] = []
    per_author_category: Counter[tuple[str, str]] = Counter()
    for category in SUPPORTED_CATEGORIES:
        category_items = [item for item in selected if item.category == category]
        for index, item in enumerate(category_items):
            author = "author-a" if index % 2 == 0 else "author-b"
            card_id = f"SUP-{len(key_rows) + 1:03d}"
            fact = _fact_card(graph, item)
            packet_rows[author].append(
                {
                    "card_id": card_id,
                    "question_type": category.value,
                    "verified_fact": fact,
                    "question": "",
                    "author_note": "",
                }
            )
            key_rows.append(
                {
                    "card_id": card_id,
                    "author_code": author,
                    "question_type": category.value,
                    "verified_fact": fact,
                    "food_names": _food_names(graph, item),
                    "source_item": item.model_dump(mode="json"),
                }
            )
            per_author_category[(author, category.value)] += 1

    packet_files: dict[str, Path] = {}
    for author, rows in packet_rows.items():
        path = output_dir / f"{author}-fact-cards.csv"
        _write_packet(path, rows)
        packet_files[author] = path
    key_file = output_dir / "private-gold-key.jsonl"
    with key_file.open("w", encoding="utf-8") as stream:
        for row in key_rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    guidelines_file = output_dir / "AUTHORING_GUIDELINES.md"
    guidelines_file.write_text(
        """# Supported QA Authoring Guidelines

Write exactly one natural English question for every fact card.

- Use the food name and requested question type shown on the card.
- Ask for the information represented by the card, but do not copy a stock
  question pattern repeatedly.
- Do not include the answer, numeric value, or country in the question.
- Do not mention TSOTSAGraph, ORKG, RDF, SPARQL, a graph, a dataset, a card,
  or an experiment.
- Keep one information request per question and preserve preparation details
  in food names when they distinguish foods.
- Do not search for additional information or alter the verified fact.
- Fill only the `question` and optional `author_note` columns.

The fact cards are provided only to guarantee that every independently phrased
question has an answer in the frozen evaluation resource. The authors do not
receive the hidden evidence, queries, identifiers, or system predictions.
""",
        encoding="utf-8",
    )
    archive_files: dict[str, Path] = {}
    for author, packet_file in packet_files.items():
        archive_file = output_dir / f"{author}-authoring-package.zip"
        _write_author_archive(archive_file, packet_file, guidelines_file)
        archive_files[author] = archive_file
    manifest = {
        "protocol": "fact-conditioned-independent-human-authoring-v1",
        "release": release,
        "seed": seed,
        "per_category": per_category,
        "question_count": len(key_rows),
        "authors": {
            author: {
                "question_count": len(rows),
                "categories": {
                    category.value: per_author_category[(author, category.value)]
                    for category in SUPPORTED_CATEGORIES
                },
            }
            for author, rows in packet_rows.items()
        },
        "inputs": {
            "benchmark": {
                "path": str(benchmark_file),
                "sha256": sha256_file(benchmark_file),
            },
            "errata": (
                {"path": str(errata_file), "sha256": sha256_file(errata_file)}
                if errata_file
                else None
            ),
        },
        "outputs": {},
    }
    outputs = [
        *packet_files.values(),
        *archive_files.values(),
        key_file,
        guidelines_file,
    ]
    manifest["outputs"] = {
        path.name: {"sha256": sha256_file(path), "size_bytes": path.stat().st_size}
        for path in outputs
    }
    manifest_file = output_dir / "authoring-manifest.json"
    manifest_file.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "output_dir": str(output_dir),
        "question_count": len(key_rows),
        "questions_per_author": {
            author: len(rows) for author, rows in packet_rows.items()
        },
        "categories": {
            category.value: per_category for category in SUPPORTED_CATEGORIES
        },
        "excluded_known_error_iris": len(_known_error_iris(errata_file)),
        "manifest": str(manifest_file),
    }


def _read_key(key_file: Path) -> list[dict[str, object]]:
    """Read the private preparation key.

    Args:
        key_file: JSONL key produced during packet preparation.

    Returns:
        Parsed key rows in frozen order.
    """
    with key_file.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _read_completed_packets(packet_specs: Iterable[tuple[str, Path]]) -> dict[str, str]:
    """Read completed author packets and validate ownership and uniqueness.

    Args:
        packet_specs: Author code and completed CSV path pairs.

    Returns:
        Mapping from card identifier to human-authored question.

    Raises:
        ValueError: If cards are duplicated or questions are missing.
    """
    completed: dict[str, str] = {}
    normalized_questions: set[str] = set()
    for author, path in packet_specs:
        with path.open("r", encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != list(PACKET_COLUMNS):
                raise ValueError(f"Unexpected columns in {path}.")
            for row in reader:
                card_id = row["card_id"].strip()
                question = " ".join(row["question"].split())
                if not card_id or card_id in completed:
                    raise ValueError(f"Duplicate or empty card ID in {path}: {card_id}.")
                if not question:
                    raise ValueError(f"Missing question for {card_id} in {path}.")
                lowered = question.casefold()
                if lowered in normalized_questions:
                    raise ValueError(f"Duplicate question wording for {card_id}.")
                if any(
                    forbidden in lowered
                    for forbidden in ("tsotsagraph", "orkg", "sparql", "rdf", "fact card")
                ):
                    raise ValueError(f"System-specific wording in {card_id}: {question}")
                normalized_questions.add(lowered)
                completed[card_id] = question
    return completed


def _validate_authored_question(row: dict[str, object], question: str) -> None:
    """Reject obvious answer leakage and missing required food names.

    Args:
        row: Private key row containing the visible fact and hidden source item.
        question: Completed human-authored question.

    Raises:
        ValueError: If an exact food name is absent or an explicit answer value
            appears in the question.
    """
    card_id = str(row["card_id"])
    normalized = _normalize_text(question)
    for food_name in row.get("food_names", []):
        food = _normalize_text(str(food_name))
        if food and food not in normalized:
            raise ValueError(f"{card_id} does not contain exact food name: {food_name}.")
    source = BenchmarkQuestion.model_validate(row["source_item"])
    if source.category == QuestionCategory.NUTRIENT_LOOKUP:
        value = str(source.answer.canonical)
        if re.search(rf"(?<![\d.]){re.escape(value)}(?![\d.])", question):
            raise ValueError(f"{card_id} includes its numeric answer: {value}.")
    elif source.category == QuestionCategory.NUTRIENT_COMPARISON:
        amounts = re.findall(
            r"Food [AB] amount:\s*([-+]?\d+(?:\.\d+)?)",
            str(row["verified_fact"]),
        )
        for value in amounts:
            if re.search(rf"(?<![\d.]){re.escape(value)}(?![\d.])", question):
                raise ValueError(f"{card_id} includes a comparison value: {value}.")
    elif source.category == QuestionCategory.GEOGRAPHIC_PROVENANCE:
        answers = source.answer.canonical
        values = answers if isinstance(answers, list) else [answers]
        for value in values:
            answer = _normalize_text(str(value))
            if answer and answer in normalized:
                raise ValueError(f"{card_id} includes its geographic answer: {value}.")


def finalize_supported_authoring(
    key_file: Path,
    packet_specs: Iterable[tuple[str, Path]],
    output_file: Path,
    manifest_file: Path,
    release: dict[str, object],
) -> dict[str, object]:
    """Merge completed human questions with the hidden executable gold.

    Args:
        key_file: Private JSONL key from packet preparation.
        packet_specs: Author code and completed packet pairs.
        output_file: Final supported benchmark JSONL path.
        manifest_file: Final benchmark manifest path.
        release: Verified release integrity metadata.

    Returns:
        Final benchmark counts, checksums, and output paths.

    Raises:
        ValueError: If packet ownership, coverage, or wording validation fails.
    """
    specs = tuple(packet_specs)
    completed = _read_completed_packets(specs)
    key_rows = _read_key(key_file)
    expected = {str(row["card_id"]) for row in key_rows}
    if set(completed) != expected:
        missing = sorted(expected - set(completed))
        extra = sorted(set(completed) - expected)
        raise ValueError(f"Packet coverage mismatch; missing={missing}, extra={extra}.")
    author_by_card = {str(row["card_id"]): str(row["author_code"]) for row in key_rows}
    for author, path in specs:
        with path.open("r", encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                if author_by_card.get(row["card_id"].strip()) != author:
                    raise ValueError(f"{row['card_id']} is not assigned to {author}.")
    for row in key_rows:
        card_id = str(row["card_id"])
        _validate_authored_question(row, completed[card_id])

    output_file.parent.mkdir(parents=True, exist_ok=True)
    final_items: list[BenchmarkQuestion] = []
    with output_file.open("w", encoding="utf-8") as stream:
        for row in key_rows:
            card_id = str(row["card_id"])
            source = BenchmarkQuestion.model_validate(row["source_item"])
            question = completed[card_id]
            item = source.model_copy(
                update={
                    "id": f"supported.{_sha256_text(f'{card_id}:{question}')[:16]}",
                    "question": question,
                    "origin": "expert-authored",
                    "split": "test",
                }
            )
            final_items.append(item)
            stream.write(item.model_dump_json() + "\n")
    packet_metadata = {
        author: {
            "path": str(path),
            "sha256": sha256_file(path),
        }
        for author, path in specs
    }
    category_counts = Counter(item.category.value for item in final_items)
    manifest = {
        "protocol": "fact-conditioned-independent-human-authoring-v1",
        "release": release,
        "private_key": {"path": str(key_file), "sha256": sha256_file(key_file)},
        "completed_packets": packet_metadata,
        "benchmark": {
            "path": str(output_file),
            "sha256": sha256_file(output_file),
            "question_count": len(final_items),
            "category_counts": dict(sorted(category_counts.items())),
        },
    }
    manifest_file.parent.mkdir(parents=True, exist_ok=True)
    manifest_file.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "output_file": str(output_file),
        "manifest_file": str(manifest_file),
        "question_count": len(final_items),
        "category_counts": dict(sorted(category_counts.items())),
        "sha256": sha256_file(output_file),
    }


def verify_supported_protocol(
    protocol_file: Path,
    release: dict[str, object],
) -> dict[str, object]:
    """Verify every frozen input and implementation file in a QA protocol.

    Args:
        protocol_file: Preregistered supported-QA protocol JSON.
        release: Integrity metadata for the currently configured graph release.

    Returns:
        Verification status and counts for all frozen files.

    Raises:
        ValueError: If release metadata, a file checksum, or author-package
            isolation differs from the preregistered protocol.
    """
    protocol = json.loads(protocol_file.read_text(encoding="utf-8"))
    expected_release = protocol["release"]
    if expected_release["version"] != release.get("release_version"):
        raise ValueError("Supported-QA protocol release version mismatch.")
    if expected_release["graph_sha256"] != release.get("sha256"):
        raise ValueError("Supported-QA protocol graph checksum mismatch.")
    base = protocol_file.parents[1]
    verified: list[str] = []
    for entry in protocol["frozen_files"]:
        path = base / entry["path"]
        if not path.is_file():
            raise ValueError(f"Frozen protocol file is missing: {path}.")
        actual = sha256_file(path)
        if actual != entry["sha256"]:
            raise ValueError(
                f"Frozen protocol checksum mismatch for {path}: "
                f"expected {entry['sha256']}, found {actual}."
            )
        verified.append(str(path))
    for package in protocol["authoring"]["packages"]:
        path = base / package["path"]
        with zipfile.ZipFile(path) as archive:
            names = set(archive.namelist())
        if "private-gold-key.jsonl" in names or len(names) != 2:
            raise ValueError(f"Author package isolation failed for {path}.")
    return {
        "protocol": protocol["protocol"],
        "status": "verified",
        "release_version": expected_release["version"],
        "verified_file_count": len(verified),
        "verified_files": verified,
    }
