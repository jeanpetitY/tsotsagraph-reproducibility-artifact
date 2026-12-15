"""Deterministic robustness and abstention challenges for grounded QA."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from rdflib import Graph, URIRef

from assistant.benchmark.generator import food_display_label
from assistant.benchmark.integrity import sha256_file
from assistant.models.schemas import (
    AbstentionCase,
    BenchmarkQuestion,
    RobustnessCase,
)


PERTURBATION_TYPES = (
    "entity_typo",
    "missing_space",
    "case_noise",
    "grammatical_noise",
)

ABSTENTION_TEMPLATES = (
    (
        "What is the current retail price of {food}?",
        "The graph contains no retail-price assertion for this food.",
    ),
    (
        "How long can {food} be stored safely after cooking?",
        "The graph contains no storage-duration or food-safety assertion.",
    ),
    (
        "Is {food} safe for someone with a peanut allergy?",
        "The graph contains no clinical allergy-safety assessment.",
    ),
    (
        "What is the recommended daily serving size of {food}?",
        "The graph contains measurements but no dietary serving recommendation.",
    ),
    (
        "Which supermarket currently sells {food}?",
        "The graph contains no retailer or live availability assertion.",
    ),
)


def _stable_digest(*parts: object) -> str:
    """Return a short deterministic digest for challenge identifiers.

    Args:
        *parts: Ordered semantic values defining a challenge.

    Returns:
        First sixteen hexadecimal characters of a SHA-256 digest.
    """
    payload = "\x1f".join(str(part) for part in parts)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _rank(question: BenchmarkQuestion, seed: int) -> str:
    """Return a deterministic sampling rank for one benchmark question.

    Args:
        question: Candidate source question.
        seed: Reproducibility seed.

    Returns:
        SHA-256 hexadecimal rank.
    """
    return hashlib.sha256(f"{seed}:{question.id}".encode("utf-8")).hexdigest()


def _stratified_sources(
    questions: list[BenchmarkQuestion],
    count: int,
    seed: int,
) -> list[BenchmarkQuestion]:
    """Select a category-balanced set of held-out source questions.

    Args:
        questions: Complete benchmark records.
        count: Maximum robustness cases to select.
        seed: Reproducibility seed.

    Returns:
        Deterministically ranked test questions balanced by category.
    """
    test_questions = [question for question in questions if question.split == "test"]
    by_category: dict[str, list[BenchmarkQuestion]] = defaultdict(list)
    for question in test_questions:
        by_category[question.category.value].append(question)
    categories = sorted(by_category)
    if not categories or count < 1:
        return []
    base, remainder = divmod(count, len(categories))
    selected: list[BenchmarkQuestion] = []
    focus_iri = "http://orkg.org/orkg/resource/R715068"
    for index, category in enumerate(categories):
        limit = base + (index < remainder)
        ranked = sorted(
            by_category[category],
            key=lambda question: (
                focus_iri not in question.food_iris,
                _rank(question, seed),
            ),
        )
        selected.extend(ranked[:limit])
    return sorted(selected, key=lambda question: question.id)


def _food_labels(graph: Graph, question: BenchmarkQuestion) -> list[str]:
    """Resolve food labels that visibly occur in a benchmark question.

    Args:
        graph: Frozen graph release.
        question: Source benchmark question.

    Returns:
        Display labels present verbatim in the question text.
    """
    labels = [food_display_label(graph, URIRef(iri)) for iri in question.food_iris]
    return [label for label in labels if label and label in question.question]


def _entity_typo(label: str) -> str:
    """Delete one internal character from the longest entity token.

    Args:
        label: Food label to perturb.

    Returns:
        Label containing one deterministic typographical deletion.
    """
    words = list(re.finditer(r"[A-Za-zÀ-ÿ]{4,}", label))
    if not words:
        return label
    match = max(words, key=lambda item: (len(item.group()), -item.start()))
    token = match.group()
    position = 1 if len(set(token.casefold())) < len(token) else len(token) // 2
    noisy = f"{token[:position]}{token[position + 1:]}"
    return f"{label[:match.start()]}{noisy}{label[match.end():]}"


def _remove_space(label: str) -> str:
    """Remove one internal space from a multi-token entity label.

    Args:
        label: Food label to perturb.

    Returns:
        Label with one missing word boundary, or the original label.
    """
    positions = [index for index, character in enumerate(label) if character == " "]
    if not positions:
        return label
    position = positions[len(positions) // 2]
    return f"{label[:position]}{label[position + 1:]}"


def _grammatical_noise(question: str) -> str:
    """Introduce one controlled grammatical omission without changing intent.

    Args:
        question: Clean natural-language question.

    Returns:
        Question with one missing auxiliary or agreement marker.
    """
    replacements = (
        ("In which country is ", "In which country "),
        ("What is the reported ", "What the reported "),
        (" is reported in ", " reported in "),
        (" does ", " "),
        (" are reported for ", " reported for "),
        (" are listed for ", " listed for "),
        ("Which food contains more ", "Which food contain more "),
    )
    for source, replacement in replacements:
        if source in question:
            return question.replace(source, replacement, 1)
    return question.replace("?", " ?", 1)


def _perturb_question(
    graph: Graph,
    source: BenchmarkQuestion,
    perturbation_type: str,
) -> tuple[str, str]:
    """Apply one controlled perturbation to a source question.

    Args:
        graph: Frozen graph release used to recover food labels.
        source: Clean held-out benchmark question.
        perturbation_type: Requested perturbation family.

    Returns:
        Perturbed question and the effective perturbation family.
    """
    labels = _food_labels(graph, source)
    if perturbation_type == "grammatical_noise" or not labels:
        return _grammatical_noise(source.question), "grammatical_noise"
    label = max(labels, key=len)
    if perturbation_type == "entity_typo":
        noisy_label = _entity_typo(label)
    elif perturbation_type == "missing_space":
        noisy_label = _remove_space(label)
        if noisy_label == label:
            noisy_label = _entity_typo(label)
            perturbation_type = "entity_typo"
    else:
        noisy_label = label.upper()
        if noisy_label == label:
            noisy_label = label.lower()
    noisy_question = source.question.replace(label, noisy_label, 1)
    if noisy_question == source.question:
        return _grammatical_noise(source.question), "grammatical_noise"
    return noisy_question, perturbation_type


def generate_robustness_cases(
    graph: Graph,
    questions: list[BenchmarkQuestion],
    count: int = 100,
    seed: int = 42,
) -> list[RobustnessCase]:
    """Derive paired noisy questions from the held-out clean benchmark.

    Args:
        graph: Frozen graph release used for entity labels.
        questions: Complete clean benchmark.
        count: Maximum number of noisy pairs.
        seed: Reproducibility seed.

    Returns:
        Robustness cases retaining the clean gold answer and SPARQL oracle.
    """
    sources = _stratified_sources(questions, count, seed)
    cases: list[RobustnessCase] = []
    for index, source in enumerate(sources):
        perturbation = PERTURBATION_TYPES[index % len(PERTURBATION_TYPES)]
        if "http://orkg.org/orkg/resource/R715068" in source.food_iris:
            perturbation = "entity_typo"
        noisy_question, effective_type = _perturb_question(
            graph, source, perturbation
        )
        cases.append(
            RobustnessCase(
                id=f"robustness.{_stable_digest(source.id, effective_type, noisy_question)}",
                source_question_id=source.id,
                clean_question=source.question,
                question=noisy_question,
                perturbation_type=effective_type,
                category=source.category,
                answer=source.answer,
                sparql=source.sparql,
                supporting_triples=source.supporting_triples,
                source_iris=source.source_iris,
                food_iris=source.food_iris,
            )
        )
    return cases


def generate_abstention_cases(
    graph: Graph,
    questions: list[BenchmarkQuestion],
    count: int = 50,
    seed: int = 42,
) -> list[AbstentionCase]:
    """Generate natural questions requiring evidence-aware abstention.

    Args:
        graph: Frozen graph release used for food labels.
        questions: Complete clean benchmark.
        count: Maximum abstention cases.
        seed: Reproducibility seed.

    Returns:
        Cases asking for relation types intentionally absent from TSOTSAGraph.
    """
    ranked = sorted(
        (question for question in questions if question.split == "test"),
        key=lambda question: _rank(question, seed + 1),
    )
    selected: list[BenchmarkQuestion] = []
    seen_foods: set[str] = set()
    for question in ranked:
        food_iri = question.food_iris[0]
        if food_iri in seen_foods:
            continue
        seen_foods.add(food_iri)
        selected.append(question)
        if len(selected) == count:
            break
    cases: list[AbstentionCase] = []
    for index, source in enumerate(selected):
        food_iri = source.food_iris[0]
        food_label = food_display_label(graph, URIRef(food_iri))
        template, reason = ABSTENTION_TEMPLATES[index % len(ABSTENTION_TEMPLATES)]
        question = template.format(food=food_label)
        cases.append(
            AbstentionCase(
                id=f"abstention.{_stable_digest(food_iri, question)}",
                question=question,
                reason=reason,
                food_iris=[food_iri],
                source_iris=source.source_iris,
            )
        )
    return cases


def write_challenge_jsonl(records: list[object], output_file: Path) -> None:
    """Serialize Pydantic challenge records as deterministic JSONL.

    Args:
        records: Robustness or abstention model instances.
        output_file: Destination JSONL path.
    """
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(record.model_dump_json(exclude_none=True))
            stream.write("\n")


def read_robustness_cases(input_file: Path) -> list[RobustnessCase]:
    """Read and schema-validate paired robustness cases.

    Args:
        input_file: JSONL file produced by challenge generation.

    Returns:
        Robustness cases in their deterministic file order.
    """
    cases: list[RobustnessCase] = []
    with input_file.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                cases.append(RobustnessCase.model_validate_json(line))
            except Exception as error:
                raise ValueError(
                    f"Invalid robustness record at {input_file}:{line_number}: {error}"
                ) from error
    return cases


def read_abstention_cases(input_file: Path) -> list[AbstentionCase]:
    """Read and schema-validate grounded-abstention cases.

    Args:
        input_file: JSONL file produced by challenge generation.

    Returns:
        Abstention cases in their deterministic file order.
    """
    cases: list[AbstentionCase] = []
    with input_file.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                cases.append(AbstentionCase.model_validate_json(line))
            except Exception as error:
                raise ValueError(
                    f"Invalid abstention record at {input_file}:{line_number}: {error}"
                ) from error
    return cases


def validate_challenge_cases(
    questions: list[BenchmarkQuestion],
    robustness_cases: list[RobustnessCase],
    abstention_cases: list[AbstentionCase],
) -> dict[str, Any]:
    """Validate pairing, oracle preservation, and challenge isolation.

    Args:
        questions: Clean benchmark questions used as source records.
        robustness_cases: Generated paired noisy questions.
        abstention_cases: Generated unsupported-relation questions.

    Returns:
        Validation report with issue details and aggregate counts.
    """
    issues: list[str] = []
    source_by_id = {question.id: question for question in questions}
    source_ids: set[str] = set()
    for case in robustness_cases:
        source = source_by_id.get(case.source_question_id)
        if source is None:
            issues.append(f"unknown_source_question:{case.id}")
            continue
        if source.split != "test" or case.split != "test":
            issues.append(f"non_test_robustness_case:{case.id}")
        if case.source_question_id in source_ids:
            issues.append(f"duplicate_source_question:{case.source_question_id}")
        source_ids.add(case.source_question_id)
        if case.question == case.clean_question:
            issues.append(f"unchanged_robustness_question:{case.id}")
        if case.clean_question != source.question:
            issues.append(f"clean_question_mismatch:{case.id}")
        if case.answer != source.answer:
            issues.append(f"gold_answer_mismatch:{case.id}")
        if case.sparql != source.sparql:
            issues.append(f"sparql_oracle_mismatch:{case.id}")
        if case.supporting_triples != source.supporting_triples:
            issues.append(f"evidence_mismatch:{case.id}")
        if case.source_iris != source.source_iris:
            issues.append(f"provenance_mismatch:{case.id}")
        if case.food_iris != source.food_iris:
            issues.append(f"food_iri_mismatch:{case.id}")

    abstention_foods = [case.food_iris[0] for case in abstention_cases]
    if len(abstention_foods) != len(set(abstention_foods)):
        issues.append("duplicate_abstention_food")
    if any(case.expected_behavior != "abstain" for case in abstention_cases):
        issues.append("invalid_abstention_behavior")
    return {
        "valid": not issues,
        "issue_count": len(issues),
        "issues": issues,
        "robustness_case_count": len(robustness_cases),
        "abstention_case_count": len(abstention_cases),
    }


def write_challenge_manifest(
    input_file: Path,
    robustness_file: Path,
    abstention_file: Path,
    robustness_cases: list[RobustnessCase],
    abstention_cases: list[AbstentionCase],
    seed: int,
    output_file: Path,
    release_metadata: dict[str, object] | None = None,
    validation_report: dict[str, Any] | None = None,
) -> dict[str, object]:
    """Write checksums, counts, and perturbation provenance for challenges.

    Args:
        input_file: Clean benchmark source file.
        robustness_file: Generated paired-noise file.
        abstention_file: Generated unsupported-relation file.
        robustness_cases: Generated answerable noisy cases.
        abstention_cases: Generated expected-abstention cases.
        seed: Reproducibility seed.
        output_file: Destination manifest path.
        release_metadata: Verified frozen-release identity, when available.
        validation_report: Automatic challenge validation results.

    Returns:
        Manifest payload written to disk.
    """
    manifest: dict[str, object] = {
        "release": release_metadata,
        "seed": seed,
        "source_benchmark": {
            "file": input_file.name,
            "sha256": sha256_file(input_file),
        },
        "robustness": {
            "file": robustness_file.name,
            "sha256": sha256_file(robustness_file),
            "case_count": len(robustness_cases),
            "perturbation_counts": dict(
                Counter(case.perturbation_type for case in robustness_cases)
            ),
            "category_counts": dict(
                Counter(case.category.value for case in robustness_cases)
            ),
        },
        "abstention": {
            "file": abstention_file.name,
            "sha256": sha256_file(abstention_file),
            "case_count": len(abstention_cases),
            "challenge_type": "unsupported_relation",
        },
        "validation": validation_report,
    }
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(
        f"{json.dumps(manifest, indent=2, ensure_ascii=False)}\n",
        encoding="utf-8",
    )
    return manifest
