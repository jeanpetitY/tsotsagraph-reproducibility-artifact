"""Evaluate contextual and equal-call no-RDF NCIt predictions side by side."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of a file.

    Args:
        path: File whose bytes should be hashed.

    Returns:
        Lowercase hexadecimal SHA-256 digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_gold(path: Path) -> tuple[dict[str, set[str]], set[tuple[str, str]]]:
    """Load accepted targets and all explicitly judged source-target pairs.

    Args:
        path: Extended gold CSV with ``subject_iri``, ``target_iri``, and
            ``status`` columns.

    Returns:
        Accepted targets by source and all explicitly judged pairs.
    """
    accepted: dict[str, set[str]] = {}
    judged: set[tuple[str, str]] = set()
    with path.open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            pair = (row["subject_iri"], row["target_iri"])
            judged.add(pair)
            if row["status"] == "accepted":
                accepted.setdefault(pair[0], set()).add(pair[1])
    return accepted, judged


def load_predictions(path: Path) -> dict[str, dict[str, Any]]:
    """Load one final decision per source from a ranked JSONL file.

    Args:
        path: Rescored ranking containing ``context_decision`` values.

    Returns:
        Accepted top-one row by source, or an empty record after abstention.
    """
    predictions: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            source = row["subject_iri"]
            predictions.setdefault(source, {})
            if row.get("context_decision") == "accepted":
                predictions[source] = row
    return predictions


def exact_mcnemar(corrections: int, regressions: int) -> float:
    """Compute a two-sided exact McNemar binomial p-value.

    Args:
        corrections: Sources fixed by context relative to the control.
        regressions: Sources broken by context relative to the control.

    Returns:
        Exact two-sided p-value, capped at one.
    """
    discordant = corrections + regressions
    if discordant == 0:
        return 1.0
    tail = sum(
        math.comb(discordant, index)
        for index in range(min(corrections, regressions) + 1)
    )
    return min(1.0, 2.0 * tail / (2**discordant))


def bootstrap_delta(
    outcomes: list[tuple[int, int]], samples: int, seed: int
) -> list[float]:
    """Estimate a source-level percentile interval for accuracy delta.

    Args:
        outcomes: Context and no-RDF correctness indicators per source.
        samples: Number of bootstrap replicates.
        seed: Deterministic random seed.

    Returns:
        Lower and upper 95 percent percentile bounds.
    """
    generator = random.Random(seed)
    deltas: list[float] = []
    for _ in range(samples):
        replicate = [outcomes[generator.randrange(len(outcomes))] for _ in outcomes]
        deltas.append(
            sum(context - control for context, control in replicate) / len(replicate)
        )
    deltas.sort()
    lower = deltas[int(0.025 * samples)]
    upper = deltas[min(samples - 1, int(0.975 * samples) - 1)]
    return [lower, upper]


def evaluate(
    context_path: Path,
    control_path: Path,
    gold_path: Path,
    samples: int,
    seed: int,
) -> dict[str, Any]:
    """Compare context and no-RDF predictions on shared positive sources.

    Args:
        context_path: Contextual Qwen rescored ranking.
        control_path: Equal-call Qwen ranking with RDF facets removed.
        gold_path: Extended adjudicated gold CSV.
        samples: Number of source bootstrap replicates.
        seed: Deterministic bootstrap seed.

    Returns:
        Input checksums, unjudged-output audit, paired transitions, and tests.
    """
    accepted, judged = load_gold(gold_path)
    context = load_predictions(context_path)
    control = load_predictions(control_path)
    shared_sources = sorted(set(context) & set(control))
    positive_sources = [source for source in shared_sources if source in accepted]

    unjudged = []
    for source, row in control.items():
        if row and (source, row["target_iri"]) not in judged:
            unjudged.append(
                {
                    "subject_iri": source,
                    "subject_label": row["subject_label"],
                    "target_iri": row["target_iri"],
                    "target_label": row["target_label"],
                    "evaluation_policy": "counted_as_incorrect",
                }
            )

    outcomes = [
        (
            int(bool(context[source]) and context[source]["target_iri"] in accepted[source]),
            int(bool(control[source]) and control[source]["target_iri"] in accepted[source]),
        )
        for source in positive_sources
    ]
    corrections = sum(context_ok and not control_ok for context_ok, control_ok in outcomes)
    regressions = sum(control_ok and not context_ok for context_ok, control_ok in outcomes)
    delta = sum(context_ok - control_ok for context_ok, control_ok in outcomes) / len(outcomes)

    return {
        "schema_version": 1,
        "protocol": "complete-vocabulary-equal-second-call-no-rdf-v1",
        "inputs": {
            "context": {"path": str(context_path), "sha256": sha256(context_path)},
            "control": {"path": str(control_path), "sha256": sha256(control_path)},
            "gold": {"path": str(gold_path), "sha256": sha256(gold_path)},
        },
        "shared_source_count": len(shared_sources),
        "gold_positive_source_count": len(positive_sources),
        "unjudged_control_prediction_count": len(unjudged),
        "unjudged_control_predictions": unjudged,
        "unjudged_policy": "Previously unjudged predictions are conservatively counted as incorrect.",
        "paired_on_gold_positive_sources": {
            "context_correct": sum(context_ok for context_ok, _ in outcomes),
            "control_correct": sum(control_ok for _, control_ok in outcomes),
            "context_corrections": corrections,
            "context_regressions": regressions,
            "accuracy_delta": delta,
            "accuracy_delta_bootstrap_ci_95": bootstrap_delta(outcomes, samples, seed),
            "mcnemar_exact_two_sided_p": exact_mcnemar(corrections, regressions),
        },
        "bootstrap": {"unit": "source", "samples": samples, "seed": seed},
    }


def main() -> None:
    """Parse command-line arguments and write the paired-control report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.bootstrap_samples < 1:
        parser.error("--bootstrap-samples must be positive")
    report = evaluate(
        args.context,
        args.control,
        args.gold,
        args.bootstrap_samples,
        args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
