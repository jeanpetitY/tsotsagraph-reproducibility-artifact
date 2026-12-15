"""Run and evaluate the pinned official LogMap matcher on a proxy task."""

from __future__ import annotations

import argparse
import csv
import json
import os
import resource
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path

from fetch_logmap import LOGMAP_RELEASE, LOGMAP_SHA256, LOGMAP_URL, LOGMAP_VERSION
from run_ontoaligner import _evaluate, _file_record, _load_entity_map


def main() -> None:
    """Run LogMap without gold input and persist auditable original-IRI results."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--logmap-home", default="tools/logmap-4.0")
    parser.add_argument("--java", default="java")
    parser.add_argument("--max-memory", default="25G")
    args = parser.parse_args()

    task_dir = Path(args.task_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    logmap_home = Path(args.logmap_home).resolve()
    jar_file = logmap_home / "logmap-matcher-4.0.jar"
    parameters_file = logmap_home / "parameters.txt"
    if not jar_file.is_file() or not parameters_file.is_file():
        parser.error(
            "LogMap is missing. Run `uv run python fetch_logmap.py` first or "
            "provide --logmap-home."
        )

    native_dir = output_dir / "native"
    native_dir.mkdir(parents=True, exist_ok=True)
    command = [
        args.java,
        "-Xms500M",
        f"-Xmx{args.max_memory}",
        "-DentityExpansionLimit=10000000",
        "--add-opens=java.base/java.lang=ALL-UNNAMED",
        "-jar",
        str(jar_file),
        "MATCHER",
        (task_dir / "source-proxy.owl").as_uri(),
        (task_dir / "target-proxy.owl").as_uri(),
        str(native_dir) + os.sep,
        "false",
    ]
    print("Running LogMap 4.0 on the frozen class proxy", flush=True)
    started = time.perf_counter()
    completed = subprocess.run(
        command,
        cwd=logmap_home,
        check=False,
        capture_output=True,
        text=True,
    )
    elapsed = time.perf_counter() - started
    log_file = output_dir / "logmap.log"
    log_file.write_text(
        completed.stdout + "\n--- STDERR ---\n" + completed.stderr,
        encoding="utf-8",
    )
    if completed.returncode:
        raise RuntimeError(
            f"LogMap failed with exit code {completed.returncode}. See {log_file}."
        )

    alignment_file = native_dir / "logmap2_mappings.rdf"
    if not alignment_file.is_file():
        raise RuntimeError(f"LogMap produced no alignment at {alignment_file}.")
    predictions = _read_alignment(
        alignment_file,
        _load_entity_map(task_dir / "entity-map.csv"),
    )
    prediction_file = output_dir / "predictions.jsonl"
    prediction_file.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in predictions),
        encoding="utf-8",
    )
    metrics = _evaluate(
        predictions,
        task_dir / "reference.tsv",
        task_dir / "entity-map.csv",
    )
    metrics.update(
        _native_alignment_metrics(
            predictions,
            task_dir / "reference.tsv",
            task_dir / "entity-map.csv",
        )
    )
    report = {
        "schema_version": 1,
        "system": "LogMap",
        "system_version": LOGMAP_VERSION,
        "release": LOGMAP_RELEASE,
        "official_release_url": LOGMAP_URL,
        "official_archive_sha256": LOGMAP_SHA256,
        "java": args.java,
        "max_memory": args.max_memory,
        "gold_used_during_generation": False,
        "metrics": metrics,
        "runtime_seconds": elapsed,
        "peak_child_rss_mib": (
            resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024
        ),
        "inputs": {
            name: _file_record(task_dir / name)
            for name in (
                "manifest.json",
                "source-proxy.owl",
                "target-proxy.owl",
                "reference.tsv",
                "entity-map.csv",
            )
        },
        "software": {
            "jar": _file_record(jar_file),
            "parameters": _file_record(parameters_file),
        },
        "native_alignment": _file_record(alignment_file),
        "predictions": _file_record(prediction_file),
        "log": _file_record(log_file),
    }
    report_file = output_dir / "evaluation.json"
    report_file.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({**report, "report": str(report_file)}, indent=2))


def _read_alignment(
    path: Path,
    entity_map: dict[str, str],
) -> list[dict[str, object]]:
    """Parse an OAEI RDF alignment and map proxy IRIs to original IRIs.

    Args:
        path: LogMap RDF alignment in the OAEI Alignment format.
        entity_map: Original IRIs keyed by proxy IRIs.

    Returns:
        Deterministically sorted predictions ranked by confidence per source.
    """
    pairs: dict[tuple[str, str], float] = {}
    root = ET.parse(path).getroot()
    for cell in (element for element in root.iter() if _local(element.tag) == "Cell"):
        entity1 = _child(cell, "entity1")
        entity2 = _child(cell, "entity2")
        measure = _child(cell, "measure")
        relation = _child(cell, "relation")
        if entity1 is None or entity2 is None:
            continue
        left = _resource(entity1)
        right = _resource(entity2)
        if left not in entity_map or right not in entity_map:
            continue
        relation_value = (relation.text or "=").strip() if relation is not None else "="
        if relation_value != "=":
            continue
        score = float(measure.text) if measure is not None and measure.text else 1.0
        pair = (entity_map[left], entity_map[right])
        pairs[pair] = max(pairs.get(pair, float("-inf")), score)

    grouped: dict[str, list[tuple[str, float]]] = {}
    for (source, target), score in pairs.items():
        grouped.setdefault(source, []).append((target, score))
    predictions: list[dict[str, object]] = []
    for source, candidates in grouped.items():
        ordered = sorted(candidates, key=lambda item: (-item[1], item[0]))
        for rank, (target, score) in enumerate(ordered, start=1):
            predictions.append({
                "source_iri": source,
                "target_iri": target,
                "score": score,
                "rank": rank,
                "decision": "accepted" if rank == 1 else "candidate",
            })
    predictions.sort(
        key=lambda row: (str(row["source_iri"]), int(row["rank"]), str(row["target_iri"]))
    )
    return predictions


def _native_alignment_metrics(
    predictions: list[dict[str, object]],
    reference_file: Path,
    entity_map_file: Path,
) -> dict[str, object]:
    """Evaluate every equivalence mapping emitted by LogMap.

    Args:
        predictions: All LogMap equivalence mappings on original IRIs.
        reference_file: Accepted proxy reference TSV used only for evaluation.
        entity_map_file: Reversible proxy entity map.

    Returns:
        Standard alignment precision, recall, and F1 without top-one filtering.
    """
    entity_map = _load_entity_map(entity_map_file)
    with reference_file.open(encoding="utf-8") as stream:
        gold = {
            (entity_map[row["source_proxy_iri"]], entity_map[row["target_proxy_iri"]])
            for row in csv.DictReader(stream, delimiter="\t")
        }
    predicted = {
        (str(row["source_iri"]), str(row["target_iri"])) for row in predictions
    }
    true_positive = len(predicted & gold)
    precision = true_positive / len(predicted) if predicted else 0.0
    recall = true_positive / len(gold) if gold else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )
    return {
        "native_alignment_predicted_count": len(predicted),
        "native_alignment_true_positive_count": true_positive,
        "native_alignment_precision": precision,
        "native_alignment_recall": recall,
        "native_alignment_f1": f1,
    }


def _child(element: ET.Element, local_name: str) -> ET.Element | None:
    """Return the first direct child with the requested XML local name."""
    return next(
        (child for child in element if _local(child.tag) == local_name),
        None,
    )


def _local(tag: str) -> str:
    """Return an XML element local name without its namespace."""
    return tag.rsplit("}", 1)[-1]


def _resource(element: ET.Element) -> str:
    """Return an RDF resource attribute independently of its namespace prefix."""
    return next(
        value for key, value in element.attrib.items() if _local(key) == "resource"
    )


if __name__ == "__main__":
    main()
