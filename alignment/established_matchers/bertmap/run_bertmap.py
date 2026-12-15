"""Run and evaluate DeepOnto's official BERTMap family on a proxy task."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch


PARENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PARENT))
from run_ontoaligner import _evaluate, _file_record, _load_entity_map  # noqa: E402
from run_logmap import _native_alignment_metrics  # noqa: E402


def main() -> None:
    """Run BERTMap or BERTMapLt without gold input and evaluate its raw ranking."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--method", choices=("bertmaplt", "bertmap"), default="bertmaplt")
    parser.add_argument("--model", default="emilyalsentzer/Bio_ClinicalBERT")
    parser.add_argument("--jvm-memory", default="25g")
    parser.add_argument("--raw-candidates", type=int, default=200)
    parser.add_argument("--best-predictions", type=int, default=10)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--training-batch-size", type=int, default=32)
    parser.add_argument("--prediction-batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    task_dir = Path(args.task_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    native_root = output_dir / "native"
    output_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(output_dir / "cache" / "huggingface"))
    _seed_everything(args.seed)

    import deeponto

    deeponto.init_jvm(args.jvm_memory)
    from deeponto.align.bertmap import BERTMapPipeline, DEFAULT_CONFIG_FILE
    from deeponto.onto import Ontology

    config = BERTMapPipeline.load_bertmap_config(DEFAULT_CONFIG_FILE)
    config.model = args.method
    config.output_path = str(native_root)
    config.annotation_property_iris = [
        "http://www.w3.org/2000/01/rdf-schema#label",
        "http://www.w3.org/2004/02/skos/core#altLabel",
    ]
    config.known_mappings = None
    config.auxiliary_ontos = []
    config.bert.pretrained_path = args.model
    config.bert.num_epochs_for_training = args.epochs
    config.bert.batch_size_for_training = args.training_batch_size
    config.bert.batch_size_for_prediction = args.prediction_batch_size
    config.global_matching.num_raw_candidates = args.raw_candidates
    config.global_matching.num_best_predictions = args.best_predictions
    config.global_matching.for_oaei = False

    started = time.perf_counter()
    source_ontology = Ontology(str(task_dir / "source-proxy.owl"))
    target_ontology = Ontology(str(task_dir / "target-proxy.owl"))
    BERTMapPipeline(source_ontology, target_ontology, config)
    elapsed = time.perf_counter() - started

    raw_file = native_root / args.method / "match" / "raw_mappings.tsv"
    if not raw_file.is_file():
        raise RuntimeError(f"BERTMap produced no raw mappings at {raw_file}.")
    predictions = _read_predictions(
        raw_file,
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
        "system": "BERTMapLt" if args.method == "bertmaplt" else "BERTMap",
        "system_version": "DeepOnto 0.9.3",
        "deeponto_commit": "3f340e4220f1171dce8fe91d50aa860fbd2cdb16",
        "method": args.method,
        "model": args.model,
        "seed": args.seed,
        "jvm_memory": args.jvm_memory,
        "raw_candidates": args.raw_candidates,
        "best_predictions": args.best_predictions,
        "epochs": args.epochs if args.method == "bertmap" else None,
        "training_batch_size": (
            args.training_batch_size if args.method == "bertmap" else None
        ),
        "prediction_batch_size": args.prediction_batch_size,
        "annotation_properties": list(config.annotation_property_iris),
        "known_mappings": None,
        "auxiliary_ontologies": [],
        "gold_used_during_generation": False,
        "metrics": metrics,
        "runtime_seconds": elapsed,
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "software_lock": _file_record(Path(__file__).with_name("uv.lock")),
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
        "raw_mappings": _file_record(raw_file),
        "predictions": _file_record(prediction_file),
    }
    report_file = output_dir / "evaluation.json"
    report_file.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({**report, "report": str(report_file)}, indent=2))


def _seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch for a reproducible matcher run.

    Args:
        seed: Shared pseudo-random seed.

    Returns:
        None.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _read_predictions(
    path: Path,
    entity_map: dict[str, str],
) -> list[dict[str, object]]:
    """Map BERTMap proxy predictions to ranked original-IRI predictions.

    Args:
        path: DeepOnto raw mapping TSV.
        entity_map: Original IRIs keyed by proxy IRIs.

    Returns:
        Deterministically ordered top-k predictions for each source entity.
    """
    grouped: dict[str, list[tuple[str, float]]] = {}
    with path.open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            source = entity_map[row["SrcEntity"]]
            target = entity_map[row["TgtEntity"]]
            grouped.setdefault(source, []).append((target, float(row["Score"])))
    predictions: list[dict[str, object]] = []
    for source, candidates in grouped.items():
        ordered = sorted(set(candidates), key=lambda item: (-item[1], item[0]))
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


if __name__ == "__main__":
    main()
