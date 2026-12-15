"""Run and evaluate pinned OntoAligner baselines on a TSOTSA proxy task."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import resource
import time
from pathlib import Path


def main() -> None:
    """Run the selected OntoAligner method and persist auditable predictions."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--method",
        choices=("fuzzy", "tfidf", "sbert", "olala"),
        default="fuzzy",
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--llm-model", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=10)
    args = parser.parse_args()

    task_dir = Path(args.task_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("PYSTOW_HOME", str(output_dir / "cache" / "pystow"))
    os.environ.setdefault("HF_HOME", str(output_dir / "cache" / "huggingface"))

    import ontoaligner
    from ontoaligner import AlignerPipeline
    from ontoaligner.aligner import (
        SBERTRetrieval,
        SimpleFuzzySMLightweight,
        TFIDFRetrieval,
    )
    from ontoaligner.encoder import ConceptLightweightEncoder
    from ontoaligner.ontology import GenericOMDataset, OLaLaOMDataset

    started = time.perf_counter()
    dataset_class = OLaLaOMDataset if args.method == "olala" else GenericOMDataset
    dataset = dataset_class().collect(
        source_ontology_path=str(task_dir / "source-proxy.owl"),
        target_ontology_path=str(task_dir / "target-proxy.owl"),
        reference_matching_path="",
    )
    if args.method == "fuzzy":
        aligner = SimpleFuzzySMLightweight(fuzzy_sm_threshold=args.threshold)
        load_params = None
    elif args.method == "tfidf":
        aligner = TFIDFRetrieval(device=args.device, top_k=args.top_k)
        load_params = {"path": None}
    elif args.method == "sbert":
        aligner = SBERTRetrieval(
            device=args.device,
            top_k=args.top_k,
            batch_size=args.batch_size,
        )
        load_params = {"path": args.model}
    else:
        if not args.llm_model:
            parser.error("--llm-model is required for the OLaLa method")
        from ontoaligner.aligner.olala import (
            OLaLaAligner,
            OLaLaHighPrecisionMatcher,
            OLaLaLLMAligner,
            OLaLaSBERTRetrieval,
        )
        from ontoaligner.encoder import OLaLaEncoder

        retriever = OLaLaSBERTRetrieval(
            device=args.device,
            top_k=args.top_k,
            both_directions=False,
            topk_per_resource=True,
            batch_size=args.batch_size,
        )
        llm_aligner = OLaLaLLMAligner(
            device=args.device,
            max_new_tokens=args.max_new_tokens,
            temperature=0.0,
            loading_arguments={"torch_dtype": "bfloat16"},
        )
        aligner = OLaLaAligner(
            retriever=retriever,
            llm_aligner=llm_aligner,
            hp_aligner=OLaLaHighPrecisionMatcher(),
        )
        load_params = {
            "llm_path": args.llm_model,
            "retriever_path": args.model,
        }
        encoder_class = OLaLaEncoder
    if args.method != "olala":
        encoder_class = ConceptLightweightEncoder
    pipeline = AlignerPipeline(
        encoder=encoder_class(),
        aligner=aligner,
        om_dataset=dataset,
        load_params=load_params,
    )
    proxy_predictions = pipeline.generate()
    entity_map = _load_entity_map(task_dir / "entity-map.csv")
    predictions = _normalize_predictions(proxy_predictions, entity_map)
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
    elapsed = time.perf_counter() - started
    report = {
        "schema_version": 1,
        "system": "OntoAligner",
        "system_version": ontoaligner.__version__,
        "method": type(aligner).__name__,
        "encoder": type(pipeline.encoder).__name__,
        "threshold": args.threshold if args.method == "fuzzy" else None,
        "retrieval_model": (
            args.model if args.method in {"sbert", "olala"} else None
        ),
        "device": args.device,
        "top_k": args.top_k if args.method != "fuzzy" else 1,
        "batch_size": (
            args.batch_size if args.method in {"sbert", "olala"} else None
        ),
        "llm_model": args.llm_model if args.method == "olala" else None,
        "max_new_tokens": args.max_new_tokens if args.method == "olala" else None,
        "gold_used_during_generation": False,
        "metrics": metrics,
        "runtime_seconds": elapsed,
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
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
        "predictions": _file_record(prediction_file),
    }
    report_file = output_dir / "evaluation.json"
    report_file.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({**report, "report": str(report_file)}, indent=2))


def _load_entity_map(path: Path) -> dict[str, str]:
    """Load proxy-to-original IRI mappings.

    Args:
        path: Proxy entity-map CSV.

    Returns:
        Original IRI keyed by proxy IRI.
    """
    with path.open(encoding="utf-8") as stream:
        return {
            row["proxy_iri"]: row["original_iri"]
            for row in csv.DictReader(stream)
        }


def _normalize_predictions(
    rows: list[dict[str, object]],
    entity_map: dict[str, str],
) -> list[dict[str, object]]:
    """Map flat or grouped OntoAligner output back to original IRIs.

    Args:
        rows: Native OntoAligner prediction dictionaries.
        entity_map: Original IRIs keyed by proxy IRIs.

    Returns:
        Deterministically ordered candidate rows with one accepted top rank.
    """
    pair_scores: dict[tuple[str, str], float] = {}
    for row in rows:
        if "target-cands" in row:
            candidates = zip(row["target-cands"], row["score-cands"])
        else:
            candidates = ((row["target"], row["score"]),)
        source_iri = entity_map[str(row["source"])]
        for target, score in candidates:
            pair = (source_iri, entity_map[str(target)])
            pair_scores[pair] = max(pair_scores.get(pair, float("-inf")), float(score))
    grouped: dict[str, list[tuple[str, float]]] = {}
    for (source, target), score in pair_scores.items():
        grouped.setdefault(source, []).append((target, score))
    predictions = []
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


def _evaluate(
    predictions: list[dict[str, object]],
    reference_file: Path,
    entity_map_file: Path,
) -> dict[str, object]:
    """Evaluate original-IRI predictions against accepted test references.

    Args:
        predictions: Matcher predictions mapped back to original IRIs.
        reference_file: Accepted OAEI-proxy reference TSV.
        entity_map_file: Reversible proxy entity map.

    Returns:
        Precision, recall, F1, top-one accuracy, and coverage.
    """
    entity_map = _load_entity_map(entity_map_file)
    with reference_file.open(encoding="utf-8") as stream:
        gold = {
            (entity_map[row["source_proxy_iri"]], entity_map[row["target_proxy_iri"]])
            for row in csv.DictReader(stream, delimiter="\t")
        }
    predicted = {
        (str(row["source_iri"]), str(row["target_iri"])) for row in predictions
        if int(row.get("rank", 1)) == 1
    }
    all_candidates = {
        (str(row["source_iri"]), str(row["target_iri"])) for row in predictions
    }
    source_count = sum(
        1
        for original in entity_map.values()
        if original.startswith("http://orkg.org/orkg/resource/")
    )
    true_positive = len(predicted & gold)
    precision = true_positive / len(predicted) if predicted else 0.0
    recall = true_positive / len(gold) if gold else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )
    return {
        "source_count": source_count,
        "gold_positive_count": len(gold),
        "predicted_count": len(predicted),
        "true_positive_count": true_positive,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "top1_accuracy": true_positive / source_count if source_count else 0.0,
        "coverage": len({source for source, _ in predicted}) / source_count,
        "candidate_recall_at_k": len(all_candidates & gold) / len(gold) if gold else 0.0,
    }


def _file_record(path: Path) -> dict[str, object]:
    """Return path, size, and SHA-256 for one file.

    Args:
        path: Existing file.

    Returns:
        Provenance record.
    """
    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


if __name__ == "__main__":
    main()
