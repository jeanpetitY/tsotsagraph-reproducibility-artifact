import argparse
import json
from pathlib import Path

from indexation.config import get_settings
from indexation.export import build_download_style_stats, prepare_indexation
from indexation.pipeline import (
    create_qdrant_snapshot,
    index_graph_records,
    qdrant_stats,
    search_index,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="TSOTSA graph indexation utilities")
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("config", help="Print resolved runtime configuration")
    subparsers.add_parser(
        "stats",
        help="Print graph statistics aligned with the download module food stats",
    )

    extract_parser = subparsers.add_parser(
        "extract",
        help="Extract canonical index records from the RDF graph",
    )
    extract_parser.add_argument(
        "--output",
        default="data/index_records.jsonl",
        help="JSONL file where extracted records are written",
    )
    extract_parser.add_argument(
        "--kind",
        action="append",
        choices=["food", "component", "ingredient", "class", "predicate"],
        help="Record kind to extract. Repeat to select multiple kinds.",
    )
    extract_parser.add_argument(
        "--write-manifest",
        action="store_true",
        help="Write the current vector_id/content_hash manifest after extraction",
    )

    index_parser = subparsers.add_parser(
        "index",
        help="Embed changed records and synchronize them to Qdrant",
    )
    index_parser.add_argument(
        "--kind",
        action="append",
        choices=["food", "component", "ingredient", "class", "predicate"],
        help="Record kind to index. Repeat to select multiple kinds.",
    )
    index_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build records and diff the manifest without embedding or writing Qdrant",
    )
    index_parser.add_argument(
        "--no-create-collection",
        action="store_true",
        help="Fail if the configured Qdrant collection does not already exist",
    )
    index_parser.add_argument(
        "--no-delete-missing",
        action="store_true",
        help="Do not delete Qdrant points missing from the current graph extract",
    )
    index_parser.add_argument(
        "--write-records",
        default=None,
        help="Optional JSONL file where the extracted records are written",
    )

    search_parser = subparsers.add_parser(
        "search",
        help="Embed a query and search the configured Qdrant collection",
    )
    search_parser.add_argument("query", help="Natural-language search query")
    search_parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Number of Qdrant matches to return",
    )
    search_parser.add_argument(
        "--include-values",
        action="store_true",
        help="Include raw vector values in the search response",
    )

    subparsers.add_parser(
        "qdrant-stats",
        help="Print statistics for the configured Qdrant collection",
    )
    subparsers.add_parser(
        "qdrant-snapshot",
        help="Create an archival snapshot of the configured Qdrant collection",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    settings = get_settings()

    if args.command in {None, "config"}:
        print(json.dumps(settings.redacted(), ensure_ascii=False, indent=2))
        return

    if args.command == "stats":
        print(json.dumps(build_download_style_stats(settings), ensure_ascii=False, indent=2))
        return

    if args.command == "extract":
        summary = prepare_indexation(
            settings=settings,
            output_file=Path(args.output),
            kinds=set(args.kind) if args.kind else None,
            write_manifest=args.write_manifest,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.command == "index":
        summary = index_graph_records(
            settings=settings,
            kinds=set(args.kind) if args.kind else None,
            dry_run=args.dry_run,
            create_collection=not args.no_create_collection,
            delete_missing=not args.no_delete_missing,
            records_output_file=Path(args.write_records) if args.write_records else None,
            progress=lambda message: print(f"[indexation] {message}", flush=True),
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.command == "search":
        results = search_index(
            settings=settings,
            query=args.query,
            top_k=args.top_k,
            include_values=args.include_values,
        )
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return

    if args.command == "qdrant-stats":
        print(json.dumps(qdrant_stats(settings), ensure_ascii=False, indent=2))
        return

    if args.command == "qdrant-snapshot":
        print(
            json.dumps(
                create_qdrant_snapshot(settings),
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    parser.error(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
