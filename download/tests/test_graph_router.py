import unittest

from fastapi import HTTPException

from retrieve import DEFAULT_OUTPUT_FILE, RDF_FORMATS
from src.routers.graph import get_download_output_path


class GraphDownloadPathTest(unittest.TestCase):
    """Verify safe and format-aware API snapshot file names."""

    def test_uses_dated_snapshot_name_inside_data_directory(self) -> None:
        """Keep a supplied snapshot name while restricting it to download/data."""
        output_path = get_download_output_path(
            filename="food_graph_2026-09-15.source.orkg.ttl",
            format_config=RDF_FORMATS["ttl"],
            default_name="food_graph.source.orkg.ttl",
        )

        self.assertEqual(
            DEFAULT_OUTPUT_FILE.parent / "food_graph_2026-09-15.source.orkg.ttl",
            output_path,
        )

    def test_adjusts_extension_to_requested_format(self) -> None:
        """Replace the supplied suffix with the selected serialization suffix."""
        output_path = get_download_output_path(
            filename="food_graph_snapshot.ttl",
            format_config=RDF_FORMATS["jsonld"],
            default_name="food_graph.ttl",
        )

        self.assertEqual(
            DEFAULT_OUTPUT_FILE.parent / "food_graph_snapshot.jsonld",
            output_path,
        )

    def test_rejects_directory_traversal(self) -> None:
        """Prevent API clients from writing outside the graph data directory."""
        with self.assertRaises(HTTPException) as context:
            get_download_output_path(
                filename="../snapshot.ttl",
                format_config=RDF_FORMATS["ttl"],
                default_name="food_graph.ttl",
            )

        self.assertEqual(400, context.exception.status_code)


if __name__ == "__main__":
    unittest.main()
