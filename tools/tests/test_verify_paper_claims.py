"""Tests for the paper-claim verifier."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


MODULE_PATH = Path(__file__).resolve().parents[1] / "verify_paper_claims.py"
SPEC = importlib.util.spec_from_file_location("verify_paper_claims", MODULE_PATH)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class VerifyPaperClaimsTest(unittest.TestCase):
    """Exercise nested selection, list lookup, tolerance, and failure reporting."""

    def test_verifies_json_and_checksum_claims(self) -> None:
        """A valid registry should resolve selectors and file checksums."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data.json"
            data.write_text('{"systems":[{"name":"ours","f1":0.81}]}', encoding="utf-8")
            digest = MODULE._sha256(data)
            spec = root / "claims.json"
            spec.write_text(
                json.dumps(
                    {
                        "release": "test",
                        "claims": [
                            {
                                "id": "metric",
                                "manuscript": "Table X",
                                "source": "data.json",
                                "select": ["systems", {"find": {"name": "ours"}}, "f1"],
                                "expected": 0.810001,
                                "tolerance": 0.00001,
                            },
                            {
                                "id": "checksum",
                                "manuscript": "Artifact",
                                "source": "data.json",
                                "kind": "file_sha256",
                                "expected": digest,
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )

            report = MODULE.verify_claims(spec, root)

        self.assertTrue(report["conforms"])
        self.assertEqual(report["passed_count"], 2)

    def test_reports_missing_or_mismatched_values(self) -> None:
        """Invalid claims should fail without stopping verification early."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "data.json").write_text('{"value":1}', encoding="utf-8")
            spec = root / "claims.json"
            spec.write_text(
                json.dumps(
                    {
                        "release": "test",
                        "claims": [
                            {
                                "id": "mismatch",
                                "manuscript": "Abstract",
                                "source": "data.json",
                                "select": ["value"],
                                "expected": 2,
                            },
                            {
                                "id": "missing",
                                "manuscript": "Table X",
                                "source": "data.json",
                                "select": ["absent"],
                                "expected": 1,
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )

            report = MODULE.verify_claims(spec, root)

        self.assertFalse(report["conforms"])
        self.assertEqual(report["failed_count"], 2)
        self.assertIsNotNone(report["results"][1]["error"])


if __name__ == "__main__":
    unittest.main()
