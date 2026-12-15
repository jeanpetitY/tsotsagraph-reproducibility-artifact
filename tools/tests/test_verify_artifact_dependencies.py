"""Tests for frozen artifact dependency verification."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


MODULE_PATH = Path(__file__).resolve().parents[1] / "verify_artifact_dependencies.py"
SPEC = importlib.util.spec_from_file_location("verify_artifact_dependencies", MODULE_PATH)
assert SPEC and SPEC.loader
dependencies = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(dependencies)


class ArtifactDependencyVerificationTest(unittest.TestCase):
    """Exercise manifest traversal, checksums, and archive membership checks."""

    def test_nested_records_are_discovered(self) -> None:
        """Path records nested in mappings and lists must all be yielded."""
        payload = {
            "inputs": {"one": {"path": "one", "sha256": "a"}},
            "artifacts": [{"path": "two", "sha256": "b"}],
        }

        self.assertEqual(
            [record["path"] for record in dependencies._records(payload)],
            ["one", "two"],
        )

    def test_missing_archive_member_fails(self) -> None:
        """A valid local dependency omitted from the archive must fail."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            alignment = root / "alignment"
            dependency = alignment / "data" / "prediction.jsonl"
            dependency.parent.mkdir(parents=True)
            dependency.write_text("{}\n", encoding="utf-8")
            digest = hashlib.sha256(dependency.read_bytes()).hexdigest()
            manifest = alignment / "manifest.json"
            manifest.write_text(
                json.dumps({
                    "prediction": {
                        "path": "data/prediction.jsonl",
                        "sha256": digest,
                        "size_bytes": dependency.stat().st_size,
                    }
                }),
                encoding="utf-8",
            )
            original = dependencies.MANIFESTS
            dependencies.MANIFESTS = (
                ("alignment", "manifest.json", ("prediction",)),
            )
            try:
                report = dependencies.verify_dependencies(root, selected_paths=set())
            finally:
                dependencies.MANIFESTS = original

        self.assertFalse(report["conforms"])
        self.assertEqual(report["failures"][0]["error"], "not_selected_for_archive")

    def test_assistant_protocol_paths_resolve_from_assistant_root(self) -> None:
        """Resolve frozen protocol paths relative to the assistant module."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            assistant = root / "assistant"
            frozen_file = assistant / "assistant" / "baselines" / "model.py"
            frozen_file.parent.mkdir(parents=True)
            frozen_file.write_text("pass\n", encoding="utf-8")
            digest = hashlib.sha256(frozen_file.read_bytes()).hexdigest()
            protocol = assistant / "experiments" / "protocol.json"
            protocol.parent.mkdir(parents=True)
            protocol.write_text(
                json.dumps(
                    {
                        "frozen_files": [
                            {
                                "path": "assistant/baselines/model.py",
                                "sha256": digest,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            original = dependencies.MANIFESTS
            dependencies.MANIFESTS = (
                ("assistant", "experiments/protocol.json", ("frozen_files",)),
            )
            try:
                report = dependencies.verify_dependencies(
                    root,
                    selected_paths={
                        "assistant/assistant/baselines/model.py",
                        "assistant/experiments/protocol.json",
                    },
                )
            finally:
                dependencies.MANIFESTS = original

        self.assertTrue(report["conforms"])
        self.assertEqual(report["dependency_count"], 1)


if __name__ == "__main__":
    unittest.main()
