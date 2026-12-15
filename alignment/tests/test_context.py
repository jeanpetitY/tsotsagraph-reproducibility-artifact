import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from alignment.context.benchmark import run_benchmark
from alignment.context.error_analysis import analyze_method_errors
from alignment.context.result_release import (
    EXPERIMENT_FILES,
    METHOD_FILES,
    freeze_alignment_results,
    verify_alignment_result_release,
)
from alignment.context.baselines import (
    _apply_llm_selection,
    _context_llm_prompt,
    rerank_with_embeddings,
    rerank_with_llm,
    rescore_context_anchor_rows,
)
from alignment.context.agreement import build_agreement_sample
from alignment.context.agreement_evaluation import (
    _is_consensus_annotation,
    build_adjudicated_gold,
    carry_forward_adjudications,
    evaluate_agreement,
)
from alignment.context.evaluation import evaluate_ranking
from alignment.context.profiles import ContextProfile
from alignment.context.reranker import _decision, rerank_candidates
from alignment.context.splits import build_evaluation_split
from alignment.context.tuning import tune_context_parameters
from alignment.kg.obo_context import build_obo_context_snapshot


class ContextRerankingTest(unittest.TestCase):
    """Exercise deterministic context scoring, abstention, and evaluation."""

    def test_binary_decision_accepts_or_abstains(self) -> None:
        """Abstain whenever either the score or margin criterion fails."""
        self.assertEqual("accepted", _decision(92, 2, 92, 2))
        self.assertEqual("abstained", _decision(91.99, 2, 92, 2))
        self.assertEqual("abstained", _decision(92, 1.99, 92, 2))

    def test_consensus_marker_must_cover_the_whole_source_group(self) -> None:
        """Exclude only source groups consistently marked as consensus."""
        rows = [
            {"subject_iri": "source:1", "annotator_note": ""},
            {"subject_iri": "source:1", "annotator_note": ""},
        ]
        self.assertFalse(_is_consensus_annotation(rows, Path("annotations.csv")))

        for row in rows:
            row["annotator_note"] = "Consensus post-parser correction; reviewed."
        self.assertTrue(_is_consensus_annotation(rows, Path("annotations.csv")))

        rows[0]["annotator_note"] = ""
        with self.assertRaisesRegex(ValueError, "consensus marker"):
            _is_consensus_annotation(rows, Path("annotations.csv"))

    def test_shared_unit_reranks_equal_lexical_candidates(self) -> None:
        """Prefer the candidate whose measurement unit matches TSOTSA."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidates = root / "candidates.jsonl"
            output = root / "context.jsonl"
            rows = [
                self._candidate("target:kj"),
                self._candidate("target:kcal"),
            ]
            candidates.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            source_profiles = {
                "source:energy": ContextProfile(
                    iri="source:energy",
                    label="Energy",
                    aliases=(),
                    kind="component",
                    facets={"unit": ("kcal",)},
                )
            }
            target_profiles = {
                "target:kj": ContextProfile(
                    iri="target:kj",
                    label="Energy",
                    aliases=(),
                    kind="nutrient",
                    facets={"unit": ("kJ",)},
                ),
                "target:kcal": ContextProfile(
                    iri="target:kcal",
                    label="Energy",
                    aliases=(),
                    kind="nutrient",
                    facets={"unit": ("kcal",)},
                ),
            }

            rerank_candidates(
                candidates,
                output,
                source_profiles,
                target_profiles,
                lexical_weight=0.7,
                alias_weight=0.0,
                context_weight=0.3,
            )

            ranked = [json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual("target:kcal", ranked[0]["target_iri"])
            self.assertEqual(1, ranked[0]["context_rank"])
            self.assertEqual(["unit"], ranked[0]["matched_context_facets"])

    def test_evaluation_counts_negative_only_subject_predictions(self) -> None:
        """Count accepted predictions for negative-only subjects as errors."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ranked_file = root / "ranked.jsonl"
            gold_file = root / "gold.csv"
            ranked_rows = [
                self._ranked("source:positive", "target:correct"),
                self._ranked("source:negative", "target:wrong"),
            ]
            ranked_file.write_text(
                "".join(json.dumps(row) + "\n" for row in ranked_rows),
                encoding="utf-8",
            )
            with gold_file.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=("subject_iri", "target_iri", "status"),
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "subject_iri": "source:positive",
                        "target_iri": "target:correct",
                        "status": "accepted",
                    }
                )
                writer.writerow(
                    {
                        "subject_iri": "source:negative",
                        "target_iri": "target:wrong",
                        "status": "rejected",
                    }
                )

            report = evaluate_ranking(ranked_file, gold_file)

            self.assertEqual(2, report["reviewed_subject_count"])
            self.assertEqual(1, report["negative_subject_count"])
            self.assertEqual(0.5, report["precision"])
            self.assertEqual(1.0, report["recall"])

    def test_split_keeps_repeated_labels_in_one_partition(self) -> None:
        """Prevent duplicate normalized labels from leaking across partitions."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gold_file = root / "gold.csv"
            split_file = root / "split.json"
            with gold_file.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=("subject_iri", "subject_label", "target_iri", "status"),
                )
                writer.writeheader()
                for subject, label in (
                    ("source:energy-1", "Energy"),
                    ("source:energy-2", "energy"),
                    ("source:protein", "Protein"),
                    ("source:fat", "Fat"),
                ):
                    writer.writerow(
                        {
                            "subject_iri": subject,
                            "subject_label": label,
                            "target_iri": f"target:{subject.rsplit(':', 1)[-1]}",
                            "status": "accepted",
                        }
                    )

            manifest = build_evaluation_split(
                gold_file,
                split_file,
                development_ratio=0.5,
                seed=42,
            )

            development = set(manifest["development"]["subjects"])
            test = set(manifest["test"]["subjects"])
            self.assertFalse(development & test)
            self.assertEqual(
                "source:energy-1" in development,
                "source:energy-2" in development,
            )

    def test_tuning_can_select_context_for_an_ambiguous_label(self) -> None:
        """Select a contextual configuration when lexical scores are tied."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            features_file = root / "features.jsonl"
            gold_file = root / "gold.csv"
            split_file = root / "split.json"
            report_file = root / "tuning.json"
            feature_rows = [
                self._feature("target:a-wrong", context_score=0),
                self._feature("target:z-correct", context_score=100),
            ]
            features_file.write_text(
                "".join(json.dumps(row) + "\n" for row in feature_rows),
                encoding="utf-8",
            )
            with gold_file.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=("subject_iri", "subject_label", "target_iri", "status"),
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "subject_iri": "source:energy",
                        "subject_label": "Energy",
                        "target_iri": "target:a-wrong",
                        "status": "rejected",
                    }
                )
                writer.writerow(
                    {
                        "subject_iri": "source:energy",
                        "subject_label": "Energy",
                        "target_iri": "target:z-correct",
                        "status": "accepted",
                    }
                )
            split_file.write_text(
                json.dumps(
                    {
                        "development": {"subjects": ["source:energy"]},
                        "test": {"subjects": []},
                    }
                ),
                encoding="utf-8",
            )

            report = tune_context_parameters(
                features_file,
                gold_file,
                split_file,
                report_file,
                weight_step=0.5,
                accept_thresholds=(0,),
                margins=(0,),
                objective="f1",
            )

            self.assertGreater(
                report["best_contextual"]["parameters"]["context_weight"],
                0,
            )
            self.assertEqual(1.0, report["best_contextual"]["metrics"]["f1"])

    def test_tuning_disables_context_without_structural_features(self) -> None:
        """Do not report a contextual model when every context feature is absent."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            features_file = root / "features.jsonl"
            gold_file = root / "gold.csv"
            split_file = root / "split.json"
            report_file = root / "tuning.json"
            feature = self._feature("target:correct", context_score=0)
            feature["context_available"] = False
            features_file.write_text(json.dumps(feature) + "\n", encoding="utf-8")
            with gold_file.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=("subject_iri", "subject_label", "target_iri", "status"),
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "subject_iri": "source:energy",
                        "subject_label": "Energy",
                        "target_iri": "target:correct",
                        "status": "accepted",
                    }
                )
            split_file.write_text(
                json.dumps(
                    {
                        "development": {"subjects": ["source:energy"]},
                        "test": {"subjects": []},
                    }
                ),
                encoding="utf-8",
            )

            report = tune_context_parameters(
                features_file,
                gold_file,
                split_file,
                report_file,
                weight_step=0.5,
                accept_thresholds=(0,),
                margins=(0,),
            )

            self.assertFalse(report["context_eligible"])
            self.assertIsNone(report["best_contextual"])

    def test_obo_context_preserves_lexical_inputs(self) -> None:
        """Build context separately without rewriting terms or candidates."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ontology_file = root / "ontology.owl"
            terms_file = root / "terms.jsonl"
            candidates_file = root / "candidates.jsonl"
            context_file = root / "context.jsonl"
            ontology_file.write_text(
                """<?xml version="1.0"?>
<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
         xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#"
         xmlns:owl="http://www.w3.org/2002/07/owl#"
         xmlns:obo="http://purl.obolibrary.org/obo/">
  <owl:Class rdf:about="target:child">
    <rdfs:subClassOf rdf:resource="target:parent"/>
    <obo:IAO_0000115>A test definition.</obo:IAO_0000115>
  </owl:Class>
</rdf:RDF>
""",
                encoding="utf-8",
            )
            terms_file.write_text(
                json.dumps({"iri": "target:parent", "label": "Parent concept"}) + "\n",
                encoding="utf-8",
            )
            candidates_file.write_text(
                json.dumps({"target_iri": "target:child"}) + "\n",
                encoding="utf-8",
            )
            original_terms = terms_file.read_bytes()
            original_candidates = candidates_file.read_bytes()

            summary = build_obo_context_snapshot(
                ontology_file,
                terms_file,
                (candidates_file,),
                context_file,
                "test",
            )

            record = json.loads(context_file.read_text(encoding="utf-8"))
            self.assertEqual(original_terms, terms_file.read_bytes())
            self.assertEqual(original_candidates, candidates_file.read_bytes())
            self.assertEqual(["Parent concept"], record["facets"]["hierarchy"])
            self.assertEqual(["A test definition."], record["facets"]["definition"])
            self.assertEqual(1, summary["records_with_context"])

    def test_benchmark_is_deterministic_and_preserves_reviews(self) -> None:
        """Produce identical statistical reports without editing human reviews."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gold_file = root / "gold.csv"
            split_file = root / "split.json"
            lexical_file = root / "lexical.jsonl"
            contextual_file = root / "contextual.jsonl"
            config_file = root / "benchmark-config.json"
            with gold_file.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=("subject_iri", "target_iri", "status"),
                )
                writer.writeheader()
                for subject in ("source:a", "source:b"):
                    writer.writerow(
                        {
                            "subject_iri": subject,
                            "target_iri": f"target:{subject[-1]}",
                            "status": "accepted",
                        }
                    )
            split_file.write_text(
                json.dumps(
                    {
                        "development": {"subjects": []},
                        "test": {"subjects": ["source:a", "source:b"]},
                    }
                ),
                encoding="utf-8",
            )
            lexical_rows = [
                self._ranked("source:a", "target:a"),
                self._ranked("source:b", "target:wrong"),
            ]
            contextual_rows = [
                self._ranked("source:a", "target:a"),
                self._ranked("source:b", "target:b"),
            ]
            lexical_file.write_text(
                "".join(json.dumps(row) + "\n" for row in lexical_rows),
                encoding="utf-8",
            )
            contextual_file.write_text(
                "".join(json.dumps(row) + "\n" for row in contextual_rows),
                encoding="utf-8",
            )
            config_file.write_text(
                json.dumps(
                    {
                        "experiment": "test",
                        "tasks": [
                            {
                                "name": "synthetic",
                                "gold_file": "gold.csv",
                                "split_file": "split.json",
                                "baseline": "lexical",
                                "comparisons": [
                                    {"baseline": "lexical"},
                                    {
                                        "baseline": "contextual",
                                        "methods": ["lexical"],
                                    },
                                ],
                                "methods": [
                                    {"name": "lexical", "ranked_file": "lexical.jsonl"},
                                    {"name": "contextual", "ranked_file": "contextual.jsonl"},
                                ],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            original_gold = gold_file.read_bytes()

            run_benchmark(config_file, root / "output-a", bootstrap_samples=50, seed=7)
            run_benchmark(config_file, root / "output-b", bootstrap_samples=50, seed=7)

            report_a = json.loads((root / "output-a" / "benchmark.json").read_text())
            report_b = json.loads((root / "output-b" / "benchmark.json").read_text())
            self.assertEqual(report_a, report_b)
            self.assertEqual(original_gold, gold_file.read_bytes())
            comparison = report_a["tasks"][0]["paired_comparisons"][0]
            self.assertEqual(0.5, comparison["differences"]["f1"]["delta"])
            reverse = report_a["tasks"][0]["paired_comparisons"][1]
            self.assertEqual("contextual", reverse["baseline"])
            self.assertEqual(-0.5, reverse["differences"]["f1"]["delta"])

    def test_error_analysis_counts_corrections_and_regressions(self) -> None:
        """Compare paired predictions while treating true abstention as correct."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            baseline_file = root / "baseline.jsonl"
            method_file = root / "method.jsonl"
            gold_file = root / "gold.csv"
            split_file = root / "split.json"
            baseline_rows = [
                self._ranked("source:corrected", "target:wrong"),
                self._ranked("source:regressed", "target:regressed"),
                self._ranked("source:negative", "target:false-positive"),
            ]
            method_rows = [
                self._ranked("source:corrected", "target:correct"),
                self._ranked("source:regressed", "target:wrong"),
                self._ranked("source:negative", "target:false-positive"),
            ]
            for row in method_rows:
                row["llm_context_action"] = "override"
            method_rows[-1]["context_decision"] = "abstained"
            baseline_file.write_text(
                "".join(json.dumps(row) + "\n" for row in baseline_rows),
                encoding="utf-8",
            )
            method_file.write_text(
                "".join(json.dumps(row) + "\n" for row in method_rows),
                encoding="utf-8",
            )
            with gold_file.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(
                    stream, fieldnames=("subject_iri", "target_iri", "status")
                )
                writer.writeheader()
                writer.writerows(
                    [
                        {
                            "subject_iri": "source:corrected",
                            "target_iri": "target:correct",
                            "status": "accepted",
                        },
                        {
                            "subject_iri": "source:regressed",
                            "target_iri": "target:regressed",
                            "status": "accepted",
                        },
                        {
                            "subject_iri": "source:negative",
                            "target_iri": "target:false-positive",
                            "status": "rejected",
                        },
                    ]
                )
            split_file.write_text(
                json.dumps(
                    {
                        "development": {"subjects": []},
                        "test": {
                            "subjects": [
                                "source:corrected",
                                "source:negative",
                                "source:regressed",
                            ]
                        },
                    }
                ),
                encoding="utf-8",
            )

            summary = analyze_method_errors(
                baseline_file,
                method_file,
                gold_file,
                split_file,
                root / "analysis",
            )

            self.assertEqual(2, summary["transitions"]["correction"])
            self.assertEqual(1, summary["transitions"]["regression"])
            self.assertTrue((root / "analysis" / "transitions.csv").is_file())

    def test_result_release_is_immutable_and_checksummed(self) -> None:
        """Freeze result artifacts once and detect subsequent byte changes."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            project = root / "alignment"
            releases = project / "results"
            for relative in (
                "data/evaluation/benchmark/results.json",
                "data/agreement/evaluation/agreement.json",
                *EXPERIMENT_FILES,
                *METHOD_FILES,
            ):
                path = project / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(f"fixture:{relative}\n", encoding="utf-8")

            with patch(
                "alignment.context.result_release._git_state",
                return_value={"commit": "abc123", "working_tree_dirty": False},
            ):
                summary = freeze_alignment_results(project, "1.0.0", releases)

            release = releases / "v1.0.0"
            verification = verify_alignment_result_release(release)
            self.assertEqual("v1.0.0", summary["release"])
            self.assertGreater(verification["verified_file_count"], 0)
            with patch(
                "alignment.context.result_release._git_state",
                return_value={"commit": "abc123", "working_tree_dirty": False},
            ):
                with self.assertRaises(FileExistsError):
                    freeze_alignment_results(project, "1.0.0", releases)

            (release / "evaluation" / "benchmark" / "results.json").write_text(
                "tampered\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                verify_alignment_result_release(release)

    def test_embedding_baseline_uses_common_ranking_schema(self) -> None:
        """Rerank candidates with a mocked deterministic embedding model."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidates_file = root / "candidates.jsonl"
            output_file = root / "embedding.jsonl"
            candidates_file.write_text(
                "".join(
                    json.dumps(self._candidate(target)) + "\n"
                    for target in ("target:correct", "target:wrong")
                ),
                encoding="utf-8",
            )
            profiles = {
                "source:energy": ContextProfile(
                    "source:energy", "Energy", (), "component"
                )
            }
            targets = {
                "target:correct": ContextProfile(
                    "target:correct", "Energy", (), "nutrient"
                ),
                "target:wrong": ContextProfile(
                    "target:wrong", "Protein", (), "nutrient"
                ),
            }

            class Vector:
                """Provide the matrix multiplication used for cosine scores."""

                def __init__(self, values: tuple[float, ...]) -> None:
                    self.values = values

                def __matmul__(self, other: "Vector") -> float:
                    return sum(a * b for a, b in zip(self.values, other.values))

            class FakeModel:
                """Return fixed normalized vectors without ML dependencies."""

                device = "cpu"

                def __init__(self, *args: object, **kwargs: object) -> None:
                    self.calls = 0

                def encode(self, texts: list[str], **kwargs: object) -> list[Vector]:
                    self.calls += 1
                    if self.calls == 1:
                        return [Vector((1.0, 0.0))]
                    return [Vector((1.0, 0.0)), Vector((0.0, 1.0))]

            fake_module = SimpleNamespace(SentenceTransformer=FakeModel)
            with patch.dict("sys.modules", {"sentence_transformers": fake_module}):
                rerank_with_embeddings(
                    candidates_file,
                    output_file,
                    profiles,
                    targets,
                    model_name="test/model",
                    model_revision="test-revision",
                    accept_threshold=0.5,
                    min_margin=0.1,
                )

            rows = [json.loads(line) for line in output_file.read_text().splitlines()]
            self.assertEqual("target:correct", rows[0]["target_iri"])
            self.assertEqual("accepted", rows[0]["context_decision"])
            self.assertEqual("sentence-embedding-cosine-v1", rows[0]["ranking_method"])

    def test_llm_baseline_checkpoints_concurrent_structured_decisions(self) -> None:
        """Run concurrent mocked requests and preserve deterministic output."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidates_file = root / "candidates.jsonl"
            output_file = root / "llm.jsonl"
            rows = []
            for suffix in ("a", "b"):
                row = self._candidate(f"target:{suffix}")
                row["subject_iri"] = f"source:{suffix}"
                row["subject_label"] = suffix.upper()
                rows.append(row)
            candidates_file.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            sources = {
                f"source:{suffix}": ContextProfile(
                    f"source:{suffix}", suffix.upper(), (), "component"
                )
                for suffix in ("a", "b")
            }
            targets = {
                f"target:{suffix}": ContextProfile(
                    f"target:{suffix}", suffix.upper(), (), "chemical"
                )
                for suffix in ("a", "b")
            }

            def fake_completion(*args: object) -> dict[str, object]:
                prompt = str(args[2])
                payload = json.loads(prompt.split("\n", 1)[1])
                return {
                    "selected_target_iri": payload["candidates"][0]["target_iri"],
                    "decision": "match",
                    "rationale": "Same entity.",
                }

            with patch(
                "alignment.context.baselines._chat_completion",
                side_effect=fake_completion,
            ) as completion:
                summary = rerank_with_llm(
                    candidates_file,
                    output_file,
                    sources,
                    targets,
                    endpoint="http://localhost/v1/chat/completions",
                    model="test/model@revision",
                    max_tokens=64,
                    workers=2,
                )

            output_rows = [
                json.loads(line) for line in output_file.read_text().splitlines()
            ]
            metadata = json.loads(
                output_file.with_suffix(".jsonl.meta.json").read_text()
            )
            self.assertEqual(["source:a", "source:b"], [
                row["subject_iri"] for row in output_rows
            ])
            self.assertTrue(all(
                row["context_decision"] == "accepted" for row in output_rows
            ))
            self.assertEqual(2, completion.call_count)
            self.assertEqual(2, summary["requested_subject_count"])
            self.assertEqual(64, metadata["max_tokens"])

    def test_llm_unknown_target_is_recorded_as_invalid_output(self) -> None:
        """Retain an out-of-set model choice as an auditable invalid output."""
        candidates = [self._candidate("target:known")]
        rows = _apply_llm_selection(
            candidates,
            {
                "selected_target_iri": "target:hallucinated",
                "decision": "match",
                "rationale": "Unsupported choice.",
            },
            model="test/model@revision",
            seed=42,
            temperature=0.0,
        )

        self.assertEqual("invalid_output", rows[0]["context_decision"])
        self.assertFalse(rows[0]["llm_output_valid"])
        self.assertEqual(
            "target:hallucinated", rows[0]["llm_selected_target_iri"]
        )

    def test_context_llm_prompt_includes_graph_facets_and_ablation(self) -> None:
        """Serialize graph evidence while omitting explicitly ablated facets."""
        source = ContextProfile(
            "source:food",
            "Test food",
            ("Test dish",),
            "food",
            facets={
                "ingredient": ("cassava", "salt"),
                "geography": ("West Africa",),
            },
        )
        target = ContextProfile(
            "target:food",
            "Test food class",
            (),
            "class",
            facets={"definition": ("A food made from cassava.",)},
        )
        prompt = _context_llm_prompt(
            source,
            [{"target_iri": "target:food", "match_relation": "rdf:type"}],
            {"target:food": target},
            excluded_facets=("geography",),
            max_values_per_facet=1,
            max_value_chars=240,
            baseline_prior={
                "target_iri": "target:food",
                "context_decision": "accepted",
                "llm_rationale": "Lexical match.",
            },
        )
        payload = json.loads(prompt.split("\n", 1)[1])

        self.assertEqual(
            {"ingredient": ["cassava"]},
            payload["source"]["graph_context"],
        )
        self.assertNotIn("geography", payload["source"]["graph_context"])
        self.assertEqual(
            "A food made from cassava.",
            payload["candidates"][0]["graph_context"]["definition"][0],
        )
        self.assertEqual("rdf:type", payload["candidates"][0]["alignment_relation"])
        self.assertEqual(
            "target:food",
            payload["label_alias_baseline"]["selected_target_iri"],
        )

    def test_context_anchor_policy_preserves_prior_and_applies_override(self) -> None:
        """Keep prior decisions unless the context model explicitly overrides."""
        rows = []
        for subject, action, prior_decision, selected in (
            ("source:keep", "keep", "abstained", "target:other"),
            ("source:override", "override", "accepted", "target:other"),
        ):
            for rank, target in enumerate(("target:prior", "target:other"), start=1):
                row = self._ranked(subject, target)
                row.update(
                    {
                        "context_rank": rank,
                        "context_decision": "accepted" if rank == 1 else "not_selected",
                        "llm_context_action": action,
                        "baseline_prior_target_iri": "target:prior",
                        "baseline_prior_decision": prior_decision,
                        "llm_selected_target_iri": selected,
                        "llm_raw_decision": "match",
                        "llm_output_valid": True,
                    }
                )
                rows.append(row)

        rescored = rescore_context_anchor_rows(rows)
        tops = {
            row["subject_iri"]: row
            for row in rescored
            if row["context_rank"] == 1
        }

        self.assertEqual("target:prior", tops["source:keep"]["target_iri"])
        self.assertEqual("abstained", tops["source:keep"]["context_decision"])
        self.assertEqual("target:other", tops["source:override"]["target_iri"])
        self.assertEqual("accepted", tops["source:override"]["context_decision"])

    def test_llm_selection_preserves_api_provenance(self) -> None:
        """Retain served-model fingerprints and token usage without API secrets."""
        rows = _apply_llm_selection(
            [self._candidate("target:correct")],
            {
                "selected_target_iri": "target:correct",
                "decision": "match",
                "_api_response": {
                    "id": "chatcmpl-test",
                    "model": "gpt-test-2026-01-01",
                    "created": 1_800_000_000,
                    "system_fingerprint": "fp_test",
                    "service_tier": "default",
                    "prompt_tokens": 100,
                    "completion_tokens": 20,
                    "total_tokens": 120,
                },
            },
            model="gpt-test-2026-01-01",
            seed=42,
            temperature=0.0,
        )

        self.assertEqual("chatcmpl-test", rows[0]["llm_response_id"])
        self.assertEqual("fp_test", rows[0]["llm_system_fingerprint"])
        self.assertEqual(120, rows[0]["llm_total_tokens"])

    def test_agreement_sample_is_blinded_and_deterministic(self) -> None:
        """Sample complete source groups without leaking first-review fields."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gold_file = root / "reviewed.csv"
            fieldnames = [
                "subject_iri", "subject_label", "subject_kind", "target_iri",
                "target_label", "score", "suggested_relation", "status",
                "final_relation", "match_method", "reviewer_note",
            ]
            rows = []
            for index, status in enumerate(("accepted", "rejected", "accepted")):
                for candidate in range(2 if index == 0 else 1):
                    rows.append({
                        "subject_iri": f"source:{index}",
                        "subject_label": f"Source {index}",
                        "subject_kind": "component",
                        "target_iri": f"target:{index}:{candidate}",
                        "target_label": f"Target {index} {candidate}",
                        "score": "100" if index == 0 else "92",
                        "suggested_relation": "rdf:type",
                        "status": status if candidate == 0 else "rejected",
                        "final_relation": "rdf:type",
                        "match_method": "test",
                        "reviewer_note": "private",
                    })
            with gold_file.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
            config_file = root / "agreement.json"
            config_file.write_text(json.dumps({
                "tasks": [{
                    "name": "Test task",
                    "slug": "test",
                    "gold_file": "reviewed.csv",
                    "quota": 2,
                }]
            }))

            first = build_agreement_sample(config_file, root / "first", seed=7)
            second = build_agreement_sample(config_file, root / "second", seed=7)
            with (root / "first" / "blind" / "test.csv").open() as stream:
                first_rows = list(csv.DictReader(stream))
            with (root / "second" / "blind" / "test.csv").open() as stream:
                second_rows = list(csv.DictReader(stream))

            self.assertEqual(first_rows, second_rows)
            self.assertEqual(2, first["sampled_sources"])
            self.assertNotIn("status", first_rows[0])
            self.assertNotIn("score", first_rows[0])
            self.assertNotIn("reviewer_note", first_rows[0])
            self.assertTrue(all(not row["annotator_status"] for row in first_rows))

    def test_agreement_evaluation_validates_and_weights_source_decisions(self) -> None:
        """Compute source-level agreement from an intact completed blind copy."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gold_file = root / "reviewed.csv"
            fieldnames = [
                "subject_iri", "subject_label", "subject_kind", "target_iri",
                "target_label", "score", "suggested_relation", "status",
                "final_relation", "match_method", "reviewer_note",
            ]
            gold_rows = [
                {
                    "subject_iri": "source:0", "subject_label": "Zero",
                    "subject_kind": "component", "target_iri": "target:0:a",
                    "target_label": "Zero A", "score": "100",
                    "suggested_relation": "rdf:type", "status": "accepted",
                    "final_relation": "rdf:type", "match_method": "test",
                    "reviewer_note": "",
                },
                {
                    "subject_iri": "source:0", "subject_label": "Zero",
                    "subject_kind": "component", "target_iri": "target:0:b",
                    "target_label": "Zero B", "score": "99",
                    "suggested_relation": "rdf:type", "status": "rejected",
                    "final_relation": "", "match_method": "test",
                    "reviewer_note": "",
                },
                {
                    "subject_iri": "source:1", "subject_label": "One",
                    "subject_kind": "component", "target_iri": "target:1",
                    "target_label": "One", "score": "92",
                    "suggested_relation": "rdf:type", "status": "rejected",
                    "final_relation": "", "match_method": "test",
                    "reviewer_note": "",
                },
                {
                    "subject_iri": "source:2", "subject_label": "Two",
                    "subject_kind": "component", "target_iri": "target:2",
                    "target_label": "Two", "score": "92",
                    "suggested_relation": "rdf:type", "status": "accepted",
                    "final_relation": "rdf:type", "match_method": "test",
                    "reviewer_note": "",
                },
            ]
            with gold_file.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(
                    stream, fieldnames=fieldnames, lineterminator="\n"
                )
                writer.writeheader()
                writer.writerows(gold_rows)
            config_file = root / "agreement.json"
            config_file.write_text(json.dumps({
                "tasks": [{
                    "name": "Test task", "slug": "test",
                    "gold_file": "reviewed.csv", "quota": 3,
                }]
            }))
            package = root / "package"
            build_agreement_sample(config_file, package, seed=7)
            annotations_dir = root / "annotations"
            annotations_dir.mkdir()
            sample_file = package / "blind" / "test.csv"
            with sample_file.open(encoding="utf-8", newline="") as stream:
                annotation_rows = list(csv.DictReader(stream))
            for row in annotation_rows:
                if row["subject_iri"] == "source:0":
                    accepted = row["target_iri"] == "target:0:a"
                elif row["subject_iri"] == "source:1":
                    accepted = True
                else:
                    accepted = False
                row["annotator_status"] = "accepted" if accepted else "rejected"
                row["annotator_relation"] = "rdf:type" if accepted else ""
            with (annotations_dir / "test.csv").open(
                "w", encoding="utf-8", newline=""
            ) as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=annotation_rows[0],
                    lineterminator="\n",
                )
                writer.writeheader()
                writer.writerows(annotation_rows)

            summary = evaluate_agreement(
                config_file,
                package / "blind",
                annotations_dir,
                root / "evaluation",
                bootstrap_samples=20,
                seed=42,
            )
            report = json.loads(
                (root / "evaluation" / "agreement.json").read_text()
            )
            metrics = report["overall"]["metrics"]

            self.assertEqual(3, summary["evaluated_sources"])
            self.assertEqual(2, summary["disagreement_count"])
            self.assertAlmostEqual(1 / 3, metrics["exact_target_agreement"])
            self.assertAlmostEqual(-0.5, metrics["binary_cohen_kappa"])
            self.assertAlmostEqual(-0.2, metrics["binary_gwet_ac1"])
            self.assertEqual(1.0, metrics["relation_agreement_on_same_target"])

    def test_build_adjudicated_gold_preserves_reviews_and_applies_decision(self) -> None:
        """Create final gold without modifying the first-review input."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reviewed_dir = root / "reviewed" / "fdc"
            reviewed_dir.mkdir(parents=True)
            reviewed = reviewed_dir / "reviewed.csv"
            fieldnames = [
                "subject_iri", "subject_label", "subject_kind", "target_iri",
                "target_label", "score", "suggested_relation", "status",
                "final_relation", "match_method", "reviewer_note",
            ]
            rows = [
                {
                    "subject_iri": "source:1", "subject_label": "Vitamin K",
                    "subject_kind": "component", "target_iri": "target:k1",
                    "target_label": "Vitamin K1", "score": "100",
                    "suggested_relation": "skos:exactMatch", "status": "accepted",
                    "final_relation": "skos:exactMatch", "match_method": "test",
                    "reviewer_note": "",
                },
                {
                    "subject_iri": "source:2", "subject_label": "Calcium",
                    "subject_kind": "component", "target_iri": "target:calcium",
                    "target_label": "Calcium", "score": "100",
                    "suggested_relation": "skos:exactMatch", "status": "accepted",
                    "final_relation": "skos:exactMatch", "match_method": "test",
                    "reviewer_note": "",
                },
            ]
            with reviewed.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
            config = root / "agreement.json"
            config.write_text(json.dumps({"tasks": [{
                "name": "FDC components", "slug": "fdc_component",
                "gold_file": "reviewed/fdc/reviewed.csv", "quota": 1,
            }]}))
            adjudication = root / "adjudication.csv"
            with adjudication.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=[
                    "task", "subject_iri", "adjudicated_target",
                    "adjudicated_relation",
                ], lineterminator="\n")
                writer.writeheader()
                writer.writerow({
                    "task": "FDC components", "subject_iri": "source:1",
                    "adjudicated_target": "target:k1",
                    "adjudicated_relation": "skos:closeMatch",
                })

            summary = build_adjudicated_gold(
                config, adjudication, root / "gold"
            )
            with (root / "gold" / "fdc" / "reviewed.csv").open(
                encoding="utf-8", newline=""
            ) as stream:
                gold = list(csv.DictReader(stream))

            self.assertEqual(1, summary["changed_sources"])
            self.assertEqual(0, summary["pending_rows"])
            self.assertEqual("skos:closeMatch", gold[0]["final_relation"])
            self.assertEqual("skos:exactMatch", rows[0]["final_relation"])

    def test_carry_forward_requires_an_identical_disagreement(self) -> None:
        """Reuse only complete decisions whose disagreement fields are unchanged."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fields = [
                "task", "subject_iri", "subject_label", "stratum",
                "first_target", "second_target", "first_relation",
                "second_relation", "disagreement_type", "adjudicated_target",
                "adjudicated_relation", "adjudication_note",
            ]
            previous_rows = [
                {
                    "task": "FoodOn foods", "subject_iri": "source:1",
                    "subject_label": "Eru", "stratum": "match|100|single",
                    "first_target": "target:1", "second_target": "__NO_MATCH__",
                    "first_relation": "rdf:type", "second_relation": "",
                    "disagreement_type": "target", "adjudicated_target": "target:1",
                    "adjudicated_relation": "rdf:type", "adjudication_note": "Verified.",
                },
                {
                    "task": "FoodKG foods", "subject_iri": "source:2",
                    "subject_label": "Fufu", "stratum": "match|100|single",
                    "first_target": "target:2", "second_target": "__NO_MATCH__",
                    "first_relation": "skos:closeMatch", "second_relation": "",
                    "disagreement_type": "target", "adjudicated_target": "target:2",
                    "adjudicated_relation": "skos:closeMatch",
                    "adjudication_note": "Verified.",
                },
            ]
            current_rows = [dict(row) for row in previous_rows]
            current_rows[1]["first_target"] = "target:changed"
            for row in current_rows:
                for column in (
                    "adjudicated_target", "adjudicated_relation", "adjudication_note"
                ):
                    row[column] = ""

            previous = root / "previous.csv"
            current = root / "current.csv"
            for path, rows_to_write in (
                (previous, previous_rows),
                (current, current_rows),
            ):
                with path.open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(
                        stream,
                        fieldnames=fields,
                        lineterminator="\n",
                    )
                    writer.writeheader()
                    writer.writerows(rows_to_write)

            summary = carry_forward_adjudications(
                current,
                previous,
                root / "carried.csv",
                root / "carry-manifest.json",
            )
            with (root / "carried.csv").open(
                encoding="utf-8", newline=""
            ) as stream:
                carried = list(csv.DictReader(stream))

            self.assertEqual(1, summary["carried_decisions"])
            self.assertEqual(1, summary["pending_decisions"])
            self.assertEqual("target:1", carried[0]["adjudicated_target"])
            self.assertEqual("", carried[1]["adjudicated_target"])

    @staticmethod
    def _candidate(target_iri: str) -> dict[str, object]:
        """Create one minimal lexical candidate for a unit test.

        Args:
            target_iri: Synthetic target identifier.

        Returns:
            Candidate dictionary accepted by the reranker.
        """
        return {
            "subject_iri": "source:energy",
            "subject_label": "Energy",
            "subject_kind": "component",
            "target_iri": target_iri,
            "target_label": "Energy",
            "score": 100.0,
            "match_relation": "skos:exactMatch",
            "match_method": "test",
        }

    @staticmethod
    def _ranked(subject_iri: str, target_iri: str) -> dict[str, object]:
        """Create one top-ranked automatic acceptance for evaluation.

        Args:
            subject_iri: Synthetic source identifier.
            target_iri: Synthetic target identifier.

        Returns:
            Minimal context ranking dictionary.
        """
        return {
            "subject_iri": subject_iri,
            "target_iri": target_iri,
            "context_rank": 1,
            "context_decision": "accepted",
        }

    @staticmethod
    def _feature(target_iri: str, context_score: float) -> dict[str, object]:
        """Create a precomputed feature row for tuning tests.

        Args:
            target_iri: Synthetic target identifier.
            context_score: Context compatibility assigned to the target.

        Returns:
            Candidate feature dictionary accepted by the rescoring function.
        """
        return {
            "subject_iri": "source:energy",
            "target_iri": target_iri,
            "lexical_score": 100.0,
            "alias_score": 100.0,
            "context_score": context_score,
            "context_available": True,
        }


if __name__ == "__main__":
    unittest.main()
