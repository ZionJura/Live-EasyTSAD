"""Focused tests for ordinary Harness paper input and failure reporting."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tsad_harness import papers, pipeline, runner


class RepositoryInputTests(unittest.TestCase):
    def test_repository_url_discards_deep_github_paths(self):
        self.assertEqual(
            papers.repository_url("https://github.com/acme/Detector/blob/main/src/model.py"),
            "https://github.com/acme/Detector",
        )
        self.assertEqual(
            papers.repository_url("https://www.github.com/acme/Detector/tree/main/src?raw=1"),
            "https://github.com/acme/Detector/tree/main",
        )
        self.assertEqual(papers.repository_url("https://gitlab.com/acme/Detector"), "")
        self.assertEqual(papers.repository_url("https://github.com/features"), "")

    def test_github_links_deduplicate_blob_and_issue_links(self):
        text = (
            "Official code https://github.com/acme/Detector/blob/main/model.py, "
            "see github.com/acme/Detector/issues/7 and https://github.com/other/Method.git."
        )
        self.assertEqual(
            papers.github_links(text),
            ["https://github.com/acme/Detector", "https://github.com/other/Method"],
        )

    def test_resolve_accepts_repository_deep_link_as_code_input(self):
        record = papers.resolve(url="https://github.com/acme/Detector/tree/main/src")
        self.assertEqual(record["code_urls"], ["https://github.com/acme/Detector/tree/main"])


class EvaluationDefaultsTests(unittest.TestCase):
    def test_mts_default_plan_is_explicit_when_data_is_not_downloaded(self):
        with tempfile.TemporaryDirectory(prefix="tsad-plan-") as directory:
            root = Path(directory)
            method_dir = root / "methods/Example"
            method_dir.mkdir(parents=True)
            (method_dir / "reproduction").mkdir()
            (method_dir / "reproduction/source.json").write_text(
                '{"compatibility": {"supported": true, "dataset_types": ["MTS"], '
                '"schemas": ["mts"]}}'
            )
            (method_dir / "reproduction/adapter.yaml").write_text(
                "compatibility:\n  supported: true\n  dataset_types: [MTS]\n  schemas: [mts]\n"
            )
            state = {}
            task = SimpleNamespace(method_dir=method_dir, dir=root / "tasks/Example",
                                   state=state, spec={}, set=lambda **fields: state.update(fields))

            class Config:
                sections = {"eval": {"dataset_type": "UTS", "datasets": ["NAB"],
                                     "evals": ["point_f1"], "seed": 2026}}

                def __getitem__(self, key):
                    return self.sections[key]

            with patch.object(pipeline, "ROOT", root), patch.object(pipeline, "load", return_value=Config()):
                plans = pipeline.evaluation_plan(task)
            self.assertEqual(plans[0]["dataset_type"], "MTS")
            self.assertEqual(plans[0]["datasets"], list(pipeline.DEFAULT_MTS_DATASETS))


class FailureDetailsTests(unittest.TestCase):
    def test_cuda_oom_is_typed_and_retryable(self):
        result = runner.failure_details("torch.OutOfMemoryError: CUDA out of memory", "Example")
        self.assertEqual(result["class"], "RESOURCE_EXECUTION")
        self.assertEqual(result["category"], "resource")
        self.assertEqual(result["kind"], "cuda_oom")
        self.assertEqual(result["action"], "retry_with_more_memory")
        self.assertTrue(result["retryable"])

    def test_non_resource_failure_does_not_get_a_resource_recovery_action(self):
        result = runner.failure_details("ModuleNotFoundError: No module named 'numpy'", "Example")
        self.assertEqual(result["class"], "ENVIRONMENT")
        self.assertEqual(result["category"], "environment")
        self.assertNotIn("kind", result)
        self.assertFalse(result["retryable"])


if __name__ == "__main__":
    unittest.main()
