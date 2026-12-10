import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from tsad_harness import config, runner


class LocalConfigTests(unittest.TestCase):
    def setUp(self):
        config.load.cache_clear()
        self.addCleanup(config.load.cache_clear)

    def test_local_config_is_deep_merged_and_legacy_fields_are_derived(self):
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp) / "config.local.toml"
            local.write_text("[host]\ngpus = [\"GPU-test\"]\nrequire_cuda = true\n"
                             "[scheduler]\ngpu_reserve_gb = 3\nmax_jobs_per_gpu = 2\n")
            with mock.patch.object(config, "LOCAL_CONFIG_PATH", local):
                config.load.cache_clear()
                loaded = config.load()
            self.assertEqual(loaded.gpu_allowlist, ["GPU-test"])
            self.assertTrue(loaded.require_cuda)
            self.assertEqual(loaded.raw["eval"]["gpus"], "auto")
            self.assertTrue(loaded.raw["eval"]["require_cuda_execution"])
            self.assertEqual(loaded.raw["interactive"]["gpu_slots_per_device"], 2)
            self.assertEqual(loaded.raw["scheduler"]["gpu_reserve_gb"], 3)

    def test_missing_local_config_keeps_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(config, "LOCAL_CONFIG_PATH", Path(tmp) / "missing.toml"):
                loaded = config.load()
        self.assertEqual(loaded.gpu_allowlist, [])

    def test_index_is_pinned_to_uuid_and_explicit_requests_cannot_escape_allowlist(self):
        cfg = config.Config({"host": {"gpus": ["6"]}})
        inventory = SimpleNamespace(stdout="6, GPU-pinned\n7, GPU-other\n")
        reordered = SimpleNamespace(stdout="7, GPU-pinned, 24000, 0, 24000, 0\n"
                                           "6, GPU-other, 24000, 0, 24000, 0\n")
        with mock.patch.dict(runner.os.environ, {"CUDA_VISIBLE_DEVICES": "7,6"}), \
             mock.patch.object(runner, "load", return_value=cfg), \
             mock.patch.object(runner.subprocess, "run", side_effect=[inventory, reordered,
                               SimpleNamespace(stdout=""), reordered]):
            self.assertEqual(runner.discover_resources()["gpus"], "GPU-pinned")
            with self.assertRaises(config.GPUSelectionError):
                runner.discover_resources("6")


if __name__ == "__main__":
    unittest.main()
