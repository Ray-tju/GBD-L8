import sys
import json
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts import run_photo_benchmark as benchmark
from scripts.photo_historical_recipe import RECIPE_RELATIVE, RECIPE_SHA256, check_historical_config, read_release_configs


class HistoricalRecipeTests(unittest.TestCase):
    def test_portable_retrain_configs_without_any_released_tensors(self):
        recipe = benchmark.ROOT / RECIPE_RELATIVE
        data = Path(__file__)
        with TemporaryDirectory() as directory:
            isolated = Path(directory)
            copied = isolated / RECIPE_RELATIVE
            copied.parent.mkdir(parents=True)
            shutil.copyfile(recipe, copied)
            argv = ["benchmark", "--dataset", str(data), "--historical-retrain", "--output", str(isolated/"fit")]
            with (patch.object(sys, "argv", argv), patch.object(benchmark, "ROOT", isolated),
                  patch("torch.load", side_effect=AssertionError("training setup read a tensor"))):
                args = benchmark.parse_args()
                protocol = benchmark.training_protocol(args)
                jobs = benchmark.training_commands(args, isolated / "fit")
            self.assertEqual(protocol["training_recipe_sha256"], RECIPE_SHA256)
            self.assertEqual(set(jobs), {"patch", "tcn", "unistk", "tcn_pinn"})
            self.assertFalse((isolated / "data/paper_release").exists())
            changed = json.loads(copied.read_text(encoding="utf-8"))
            changed["models"]["PatchTST-Fusion"]["config"]["batch_size"] = 1
            copied.write_text(json.dumps(changed), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unrecognized historical training recipe"):
                read_release_configs(copied)

    def test_full_config_parity_when_original_checkpoints_are_available(self):
        import torch
        from scripts.photo_paper_release import WEIGHT_FILES

        package = benchmark.ROOT / "data/paper_release"
        if not all((package/"models"/filename).is_file() for filename, _ in WEIGHT_FILES.values()):
            self.skipTest("Export parity requires the historical source checkpoints")
        portable = read_release_configs()
        for method, (filename, digest) in WEIGHT_FILES.items():
            with self.subTest(method=method):
                path = package / "models" / filename
                self.assertEqual(benchmark.sha256(path), digest)
                original = torch.load(path, weights_only=True, mmap=True, map_location="cpu")["config"]
                self.assertEqual(portable[method], original)
                self.assertEqual({k: type(v) for k, v in portable[method].items()},
                                 {k: type(v) for k, v in original.items()})

    def test_only_paths_and_device_are_portable(self):
        reference = {"device": "cuda:1", "batch_size": 7000, "learning_rate": .0002}
        actual = dict(reference, device="cuda:2", linear_residual=False, dual_anchor=False)
        check_historical_config("Time-Aware TCN", actual, reference)
        for changes in ({"batch_size": 64}, {"learning_rate": .001}, {"dual_anchor": True}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                check_historical_config("Time-Aware TCN", actual | changes, reference)

    def test_single_gpu_schedules_four_seeded_fits_with_original_budgets(self):
        data = Path(__file__)
        with TemporaryDirectory() as tmp:
            argv = ["benchmark", "--dataset", str(data), "--historical-retrain", "--output", tmp]
            with patch.object(sys, "argv", argv):
                args = benchmark.parse_args()
            self.assertTrue(args.require_paper_dataset)
            jobs = benchmark.training_commands(args, Path(tmp))
            self.assertEqual(set(jobs), {"patch", "tcn", "unistk", "tcn_pinn"})
            for name, cmd in jobs.items():
                with self.subTest(name=name):
                    get = lambda flag: cmd[cmd.index(flag) + 1]
                    self.assertEqual(get("--batch-size"), "2048" if name == "tcn_pinn" else "7000")
                    self.assertEqual(get("--num-workers"), "8" if name == "tcn_pinn" else "6")
                    self.assertEqual(get("--learning-rate"), "0.0002")
                    self.assertEqual(get("--epochs"), "120")
                    self.assertEqual(get("--samples-per-epoch"), "640000")
                    self.assertEqual(get("--seed"), "42")
                    self.assertEqual(get("--max-val-samples"), "8192")
                    self.assertNotIn("--auto-batch", cmd)


if __name__ == "__main__":
    unittest.main()
