"""Tiny-data training checks for deferred evaluation and reusable partitions."""
import importlib.util
import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from ecg_pipeline import CLASS_CODES, ROOT, file_hash, load_checkpoint, load_dataset, predict_cnn


spec = importlib.util.spec_from_file_location("deep_training", ROOT / "02_train_cnn.py")
training = importlib.util.module_from_spec(spec)
spec.loader.exec_module(training)


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.data_path = self.directory / "data.npz"
        random = np.random.default_rng(17)
        self.x = random.random((25, 187), dtype=np.float32)
        self.y = np.tile(np.arange(5), 5)
        self.xt = random.random((10, 187), dtype=np.float32)
        np.savez(self.data_path, X_train=self.x, y_train=self.y,
                 X_test=self.xt, y_test=np.tile(np.arange(5), 2))
        self.digest = file_hash(self.data_path)
        self.train = np.arange(20)
        self.validation = np.arange(20, 25)

    def saved_split(self, train=None, validation=None, digest=None):
        source = self.directory / "source"
        source.mkdir(exist_ok=True)
        np.savez(source / "split.npz", train=self.train if train is None else train,
                 validation=self.validation if validation is None else validation)
        (source / "manifest.json").write_text(json.dumps({
            "dataset_sha256": self.digest if digest is None else digest,
        }))
        return source

    def run_training(self, output, *options):
        argv = ["02_train_cnn.py", "--data", str(self.data_path), "--output", str(output),
                "--epochs", "1", "--batch-size", "10", "--threads", "1", "--device", "cpu", *options]
        with patch("sys.argv", argv), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            training.main()

    def test_resnet_defaults_to_validation_only_and_reloads_same_scores(self):
        output = self.directory / "resnet"
        source = self.saved_split()
        calls = []
        original_predict = training.predict_cnn

        def validation_prediction_only(model, rows, device, *args, **kwargs):
            self.assertEqual(len(rows), 5, "The held-out test partition must not be predicted in this run.")
            calls.append(len(rows))
            return original_predict(model, rows, device, *args, **kwargs)

        with patch.object(training, "predict_cnn", side_effect=validation_prediction_only):
            self.run_training(output, "--architecture", "resnet1d", "--split-from", str(source),
                              "--learning-rate", "0.002")

        self.assertTrue(calls)
        model, checkpoint = load_checkpoint(output / "resnet1d.pt")
        self.assertEqual(checkpoint["architecture"], "resnet1d")
        self.assertEqual(checkpoint["architecture_version"], 1)
        self.assertEqual(checkpoint["class_codes"], CLASS_CODES)
        manifest = json.loads((output / "manifest.json").read_text())
        self.assertFalse(manifest["test_evaluated"])
        self.assertEqual(manifest["evaluation_requested"], "validation_only")
        self.assertEqual(manifest["status"], "complete")
        self.assertEqual(manifest["learning_rate"], .002)
        with np.load(output / "split.npz", allow_pickle=False) as partition:
            np.testing.assert_array_equal(partition["train"], self.train)
            np.testing.assert_array_equal(partition["validation"], self.validation)
        with np.load(output / "resnet1d_probabilities.npz", allow_pickle=False) as probabilities:
            self.assertEqual(probabilities.files, ["validation"])
            np.testing.assert_allclose(probabilities["validation"],
                                       predict_cnn(model, self.x[self.validation], "cpu"), atol=1e-7)
        self.assertTrue((output / "resnet1d_validation_metrics.json").is_file())
        self.assertFalse((output / "resnet1d_metrics.json").exists())

    def test_cnn_validation_only_explicitly_defers_test(self):
        output = self.directory / "cnn_validation"
        self.run_training(output, "--validation-only")
        manifest = json.loads((output / "manifest.json").read_text())
        self.assertEqual(manifest["architecture"], "cnn")
        self.assertFalse(manifest["test_evaluated"])
        self.assertTrue((output / "cnn.pt").is_file())
        with np.load(output / "cnn_probabilities.npz", allow_pickle=False) as probabilities:
            self.assertEqual(probabilities.files, ["validation"])
        self.assertFalse((output / "cnn_metrics.json").exists())

    def test_legacy_cnn_cli_still_produces_test_artifacts(self):
        output = self.directory / "cnn_legacy_cli"
        self.run_training(output)
        model, checkpoint = load_checkpoint(output / "cnn.pt")
        self.assertEqual(checkpoint["architecture"], "cnn")
        with np.load(output / "cnn_probabilities.npz", allow_pickle=False) as probabilities:
            self.assertEqual(set(probabilities.files), {"validation", "test"})
            np.testing.assert_allclose(probabilities["test"], predict_cnn(model, self.xt, "cpu"), atol=1e-7)
        self.assertTrue((output / "cnn_metrics.json").is_file())
        manifest = json.loads((output / "manifest.json").read_text())
        self.assertTrue(manifest["test_evaluated"])

    def test_saved_split_rejects_wrong_hash_overlap_missing_and_out_of_bounds_rows(self):
        data = load_dataset(self.data_path)
        cases = [
            (self.train, self.validation, "wrong hash", "hash"),
            (self.train, np.array([19, 21, 22, 23, 24]), self.digest, "overlap"),
            (np.arange(19), self.validation, self.digest, "cover"),
            (np.array([*range(19), 25]), self.validation, self.digest, "bounds"),
            (np.array([*range(19), -1]), self.validation, self.digest, "bounds"),
            (self.train.astype(float), self.validation, self.digest, "integer"),
        ]
        for train, validation, digest, expected in cases:
            with self.subTest(expected=expected):
                source = self.saved_split(train, validation, digest)
                with self.assertRaisesRegex(ValueError, expected):
                    training.experiment_split(data, 42, source, self.digest)

    def test_saved_split_rejects_patient_overlap_and_missing_training_class(self):
        source = self.saved_split()
        data = load_dataset(self.data_path)
        groups = np.repeat(np.arange(5), 5)
        groups[20] = groups[0]
        data["groups_train"] = groups
        with self.assertRaisesRegex(ValueError, "Patient leakage"):
            training.experiment_split(data, 42, source, self.digest)
        data.pop("groups_train")
        train = np.flatnonzero(self.y != 4)
        validation = np.flatnonzero(self.y == 4)
        source = self.saved_split(train, validation)
        with self.assertRaisesRegex(ValueError, "five classes"):
            training.experiment_split(data, 42, source, self.digest)

    def test_invalid_split_is_rejected_before_creating_run(self):
        source = self.saved_split(digest="another dataset")
        output = self.directory / "invalid_run"
        with self.assertRaises(SystemExit) as error:
            self.run_training(output, "--architecture", "resnet1d", "--split-from", str(source))
        self.assertEqual(error.exception.code, 2)
        self.assertFalse(output.exists())

    def test_existing_run_contents_are_preserved(self):
        output = self.directory / "existing"
        output.mkdir()
        protected = output / "existing_results.txt"
        protected.write_text("preserve this experiment")
        with self.assertRaises(SystemExit) as error:
            self.run_training(output, "--architecture", "resnet1d")
        self.assertEqual(error.exception.code, 2)
        self.assertEqual(protected.read_text(), "preserve this experiment")
        self.assertEqual(list(output.iterdir()), [protected])

    def test_tempered_weights_preserve_legacy_and_allow_unweighted_loss(self):
        counts = np.array([100, 10, 20, 2, 8])
        inverse = counts.sum() / (5 * counts)
        np.testing.assert_allclose(training.training_class_weights(counts), inverse)
        np.testing.assert_allclose(training.training_class_weights(counts, 0.5), np.sqrt(inverse))
        np.testing.assert_array_equal(training.training_class_weights(counts, 0), np.ones(5))
        for invalid in (-.1, 1.1, float("nan"), float("inf")):
            with self.subTest(power=invalid), self.assertRaises(ValueError):
                training.training_class_weights(counts, invalid)
        for invalid in ([1, 2, 3, 4, 0], [1, 2, 3, 4], [1, 2, 3, 4, float("nan")]):
            with self.subTest(counts=invalid), self.assertRaises(ValueError):
                training.training_class_weights(invalid)

    def test_tuned_training_records_config_and_reloads_probabilities(self):
        output = self.directory / "tuned"
        self.run_training(output, "--architecture", "resnet1d", "--epochs", "2",
                          "--class-weight-power", "0.5", "--optimizer", "adamw",
                          "--weight-decay", "0.0001", "--scheduler", "cosine",
                          "--minimum-learning-rate", "0.00001", "--dropout", "0.1",
                          "--gradient-clip", "1")
        manifest = json.loads((output / "manifest.json").read_text())
        history = json.loads((output / "history.json").read_text())
        self.assertEqual(manifest["class_weight_power"], .5)
        self.assertEqual(manifest["optimizer"], "AdamW")
        self.assertEqual(manifest["weight_decay"], .0001)
        self.assertEqual(manifest["scheduler"], "cosine")
        self.assertEqual(manifest["gradient_clip"], 1)
        self.assertEqual(manifest["model_config"], {"dropout": .1})
        self.assertLess(history[1]["learning_rate"], history[0]["learning_rate"])
        self.assertTrue(all(np.isfinite(item["train_loss"]) for item in history))
        model, checkpoint = load_checkpoint(output / "resnet1d.pt")
        self.assertEqual(checkpoint["model_config"], {"dropout": .1})
        with np.load(output / "split.npz", allow_pickle=False) as saved:
            validation = saved["validation"]
        with np.load(output / "resnet1d_probabilities.npz", allow_pickle=False) as probabilities:
            self.assertEqual(probabilities.files, ["validation"])
            np.testing.assert_allclose(probabilities["validation"],
                                       predict_cnn(model, self.x[validation], "cpu"), atol=1e-7)

    def test_invalid_tuning_settings_fail_before_creating_run(self):
        cases = [("--class-weight-power", "1.1"), ("--weight-decay", "-0.1"),
                 ("--gradient-clip", "nan"), ("--dropout", "1"),
                 ("--scheduler", "cosine", "--minimum-learning-rate", "0.1")]
        for i, options in enumerate(cases):
            output = self.directory / f"invalid_tuning_{i}"
            with self.subTest(options=options), self.assertRaises(SystemExit):
                self.run_training(output, "--architecture", "resnet1d", *options)
            self.assertFalse(output.exists())

    def test_se_resnet_configuration_reloads_and_never_predicts_test(self):
        original_predict = training.predict_cnn

        def validation_only(model, rows, *args, **kwargs):
            self.assertEqual(len(rows), 5, "SE-ResNet must default to validation-only inference.")
            return original_predict(model, rows, *args, **kwargs)

        cases = [([], {"dropout": .1, "base_channels": 32, "pool_bins": 4}),
                 (["--base-channels", "16", "--pool-bins", "1"],
                  {"dropout": .1, "base_channels": 16, "pool_bins": 1})]
        for index, (options, expected_config) in enumerate(cases):
            with self.subTest(config=expected_config):
                output = self.directory / f"attention_{index}"
                with patch.object(training, "predict_cnn", side_effect=validation_only):
                    self.run_training(output, "--architecture", "se_resnet1d", *options)
                model, checkpoint = load_checkpoint(output / "se_resnet1d.pt")
                self.assertEqual(checkpoint["architecture"], "se_resnet1d")
                self.assertEqual(checkpoint["model_config"], expected_config)
                manifest = json.loads((output / "manifest.json").read_text())
                history = json.loads((output / "history.json").read_text())
                result = json.loads((output / "se_resnet1d_validation_metrics.json").read_text())
                self.assertEqual(manifest["model_config"], expected_config)
                self.assertFalse(manifest["test_evaluated"])
                self.assertEqual(manifest["evaluation_requested"], "validation_only")
                self.assertFalse((output / "se_resnet1d_metrics.json").exists())
                for field in ("validation_macro_precision", "validation_macro_recall",
                              "validation_s_f1", "validation_f_f1"):
                    self.assertGreaterEqual(history[0][field], 0)
                    self.assertLessEqual(history[0][field], 1)
                    self.assertAlmostEqual(manifest[field], history[0][field])
                self.assertAlmostEqual(history[0]["validation_macro_precision"],
                                       result["per_class"]["macro avg"]["precision"])
                with np.load(output / "split.npz", allow_pickle=False) as saved:
                    val = saved["validation"]
                with np.load(output / "se_resnet1d_probabilities.npz", allow_pickle=False) as probabilities:
                    self.assertEqual(probabilities.files, ["validation"])
                    np.testing.assert_allclose(probabilities["validation"],
                                               predict_cnn(model, self.x[val], "cpu"), atol=1e-7)

    def test_invalid_or_inapplicable_attention_settings_preserve_outputs(self):
        cases = [("se_resnet1d", "--base-channels", "8"),
                 ("se_resnet1d", "--pool-bins", "3"),
                 ("resnet1d", "--base-channels", "16"),
                 ("cnn", "--pool-bins", "4")]
        for index, (architecture, *options) in enumerate(cases):
            output = self.directory / f"invalid_attention_{index}"
            with self.subTest(architecture=architecture, options=options), self.assertRaises(SystemExit):
                self.run_training(output, "--architecture", architecture, *options)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
