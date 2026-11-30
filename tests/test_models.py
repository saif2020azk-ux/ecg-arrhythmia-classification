"""Numerical and input-contract checks for the compact residual network."""
import io
import unittest

import torch

from ecg_models import ECGResNet1D, ECGSEResNet1D


class ResNetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_training_pass_produces_finite_logits_and_gradients(self):
        torch.manual_seed(7)
        model = ECGResNet1D().train()
        logits = model(torch.rand(5, 1, 187))
        self.assertEqual(tuple(logits.shape), (5, 5))
        self.assertTrue(torch.isfinite(logits).all())
        loss = torch.nn.functional.cross_entropy(logits, torch.arange(5))
        loss.backward()
        for name, parameter in model.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
        self.assertGreater(float(model.stem[0].weight.grad.abs().sum()), 0)

    def test_single_beat_eval_is_deterministic_and_returns_logits(self):
        model = ECGResNet1D().eval()
        x = torch.rand(1, 1, 187)
        with torch.inference_mode():
            first, second = model(x), model(x)
        self.assertEqual(tuple(first.shape), (1, 5))
        torch.testing.assert_close(first, second, rtol=0, atol=0)
        self.assertTrue(torch.isfinite(first).all())
        # A softmax belongs to inference, not the training architecture.
        self.assertFalse(any(isinstance(layer, torch.nn.Softmax) for layer in model.modules()))

    def test_projection_connections_align_odd_temporal_lengths(self):
        model = ECGResNet1D().eval()
        x = torch.rand(2, 16, 187)
        with torch.inference_mode():
            for block in model.blocks:
                self.assertEqual(block.main(x).shape, block.shortcut(x).shape)
                x = block(x)
        self.assertEqual(tuple(x.shape), (2, 64, 47))

    def test_invalid_input_shapes_fail_with_contract_error(self):
        model = ECGResNet1D().eval()
        for shape in ((1, 187), (2, 2, 187), (2, 1, 186), (2, 1, 188), (0, 1, 187)):
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, "batch, 1, 187"):
                model(torch.zeros(shape))

    def test_invalid_constructor_configuration_is_rejected(self):
        for dropout in (-0.1, 1, float("nan"), float("inf"), True, "0.3"):
            with self.subTest(dropout=dropout), self.assertRaises(ValueError):
                ECGResNet1D(dropout=dropout)
        for classes in (0, 1, 5.5, True, "5"):
            with self.subTest(num_classes=classes), self.assertRaises(ValueError):
                ECGResNet1D(num_classes=classes)


class SEResNetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_channel_attention_model_has_finite_training_gradients(self):
        torch.manual_seed(19)
        model = ECGSEResNet1D().train()
        logits = model(torch.rand(5, 1, 187))
        self.assertEqual(tuple(logits.shape), (5, 5))
        self.assertTrue(torch.isfinite(logits).all())
        torch.nn.functional.cross_entropy(logits, torch.arange(5)).backward()
        for name, parameter in model.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
        gate_weight = model.blocks[0].attention.scale[1].weight
        self.assertGreater(float(gate_weight.grad.abs().sum()), 0)
        features = torch.rand(2, 128, 47, requires_grad=True)
        output_weights = torch.rand(2, 128, 4)
        pooled = model.pool(features)
        reference = torch.nn.functional.adaptive_avg_pool1d(features, 4)
        actual_gradient, = torch.autograd.grad((pooled * output_weights).sum(), features)
        reference_gradient, = torch.autograd.grad((reference * output_weights).sum(), features)
        torch.testing.assert_close(pooled, reference)
        torch.testing.assert_close(actual_gradient, reference_gradient)

    def test_attention_gates_shortcuts_and_temporal_pooling(self):
        for width in (16, 32):
            for bins in (1, 4):
                with self.subTest(width=width, bins=bins), torch.inference_mode():
                    model = ECGSEResNet1D(base_channels=width, pool_bins=bins).eval()
                    x = model.stem(torch.rand(1, 1, 187))
                    for block in model.blocks:
                        original = x.clone()
                        main = block.main(x)
                        gates = block.attention.scale(main)
                        self.assertEqual(tuple(gates.shape), (1, main.shape[1], 1))
                        self.assertTrue(((gates >= 0) & (gates <= 1)).all())
                        self.assertEqual(main.shape, block.shortcut(x).shape)
                        output = block(x)
                        torch.testing.assert_close(x, original, rtol=0, atol=0)
                        x = output
                    self.assertEqual(tuple(x.shape), (1, 4 * width, 47))
                    pooled = model.pool(x)
                    torch.testing.assert_close(pooled, torch.nn.functional.adaptive_avg_pool1d(x, bins))
                    self.assertEqual(tuple(pooled.shape), (1, 4 * width, bins))
                    self.assertEqual(tuple(model.classifier(pooled).shape), (1, 5))

    def test_single_beat_checkpoint_roundtrip_reproduces_raw_logits(self):
        config = {"dropout": .1, "base_channels": 16, "pool_bins": 4}
        model = ECGSEResNet1D(**config).eval()
        x = torch.rand(1, 1, 187)
        with torch.inference_mode():
            expected = model(x)
        buffer = io.BytesIO()
        torch.save({"model_config": config, "state_dict": model.state_dict()}, buffer)
        buffer.seek(0)
        checkpoint = torch.load(buffer, weights_only=True)
        restored = ECGSEResNet1D(**checkpoint["model_config"]).eval()
        restored.load_state_dict(checkpoint["state_dict"])
        with torch.inference_mode():
            actual = restored(x)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertFalse(any(isinstance(layer, torch.nn.Softmax) for layer in restored.modules()))

    def test_invalid_configuration_and_input_fail_explicitly(self):
        cases = [{"dropout": value} for value in (-.1, 1, float("nan"), float("inf"), True, "0.1")]
        cases += [{"base_channels": value} for value in (0, 8, 64, 16.0, True, "32")]
        cases += [{"pool_bins": value} for value in (0, 2, 4.0, True, "4")]
        cases += [{"num_classes": value} for value in (1, 5.0, True, "5")]
        for config in cases:
            with self.subTest(config=config), self.assertRaises(ValueError):
                ECGSEResNet1D(**config)
        model = ECGSEResNet1D().eval()
        for shape in ((1, 187), (2, 2, 187), (2, 1, 186), (2, 1, 188), (0, 1, 187)):
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, "batch, 1, 187"):
                model(torch.zeros(shape))


if __name__ == "__main__":
    unittest.main()
