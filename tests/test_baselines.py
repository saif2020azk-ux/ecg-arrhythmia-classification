"""Regression coverage for serializable experiment provenance."""
import importlib.util
import json
import unittest

from ecg_pipeline import ROOT

spec = importlib.util.spec_from_file_location('baseline_training', ROOT / '03_train_baselines.py')
baselines = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baselines)


class BaselineReportingTests(unittest.TestCase):
    def test_xgboost_missing_value_sentinel_is_valid_strict_json(self):
        class Estimator:
            def get_params(self):
                return {'missing': float('nan'), 'n_estimators': 400, 'max_depth': 5}
        described = baselines.describe_parameters(Estimator())
        encoded = json.dumps(described, allow_nan=False)
        self.assertEqual(json.loads(encoded)['missing'], 'NaN (missing-value sentinel)')
        self.assertEqual(described['n_estimators'], 400)


if __name__ == '__main__':
    unittest.main()
