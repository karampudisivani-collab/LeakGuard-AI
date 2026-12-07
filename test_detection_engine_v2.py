import unittest
import pandas as pd

from detection_engine_v2 import DetectionConfig, detect_leakage, detection_summary


class HybridDetectionTests(unittest.TestCase):
    def test_small_dataset_skips_ml_but_keeps_rules(self):
        data = pd.DataFrame({
            "transaction_id": ["A", "A", "C"],
            "vendor_id": ["V1", "V1", "V2"],
            "product_id": ["P1", "P1", "P2"],
            "quantity": [2, 2, 1],
            "unit_price": [10, 10, 5],
            "total_amount": [20, 20, 9],
        })
        result, meta = detect_leakage(data)
        self.assertEqual(meta["model_status"], "skipped")
        self.assertTrue(result.loc[0, "rule_duplicate_id"])
        self.assertTrue(result.loc[1, "rule_duplicate_id"])
        self.assertTrue(result.loc[2, "rule_amount_mismatch"])
        self.assertGreaterEqual(result.loc[2, "risk_score"], 80)
        self.assertEqual(result.loc[2, "potential_exposure"], 4)

    def test_sample_dataset_trains_isolation_forest(self):
        data = pd.read_csv("sample_transactions.csv")
        result, meta = detect_leakage(data)
        self.assertEqual(len(result), len(data))
        self.assertEqual(meta["model_status"], "trained")
        self.assertTrue(result["risk_score"].between(0, 100).all())
        self.assertTrue(result["risk_level"].notna().all())
        self.assertIn("ml_flag", result.columns)
        self.assertIn("evidence", result.columns)

    def test_statistical_or_ml_only_does_not_create_financial_exposure(self):
        data = pd.DataFrame({
            "transaction_id": [f"T{i}" for i in range(10)],
            "vendor_id": ["V1"] * 10,
            "product_id": ["P1"] * 10,
            "quantity": list(range(1, 11)),
            "unit_price": [10] * 9 + [11],
            "total_amount": [10 * i for i in range(1, 10)] + [110],
        })
        result, _ = detect_leakage(data)
        self.assertTrue((result["potential_exposure"] == 0).all())

    def test_invalid_weights_are_rejected(self):
        data = pd.read_csv("sample_transactions.csv").head(40)
        with self.assertRaises(ValueError):
            detect_leakage(data, DetectionConfig(rule_weight=0.5, iqr_weight=0.2, ml_weight=0.2))

    def test_summary_is_consistent(self):
        data = pd.read_csv("sample_transactions.csv")
        result, _ = detect_leakage(data)
        summary = detection_summary(result)
        self.assertEqual(summary["transactions"], len(data))
        self.assertEqual(summary["flagged"], int(result["risk_score"].ge(30).sum()))


    def test_raw_total_amount_is_not_an_anomaly_feature(self):
        data = pd.read_csv("sample_transactions.csv")
        result, meta = detect_leakage(data)
        self.assertNotIn("total_amount", meta.get("anomaly_features", []))
        self.assertFalse(meta["raw_total_amount_used_for_anomaly_detection"])
        self.assertNotIn("total_amount", meta["iqr_bounds"])

    def test_quantity_is_compared_within_product(self):
        data = pd.DataFrame({
            "transaction_id": [f"T{i}" for i in range(12)],
            "product_id": ["RICE"] * 6 + ["OIL"] * 6,
            "quantity": [10, 10, 10, 10, 10, 100] + [1, 1, 1, 1, 1, 10],
            "unit_price": [20] * 6 + [100] * 6,
            "total_amount": [200, 200, 200, 200, 200, 2000] +
                            [100, 100, 100, 100, 100, 1000],
        })
        result, _ = detect_leakage(data)
        self.assertAlmostEqual(
            result.loc[5, "quantity_deviation_pct"],
            result.loc[11, "quantity_deviation_pct"],
            places=6,
        )
        self.assertGreater(result.loc[5, "quantity_deviation_pct"], 0)

    def test_unit_price_rule_is_product_specific(self):
        data = pd.DataFrame({
            "transaction_id": [f"T{i}" for i in range(12)],
            "product_id": ["A"] * 6 + ["B"] * 6,
            "quantity": [1] * 12,
            "unit_price": [10, 10, 10, 10, 10, 20] +
                          [100, 100, 100, 100, 100, 200],
            "total_amount": [10, 10, 10, 10, 10, 20] +
                            [100, 100, 100, 100, 100, 200],
        })
        result, _ = detect_leakage(data)
        self.assertTrue(result.loc[5, "rule_high_product_price"])
        self.assertTrue(result.loc[11, "rule_high_product_price"])
        self.assertGreaterEqual(result.loc[5, "risk_score"], 60)
        self.assertGreaterEqual(result.loc[11, "risk_score"], 60)


if __name__ == "__main__":
    unittest.main(verbosity=2)
