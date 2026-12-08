import unittest
import pandas as pd

from data_normalization import build_normalization_preview


class NormalizationPreviewTests(unittest.TestCase):
    def test_source_dataframe_is_not_modified(self):
        source = pd.DataFrame({"Supplier Name": [" A ", "B"], "Qty": ["2", "3"]})
        before = source.copy(deep=True)
        build_normalization_preview(source)
        pd.testing.assert_frame_equal(source, before)

    def test_aliases_and_numeric_values_are_proposed(self):
        source = pd.DataFrame({
            "Supplier Name": ["Vendor A", "Vendor B"],
            "Qty": ["1,000", "2,000"],
            "Rate": ["₹12.50", "₹13.00"],
        })
        result = build_normalization_preview(source)
        self.assertIn("vendor_name", result["proposed"].columns)
        self.assertIn("quantity", result["proposed"].columns)
        self.assertIn("unit_price", result["proposed"].columns)
        self.assertEqual(float(result["proposed"]["quantity"].iloc[0]), 1000.0)
        self.assertEqual(float(source["Qty"].iloc[0].replace(",", "")), 1000.0)

    def test_missing_values_are_not_imputed(self):
        source = pd.DataFrame({"Quantity": ["1", "", "3"]})
        result = build_normalization_preview(source)
        self.assertTrue(pd.isna(result["proposed"]["quantity"].iloc[1]))

    def test_unrecognised_text_is_preserved(self):
        source = pd.DataFrame({"Notes": ["  check invoice  ", "pending"]})
        result = build_normalization_preview(source)
        self.assertEqual(result["proposed"]["notes"].iloc[0], "check invoice")


if __name__ == "__main__":
    unittest.main()
