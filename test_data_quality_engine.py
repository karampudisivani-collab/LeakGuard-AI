import unittest
import pandas as pd

from data_quality_engine import profile_dataset, normalise_column_name


class DataQualityEngineTests(unittest.TestCase):
    def test_header_normalisation_and_alias_mapping(self):
        df = pd.DataFrame({
            "Transaction Date": ["2026-01-01"],
            "Supplier Name": ["ABC"],
            "Qty": ["2"],
            "Unit Price": ["₹10.00"],
            "Total Amount": ["20.00"],
        })
        report = profile_dataset(df)
        self.assertEqual(report["canonical_columns"]["Transaction Date"], "date")
        self.assertEqual(report["canonical_columns"]["Supplier Name"], "vendor_name")
        self.assertEqual(report["canonical_columns"]["Qty"], "quantity")

    def test_numeric_parse_failures_are_reported(self):
        df = pd.DataFrame({
            "quantity": ["2", "three", "4"],
            "unit_price": ["10.00", "₹12.50", "15.00"],
            "total_amount": ["20", "25", "60"],
        })
        report = profile_dataset(df)
        self.assertGreaterEqual(report["parse_failure_cells"], 1)
        self.assertIn("Type consistency", set(report["issues"]["Category"]))

    def test_negative_amounts_are_review_signals_not_removed(self):
        df = pd.DataFrame({
            "quantity": [1, 1, 1],
            "unit_price": [10, 10, 10],
            "total_amount": [10, -10, 10],
        })
        report = profile_dataset(df)
        self.assertIn("Domain validation", set(report["issues"]["Category"]))
        self.assertEqual(df.loc[1, "total_amount"], -10)

    def test_duplicate_transaction_ids_are_reported(self):
        df = pd.DataFrame({
            "transaction_id": ["T1", "T1", "T2"],
            "quantity": [1, 2, 1],
            "unit_price": [10, 10, 10],
            "total_amount": [10, 20, 10],
        })
        report = profile_dataset(df)
        duplicate_issues = report["issues"][
            report["issues"]["Category"] == "Identifier duplication"
        ]
        self.assertFalse(duplicate_issues.empty)
        self.assertEqual(int(duplicate_issues.iloc[0]["Affected records"]), 2)

    def test_arithmetic_mismatch_is_contextual_warning(self):
        df = pd.DataFrame({
            "quantity": [1, 2, 3],
            "unit_price": [10, 10, 10],
            "total_amount": [10, 25, 30],
        })
        report = profile_dataset(df)
        reconciliation = report["issues"][
            report["issues"]["Category"] == "Reconciliation"
        ]
        self.assertEqual(int(reconciliation.iloc[0]["Affected records"]), 1)

    def test_source_dataframe_is_not_modified(self):
        df = pd.DataFrame({"Qty": ["1", "bad"], "Total Amount": ["10", "20"]})
        before = df.copy(deep=True)
        profile_dataset(df)
        pd.testing.assert_frame_equal(df, before)

    def test_empty_dataset_returns_guidance(self):
        report = profile_dataset(pd.DataFrame())
        self.assertEqual(report["grade"], "No data")
        self.assertIn("Upload a non-empty table.", report["recommendations"])

    def test_normalise_column_name(self):
        self.assertEqual(normalise_column_name(" Invoice / Number "), "invoice_number")


if __name__ == "__main__":
    unittest.main()
