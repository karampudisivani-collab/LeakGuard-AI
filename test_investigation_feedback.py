import tempfile
import unittest
from pathlib import Path

import pandas as pd

from investigation_feedback import (
    load_feedback, load_labeled_examples, make_dataset_id, save_feedback,
)


class InvestigatorFeedbackTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.db = Path(self.temp.name) / "feedback.sqlite"
        self.source = pd.DataFrame({"transaction_id": ["T1", "T2"], "amount": [100, 200]})
        self.dataset_id = make_dataset_id(self.source)

    def tearDown(self):
        self.temp.cleanup()

    def save(self, label, row=0):
        save_feedback(
            dataset_id=self.dataset_id, source_row_index=row,
            transaction={"transaction_id": f"T{row + 1}", "total_amount": 100},
            label_name=label, reviewer="Reviewer A", notes="Checked against source",
            db_path=self.db,
        )

    def test_verified_labels_export_and_pending_excluded(self):
        self.save("Confirmed leakage", 0)
        self.save("Legitimate transaction", 1)
        self.save("Needs further investigation", 2)
        labeled = load_labeled_examples(self.db)
        self.assertEqual(sorted(labeled["leakage_label"].tolist()), [0, 1])
        self.assertEqual(len(load_feedback(self.db)), 3)

    def test_re_review_updates_same_case_not_duplicate(self):
        self.save("Confirmed leakage", 0)
        self.save("Legitimate transaction", 0)
        self.assertEqual(len(load_feedback(self.db)), 1)
        self.assertEqual(load_labeled_examples(self.db).iloc[0]["leakage_label"], 0)

    def test_reviewer_required(self):
        with self.assertRaises(ValueError):
            save_feedback(
                dataset_id=self.dataset_id, source_row_index=0,
                transaction={"transaction_id": "T1"},
                label_name="Confirmed leakage", reviewer=" ", db_path=self.db,
            )


if __name__ == "__main__":
    unittest.main()
