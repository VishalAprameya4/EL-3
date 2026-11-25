import tempfile
import unittest
from pathlib import Path
import zipfile

from src.finance_labeling import parse_sentiment, prompt_for_sentence
from src.finance_laya_task import QUESTION_ID, to_laya_training_row
from src.financial_phrasebank import (
    ARCHIVE_MEMBER,
    build_manifest_rows,
    manifest_summary,
    validate_manifest_rows,
)


class FinancialPhraseBankManifestTests(unittest.TestCase):
    def make_archive(self, path: Path) -> None:
        records = "\r\n".join(
            (
                "A profit increase was reported.@positive",
                "A profit increase was reported.@positive",
                "The results were unchanged.@neutral",
                "The company reported a loss.@negative",
            )
        ) + "\r\n"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr(ARCHIVE_MEMBER, records.encode("iso-8859-1"))

    def test_manifest_is_stable_and_keeps_duplicates_in_one_split(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            archive_path = Path(temporary_directory) / "FinancialPhraseBank-v1.0.zip"
            self.make_archive(archive_path)
            first = build_manifest_rows(archive_path)
            second = build_manifest_rows(archive_path)

        self.assertEqual(first, second)
        self.assertEqual(4, len(first))
        duplicate_rows = [row for row in first if row["sentence"] == "A profit increase was reported."]
        self.assertEqual(2, len(duplicate_rows))
        self.assertEqual(1, len({row["sentence_group_id"] for row in duplicate_rows}))
        self.assertEqual(1, len({row["split"] for row in duplicate_rows}))
        self.assertEqual(2, len({row["item_id"] for row in duplicate_rows}))
        validate_manifest_rows(first)

    def test_summary_counts_duplicate_groups(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            archive_path = Path(temporary_directory) / "FinancialPhraseBank-v1.0.zip"
            self.make_archive(archive_path)
            summary = manifest_summary(build_manifest_rows(archive_path))

        self.assertEqual(4, summary["rows"])
        self.assertEqual(3, summary["unique_sentence_groups"])
        self.assertEqual(1, summary["duplicate_sentence_groups"])
        self.assertEqual(1, summary["duplicate_rows"])


class FinancialPhraseBankLabelParserTests(unittest.TestCase):
    def test_accepts_only_one_exact_sentiment_word(self):
        self.assertEqual("positive", parse_sentiment(" positive\n"))
        self.assertEqual("neutral", parse_sentiment("NEUTRAL"))
        self.assertIsNone(parse_sentiment("positive."))
        self.assertIsNone(parse_sentiment("The answer is negative"))
        self.assertIsNone(parse_sentiment(None))

    def test_prompt_uses_only_the_source_sentence(self):
        messages = prompt_for_sentence("Revenue grew by 10%.")
        self.assertEqual("system", messages[0]["role"])
        self.assertIn("Revenue grew by 10%.", messages[1]["content"])
        self.assertIn("exactly one lowercase word", messages[1]["content"])


class FinanceLayaTaskTests(unittest.TestCase):
    def test_exported_state_excludes_post_generation_fields(self):
        record = {
            "split": "train",
            "runtime_status": "success",
            "parse_status": "parsed",
            "correctness_label": 0,
            "laya_input": "The company reported a loss.",
            "gold_sentiment": "negative",
            "raw_response": "neutral",
        }
        row = to_laya_training_row(record)

        self.assertEqual("The company reported a loss.", row["state"])
        self.assertEqual(False, row["expected"][QUESTION_ID])
        self.assertEqual({"state", "questions", "expected"}, set(row))

    def test_test_split_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "held-out test"):
            to_laya_training_row(
                {
                    "split": "test",
                    "runtime_status": "success",
                    "parse_status": "parsed",
                    "correctness_label": 1,
                    "laya_input": "A sentence.",
                }
            )


if __name__ == "__main__":
    unittest.main()
