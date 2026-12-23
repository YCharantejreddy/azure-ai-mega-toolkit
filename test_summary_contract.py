"""Run with python -m unittest -v test_summary_contract."""
import unittest
from types import SimpleNamespace as Record

from summary_contract import read_summary, sentence_count


class SummaryTests(unittest.TestCase):
    def test_default(self):
        self.assertEqual(sentence_count(None), 3)

    def test_limits(self):
        for n in range(1, 11):
            self.assertEqual(sentence_count(str(n)), n)

    def test_invalid(self):
        for raw in ("", "0", "-1", "11", "1.5", "three", " "):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                sentence_count(raw)

    def test_extractive_preserves_order(self):
        parts = [Record(text=" Ticket opened. "), Record(text=""), Record(text="Service restored.")]
        result = Record(kind="ExtractiveSummarization", sentences=parts)
        self.assertEqual(read_summary([[], [result]], "extractive"),
                         {"summary": "Ticket opened. Service restored."})

    def test_abstractive(self):
        result = Record(kind="AbstractiveSummarization", summaries=[Record(text="Recovered.")])
        self.assertEqual(read_summary([[result]], "abstractive"), {"summary": "Recovered."})

    def test_no_false_success(self):
        for pages in ([], [[Record(kind="Other")]],
                      [[Record(kind="ExtractiveSummarization", sentences=[Record(text="  ")])]]):
            self.assertEqual(set(read_summary(pages, "extractive")), {"error"})

    def test_document_error(self):
        for result in (Record(is_error=True), Record(error="internal details")):
            response = read_summary([[result]], "extractive")
            self.assertEqual(set(response), {"error"})
            self.assertNotIn("internal details", response["error"])


if __name__ == "__main__":
    unittest.main()
