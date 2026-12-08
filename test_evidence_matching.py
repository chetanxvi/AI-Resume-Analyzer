import unittest
from utils import build_skill_evidence_report


class EvidenceMatchingTests(unittest.TestCase):
    def test_explicit_skill_phrase_is_matched_with_sentence(self):
        report = build_skill_evidence_report(
            "Developed APIs using Python and Flask.",
            ["Python", "Flask"]
        )
        self.assertEqual(report["matched_count"], 2)
        self.assertTrue(all(x["snippets"] for x in report["items"]))

    def test_partial_multiword_skill(self):
        report = build_skill_evidence_report(
            "Worked with cloud infrastructure and computing workloads.",
            ["Cloud Computing"]
        )
        self.assertEqual(report["partial_count"], 1)
        self.assertEqual(report["items"][0]["status"], "Partial")

    def test_missing_skill_has_no_fabricated_evidence(self):
        report = build_skill_evidence_report(
            "Built a small website using HTML and CSS.",
            ["Kubernetes"]
        )
        self.assertEqual(report["missing_count"], 1)
        self.assertEqual(report["items"][0]["snippets"], [])

    def test_required_and_preferred_categories_are_preserved(self):
        report = build_skill_evidence_report(
            "Used Python for automation.",
            ["Python"], ["Docker"]
        )
        self.assertEqual([x["category"] for x in report["items"]], ["Required", "Preferred"])
        self.assertEqual(report["items"][1]["status"], "Missing")


if __name__ == "__main__":
    unittest.main()
