import unittest
from utils import compare_dynamic_skills, calculate_weighted_skill_coverage

class DynamicSkillAliasTests(unittest.TestCase):
    def test_exact_and_alias_matches(self):
        resume = "Technical Skills: Networking, TCP IP, firewall configuration."
        result = compare_dynamic_skills(resume, ["Networking", "TCP/IP", "Firewall", "DNS"])
        self.assertEqual(result["matched_skills"], ["Networking", "TCP/IP", "Firewall"])
        self.assertEqual(result["missing_skills"], ["DNS"])

    def test_case_and_spacing(self):
        result = compare_dynamic_skills("Experience with PYTHON and computer networking.", ["Python", "Networking"])
        self.assertEqual(len(result["matched_skills"]), 2)

    def test_weighted_score_uses_role_profile_skill_sets(self):
        result = calculate_weighted_skill_coverage(["Networking"], ["Firewall", "TCP/IP"])
        self.assertEqual(result["weighted_skill_coverage"], 33.3)
        self.assertEqual(result["earned_points"], 3)
        self.assertEqual(result["possible_points"], 9)

if __name__ == "__main__":
    unittest.main()
