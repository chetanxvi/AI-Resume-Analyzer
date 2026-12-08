import unittest
from utils import build_skill_evidence_report, compare_dynamic_skills, calculate_weighted_skill_coverage

class NetworkEngineerSkillTests(unittest.TestCase):
    def test_packet_tracer_is_detected_as_tool_not_protocol(self):
        text = "Technical skills: Networking. Cisco Packet Tracer."
        report = build_skill_evidence_report(text, ["Networking", "TCP/IP"], ["Cisco Packet Tracer"])
        rows = {x["skill"]: x for x in report["items"]}
        self.assertEqual(rows["Networking"]["status"], "Matched")
        self.assertEqual(rows["TCP/IP"]["status"], "Missing")
        self.assertEqual(rows["Cisco Packet Tracer"]["status"], "Matched")

    def test_related_firewall_word_is_partial_not_matched(self):
        report = build_skill_evidence_report("Familiar with firewall concepts.", ["Firewall Configuration"])
        row = report["items"][0]
        self.assertEqual(row["status"], "Partial")
        self.assertTrue(row["snippets"])

    def test_explicit_aliases_match(self):
        result = compare_dynamic_skills("Worked with TCP IP, DNS and subnetting.", ["TCP/IP", "DNS", "IP Addressing and Subnetting"])
        self.assertEqual(len(result["matched_skills"]), 3)
        self.assertEqual(result["missing_skills"], [])

    def test_network_profile_weight_math(self):
        result = calculate_weighted_skill_coverage(["Networking"], ["TCP/IP", "DNS"], ["Cisco Packet Tracer"], ["Wireshark"])
        self.assertEqual(result["earned_points"], 4)
        self.assertEqual(result["possible_points"], 11)
        self.assertEqual(result["weighted_skill_coverage"], 36.4)

if __name__ == "__main__":
    unittest.main()
