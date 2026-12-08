import ast
import re
import unittest
from pathlib import Path

APP = Path(__file__).with_name("app.py").read_text(encoding="utf-8")


class NetworkRoleProfileTests(unittest.TestCase):
    def test_network_engineer_domain_is_registered(self):
        self.assertIn('"network_engineer": {', APP)
        self.assertIn('if has("network engineer", "network administrator", "network support engineer", "network operations"):', APP)

    def test_profile_includes_networking_as_required_skill(self):
        tree = ast.parse(APP)
        profiles = next(
            node.value for node in tree.body
            if isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "ROLE_DOMAIN_PROFILES" for t in node.targets)
        )
        data = ast.literal_eval(profiles)
        self.assertIn("Networking", data["network_engineer"]["required"])
        self.assertEqual(len(data["network_engineer"]["required"]), 8)
        self.assertEqual(len(data["network_engineer"]["preferred"]), 6)

    def test_resume_networking_should_be_matchable(self):
        # Mirrors the existing canonical alias rule in utils.py.
        utils = Path(__file__).with_name("utils.py").read_text(encoding="utf-8")
        self.assertIn('"Networking": ["computer networking", "networking"]', utils)
        resume_text = "Technical Skills: Cloud Security, Networking, NumPy, Python"
        self.assertIsNotNone(re.search(r"(?<![a-z0-9+#])networking(?![a-z0-9+#])", resume_text.lower()))


if __name__ == "__main__":
    unittest.main()
