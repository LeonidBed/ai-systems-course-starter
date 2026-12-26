import json
import tempfile
import unittest
from pathlib import Path

from check_data import validate_dataset
from make_demo import write_demo


class DemoDataTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.data = Path(self.tmp.name) / "demo"
        write_demo(self.data)

    def test_six_groups_and_separate_oracle(self):
        report = validate_dataset(self.data, "demo")
        self.assertEqual(report["cases"], 6)
        self.assertEqual(set(report["groups"].values()), {1})
        cases = [json.loads(s) for s in (self.data / "cases_demo.jsonl").read_text(
            encoding="utf-8").splitlines()]
        self.assertTrue(all("action_code" not in case and "status" not in case
                            for case in cases))
        self.assertFalse(any("oracle" in p.name for p in
                             (self.data / "records.json", self.data / "policies.json")))

    def test_no_automatic_overwrite(self):
        before = (self.data / "cases_demo.jsonl").read_bytes()
        with self.assertRaises(FileExistsError):
            write_demo(self.data)
        self.assertEqual((self.data / "cases_demo.jsonl").read_bytes(), before)

    def test_duplicate_case_rejected(self):
        path = self.data / "cases_demo.jsonl"
        rows = path.read_text(encoding="utf-8").splitlines()
        rows[1] = rows[0]
        path.write_text("\n".join(rows) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "repeated id"):
            validate_dataset(self.data, "demo")

    def test_oracle_leak_in_case_rejected(self):
        path = self.data / "cases_demo.jsonl"
        rows = [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]
        rows[0]["action_code"] = "ESCALATE"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                        encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "case fields"):
            validate_dataset(self.data, "demo")

    def test_oracle_disagreement_rejected(self):
        path = self.data / "oracle_demo.jsonl"
        rows = [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]
        rows[0]["record_id"] = "R02"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                        encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Oracle target disagrees"):
            validate_dataset(self.data, "demo")

    def test_custom_domain_action_codes_are_allowed(self):
        policies_path = self.data / "policies.json"
        policies = json.loads(policies_path.read_text(encoding="utf-8"))
        policies[0]["allowed_codes"].append("SEND_TO_REVIEW")
        policies_path.write_text(json.dumps(policies, ensure_ascii=False),
                                 encoding="utf-8")
        self.assertEqual(validate_dataset(self.data, "demo")["policies"], 1)


if __name__ == "__main__":
    unittest.main()
