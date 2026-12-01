"""CPU checks for Task 100 (monitor_adjustment) in the decision comparison.

Task 100 authors articulated-monitor preferences. This pins the fix that made
its personas scorcable by the comparison harness: discrete decision keys,
deterministic prompts, and cross-persona rejection.
"""

from pathlib import Path
import unittest

from persona_bridge.fleet_compare import load_cases, score_case

REPO_ROOT = Path(__file__).resolve().parents[1]
TASK_DIR = REPO_ROOT / "tasks" / "monitor_adjustment"


class Task100ComparisonTest(unittest.TestCase):
    def setUp(self):
        self.cases = load_cases(tasks=(100,), personas=("A", "B", "C"),
                                repo_root=REPO_ROOT)

    def test_every_persona_builds_a_case(self):
        self.assertEqual([c["case_id"] for c in self.cases],
                         ["task-100/A", "task-100/B", "task-100/C"])
        for case in self.cases:
            self.assertEqual(case["folder"], "monitor_adjustment")
            self.assertEqual(sorted(case["expected"]), ["screen_faces", "tilt"])
            for value in case["expected"].values():
                self.assertTrue(isinstance(value, str) and value.strip(),
                                f"{case['case_id']} has an empty preference value")

    def test_prompts_are_deterministic_and_persona_specific(self):
        again = load_cases(tasks=(100,), personas=("A", "B", "C"),
                           repo_root=REPO_ROOT)
        hashes = [c["prompt_sha256"] for c in self.cases]
        self.assertEqual(hashes, [c["prompt_sha256"] for c in again])
        self.assertEqual(len(set(hashes)), 3, "personas must not share a prompt")

    def test_authored_decisions_pass_their_own_case(self):
        for case in self.cases:
            scored = score_case(case["expected"], dict(case["expected"]))
            self.assertEqual(scored["outcome"], "PASS", case["case_id"])
            self.assertEqual(scored["matched"], scored["total"], case["case_id"])

    def test_another_personas_decisions_never_fully_pass(self):
        for case in self.cases:
            for other in self.cases:
                if other is case:
                    continue
                scored = score_case(case["expected"], dict(other["expected"]))
                self.assertNotEqual(scored["outcome"], "PASS",
                                    f"{other['case_id']} decisions passed {case['case_id']}")

    def test_decisions_match_the_authored_persona_text(self):
        text = (TASK_DIR / "config" / "personas.json").read_text(encoding="utf-8")
        self.assertIn('"seated position"', text)
        self.assertIn('"collaborator on the right"', text)
        self.assertIn('"farther upward"', text)


if __name__ == "__main__":
    unittest.main()
