import json
import unittest
from quality import FIXTURE, score


class Scorecard(unittest.TestCase):
    def setUp(self):
        cases = [json.loads(line) for line in FIXTURE.read_text().splitlines()]
        self.run_data = dict(
            variant=dict(sha256="0"*64, template_sha256="1"*64,
                         quantization="Q4_K_M", reasoning="off",
                         backend="llamacpp", native_revision="fixture"),
            answers={case["id"]: {"status": "completed", "value": case["expected"]}
                     for case in cases},
        )

    def test_negative_cases_and_incomplete_answers(self):
        base = score(self.run_data)
        self.assertEqual(base["ranking"], dict(Assistant=100, Extraction=100, Tools=100))
        answers = self.run_data["answers"]
        answers["abstain"] = {"status": "refused"}
        answers["absent"] = {"status": "invalid"}
        answers["edit"] = {"status": "cancelled"}
        result = score(self.run_data, base)
        self.assertEqual(result["ranking"], dict(Assistant=50, Extraction=50, Tools=50))
        self.assertCountEqual(result["review_required"], ["abstain", "absent", "edit"])
        del answers["lookup"]
        with self.assertRaises(ValueError):
            score(self.run_data)

    def test_holdouts_never_influence_ranking_but_still_require_review(self):
        base = score(self.run_data)
        self.run_data["answers"]["missing_id"]["value"] = {"name": "lookup", "arguments": {"id": 1}}
        result = score(self.run_data, base)
        self.assertEqual(result["ranking"], base["ranking"])
        self.assertEqual(result["stats"]["holdout"]["Tools"]["score"], 0)
        self.assertEqual(result["review_required"], ["missing_id"])

    def test_no_credit_for_refusal_or_unknown_variant(self):
        for case in self.run_data["answers"]:
            self.run_data["answers"][case] = {"status": "refused"}
        self.assertEqual(score(self.run_data)["ranking"], dict(Assistant=0, Extraction=0, Tools=0))
        del self.run_data["variant"]["template_sha256"]
        with self.assertRaises(KeyError):
            score(self.run_data)


if __name__ == "__main__":
    unittest.main()
