import unittest
from onboarding import assess


def trial(i):
    return dict(version=1, participant=str(i), protocol="fresh", start_utc="2026-01-11T05:00:00Z",
                elapsed_ms=599999, build_ms=200000, download_ms=300000,
                model="qwen", device="desktop", bandwidth_mbps=50, errors=[],
                assistance=[], first_use=True, empty_cache=True, no_installed_model=True,
                offline_restart=True, correct_answer=True, existing_app=True)


class Onboarding(unittest.TestCase):
    def test_only_five_independent_unassisted_fresh_integrations_qualify(self):
        rows = [trial(i) for i in range(5)]
        self.assertTrue(assess(rows)["qualified"])
        self.assertFalse(assess(rows[:-1])["qualified"])
        for change in (dict(participant="1"), dict(first_use=False), dict(assistance=["hint"]),
                       dict(elapsed_ms=600000), dict(offline_restart=False), dict(protocol="bundle"),
                       dict(no_installed_model=False), dict(correct_answer=False)):
            report = assess([dict(rows[0], **change), *rows[1:]])
            self.assertFalse(report["qualified"], change)
            self.assertEqual(len(report["attempts"]), 5)

    def test_incomplete_and_failed_runs_remain_in_denominator(self):
        report = assess([dict(trial(0), elapsed_ms=None), dict(trial(1), correct_answer=False), trial(2)])
        self.assertEqual((report["successful"], report["total"]), (1, 3))
        self.assertFalse(report["qualified"])
