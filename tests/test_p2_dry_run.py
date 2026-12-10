"""
The P2 dry run (P2 design, section 9), switch off: the 60 SYNTHETIC questions
of tests/fixtures/p2_mix/ run through the whole path (tests/p2_mix.py), and
with GLASS_EARTH_P2_NUMERIC unset or false every payload, comment, sealed
record, prompt, worst case, reservation and spend line equals the golden
recorded from today's path (golden_off.json), byte for byte. Fake models, a
fake Metaculus and a virtual clock: nothing waits on the real clock, depends
on the time of day, spends or leaves this computer.
"""

import faulthandler
import json
from unittest import mock

# First: support refuses the network and keeps .env unread before anything else is imported.
from support import OfflineTestCase  # isort: skip

from p2_mix import (
    GOLDEN_FILE,
    MixAnswers,
    file_sha256,
    golden_differences,
    golden_view,
    load_answers,
    load_golden,
    load_questions,
    run_mix,
    site_problems,
)

# SHA-256 of golden_off.json with LF line endings, as tests/record_p2_golden.py
# printed it. A new recording must change this line, so it shows in review.
GOLDEN_SHA256 = "08a844c089d1cbfe11e4cc77eff2c91ad3de6bead965a4213ad90b84505b8ccc"
QUESTIONS = 60
# A hard limit on each test, in real seconds: a hang ends the run with a traceback.
HARD_LIMIT_SECONDS = 600


class SwitchOff(OfflineTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.golden = load_golden()

    def setUp(self):
        super().setUp()
        faulthandler.dump_traceback_later(HARD_LIMIT_SECONDS, exit=True)
        self.addCleanup(faulthandler.cancel_dump_traceback_later)

    def assert_as_golden(self, result):
        """Per question and field, text against text; a difference names the question and the field only."""
        self.assertEqual(result.exceptions, [])
        self.assertEqual(result.posted_twice, [])
        self.assertEqual(len(result.forecasts), QUESTIONS)
        differences = golden_differences(golden_view(result), self.golden)
        if differences:
            self.fail(f"Not as the golden: {', '.join(differences)}")

    def test_the_golden_file_is_the_pinned_one(self):
        self.assertEqual(
            file_sha256(GOLDEN_FILE),
            GOLDEN_SHA256,
            "golden_off.json is not the pinned recording; record it with tests/record_p2_golden.py "
            "and pin its new SHA-256 here",
        )
        self.assertEqual(len(self.golden["questions"]), QUESTIONS)

    def test_switch_off_reproduces_the_golden_byte_for_byte(self):
        result = run_mix(self, switch=None)
        self.assert_as_golden(result)
        # Today's prompts only: every forecast call was answered "live".
        self.assertEqual({kind for kinds in result.kinds.values() for kind in kinds}, {"live"})

    def test_switch_set_to_false_in_any_case_is_off(self):
        for value in ("false", " FALSE "):
            with self.subTest(value=value):
                self.assert_as_golden(run_mix(self, switch=value))

    def test_a_bad_floor_value_is_not_read_while_the_switch_is_off(self):
        self.assert_as_golden(run_mix(self, switch=None, floor="junk"))

    def test_with_the_switch_off_no_p2_code_runs(self):
        """P2's entry points replaced by stand-ins that raise: the off run is still the golden, and no P2 model is made."""
        import main
        import p2_numeric

        def refuse(*args, **kwargs):
            raise AssertionError("P2 code ran with the switch off")

        with (
            mock.patch.object(p2_numeric, "ask_member", refuse),
            mock.patch.object(p2_numeric, "pooled", refuse),
            mock.patch.object(p2_numeric, "p2_distribution", refuse),
            mock.patch.object(p2_numeric, "bounds_for", refuse),
            mock.patch.object(p2_numeric, "P2NumericDistribution", refuse),
            mock.patch.object(main.GlassEarthBot, "_p2_forecast_prompt", refuse),
        ):
            self.assert_as_golden(run_mix(self, switch=None))
        self.assertEqual(self.make_bot(publish=False)._p2_llms, {})


class TheMix(OfflineTestCase):
    """The fixtures are the mix the design lays out, and the helper's own rules hold."""

    def test_the_mix_is_sixty_synthetic_questions_in_the_planned_shares(self):
        questions = load_questions()
        answers = load_answers()
        self.assertEqual([q.id_of_question for q in questions], list(range(95001, 95061)))
        kinds = [q.get_api_type_name() for q in questions]
        self.assertEqual(
            {k: kinds.count(k) for k in set(kinds)},
            {"binary": 24, "multiple_choice": 8, "numeric": 14, "discrete": 10, "date": 4},
        )
        for q in questions:
            self.assertTrue(q.question_text.startswith("SYNTHETIC: "))
            self.assertTrue(answers[str(q.id_of_question)]["live"].startswith("SYNTHETIC reasoning for question"))
        by_id = {q.id_of_question: q for q in questions}
        self.assertEqual(by_id[95045].id_of_post, 9545)
        self.assertEqual(by_id[95046].id_of_post, 9545)
        self.assertEqual(
            {q: by_id[q].cdf_size - 1 for q in range(95047, 95057)},
            {95047: 11, 95048: 11, 95049: 11, 95050: 11, 95051: 40, 95052: 41, 95053: 60, 95054: 101,
             95055: 170, 95056: 21},
        )
        self.assertEqual([by_id[q].zero_point for q in (95042, 95043, 95044)], [0.0, 0.0, 0.0])
        self.assertEqual([len(by_id[q].options) for q in range(95025, 95033)], [3, 4, 5, 6, 3, 4, 5, 6])
        # Six re-asks are scripted (calculated): the P2 cases of the design's section 9.
        reasked = sorted(int(k) for k, v in answers.items() if v.get("p2_again") is not None)
        self.assertEqual(reasked, [95034, 95036, 95039, 95043, 95044, 95056])
        scripted = sorted(int(k) for k, v in answers.items() if v.get("p2_first") is not None)
        self.assertEqual(scripted, list(range(95033, 95057)))
        document = json.loads((GOLDEN_FILE.parent / "questions.json").read_text(encoding="utf-8"))
        self.assertIn("SYNTHETIC", document["about"])

    def test_the_fake_forecaster_tells_the_three_kinds_apart(self):
        self.assertEqual(MixAnswers.kind_of("x\nThere is a problem with your answer: y\nPercentile 99: XX"), "p2_again")
        self.assertEqual(MixAnswers.kind_of("Percentile 10: XX\nPercentile 99: XX"), "p2_first")
        self.assertEqual(MixAnswers.kind_of("Give one probability for each outcome below, as a percent"), "p2_first")
        self.assertEqual(MixAnswers.kind_of("Percentile 10: XX (lowest number value)\nPercentile 90: XX"), "live")

    def test_the_site_checker_follows_the_sites_rules(self):
        n = 10
        fine = [0.01 + 0.98 * i / n for i in range(n + 1)]
        self.assertEqual(site_problems(fine, open_lower=True, open_upper=True, outcomes=n), [])
        closed = [i / n for i in range(n + 1)]
        self.assertEqual(site_problems(closed, open_lower=False, open_upper=False, outcomes=n), [])
        self.assertTrue(site_problems(closed[:-1], open_lower=False, open_upper=False, outcomes=n))
        self.assertTrue(site_problems(fine, open_lower=False, open_upper=True, outcomes=n))
        self.assertTrue(site_problems(fine, open_lower=True, open_upper=False, outcomes=n))
        self.assertTrue(site_problems([0.0005] + fine[1:], open_lower=True, open_upper=True, outcomes=n))
        self.assertTrue(site_problems(fine[:-1] + [0.9995], open_lower=True, open_upper=True, outcomes=n))
        flat = list(closed)
        flat[5] = flat[4] + 0.0009  # a step under 0.01 / 10
        self.assertTrue(site_problems(flat, open_lower=False, open_upper=False, outcomes=n))
        # On 200 outcomes the most a step may hold is 0.2 x 200 / 200 = 0.2.
        n = 200
        for first, allowed in ((0.19, True), (0.25, False)):
            cdf = [0.0, first] + [first + (1 - first) * i / (n - 1) for i in range(1, n)]
            cdf[-1] = 1.0
            found = site_problems(cdf, open_lower=False, open_upper=False, outcomes=n)
            self.assertEqual(found == [], allowed, (first, found))
