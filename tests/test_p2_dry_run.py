"""
The P2 dry run (P2 design, section 9). Switch off: the 60 SYNTHETIC questions
of tests/fixtures/p2_mix/ run through the whole path (tests/p2_mix.py), and
with GLASS_EARTH_P2_NUMERIC unset or false every payload, comment, sealed
record, prompt, worst case, reservation and spend line equals the golden
recorded from today's path (golden_off.json), byte for byte. Switch on, at
each even floor, and in shadow: every question posts, P2's payloads meet the
site's limits, the other types and the fallbacks post as the golden, and the
shadow, asked after the run's last live forecast on its own allowance, leaves
the run as the golden. Fake models, a
fake Metaculus and a virtual clock: nothing waits on the real clock, depends
on the time of day, spends or leaves this computer.
"""

import faulthandler
import json
from decimal import Decimal
from unittest import mock

# First: support refuses the network and keeps .env unread before anything else is imported.
from support import OfflineTestCase  # isort: skip

import numeric
import p2_numeric
from p2_mix import (
    GOLDEN_FILE,
    QUESTIONS_FILE,
    TYPICAL_COSTS,
    MixAnswers,
    canonical,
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
GOLDEN_SHA256 = "639a5d135c8840672ef87397bad9d84f73a5faa91d052cc8b4b8cec87a3891d0"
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
        self.assertEqual(reasked, [95034, 95036, 95039, 95043, 95044, 95049, 95056])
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


# ------------------------------------------------------------ switch on and shadow (part 5)

# P2's scripted cases (P2 design, section 9): the questions asked again, and the two that fall back.
# 95049's first answer leaves out an outcome, and so does its second, which is then used.
REASKED = {95034, 95036, 95039, 95043, 95044, 95049, 95056}
FALLBACKS = {95043, 95044}
# The runs with the switch on: each floor one question at a time, and the default floor (5%) eight at once.
ON_RUNS = (("1", 1), ("2", 1), ("5", 1), (None, 8))
SHARE_WORDS = {"1": "1.01%", "2": "2%", "5": "5%", None: "5%"}
RULE = "*How the final prediction was made*"
COST = "*Total Cost*"
# Daily caps, in US dollars, at which the mix's own cap binds or nearly binds with TYPICAL_COSTS.
BINDING_CAPS = ("5.00", "7.00", "8.00")
# Each question dearer than its reservation (US$0.27 a forecast, calculated in spend.py): the Opus call at a
# SYNTHETIC price above the one in TYPICAL_COSTS, and the caps, in US dollars, at which the shadow took a live
# question's start or route when it kept each waiting question's reservation only (fix round 3, R1-1, measured
# at 159b92c).
DEAR_CASES = (("0.30", "20.00"), ("0.30", "21.50"), ("0.30", "23.00"), ("0.40", "23.00"))
# A record's cost fields.
COST_FIELDS = {"cost_usd", "cost_usd_cap_basis", "cost_by_model_usd", "model_calls"}
# P2's shadow allowance, in US dollars a UTC day (SYNTHETIC): ample for the mix at the fakes' own costs, and the
# planned one (US$3.00) where the costs are TYPICAL_COSTS.
SHADOW_ALLOWANCE = "50.00"
TYPICAL_ALLOWANCE = "3.00"
# What a P2 note may hold besides numbers (p2_numeric.question_note and member_note).
NOTE_KEYS = {
    "version", "mode", "even_floor", "answer", "used", "cdf", "members",
    "member", "stated", "pmf", "below", "above", "asked_again", "first_problem", "result", "reason",
}
NOTE_WORDS = {
    *p2_numeric.MODES, "percentiles", "pmf", *p2_numeric.RESULTS, *p2_numeric.REASONS, *numeric.PROBLEM_KINDS,
}
# Each run is made once and kept for the tests that read it; none changes it.
_RUNS = {}


def fixture_questions():
    return {q["id"]: q for q in json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))["questions"]}


def rule_line(comment):
    return next(line for line in comment.splitlines() if line.startswith(RULE))


def without_cost(comment):
    return [line for line in comment.splitlines() if not line.startswith(COST)]


def outcomes_of(question):
    return question["outcomes"] if question["type"] == "discrete" else 200


def note_problems(value, path="p2"):
    """Where a P2 note holds anything but numbers, fixed keys and fixed words: paths only, never the contents."""
    if isinstance(value, dict):
        found = [f"{path}: a key that is not fixed" for key in value if key not in NOTE_KEYS]
        for key, item in value.items():
            found += note_problems(item, f"{path}.{key}" if key in NOTE_KEYS else path)
        return found
    if isinstance(value, list):
        return [problem for i, item in enumerate(value) for problem in note_problems(item, f"{path}[{i}]")]
    if isinstance(value, str):
        return [] if value in NOTE_WORDS else [f"{path}: a word that is not fixed"]
    if value is None or isinstance(value, (bool, int, float)):
        return []
    return [f"{path}: a {type(value).__name__}"]


class SwitchOn(OfflineTestCase):
    """The mix with GLASS_EARTH_P2_NUMERIC true at each floor, and in shadow (P2 design, section 9)."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.golden = load_golden()
        cls.questions = fixture_questions()
        cls.p2_ids = {qid for qid, q in cls.questions.items() if q["type"] in ("numeric", "discrete")}
        cls.other_ids = set(cls.questions) - cls.p2_ids

    def setUp(self):
        super().setUp()
        faulthandler.dump_traceback_later(HARD_LIMIT_SECONDS, exit=True)
        self.addCleanup(faulthandler.cancel_dump_traceback_later)

    def mix(self, switch, floor=None, at_once=1):
        key = (switch, floor, at_once)
        if key not in _RUNS:
            allowance = SHADOW_ALLOWANCE if switch == "shadow" else None
            _RUNS[key] = run_mix(self, switch=switch, floor=floor, at_once=at_once, allowance=allowance)
        return _RUNS[key]

    def golden_comment(self, qid):
        return self.golden["questions"][str(qid)]["comment"]

    def test_with_the_switch_on_every_question_posts_a_forecast(self):
        for floor, at_once in ON_RUNS:
            with self.subTest(floor=floor, at_once=at_once):
                result = self.mix("true", floor, at_once)
                self.assertEqual(result.exceptions, [])
                self.assertEqual(result.posted_twice, [])
                self.assertEqual(sorted(result.forecasts), sorted(self.questions))

    def test_every_numeric_and_discrete_payload_passes_the_sites_limits(self):
        for floor, at_once in ON_RUNS:
            with self.subTest(floor=floor, at_once=at_once):
                result = self.mix("true", floor, at_once)
                for qid in sorted(self.p2_ids):
                    q = self.questions[qid]
                    cdf = result.forecasts[qid]["continuous_cdf"]
                    problems = site_problems(
                        cdf, open_lower=q["open_lower"], open_upper=q["open_upper"], outcomes=outcomes_of(q)
                    )
                    self.assertEqual(problems, [], qid)

    def test_p2_leaves_other_types_byte_for_byte(self):
        fields = {"forecast", "comment", "record", "calls", "worst_case_usd", "reservation_usd"}
        for floor, at_once in ON_RUNS:
            with self.subTest(floor=floor, at_once=at_once):
                view = golden_view(self.mix("true", floor, at_once))
                self.assertEqual(golden_differences(view, self.golden, ids=self.other_ids, fields=fields), [])

    def test_the_two_fallbacks_post_the_switch_off_forecast(self):
        for floor, at_once in ON_RUNS:
            with self.subTest(floor=floor, at_once=at_once):
                result = self.mix("true", floor, at_once)
                view = golden_view(result)
                self.assertEqual(golden_differences(view, self.golden, ids=FALLBACKS, fields={"forecast"}), [])
                for qid in sorted(FALLBACKS):
                    self.assertEqual(rule_line(result.comments[qid]), rule_line(self.golden_comment(qid)))
                    self.assertEqual(result.kinds[qid], ["p2_first", "p2_again", "live"])
                    note = result.records[qid]["p2"]
                    self.assertFalse(note["used"])
                    self.assertEqual([m["result"] for m in note["members"]], ["fell_back"])

    def test_each_p2_comment_states_the_floor_used(self):
        for floor, at_once in ON_RUNS:
            with self.subTest(floor=floor, at_once=at_once):
                result = self.mix("true", floor, at_once)
                for qid in sorted(self.p2_ids - FALLBACKS):
                    q = self.questions[qid]
                    pmf = q["type"] == "discrete" and q["outcomes"] <= 40
                    line = rule_line(result.comments[qid])
                    self.assertIn("from a probability for each outcome" if pmf else "from eleven percentiles", line)
                    self.assertIn(f"with {SHARE_WORDS[floor]} of the probability spread evenly over the range", line)
                    note = result.records[qid]["p2"]
                    self.assertEqual((note["used"], note["answer"]), (True, "pmf" if pmf else "percentiles"))
                    self.assertEqual(result.records[qid]["combined_by"], line[len(RULE) + 2:])

    def test_at_most_one_reask_a_member(self):
        for floor, at_once in ON_RUNS:
            with self.subTest(floor=floor, at_once=at_once):
                result = self.mix("true", floor, at_once)
                kinds = {qid: result.kinds.get(qid, []) for qid in self.questions}
                self.assertEqual({qid for qid, k in kinds.items() if "p2_again" in k}, REASKED)
                self.assertEqual(sum(k.count("p2_again") for k in kinds.values()), len(REASKED))
                for qid, k in sorted(kinds.items()):
                    self.assertEqual(k.count("p2_first"), 1 if qid in self.p2_ids else 0, qid)
                    self.assertLessEqual(k.count("p2_again"), 1, qid)
                    self.assertEqual("live" in k, qid not in self.p2_ids or qid in FALLBACKS, qid)

    def test_a_held_lower_bound_and_the_widest_grid_keep_their_limits(self):
        # 95040 holds 30% at its closed lower bound: the bound stays 0 and the first cell is capped at 38 / 200 (c).
        for floor, at_once in ON_RUNS:
            with self.subTest(floor=floor, at_once=at_once):
                cdf = self.mix("true", floor, at_once).forecasts[95040]["continuous_cdf"]
                self.assertEqual(cdf[0], 0.0)
                self.assertAlmostEqual(cdf[1] - cdf[0], 0.19, delta=1e-9)
        # 95055, 170 outcomes, at a 1% floor: every step clears the site's least step with 1% to spare (c).
        cdf = self.mix("true", "1", 1).forecasts[95055]["continuous_cdf"]
        least = round(0.01 / 170, 10)
        self.assertGreaterEqual(min(round(b - a, 10) for a, b in zip(cdf, cdf[1:])), round(1.01 * least, 10) - 1e-10)

    def test_no_site_text_reaches_a_record(self):
        texts = {q["text"] for q in self.questions.values()}
        # Units and option labels long enough to be told apart from the record's own words.
        names = {
            word
            for q in self.questions.values()
            for word in (q.get("unit"), *(q.get("options") or []))
            if word and len(word) >= 5 and word not in NOTE_WORDS
        }
        for floor, at_once in ON_RUNS:
            with self.subTest(floor=floor, at_once=at_once):
                result = self.mix("true", floor, at_once)
                for qid, record in sorted(result.records.items()):
                    text = json.dumps({k: v for k, v in record.items() if k != "url"}, ensure_ascii=False)
                    self.assertFalse(any(word in text for word in texts | names), qid)
                    if qid in self.p2_ids:
                        self.assertEqual((record["p2"]["version"], record["p2"]["mode"]), (1, "on"))
                        self.assertEqual(note_problems(record["p2"]), [], qid)
                    else:
                        self.assertNotIn("p2", record)

    def test_shadow_posts_exactly_the_switch_off_forecasts(self):
        # Changed on purpose with the shadow's own allowance: asked after the run's last live forecast, the shadow
        # leaves everything of the run as the golden, the comments' costs, the records and the spend lines included.
        result = self.mix("shadow")
        self.assertEqual(result.exceptions, [])
        self.assertEqual(result.posted_twice, [])
        self.assertEqual(golden_differences(golden_view(result), self.golden), [])
        for qid in sorted(self.questions):
            self.assertNotIn("p2", result.records[qid])
        # The shadow asked P2 on every numeric and discrete question, and on nothing else, and recorded each apart.
        self.assertEqual({qid for qid, kinds in result.kinds.items() if "p2_first" in kinds}, self.p2_ids)
        self.assertEqual(set(result.shadow_records), self.p2_ids)
        self.assertEqual({line["event"] for line in result.shadow_spend}, {"p2_shadow_call"})

    def test_shadow_gives_way_to_every_live_question_when_the_cap_binds(self):
        # With the typical costs the switch-off run's own cap binds or nearly binds at these caps. The shadow must post
        # the same questions, on the same routes and with the same payloads, as the switch off at the same cap: it
        # never takes a later question's start (P2 design, section 8). On its own allowance, after the run's last
        # live forecast, it leaves the run's live spend lines as they are too.
        for cap in BINDING_CAPS:
            with self.subTest(cap=cap):
                off = run_mix(self, switch=None, cap=cap, costs=TYPICAL_COSTS)
                shadow = run_mix(self, switch="shadow", cap=cap, costs=TYPICAL_COSTS, allowance=TYPICAL_ALLOWANCE)
                for result in (off, shadow):
                    self.assertEqual((result.exceptions, result.posted_twice), ([], []))
                self.assertEqual(sorted(shadow.forecasts), sorted(off.forecasts))
                self.assertEqual(canonical(shadow.spend), canonical(off.spend))
                routes = {
                    name: {qid: (record or {}).get("route") for qid, record in result.records.items()}
                    for name, result in (("off", off), ("shadow", shadow))
                }
                self.assertEqual(routes["shadow"], routes["off"])
                for qid in sorted(off.forecasts):
                    self.assertEqual(canonical(shadow.forecasts[qid]), canonical(off.forecasts[qid]), qid)

    def test_shadow_gives_way_when_live_questions_cost_more_than_their_reservation(self):
        # A question may cost more than its reservation, up to its calculated worst case. The shadow, on its own
        # allowance after the run's last live forecast, still posts the same questions, on the same routes and with
        # the same payloads, as the switch off at the same cap (P2 design, section 8), and it still asks.
        asked = 0
        for price, cap in DEAR_CASES:
            with self.subTest(opus=price, cap=cap):
                costs = dict(TYPICAL_COSTS, **{"openrouter/anthropic/claude-opus-5.5": price})
                off = run_mix(self, switch=None, cap=cap, costs=costs)
                shadow = run_mix(self, switch="shadow", cap=cap, costs=costs, allowance=TYPICAL_ALLOWANCE)
                asked += sum(
                    1
                    for record in shadow.shadow_records.values()
                    for member in record["p2"]["members"]
                    if member["result"] != "skipped"
                )
                self.assertEqual(canonical(shadow.spend), canonical(off.spend))
                for result in (off, shadow):
                    self.assertEqual((result.exceptions, result.posted_twice), ([], []))
                # The case holds: with the switch off, a question booked more than its reservation.
                booked = {}
                for line in off.spend:
                    if line.get("event") == "model_call" and line.get("question_id") in off.reservation:
                        qid = line["question_id"]
                        booked[qid] = booked.get(qid, Decimal(0)) + Decimal(line["cap_basis_usd"])
                self.assertTrue(any(booked[qid] > Decimal(off.reservation[qid]) for qid in booked))
                self.assertEqual(sorted(shadow.forecasts), sorted(off.forecasts))
                routes = {
                    name: {qid: (record or {}).get("route") for qid, record in result.records.items()}
                    for name, result in (("off", off), ("shadow", shadow))
                }
                self.assertEqual(routes["shadow"], routes["off"])
                for qid in sorted(off.forecasts):
                    self.assertEqual(canonical(shadow.forecasts[qid]), canonical(off.forecasts[qid]), qid)
        self.assertGreater(asked, 0)

    def test_shadow_notes_hold_the_would_be_cdf(self):
        result = self.mix("shadow")
        switched_on = self.mix("true", "5", 1)
        for qid in sorted(self.p2_ids):
            with self.subTest(question=qid):
                q = self.questions[qid]
                # The note is in the shadow's own record (changed on purpose with its own allowance).
                note = result.shadow_records[qid]["p2"]
                self.assertEqual((note["version"], note["mode"], note["used"]), (1, "shadow", qid not in FALLBACKS))
                self.assertEqual(note_problems(note), [])
                cdf = note["cdf"]
                self.assertEqual(
                    site_problems(cdf, open_lower=q["open_lower"], open_upper=q["open_upper"], outcomes=outcomes_of(q)),
                    [],
                )
                # Used: the CDF the switch on posts. One member fallen back: the live forecast itself (section 8).
                expected = (result if qid in FALLBACKS else switched_on).forecasts[qid]["continuous_cdf"]
                self.assertEqual(len(cdf), len(expected))
                self.assertLessEqual(max(abs(a - b) for a, b in zip(cdf, expected)), 1e-9)
