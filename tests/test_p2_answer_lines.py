"""
Faults in the lines of a P2 answer that its reading lets pass: a missing line for an open bound, a stated chance
beyond a bound that contradicts the percentiles, and in a discrete answer an outcome with no line or two, or a line
for something that is no outcome. Each is a soft problem, as a forecast mostly beyond a bound is: the
answer is asked about once, then the second answer is read as P2 always read it, and the first one stands if the
second gives nothing.

NeverLoseADrawTests holds that no answer is lost by this. Over many made-up pairs of answers, every draw that commit
2122e38 would have used is still used. tests/fixtures/p2_pairs_2122e38.json holds what that commit's code did with
each pair, recorded by this file from its own tree. To record again, on purpose only: copy this file there and run
this class with P2_PAIRS=record.

Every number here is SYNTHETIC: made-up answers on made-up ranges, no question or forecast of ours. Fakes and a
virtual clock only: no model, no network, no real waiting.
"""

import asyncio
import hashlib
import json
import os
import random
import unittest

import support  # noqa: F401  (blocks the network)
import numeric
import p2_numeric
from numeric import PERCENTILES, Bounds, Grid
from support import FIXTURES
from virtual_time import VirtualTimeLoop, run_virtual

RECORD = os.environ.get("P2_PAIRS") == "record"
PAIRS_GOLDEN = FIXTURES / "p2_pairs_2122e38.json"
OPEN = Bounds(0, 100, True, True)
OPEN_BELOW = Bounds(0, 100, True, False)
CLOSED = Bounds(0, 100, False, False)
SIXTY = Bounds(-0.5, 59.5, True, True, inbound_outcome_count=60)
FIVE = Bounds(-0.5, 4.5, True, True, inbound_outcome_count=5)
FINE = (3, 12, 20, 28, 35, 45, 55, 65, 75, 85, 95)
OUTAGE = RuntimeError("SYNTHETIC outage")


def stated(values, below=None, above=None, names=(0, 100)):
    """A percentile answer; a tail of None leaves its line out."""
    lines = ["SYNTHETIC reasoning.", "Unit: points"]
    lines += [f"Percentile {p}: {v}" for p, v in zip(PERCENTILES, values, strict=True)]
    lines += [] if below is None else [f"Probability below {names[0]}: {below}%"]
    lines += [] if above is None else [f"Probability above {names[1]}: {above}%"]
    return "\n".join(lines)


def listed(shares, below=None, above=None, last=None):
    """A discrete answer: a line for each label of shares, in order (pairs of label and percent)."""
    lines = ["SYNTHETIC reasoning."]
    lines += [] if below is None else [f"Below 0: {below}%"]
    lines += [f"{label}: {share}%" for label, share in shares]
    lines += [] if above is None else [f"Above {shares[-1][0] if last is None else last}: {above}%"]
    return "\n".join(lines)


async def ask_member(bounds, first, second=None, *, may_reask=True, percent=False, stands_down=False):
    """(the result, the prompts asked): second is the answer to the re-ask, or the error it ends in."""
    asked = []

    async def ask(prompt):
        asked.append(prompt)
        answer = first if len(asked) == 1 else second
        if isinstance(answer, Exception):
            raise answer
        return answer

    result = await p2_numeric.ask_member(
        ask, "SYNTHETIC prompt", Grid(bounds), member=1, even_floor=0.05, percent=percent,
        unit_text="%" if percent else "points", may_reask=lambda: may_reask, stands_down=lambda error: stands_down,
    )
    return result, asked


def member(*args, **kwargs):
    return run_virtual(ask_member(*args, **kwargs), VirtualTimeLoop())


def problem_of(bounds, text):
    return p2_numeric.read_answer(text, Grid(bounds), percent=False, unit="points")[2]


class OneReaskCase(unittest.TestCase):
    def assert_asked_once_and_never_lost(self, bounds, faulty, good, kind):
        """The order after the one re-ask, for a first answer with a fault of this kind."""
        self.assertEqual(problem_of(bounds, faulty)[0], kind)
        self.assertIsNone(problem_of(bounds, good))
        both = f"{faulty}\n\n{good}"
        for name, second, options, reasoning in (
            ("a second answer with no problem is used", good, {}, both),
            ("a second answer with the same fault is read as ever", faulty, {}, f"{faulty}\n\n{faulty}"),
            ("a second answer that cannot be read leaves the first", "SYNTHETIC: nothing to read.", {}, faulty),
            ("a re-ask whose call fails leaves the first", OUTAGE, {}, faulty),
            ("a re-ask that may not be made leaves the first", None, {"may_reask": False}, faulty),
        ):
            with self.subTest(name):
                result, asked = member(bounds, faulty, second, **options)
                self.assertEqual((result.used, result.reasoning), (True, reasoning))
                self.assertEqual(len(asked), 1 if options else 2)
                note = result.note
                self.assertEqual(
                    (note["result"], note["reason"], note["first_problem"], note["asked_again"]),
                    ("used", None, kind, not options),
                )
        with self.subTest("a fault after an answer that could not be read is read as ever"):
            result, asked = member(bounds, "SYNTHETIC: nothing to read.", faulty)
            self.assertEqual((result.used, result.note["first_problem"], len(asked)), (True, "invalid", 2))

    def reask_of(self, bounds, faulty):
        _, asked = member(bounds, faulty, faulty)
        prompt, answer, again = asked[1]
        self.assertEqual((prompt["content"], answer["content"]), ("SYNTHETIC prompt", faulty))
        return again["content"]


class MissingTailLineTests(OneReaskCase):
    GOOD = stated(FINE, 0.5, 0.5)

    def test_a_missing_line_at_an_open_bound_is_asked_about_once(self):
        for below, above in ((None, 0.5), (0.5, None), (None, None)):
            with self.subTest(below=below, above=above):
                self.assert_asked_once_and_never_lost(OPEN, stated(FINE, below, above), self.GOOD, "tails")

    def test_no_line_is_asked_for_at_a_closed_bound(self):
        self.assertIsNone(problem_of(CLOSED, stated(FINE)))
        self.assertIsNone(problem_of(OPEN_BELOW, stated(FINE, 0.5)))
        self.assertEqual(problem_of(OPEN_BELOW, stated(FINE, None, 0.5))[0], "tails")

    def test_the_reask_names_the_line_and_asks_for_the_lines_only(self):
        self.assertEqual(
            self.reask_of(OPEN, stated(FINE, 0.5, None)),
            'There is a problem with your answer: the line "Probability above 100: XX%" is missing.\n'
            "The question's range is 0 (open: the answer can lie beyond it) to 100 (open: the answer can lie beyond "
            "it), in points.\n"
            "Correct this and keep every other number you still hold. Give all the answer lines again, each once, in "
            "the same format, and nothing else.",
        )

    def test_a_discrete_answer_in_percentiles(self):
        values = (1, 5, 9, 14, 20, 27, 33, 40, 46, 51, 57)
        good = stated(values, 0.5, 0.5, (0, 59))
        self.assert_asked_once_and_never_lost(SIXTY, stated(values, None, 0.5, (0, 59)), good, "tails")
        self.assertIn('"Probability below 0: XX%"', self.reask_of(SIXTY, stated(values, None, 0.5, (0, 59))))

    def test_a_discrete_answer_with_one_probability_an_outcome(self):
        shares = [(0, 10), (1, 25), (2, 30), (3, 20), (4, 10)]
        faulty = listed(shares, 3, None)
        self.assert_asked_once_and_never_lost(FIVE, faulty, listed(shares, 3, 2), "tails")
        self.assertIn('the line "Above 4: XX%" is missing', self.reask_of(FIVE, faulty))

    def test_a_forecast_mostly_beyond_a_bound_with_no_line_for_it_is_told_both(self):
        beyond = tuple(v + 60 for v in FINE)
        kind, text = problem_of(OPEN, stated(beyond, 0.5, None))
        self.assertEqual(kind, "tails")
        self.assertIn("is missing; ", text)
        self.assertIn("of the forecast lies above the upper bound", text)
        # With its lines complete it is a range problem, as before.
        self.assertEqual(problem_of(OPEN, stated((90, 95, 99, 101, 102) + beyond[5:], 0.5, 88))[0], "range")

    def test_an_answer_that_could_not_be_used_keeps_its_own_problem(self):
        self.assertEqual(problem_of(OPEN, stated(FINE[::-1]))[0], "invalid")
        self.assertEqual(problem_of(OPEN, stated([v * 1e6 for v in FINE]))[0], "units")


class ContradictingTailTests(OneReaskCase):
    def test_a_tail_line_that_contradicts_the_percentiles_is_asked_about_once(self):
        good = stated(FINE, 0.5, 0.5)
        for name, faulty in {
            "0% below beside a percentile below": stated((-4, 5) + FINE[2:], 0, 0.5),
            "0% above beside two percentiles above": stated(FINE[:-2] + (101, 120), 0.5, 0),
            "3% below with the 1st percentile at the bound": stated((0, 5) + FINE[2:], 3, 0.5),
            "4% above with the 99th percentile at the bound": stated(FINE[:-1] + (100,), 0.5, 4),
        }.items():
            with self.subTest(name):
                self.assert_asked_once_and_never_lost(OPEN, faulty, good, "tails")

    def test_the_reask_names_the_two_lines(self):
        self.assertIn(
            "There is a problem with your answer: it gives 3% below 0, but its Percentile 1 is 0.\n",
            self.reask_of(OPEN, stated((0, 5) + FINE[2:], 3, 0.5)),
        )
        self.assertIn(
            "it gives 0% above 100, but its Percentile 99 is 120.\n", self.reask_of(OPEN, stated(FINE[:-1] + (120,), 0.5, 0))
        )

    def test_tails_that_agree_are_no_problem(self):
        for name, bounds, text in (
            ("the owner's case: ties at the bound", OPEN_BELOW, stated((-1, 0, 0, 0, 10, 20, 30, 40, 50, 60, 80), 3)),
            ("ties at both bounds", OPEN, stated((-1, 0, 0, 0, 10, 50, 90, 100, 100, 100, 101), 3, 4)),
            ("nothing beyond", OPEN, stated(FINE, 0, 0)),
            ("the percentiles end at the bounds", OPEN, stated((0,) + FINE[1:-1] + (100,), 0, 0)),
            ("exactly a percentile's share at the bound", OPEN, stated((0,) + FINE[1:-1] + (100,), 1, 1)),
            ("a percentile's own share, a rounding away", OPEN, stated((-3, 0.4) + FINE[2:], 5, 0.5)),
            ("a share between two percentiles", OPEN, stated((-5, -1, 4) + FINE[3:], 7.5, 0.5)),
        ):
            with self.subTest(name):
                self.assertIsNone(problem_of(bounds, text))

    def test_a_reask_that_fails_stands_p2_down_only_where_the_answer_was_asked_about_before(self):
        # The re-ask for a fault in the lines is a call 2122e38 never made: its failure must not cost the run's later
        # questions their P2 forecasts. For a range problem it stands P2 down as before.
        beyond = (90, 95, 99, 101, 102, 105, 115, 125, 135, 145, 155)
        for text, kind, stands_down in (
            (stated(FINE, 0.5, None), "tails", None), (stated(beyond, 0.5, 88), "range", "RuntimeError"),
        ):
            with self.subTest(kind):
                result, _ = member(OPEN, text, OUTAGE, stands_down=True)
                self.assertEqual((result.used, result.note["first_problem"]), (True, kind))
                self.assertEqual(result.stand_down, stands_down)

    def test_a_contradiction_that_could_never_be_used_stays_invalid(self):
        self.assertEqual(problem_of(OPEN, stated(FINE, 30, 0.5))[0], "invalid")
        self.assertEqual(problem_of(OPEN, stated((-9, -5, -1) + FINE[3:], 3, 0.5))[0], "invalid")


class LabelTests(OneReaskCase):
    SHARES = ((0, 10), (1, 25), (2, 30), (3, 22), (4, 8))
    GOOD = listed(SHARES, 3, 2)
    # The same outcomes with both bounds closed.
    CLOSED_FIVE = Bounds(-0.5, 4.5, False, False, inbound_outcome_count=5)

    def changed(self, old, new):
        self.assertEqual(self.GOOD.count(old), 1)
        return self.GOOD.replace(old, new)

    def test_a_missing_duplicate_or_unknown_label_is_asked_about_once(self):
        for name, faulty in {
            "missing": self.changed("\n4: 8%", ""),
            "duplicate": self.changed("\n3: 22%", "\n3: 15%\n3: 22%"),
            "duplicate tail": self.changed("Below 0: 3%", "Below 0: 1%\nBelow 0: 3%"),
            "unknown, far beyond the outcomes": self.changed("\n4: 8%", "\n4: 8%\n7: 5%"),
            "unknown, in the middle of the list": self.changed("\n3: 22%", "\n2024: 5%\n3: 22%"),
            "unknown, several outcomes": self.changed("\n4: 8%", "\n4: 8%\n3-4: 5%"),
            "unknown, a tail from another outcome": self.changed("Above 4: 2%", "Above 2: 2%"),
        }.items():
            with self.subTest(name):
                self.assert_asked_once_and_never_lost(FIVE, faulty, self.GOOD, "labels")

    def test_the_reask_names_the_labels_and_asks_for_the_lines_only(self):
        faulty = self.changed("\n4: 8%", "\n10+: 20%").replace("\n3: 22%", "\n3: 15%\n3: 22%")
        self.assertEqual(
            self.reask_of(FIVE, faulty),
            "There is a problem with your answer: there is no line for 4; there is more than one line for 3; there "
            "is a line for 10+, which was not asked for.\n"
            "The question's range is 0 (open: the answer can lie beyond it) to 4 (open: the answer can lie beyond it), "
            "in points.\n"
            "Correct this and keep every other number you still hold. Give all the answer lines again, each once, in "
            "the same format, and nothing else.",
        )

    def test_a_fault_in_the_labels_and_a_missing_tail_are_told_together(self):
        kind, text = problem_of(FIVE, self.changed("\n4: 8%\nAbove 4: 2%", "").replace("3: 22%", "3: 30%"))
        self.assertEqual((kind, text), ("labels", 'there is no line for 4; the line "Above 4: XX%" is missing'))

    def test_a_chance_beyond_a_closed_bound_is_a_label_nobody_asked_for(self):
        whole = listed(self.SHARES)
        self.assertIsNone(problem_of(self.CLOSED_FIVE, whole))
        self.assertIsNone(problem_of(self.CLOSED_FIVE, listed(self.SHARES, 0, 0)))
        self.assertEqual(problem_of(self.CLOSED_FIVE, listed(self.SHARES, 0, 5))[0], "labels")

    def test_what_is_no_fault(self):
        lines = self.GOOD.splitlines()
        draft = "\n".join(["First guess:", "3: 40%", "4: 5%", "2024: 35%", "So, in the end:"])
        for name, text in {
            "a first draft and a year before the list": f"{draft}\n{self.GOOD}",
            "a year right above it, a blank line between": "\n".join([lines[0], "2024: 35%", "", *lines[1:]]),
            "a year right above it": "\n".join([lines[0], "Base rate:", "2024: 35%", *lines[1:]]),
            "a line of reasoning with figures": f"3 of the last 20 years: 50%\n{self.GOOD}",
            "a year with no percent": "\n".join([lines[0], "2024: 7 storms", *lines[1:]]),
            "blank lines, bullets and bold in the list": "\n\n".join(f"- **{line}**" for line in lines),
            "a list in parts": "\n".join([*lines[:3], "The rest:", *lines[3:]]),
            "words after the number": self.changed("\n3: 22%", "\n3 storms: 20%"),
            "a total at the end": f"{self.GOOD}\nTotal: 100%",
            "the end of the range as the bound's name": self.changed("Below 0: 3%", "Below -0.5: 3%"),
            "another order": "\n".join(reversed(lines)),
        }.items():
            with self.subTest(name):
                self.assertIsNone(problem_of(FIVE, text))

    def test_a_label_missing_from_the_list_is_not_taken_for_said_in_a_draft(self):
        draft = "\n".join(["First guess:", "3: 40%", "4: 5%", "So, in the end:"])
        self.assertEqual(
            problem_of(FIVE, f"{draft}\n" + self.changed("\n4: 8%", "")), ("labels", "there is no line for 4")
        )


class FixedWordsTests(unittest.TestCase):
    def test_a_note_takes_the_problem_kinds_and_no_other_word(self):
        for kind in (None, *numeric.PROBLEM_KINDS):
            self.assertEqual(p2_numeric.member_note(1, result="used", first_problem=kind)["first_problem"], kind)
        with self.assertRaises(ValueError):
            p2_numeric.member_note(1, result="used", first_problem="SYNTHETIC words of a model")
        self.assertLess(set(numeric.LINE_KINDS), set(numeric.SOFT_KINDS))
        self.assertLess(set(numeric.SOFT_KINDS), set(numeric.PROBLEM_KINDS))


# ------------------------------------------------------------ no draw is lost


class Dice:
    """Made-up answers from random.Random.random alone, whose numbers are the same in every Python."""

    def __init__(self, seed):
        self.roll = random.Random(seed).random

    def below(self, n):
        return int(self.roll() * n)

    def one_of(self, *items):
        return items[self.below(len(items))]

    def often(self, share):
        return self.roll() < share

    def percentiles(self, low, high, names, percent):
        width = high - low
        centre, spread = self.roll() * 1.3 - 0.15, 0.02 + 0.5 * self.roll()
        values = sorted(low + width * (centre + spread * (self.roll() + self.roll() - 1)) for _ in PERCENTILES)
        values = [round(v, 2) for v in values]
        habit = self.below(8)
        if habit == 0:
            values = [min(high, max(low, v)) for v in values]  # held at the bounds: ties there
        elif habit == 1:
            values = [low if i and v < low + width * 0.2 else v for i, v in enumerate(values)]
        elif habit == 2:
            values = [float(round(v)) for v in values]
        elif habit == 3 and percent:
            values = [round(v / 100, 4) for v in values]
        elif habit == 4 and self.often(0.3):
            values = [v * 10000 for v in values]
        if self.often(0.06):
            values[self.below(11)] = high
        mark = "%" if percent and self.often(0.5) else ""
        lines = [f"Unit: {'%' if percent else self.one_of('points', 'points', 'points', 'thousand points')}"]
        if self.often(0.8):
            lines = ["Unit: %" if percent else "Unit: points"]
        lines += [f"Percentile {p}: {v}{mark}" for p, v in zip(PERCENTILES, values)]
        if self.often(0.05):
            del lines[1 + self.below(11)]
        for side, name in zip(("below", "above"), names):
            beyond = [v for v in values if (v < low if side == "below" else v > high)]
            fitting = f"{round(100 * len(beyond) / 11, 1)}%"
            tail = self.one_of(None, "0%", "0.5%", "1%", "3%", fitting, fitting, fitting, f"{self.below(100)}%", "about 3")
            lines += [] if tail is None else [f"Probability {side} {name}: {tail}"]
        return lines

    def outcomes(self, count):
        weights = [self.roll() ** 3 + 0.01 for _ in range(count + 2)]
        for end in (0, -1):
            weights[end] *= self.one_of(0.2, 0.2, 0.2, 8)
        scale = self.one_of(100, 100, 100, 100, 96, 105, 130)
        shares = [round(scale * w / sum(weights), 1) for w in weights]
        lines = [f"Below 0: {shares[0]}%"] + [f"{i}: {s}%" for i, s in enumerate(shares[1:-1])]
        lines += [f"Above {count - 1}: {shares[-1]}%"]
        for change in (self.below(9), self.below(9)):
            place = self.below(len(lines))
            if change == 0:
                del lines[place]
            elif change == 1:
                lines.insert(place, self.one_of(*lines))
            elif change == 2:
                lines.insert(place, f"{self.one_of(count, count + 3, 2024, 1.5)}: {self.below(6)}%")
            elif change == 3:
                lines[place] = lines[place].replace("%", self.one_of("", " percent", "% or so"))
            elif change == 4 and self.often(0.5):
                lines = [self.one_of(*lines), "SYNTHETIC: and so, in the end:", *lines]
        return lines

    def answer(self, shape):
        if self.often(0.04):
            return "SYNTHETIC: nothing to read."
        bounds, names, percent = shape
        if numeric.answer_kind(bounds) == "pmf":
            lines = self.outcomes(bounds.inbound_outcome_count)
        else:
            lines = self.percentiles(bounds.lower, bounds.upper, names, percent)
        return "\n".join(["SYNTHETIC reasoning.", *lines])


SHAPES = (
    (OPEN, (0, 100), False),
    (OPEN, (0, 100), True),
    (OPEN_BELOW, (0, 100), False),
    (Bounds(1, 1000, True, True, zero_point=0), (1, 1000), False),
    (SIXTY, (0, 59), False),
    (FIVE, (0, 4), False),
    (Bounds(-0.5, 10.5, False, True, inbound_outcome_count=11), (0, 10), False),
)
PAIRS = 2100


def pairs():
    dice = Dice(20261222)
    for n in range(PAIRS):
        shape = SHAPES[n % len(SHAPES)]
        yield shape, dice.answer(shape), dice.answer(shape)


def which(result, first):
    """The answer a draw stands on: the first (f), the second (s) or none (-)."""
    return "-" if not result.used else "f" if result.reasoning == first else "s"


async def outcomes_of_pairs():
    """
    For each pair, what becomes of a draw: with its second answer, with a re-ask that fails, with none allowed, and
    of the second answer had it been the only one. With them each answer's problem, and the points it is built from.
    """
    found = []
    for (bounds, _, percent), first, second in pairs():
        results = [
            which((await ask_member(bounds, first, second, percent=percent))[0], first),
            which((await ask_member(bounds, first, OUTAGE, percent=percent))[0], first),
            which((await ask_member(bounds, first, may_reask=False, percent=percent))[0], first),
            which((await ask_member(bounds, second, may_reask=False, percent=percent))[0], second),
        ]
        readings = []
        for text in (first, second):
            _, points, problem = p2_numeric.read_answer(text, Grid(bounds), percent=percent, unit="%" if percent else "points")
            built = (points.pmf, points.below, points.above) if isinstance(points, numeric.Answer) else points
            readings.append((None if problem is None else problem[0], repr(built)))
        found.append(("".join(results), readings))
    return found


def digest(texts):
    return hashlib.sha256("\n".join(texts).encode()).hexdigest()


class NeverLoseADrawTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.found = run_virtual(outcomes_of_pairs(), VirtualTimeLoop())
        cls.asked = digest(text for _, first, second in pairs() for text in (first, second))
        if RECORD:
            letters = {None: "n", "range": "r", "invalid": "i", "units": "u"}
            PAIRS_GOLDEN.write_text(json.dumps({
                "answers_sha256": cls.asked,
                "draws": " ".join(results for results, _ in cls.found),
                "problems": " ".join("".join(letters[kind] for kind, _ in readings) for _, readings in cls.found),
                "points_sha256": digest(built for _, readings in cls.found for _, built in readings),
            }, indent=1) + "\n", encoding="utf-8", newline="\n")
            raise unittest.SkipTest("recorded")
        cls.golden = json.loads(PAIRS_GOLDEN.read_text(encoding="utf-8"))
        cls.old = list(zip(cls.golden["draws"].split(), cls.golden["problems"].split(), strict=True))

    def test_the_answers_are_the_ones_recorded_and_hold_every_case(self):
        self.assertEqual((self.asked, len(self.old)), (self.golden["answers_sha256"], PAIRS))
        # Enough of each to mean something: first answers 2122e38 used, asked about, or dropped.
        for letter in "nriu":
            self.assertGreater(sum(problems[0] == letter for _, problems in self.old), 20, letter)
        for kind in numeric.SOFT_KINDS:
            self.assertGreater(sum(readings[0][0] == kind for _, readings in self.found), 20, kind)

    def test_every_draw_2122e38_would_have_used_is_still_used(self):
        lost = [
            n for n, ((old, _), (new, _)) in enumerate(zip(self.old, self.found))
            if any(was != "-" and now == "-" for was, now in zip(old, new, strict=True))
        ]
        self.assertEqual(lost, [])

    def test_each_usable_answer_is_read_as_2122e38_read_it(self):
        self.assertEqual(digest(built for _, readings in self.found for _, built in readings), self.golden["points_sha256"])
        for n, ((_, old), (_, readings)) in enumerate(zip(self.old, self.found)):
            for letter, (kind, _) in zip(old, readings, strict=True):
                # What was invalid or a slip of units still is; what was used has no problem or a soft one.
                self.assertEqual(kind, {"i": "invalid", "u": "units"}[letter]) if letter in "iu" else self.assertIn(
                    kind, (None, *numeric.SOFT_KINDS), n
                )

    def test_after_the_reask_the_second_answer_comes_first_if_it_can_be_used(self):
        # new[2] and new[3]: what becomes of each answer alone. It is at least as 2122e38 had it (the test above), and
        # more where that commit took weight tied at the lower bound for weight below it, and then refused the answer.
        for n, ((old, problems), (new, readings)) in enumerate(zip(self.old, self.found)):
            with self.subTest(pair=n):
                if problems[0] in "iu":
                    # Asked about as before, and answered as before.
                    self.assertIn(new[0], (old[0], "s") if old[0] == "-" and new[3] != "-" else (old[0],))
                elif readings[0][0] is None:
                    self.assertEqual(new[0], new[2])
                else:
                    self.assertEqual(new[0], "s" if new[3] != "-" else new[2])
                self.assertEqual(new[1], new[2])


if __name__ == "__main__":
    unittest.main()
