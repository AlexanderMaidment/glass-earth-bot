"""
N4: discrete questions on P2 (part 4). Up to 40 outcomes a member gives one probability an outcome (and beyond each
open bound), read by numeric.parse_discrete_answer; above 40 it gives eleven percentiles, whose tail lines name the
first and last outcomes. The floors are P2's: an even share over the outcomes and at least 2% beyond an open bound.
SYNTHETIC questions and answers; fake models, a fake Metaculus and a virtual clock.
"""

import faulthandler
import json

# First: support refuses the network and keeps .env unread before anything else is imported.
from support import OfflineTestCase  # isort: skip

from forecasting_tools import DiscreteQuestion

import numeric
import p2_numeric
from p2_mix import site_problems
from test_p2_wiring import P2Case, Script, numeric_question


def setUpModule():
    faulthandler.dump_traceback_later(120, exit=True)


def tearDownModule():
    faulthandler.cancel_dump_traceback_later()


def discrete(outcomes=11, *, open_lower=False, open_upper=False, question_id=92001):
    return numeric_question(question_id, low=-0.5, high=outcomes - 0.5, open_lower=open_lower, open_upper=open_upper,
                            cdf_size=outcomes + 1, kind=DiscreteQuestion)


def pmf_answer(shares, *, below=None, above=None, first=0):
    lines = ["SYNTHETIC P2 reasoning.", "2026: a SYNTHETIC year line, not an answer."]
    if below is not None:
        lines.append(f"Below {first}: {below}")
    lines += [f"{first + i}: {s}%" for i, s in enumerate(shares)]
    if above is not None:
        lines.append(f"Above {first + len(shares) - 1}: {above}")
    return "\n".join(lines)


ELEVEN = pmf_answer([2, 3, 5, 10, 20, 25, 15, 10, 5, 3, 2])
GRID_11 = numeric.Grid(numeric.Bounds(-0.5, 10.5, False, False, inbound_outcome_count=11))


class DiscreteParserTests(P2Case):
    def test_forty_outcomes_is_the_last_grid_asked_for_one_probability_each(self):
        bot = self.bot("true", publish=False)
        for outcomes, kind in ((11, "pmf"), (40, "pmf"), (41, "percentiles"), (60, "percentiles")):
            with self.subTest(outcomes=outcomes):
                question = discrete(outcomes)
                bounds, why = p2_numeric.bounds_for(question)
                self.assertIsNone(why)
                self.assertEqual(numeric.answer_kind(bounds), kind)
                prompt = bot._p2_forecast_prompt(question, "SYNTHETIC research.", bounds)
                if kind == "pmf":
                    self.assertIn("Give one probability for each outcome below", prompt)
                    self.assertIn(f"\n{outcomes - 1}: XX%", prompt)
                    self.assertIn("Do not write outcome lines here; keep them for your final answer.", prompt)
                    self.assertNotIn("Percentile", prompt)
                else:
                    self.assertIn("Percentile 99:", prompt)
                    self.assertIn('Do not use the "Percentile" format here', prompt)
                    self.assertNotIn("Give one probability for each outcome below", prompt)

    def test_a_missing_outcome_line_reads_as_zero(self):
        answer = numeric.parse_discrete_answer(ELEVEN.replace("\n9: 3%", "\n9: 2%").replace("\n10: 2%", ""), GRID_11)
        self.assertIsNone(answer.problem)
        self.assertEqual(answer.pmf[10], 0.0)
        self.assertEqual(answer.pmf[9], 0.02)

    def test_discrete_labels_map_to_outcomes_by_place(self):
        for label in ("3", "3.0", "3.00001", "**3**"):
            with self.subTest(label=label):
                answer = numeric.parse_discrete_answer(ELEVEN.replace("\n3: 10%", f"\n{label}: 10%"), GRID_11)
                self.assertIsNone(answer.problem)
                self.assertEqual(answer.pmf[3], 0.10)
        answer = numeric.parse_discrete_answer(ELEVEN + "\n3.5: 1%", GRID_11)
        self.assertEqual(answer.problem, ("invalid", "3.5 is not one of the outcomes"))
        answer = numeric.parse_discrete_answer(ELEVEN + "\n11: 1%", GRID_11)
        self.assertEqual(answer.problem, ("invalid", "11 is not one of the outcomes"))
        # More than one cell beyond the last outcome: a number in the reasoning, not read.
        answer = numeric.parse_discrete_answer(ELEVEN + "\n12: 1%", GRID_11)
        self.assertIsNone(answer.problem)
        self.assertAlmostEqual(sum(answer.pmf), 1.0, places=9)
        # Only the last line for an outcome is read, and a line of words on a number that is no outcome is skipped.
        noisy = "3: the third reason holds 40% of cases\n2025: growth was 5%\n" + ELEVEN
        answer = numeric.parse_discrete_answer(noisy, GRID_11)
        self.assertIsNone(answer.problem)
        self.assertEqual(answer.pmf[3], 0.10)
        answer = numeric.parse_discrete_answer(ELEVEN.replace("\n3: 10%", "\n3: about 10%"), GRID_11)
        self.assertEqual(answer.problem, ("invalid", "give each probability as a percent such as 3%"))

    def test_a_discrete_grid_above_40_outcomes_takes_the_percentile_path(self):
        for outcomes in (41, 60):
            with self.subTest(outcomes=outcomes):
                question = discrete(outcomes, open_lower=True, question_id=92000 + outcomes)
                bounds, _ = p2_numeric.bounds_for(question)
                lines = numeric.answer_format(bounds)
                self.assertIn("Probability below 0: XX%", lines)
                self.assertNotIn("-0.5", lines)
                reask = numeric.reask_text(("range", "SYNTHETIC"), bounds)
                self.assertIn(
                    f"The question's range is 0 (open: the answer can lie beyond it) to {outcomes - 1} (closed", reask
                )
                values = [0, 1, 2, 4, 7, 10, 13, 17, 21, 26, outcomes - 2]
                text = "SYNTHETIC.\n" + "\n".join(f"Percentile {p}: {v}" for p, v in zip(numeric.PERCENTILES, values))
                text += "\nProbability below 0: 0.5%"
                _, _, [forecast], [comment] = self.run_one("true", Script(first=text), question)
                cdf = forecast["continuous_cdf"]
                self.assertEqual(len(cdf), outcomes + 1)
                self.assertEqual(site_problems(cdf, open_lower=True, open_upper=False, outcomes=outcomes), [])
                self.assertIn("from eleven percentiles", self.rule_line(comment))
                self.assertEqual(self.sealed_records()[-1]["p2"]["answer"], "percentiles")


    def test_discrete_tail_lines_name_the_first_and_last_outcomes(self):
        bounds, _ = p2_numeric.bounds_for(discrete(41, open_lower=True, open_upper=True, question_id=92141))
        lines = numeric.answer_format(bounds)
        self.assertIn("Probability below 0: XX%", lines)
        self.assertIn("Probability above 40: XX%", lines)
        self.assertNotIn("0.5", lines)
        reask = numeric.reask_text(("range", "SYNTHETIC"), bounds)
        self.assertIn(
            "The question's range is 0 (open: the answer can lie beyond it) to 40 (open: the answer can lie beyond it)",
            reask,
        )
        # The tails themselves still sit at the half-step bounds.
        points = numeric.with_tails({50: 20.0}, bounds, below=0.03, above=0.02)
        self.assertEqual((points[3.0], points[98.0]), (-0.5, 40.5))
        with self.assertRaises(numeric.DistributionError) as caught:
            numeric.with_tails({5: 20.0, 50: 22.0}, bounds, below=0.05)
        self.assertEqual(str(caught.exception), "The stated probability below 0 contradicts the stated 5th percentile")
        small, _ = p2_numeric.bounds_for(discrete(11, open_lower=True, open_upper=True))
        lines = numeric.discrete_answer_format(numeric.Grid(small))
        self.assertTrue(lines.startswith("Below 0: XX%\n0: XX%\n"), lines)
        self.assertTrue(lines.endswith("\n10: XX%\nAbove 10: XX%"), lines)


class DiscreteFlowTests(P2Case):
    def test_a_discrete_grid_with_an_open_lower_bound_keeps_its_stated_tail(self):
        question = discrete(11, open_lower=True)
        answer = pmf_answer([2, 3, 5, 10, 20, 21, 15, 10, 5, 3, 2], below="4%")
        _, _, [forecast], [comment] = self.run_one("true", Script(first=answer), question)
        cdf = forecast["continuous_cdf"]
        self.assertAlmostEqual(cdf[0], 0.04, places=9)
        self.assertEqual(cdf[-1], 1.0)
        self.assertEqual(site_problems(cdf, open_lower=True, open_upper=False, outcomes=11), [])
        self.assertIn("from a probability for each outcome and its chance beyond each open bound", self.rule_line(comment))
        note = self.sealed_records()[-1]["p2"]
        self.assertEqual(note["answer"], "pmf")
        self.assertEqual(note["members"][0]["below"], 0.04)
        self.assertEqual(len(note["members"][0]["pmf"]), 11)
        self.assertIsNone(note["members"][0]["stated"])

    def test_a_discrete_sum_off_by_more_than_ten_points_is_reasked(self):
        too_much = pmf_answer([5, 5, 10, 15, 25, 30, 20, 10, 5, 3, 2])
        self.assertEqual(numeric.parse_discrete_answer(too_much, GRID_11).problem,
                         ("invalid", "the probabilities sum to 130%"))
        _, _, [forecast], _ = self.run_one("true", script := Script(first=too_much, again=ELEVEN), discrete(11))
        self.assertEqual([k for k, _ in script.calls], ["first", "again"])
        member = self.sealed_records()[-1]["p2"]["members"][0]
        self.assertEqual((member["asked_again"], member["first_problem"], member["result"]), (True, "invalid", "used"))

    def test_a_valid_first_discrete_answer_survives_a_bad_reask(self):
        question = discrete(11, open_upper=True)
        mostly_above = pmf_answer([1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 2], above="80%")
        _, _, [forecast], _ = self.run_one("true", script := Script(first=mostly_above, again="SYNTHETIC: no lines."),
                                           question)
        self.assertEqual([k for k, _ in script.calls], ["first", "again"])
        member = self.sealed_records()[-1]["p2"]["members"][0]
        self.assertEqual((member["first_problem"], member["result"]), ("range", "used"))
        self.assertEqual(member["above"], 0.8)
        self.assertEqual(site_problems(forecast["continuous_cdf"], open_lower=False, open_upper=True, outcomes=11), [])

    def test_a_discrete_fallback_posts_todays_forecast(self):
        live = "SYNTHETIC live.\n" + "\n".join(
            f"Percentile {p}: {v}" for p, v in zip((10, 20, 40, 60, 80, 90), (1, 2, 4, 6, 8, 9))
        )
        _, _, [off_forecast], [off_comment] = self.run_one(None, Script(first=None, live=live), discrete(11))
        _, _, [forecast], [comment] = self.run_one("true", Script(first="SYNTHETIC.", again="SYNTHETIC.", live=live),
                                                   discrete(11))
        self.assertEqual(json.dumps(forecast, sort_keys=True), json.dumps(off_forecast, sort_keys=True))
        self.assertEqual(self.rule_line(comment), self.rule_line(off_comment))
