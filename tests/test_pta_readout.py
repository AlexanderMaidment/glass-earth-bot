"""
The PT-A read-out (pta_readout.py) on SYNTHETIC pairs only. Every forecast,
gain, cost and question here is made up; no file under forecasts/ is read and
nothing reaches the network. Anchors marked (c) are calculated: by hand where
the comment shows the working, and for the bootstrap from the project's arena
scoring code at seed 20261208 and 4,000 draws, the read-out's rule.

Where a test needs exact gains (the rule's edges), it gives them through
pair_gain, the one place the read-out turns a pair's p values into its gain;
test_each_type_flows_from_p_values_to_the_mean covers that step on real p
values.
"""

import ast
import contextlib
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest import mock

import support  # noqa: F401  (the repository on sys.path, and every network connection refused)

ROOT = Path(__file__).resolve().parent.parent
# scripts/pta_readout.py has the module's name, and some tests put scripts/ first on the path, so
# the top of the repository goes first again: the import below must find the module, not the script.
sys.path.insert(0, str(ROOT))

import pta_readout as pta  # noqa: E402

FINGERPRINT = "0123456789ab"  # SYNTHETIC
# SYNTHETIC gains, a question each: the worked example of the read-out's design.
BASE = [10, -5, 3, 8, 0, 12, -2, 7]
FORTY = BASE * 5  # mean 4.125 (c)
_GIVEN = object()


def make_pair(
    question_id,
    *,
    round_no=1,
    post_id=None,
    group=None,
    qtype="binary",
    resolution="resolved",
    p_live=_GIVEN,
    p_loop=_GIVEN,
    live_posted=True,
    status="completed",
    cost="0.60",
    seconds=300.0,
    fingerprint=FINGERPRINT,
):
    """One SYNTHETIC pair. A resolved question gets p values of 0.5 unless given; any other gets none."""
    post_id = question_id if post_id is None else post_id
    default_p = 0.5 if resolution == "resolved" else None
    return pta.Pair(
        round=round_no,
        question_id=question_id,
        post_id=post_id,
        group=str(post_id) if group is None else group,
        qtype=qtype,
        resolution=resolution,
        p_live=default_p if p_live is _GIVEN else p_live,
        p_loop=default_p if p_loop is _GIVEN else p_loop,
        live_posted=live_posted,
        loop_status=status,
        loop_cost_usd=None if cost is None else Decimal(cost),
        loop_seconds=seconds,
        loop_fingerprint=fingerprint,
    )


def singletons(gains, *, round_no=1, first=1001, cost="0.60"):
    """A SYNTHETIC resolved pair for each gain, each its own post and group. The ids count up from
    `first` with the same number of digits, so the groups sort in the order the gains are given."""
    pairs = [make_pair(first + i, round_no=round_no, cost=cost) for i in range(len(gains))]
    table = {(round_no, first + i): float(gain) for i, gain in enumerate(gains)}
    return pairs, table


@contextlib.contextmanager
def gains_from(table):
    """Exact SYNTHETIC gains, keyed by (round, question id), in place of the gains of the p values."""
    with mock.patch.object(pta, "pair_gain", lambda pair: table[(pair.round, pair.question_id)]):
        yield


def read_with(pairs, table, gate=pta.DEFAULT_GATE):
    with gains_from(table):
        return pta.read_out(pairs, gate=gate)


def as_line(pair, **changes):
    """A pair as a line of the pairs file, with any field changed, or left out when given "drop"."""
    line = {
        "round": pair.round,
        "question_id": pair.question_id,
        "post_id": pair.post_id,
        "group": pair.group,
        "qtype": pair.qtype,
        "resolution": pair.resolution,
        "p_live": pair.p_live,
        "p_loop": pair.p_loop,
        "live_posted": pair.live_posted,
        "loop_status": pair.loop_status,
        "loop_cost_usd": None if pair.loop_cost_usd is None else str(pair.loop_cost_usd),
        "loop_seconds": pair.loop_seconds,
        "loop_fingerprint": pair.loop_fingerprint,
    }
    for name, value in changes.items():
        if value == "drop":
            line.pop(name, None)
        else:
            line[name] = value
    return line


class TempFolderTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def write_pairs(self, lines, name="pairs.jsonl"):
        path = self.folder / name
        path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
        return path

    def run_main(self, argv, environ=None):
        printed = []
        code = pta.main(argv, environ={} if environ is None else environ, out=printed.append)
        return code, printed


class FormulaTests(unittest.TestCase):
    def test_gain_formula_and_floor(self):
        # (c) 100 x ln(0.8 / 0.5) = 100 x ln 1.6; half that for a numeric question (k = 0.5).
        self.assertAlmostEqual(pta.paired_gain(0.8, 0.5, "binary"), 47.00036292457356, places=9)
        self.assertAlmostEqual(pta.paired_gain(0.8, 0.5, "numeric"), 23.50018146228678, places=9)
        # (c) p_loop 0 counts as 1e-12: 100 x (ln 1e-12 - ln 0.5).
        self.assertAlmostEqual(pta.paired_gain(0.0, 0.5, "binary"), -2693.7873935368602, places=7)
        self.assertEqual(pta.paired_gain(0.5, 0.5, "date"), 0.0)
        for qtype, k in (("binary", 1.0), ("multiple_choice", 1.0), ("numeric", 0.5), ("discrete", 0.5), ("date", 0.5)):
            self.assertEqual(pta.k_of(qtype), k, qtype)
        with self.assertRaises(pta.ReadOutError):
            pta.paired_gain(0.8, 0.5, "conditional")

    def test_continuous_bucket_edges_match_the_arena_code(self):
        # (c) 0.7 / 3 x 200 = 46.67 of the way, so bucket 47; the bounds are in buckets 1 and 200.
        self.assertEqual(pta.continuous_bucket("3.7", 3, 6), 47)
        self.assertEqual(pta.continuous_bucket("below_lower_bound", 3, 6), 0)
        self.assertEqual(pta.continuous_bucket("above_upper_bound", 3, 6), 201)
        self.assertEqual(pta.continuous_bucket("6.0", 3, 6), 200)
        self.assertEqual(pta.continuous_bucket("3.0", 3, 6), 1)
        self.assertEqual(pta.continuous_bucket("2.0", 3, 6), 0)
        self.assertEqual(pta.continuous_bucket("6.5", 3, 6), 201)
        # (c) log scale, zero point 0: ln 50 / ln 1000 = 0.5663 of the way, so bucket 114.
        self.assertAlmostEqual(pta.unscaled_location(50, 1, 1000, 0), 0.5663233347786729, places=12)
        self.assertEqual(pta.continuous_bucket("50", 1, 1000, zero_point=0), 114)
        self.assertEqual(pta.bucket_of_unscaled(1.0, 4), 4)
        self.assertEqual(pta.p_at_bucket([0.1, 0.4, 0.8], 0), 0.1)
        self.assertAlmostEqual(pta.p_at_bucket([0.1, 0.4, 0.8], 3), 0.2, places=12)

    def test_p_at_outcome_each_type_by_hand(self):
        # Binary: the live path said 0.6 yes, the loop 0.75 yes.
        live, loop = {"probability_yes": 0.6}, {"probability_yes": 0.75}
        self.assertEqual(pta.p_at_outcome(live, "binary", "yes"), 0.6)
        self.assertEqual(pta.p_at_outcome(loop, "binary", "yes"), 0.75)
        self.assertAlmostEqual(pta.p_at_outcome(live, "binary", "no"), 0.4, places=12)
        self.assertAlmostEqual(pta.p_at_outcome(loop, "binary", "no"), 0.25, places=12)
        # (c) yes: 100 x ln(0.75 / 0.6) = 100 x ln 1.25 = +22.314; no: 100 x ln(0.25 / 0.4) = -47.000.
        self.assertAlmostEqual(pta.paired_gain(0.75, 0.6, "binary"), 22.314355131421, places=9)
        self.assertAlmostEqual(pta.paired_gain(0.25, 0.4, "binary"), -47.000362924574, places=9)

        # Multiple choice: three options, keyed by index as a sealed record keeps them; option 2 happened.
        live = {"probability_yes_per_category": {"0": 0.2, "1": 0.5, "2": 0.3}}
        loop = {"probability_yes_per_category": {"0": 0.1, "1": 0.4, "2": 0.5}}
        self.assertEqual(pta.p_at_outcome(live, "multiple_choice", "2"), 0.3)
        self.assertEqual(pta.p_at_outcome(loop, "multiple_choice", 2), 0.5)
        # (c) 100 x ln(0.5 / 0.3) = 100 x ln(5 / 3) = +51.083.
        self.assertAlmostEqual(pta.paired_gain(0.5, 0.3, "multiple_choice"), 51.082562376599, places=9)

        # Numeric: range 0 to 100, closed bounds, 4 buckets of 25 inside (5 heights). 60 is in bucket 3,
        # 50 to 75: the live path gave it 0.75 - 0.5 = 0.25, the loop 0.75 - 0.25 = 0.5.
        live_cdf = {"continuous_cdf": [0.0, 0.25, 0.5, 0.75, 1.0]}
        loop_cdf = {"continuous_cdf": [0.0, 0.125, 0.25, 0.75, 1.0]}
        self.assertEqual(pta.p_at_outcome(live_cdf, "numeric", "60", range_min=0, range_max=100), 0.25)
        self.assertEqual(pta.p_at_outcome(loop_cdf, "numeric", "60", range_min=0, range_max=100), 0.5)
        # (c) 100 x 0.5 x ln 2 = +34.657.
        self.assertAlmostEqual(pta.paired_gain(0.5, 0.25, "numeric"), 34.657359027997, places=9)

        # Discrete: outcomes 0 to 3, so the range is -0.5 to 3.5 with 4 buckets of 1. 0 is in bucket 1.
        disc_loop = {"continuous_cdf": [0.0, 0.0625, 0.125, 0.625, 1.0]}
        self.assertEqual(pta.p_at_outcome(live_cdf, "discrete", "0", range_min=-0.5, range_max=3.5), 0.25)
        self.assertEqual(pta.p_at_outcome(disc_loop, "discrete", 0, range_min=-0.5, range_max=3.5), 0.0625)
        # (c) 100 x 0.5 x ln(0.0625 / 0.25) = 50 x ln 0.25 = -69.315.
        self.assertAlmostEqual(pta.paired_gain(0.0625, 0.25, "discrete"), -69.314718055995, places=9)

        # Date: 1 Jan 2026 00:00 UTC (1767225600, Unix seconds) to 5 Jan, 4 buckets of a day.
        # 3 Jan 12:00 UTC is 216,000 s in: bucket 3.
        start, day = 1767225600, 86400
        outcome = str(start + 216000)
        self.assertEqual(
            pta.p_at_outcome(live_cdf, "date", outcome, range_min=start, range_max=start + 4 * day), 0.25
        )
        self.assertEqual(
            pta.p_at_outcome(loop_cdf, "date", start + 216000, range_min=start, range_max=start + 4 * day), 0.5
        )

        # A cdf of 201 heights rising evenly gives 1/200 to each bucket inside, here bucket 114 on a log scale.
        even = {"continuous_cdf": [i / 200 for i in range(201)]}
        self.assertAlmostEqual(
            pta.p_at_outcome(even, "numeric", "50", range_min=1, range_max=1000, zero_point=0), 0.005, places=12
        )
        # Open bounds: 0.05 below the range and 0.05 above it.
        heights = [0.05] + [0.05 + 0.9 * i / 200 for i in range(1, 200)] + [0.95]
        open_cdf = {"continuous_cdf": heights}
        self.assertEqual(pta.p_at_outcome(open_cdf, "numeric", "below_lower_bound", range_min=3, range_max=6), 0.05)
        self.assertAlmostEqual(
            pta.p_at_outcome(open_cdf, "numeric", "above_upper_bound", range_min=3, range_max=6), 0.05, places=12
        )
        self.assertAlmostEqual(pta.p_at_outcome(open_cdf, "numeric", 7.5, range_min=3, range_max=6), 0.05, places=12)

    def test_p_at_outcome_refuses_a_forecast_with_no_outcome(self):
        for resolution in (None, "unresolved"):
            with self.subTest(resolution=resolution), self.assertRaises(pta.UnresolvedRefused):
                pta.p_at_outcome({"probability_yes": 0.6}, "binary", resolution)
        # The refusal comes before the forecast is looked at: a broken one is refused, not read.
        with self.assertRaises(pta.UnresolvedRefused):
            pta.p_at_outcome("not a forecast", "numeric", "unresolved")
        for resolution in ("annulled", "ambiguous"):
            with self.subTest(resolution=resolution):
                with self.assertRaises(pta.ReadOutError) as caught:
                    pta.p_at_outcome({"probability_yes": 0.6}, "binary", resolution)
                self.assertNotIsInstance(caught.exception, pta.UnresolvedRefused)
        cdf = {"continuous_cdf": [0.0, 0.5, 1.0]}
        bad = {
            "a yes/no outcome that is neither": ({"probability_yes": 0.6}, "binary", "maybe", {}),
            "a probability over 1": ({"probability_yes": 1.2}, "binary", "yes", {}),
            "an option the forecast lacks": (
                {"probability_yes_per_category": {"0": 0.4, "1": 0.6}}, "multiple_choice", "2", {}
            ),
            "an option index with a leading zero": (
                {"probability_yes_per_category": {"0": 0.4, "1": 0.6}}, "multiple_choice", "01", {}
            ),
            "no bounds": (cdf, "numeric", "5", {}),
            "bounds the wrong way round": (cdf, "numeric", "5", {"range_min": 10, "range_max": 0}),
            "an outcome that is not a number": (cdf, "numeric", "nan", {"range_min": 0, "range_max": 10}),
            "a cdf that falls": ({"continuous_cdf": [0.0, 0.6, 0.5]}, "numeric", "5", {"range_min": 0, "range_max": 10}),
            "a zero point inside the range": (cdf, "numeric", "5", {"range_min": 0, "range_max": 10, "zero_point": 5}),
            "a type the read-out does not know": ({"probability_yes": 0.6}, "conditional", "yes", {}),
        }
        for name, (forecast, qtype, resolution, bounds) in bad.items():
            with self.subTest(name), self.assertRaises(pta.ReadOutError):
                pta.p_at_outcome(forecast, qtype, resolution, **bounds)


class BootstrapTests(unittest.TestCase):
    def test_bootstrap_reproducible_with_seed_20261208(self):
        draws = pta.cluster_bootstrap([[gain] for gain in BASE])
        self.assertEqual(len(draws), 4000)
        self.assertEqual(draws, sorted(draws))
        # (c) the arena's own bootstrap of these 8 gains gives the same draws.
        self.assertEqual((draws[100], draws[800], draws[3899]), (0.125, 2.5, 8.125))
        self.assertEqual(pta.interval_two_sided_95(draws), (0.125, 8.125))
        self.assertEqual(pta.lower_one_sided_80(draws), 2.5)
        self.assertEqual(sum(1 for draw in draws if draw > 0) / 4000, 0.97875)
        # The same seed gives the same draws, twice; another seed does not.
        self.assertEqual(pta.cluster_bootstrap([[gain] for gain in BASE]), draws)
        self.assertNotEqual(pta.cluster_bootstrap([[gain] for gain in BASE], seed=20261209), draws)
        equal = pta.cluster_bootstrap([[5.0]] * 8)
        self.assertEqual(set(equal), {5.0})
        self.assertEqual(pta.interval_two_sided_95(equal), (5.0, 5.0))
        with self.assertRaises(pta.ReadOutError):
            pta.cluster_bootstrap([])
        with self.assertRaises(pta.ReadOutError):
            pta.cluster_bootstrap([[1.0], []])

    def test_grouped_bootstrap_resamples_whole_groups(self):
        groups = [[10, -5], [3], [8, 0, 12], [-2], [7]]
        draws = pta.cluster_bootstrap(groups)
        # (c) the same 8 gains in 5 groups: a narrower spread here than as singletons, and other draws.
        self.assertEqual((draws[100], draws[800], draws[3899]), (0.8, 2.6666666666666665, 6.333333333333333))
        self.assertEqual(sum(1 for draw in draws if draw > 0) / 4000, 0.9905)
        # Every draw is made of whole groups: with a group of four 1s and a group of one -100, a draw of
        # 2 groups can only be 1, (4 - 100) / 5 = -19.2 or -100 (c).
        self.assertEqual(set(pta.cluster_bootstrap([[1, 1, 1, 1], [-100]])), {1.0, -19.2, -100.0})

        # Through the read-out: the questions of a post are one group, unless the file says otherwise.
        posts = {101: [10, -5], 102: [3], 103: [8, 0, 12], 104: [-2], 105: [7]}
        pairs, table = [], {}
        for post, gains in posts.items():
            for index, gain in enumerate(gains):
                question = post * 10 + index + 1
                pairs.append(make_pair(question, post_id=post))
                table[(1, question)] = float(gain)
        grouped = read_with(pairs, table)
        self.assertEqual((grouped.n_pairs, grouped.n_groups, grouped.mean_gain), (8, 5, 4.125))
        self.assertEqual(grouped.two_sided_95, (0.8, 6.333333333333333))
        self.assertEqual(grouped.one_sided_80_lower, 2.6666666666666665)
        self.assertEqual(grouped.share_above_zero, 0.9905)
        alone = [make_pair(p.question_id, post_id=p.post_id, group=str(p.question_id)) for p in pairs]
        ungrouped = read_with(alone, table)
        self.assertEqual((ungrouped.n_groups, ungrouped.two_sided_95), (8, (0.125, 8.125)))


class RuleTests(unittest.TestCase):
    def test_pass_rule(self):
        pairs, table = singletons(FORTY)
        result = read_with(pairs, table)
        # (c) mean 4.125, draws[100] 2.375 and draws[3899] 5.9; draws[800] 3.375; every draw above 0.
        self.assertEqual(result.verdict, "PASS")
        self.assertEqual(result.reasons, [])
        self.assertEqual((result.n_pairs, result.n_groups, result.mean_gain), (40, 40, 4.125))
        self.assertEqual(result.two_sided_95, (2.375, 5.9))
        self.assertEqual(result.one_sided_80_lower, 3.375)
        self.assertEqual(result.share_above_zero, 1.0)
        self.assertEqual((result.completion, result.mean_cost_usd), (1.0, Decimal("0.60")))
        self.assertEqual(result.fingerprints, [FINGERPRINT])

    def test_fail_rule(self):
        for shift, mean in ((5, -0.875), (4.125, 0.0)):
            with self.subTest(shift=shift):
                pairs, table = singletons([gain - shift for gain in FORTY])
                result = read_with(pairs, table)
                self.assertEqual((result.verdict, result.mean_gain), ("FAIL", mean))
                self.assertEqual(len(result.reasons), 1)
        # Just above 0 is not a FAIL: mean 0.125 and draws[100] -1.625 (c), so OPEN.
        pairs, table = singletons([gain - 4 for gain in FORTY])
        result = read_with(pairs, table)
        self.assertEqual((result.verdict, result.mean_gain), ("OPEN", 0.125))
        self.assertEqual(result.reasons, ["the two-sided 95% interval is not above 0"])
        # FAIL is checked first: it stands even when completion and cost fail too.
        pairs, table = singletons([gain - 5 for gain in FORTY], cost="2.00")
        pairs += [make_pair(2001 + i, p_live=0.5, p_loop=None, status="failed", cost="2.00") for i in range(10)]
        self.assertEqual(read_with(pairs, table).verdict, "FAIL")
        # FAIL needs 40 resolved pairs: 39 at -1 are OPEN, 40 are FAIL.
        pairs, table = singletons([-1] * 39)
        result = read_with(pairs, table)
        self.assertEqual(result.verdict, "OPEN")
        self.assertIn("39 resolved pairs, under 40", result.reasons)
        pairs, table = singletons([-1] * 40)
        self.assertEqual(read_with(pairs, table).verdict, "FAIL")

    def test_two_sided_gate_at_its_edge(self):
        # (c) shifting every gain by 2.375 puts draws[100] at exactly 0: not above 0, so OPEN.
        pairs, table = singletons([gain - 2.375 for gain in FORTY])
        result = read_with(pairs, table)
        self.assertEqual(result.two_sided_95[0], 0.0)
        self.assertEqual((result.verdict, result.reasons), ("OPEN", ["the two-sided 95% interval is not above 0"]))
        # (c) by 2.25, draws[100] is 0.125: PASS.
        pairs, table = singletons([gain - 2.25 for gain in FORTY])
        result = read_with(pairs, table)
        self.assertEqual((result.two_sided_95[0], result.verdict), (0.125, "PASS"))

    def test_one_sided_gate_at_its_edge(self):
        # (c) by 2.5: mean 1.625, draws[100] -0.125 and draws[800] 0.875. OPEN at the default gate, PASS
        # at one_sided_80.
        pairs, table = singletons([gain - 2.5 for gain in FORTY])
        two = read_with(pairs, table, gate="two_sided_95")
        one = read_with(pairs, table, gate="one_sided_80")
        self.assertEqual((two.mean_gain, two.two_sided_95[0], two.one_sided_80_lower), (1.625, -0.125, 0.875))
        self.assertEqual((two.verdict, one.verdict), ("OPEN", "PASS"))
        self.assertEqual((two.gate, one.gate), ("two_sided_95", "one_sided_80"))
        # (c) by 3.375, draws[800] is exactly 0: OPEN at one_sided_80 too.
        pairs, table = singletons([gain - 3.375 for gain in FORTY])
        result = read_with(pairs, table, gate="one_sided_80")
        self.assertEqual(result.one_sided_80_lower, 0.0)
        self.assertEqual((result.verdict, result.reasons), ("OPEN", ["the one-sided 80% lower bound is not above 0"]))
        # (c) by 3.25, draws[800] is 0.125: PASS at one_sided_80, OPEN at two_sided_95 (draws[100] -0.875).
        pairs, table = singletons([gain - 3.25 for gain in FORTY])
        self.assertEqual(read_with(pairs, table, gate="one_sided_80").verdict, "PASS")
        self.assertEqual(read_with(pairs, table, gate="two_sided_95").verdict, "OPEN")

    def test_open_under_40_pairs(self):
        # (c) the first 39 gains: mean 4.05 and draws[100] 2.21, so only the count is short.
        pairs, table = singletons(FORTY[:39])
        result = read_with(pairs, table)
        self.assertEqual((result.verdict, result.reasons), ("OPEN", ["39 resolved pairs, under 40"]))
        empty = pta.read_out([])
        self.assertEqual(empty.verdict, "OPEN")
        self.assertEqual(
            empty.reasons,
            [
                "0 resolved pairs, under 40",
                "no interval, with no resolved pairs",
                "no question in the sample",
                "no loop started, so there is no mean cost",
            ],
        )
        self.assertIsNone(empty.mean_gain)

    def test_completion_check_at_its_edge(self):
        # (c) 57 completed of 60 is 95% exactly: PASS. The 57 gains have draws[100] 2.74.
        pairs, table = singletons(BASE * 7 + [10])
        failed = [make_pair(1058 + i, p_live=0.5, p_loop=None, status="failed") for i in range(4)]
        result = read_with(pairs + failed[:3], table)
        self.assertEqual((result.n_completed, result.n_posted, result.completion), (57, 60, 0.95))
        self.assertEqual(result.verdict, "PASS")
        # 57 of 61 is 93.44%: OPEN, for completion alone.
        result = read_with(pairs + failed, table)
        self.assertEqual(result.verdict, "OPEN")
        self.assertEqual(result.reasons, ["completion 57 of 61 (93.44%) is under 95%"])

    def test_cost_check_at_its_edge(self):
        # A mean of US$1.50 exactly passes.
        pairs, table = singletons(FORTY, cost="1.50")
        result = read_with(pairs, table)
        self.assertEqual((result.mean_cost_usd, result.verdict), (Decimal("1.50"), "PASS"))
        # (c) one loop at 1.51: 60.01 / 40 = 1.50025, over the limit.
        pairs[-1] = make_pair(pairs[-1].question_id, cost="1.51")
        result = read_with(pairs, table)
        self.assertEqual((result.mean_cost_usd, result.verdict), (Decimal("1.50025"), "OPEN"))
        self.assertEqual(result.reasons, ["the mean cost US$1.5003 is over US$1.50"])
        # (c) a started loop with an unknown cost counts at 1.50: (39 x 0.60 + 1.50) / 40 = 0.6225.
        pairs, table = singletons(FORTY)
        pairs[-1] = make_pair(pairs[-1].question_id, cost=None)
        self.assertEqual(read_with(pairs, table).mean_cost_usd, Decimal("0.6225"))
        # (c) a failed loop's cost counts: (40 x 1.50 + 1.80) / 41 = 1.50732, over the limit (shown raised).
        pairs, table = singletons(FORTY, cost="1.50")
        pairs.append(make_pair(2001, p_live=0.5, p_loop=None, status="failed", cost="1.80"))
        result = read_with(pairs, table)
        self.assertEqual((result.n_started, result.verdict), (41, "OPEN"))
        self.assertEqual(result.reasons, ["the mean cost US$1.5074 is over US$1.50"])
        # A loop that never started costs nothing and is not in the mean cost, though it fails completion:
        # 40 of 42 is 95.24%, still a PASS.
        pairs, table = singletons(FORTY, cost="1.50")
        pairs += [make_pair(2001 + i, p_live=0.5, p_loop=None, status=s, cost=None) for i, s in
                  enumerate(("not_started", "not_due"))]
        result = read_with(pairs, table)
        self.assertEqual((result.n_started, result.mean_cost_usd, result.verdict), (40, Decimal("1.50"), "PASS"))

    def test_failures_count_against_completion_not_the_mean(self):
        pairs, table = singletons(FORTY)
        # Two late loops with forecasts that would have scored very badly: left out of the mean.
        late = [make_pair(2001 + i, status="late") for i in range(2)]
        table.update({(1, 2001): -500.0, (1, 2002): -500.0})
        result = read_with(pairs + late, table)
        self.assertEqual((result.mean_gain, result.n_pairs, result.n_completed, result.n_posted), (4.125, 40, 40, 42))
        self.assertEqual(result.statuses["late"], 2)
        self.assertEqual(result.verdict, "PASS")  # 40 of 42 is 95.24%
        # A line marked completed that ran over 20 minutes counts as an overrun; 1,200 s exactly does not.
        over = make_pair(2003, seconds=1200.5)
        table[(1, 2003)] = -500.0
        result = read_with(pairs + late + [over], table)
        self.assertEqual((result.statuses["overrun"], result.n_completed, result.mean_gain), (1, 40, 4.125))
        self.assertEqual((result.verdict, result.reasons), ("OPEN", ["completion 40 of 43 (93.02%) is under 95%"]))
        at_wall = make_pair(2003, seconds=1200.0)
        table[(1, 2003)] = 4.125
        result = read_with(pairs + [at_wall], table)
        self.assertEqual((result.n_completed, result.n_pairs, result.mean_gain), (41, 41, 4.125))

    def test_annulled_and_unposted_left_out(self):
        pairs, table = singletons(FORTY)
        plain = read_with(pairs, table)
        extra = [
            make_pair(3001, resolution="annulled", cost="9.99"),
            make_pair(3002, resolution="ambiguous", status="failed", cost="9.99"),
            make_pair(3003, live_posted=False, status="not_started", cost=None),
            # Not posted, though resolved and with a completed loop: still left out.
            make_pair(3004, live_posted=False, p_live=None, p_loop=0.9, cost="9.99"),
        ]
        table[(1, 3004)] = 1000.0
        result = read_with(pairs + extra, table)
        self.assertEqual((result.n_read, result.n_annulled, result.n_not_posted), (44, 2, 2))
        for name in ("n_posted", "n_completed", "n_started", "n_pairs", "n_groups", "mean_gain", "two_sided_95",
                     "one_sided_80_lower", "share_above_zero", "completion", "mean_cost_usd", "verdict", "reasons"):
            self.assertEqual(getattr(result, name), getattr(plain, name), name)

    def test_unresolved_questions_refused(self):
        # A forecast of a question that has not resolved cannot even be made into a pair.
        with self.assertRaises(pta.UnresolvedRefused):
            make_pair(2001, resolution="unresolved", p_live=0.5, p_loop=0.7)
        with self.assertRaises(pta.UnresolvedRefused):
            make_pair(2001, resolution="unresolved", p_live=None, p_loop=0.7)
        # An unresolved question's status and cost are public and count; it has no forecast in the mean.
        pairs, table = singletons(FORTY)
        waiting = [make_pair(2001 + i, resolution="unresolved", cost="1.00") for i in range(2)]
        result = read_with(pairs + waiting, table)
        self.assertEqual((result.n_unresolved, result.n_posted, result.n_completed), (2, 42, 42))
        self.assertEqual((result.n_pairs, result.mean_gain, result.n_started), (40, 4.125, 42))


class FileTests(TempFolderTestCase):
    def test_unresolved_line_with_a_forecast_stops_the_read_out(self):
        pairs, _ = singletons(FORTY[:3])
        lines = [as_line(pair) for pair in pairs]
        lines.insert(1, as_line(make_pair(2001, resolution="unresolved"), p_live=0.4, p_loop=0.7123))
        path = self.write_pairs(lines)
        with self.assertRaises(pta.UnresolvedRefused) as caught:
            pta.read_pairs(path)
        message = str(caught.exception)
        self.assertIn("pairs line 2: round 1, question 2001 has not resolved", message)
        self.assertNotIn("0.7123", message)
        self.assertNotIn("0.4", message)
        code, printed = self.run_main(["--pairs", str(path)])
        self.assertEqual(code, 1)
        self.assertEqual(len(printed), 1)
        self.assertTrue(printed[0].startswith("Refused: pairs line 2"), printed)
        # Without a forecast the same line is read: it counts in completion and cost only.
        lines[1] = as_line(make_pair(2001, resolution="unresolved"))
        self.assertEqual(len(pta.read_pairs(self.write_pairs(lines))), 4)

    def test_read_pairs_checks_every_field(self):
        good = as_line(make_pair(1001))
        self.assertEqual(pta.read_pairs(self.write_pairs([good])), [make_pair(1001)])
        # The group defaults to the post id; a group given is kept.
        self.assertEqual(pta.read_pairs(self.write_pairs([dict(good, group=None, post_id=77)]))[0].group, "77")
        self.assertEqual(pta.read_pairs(self.write_pairs([dict(good, group="g1")]))[0].group, "g1")
        self.assertEqual(pta.read_pairs(self.write_pairs([as_line(make_pair(1001), group="drop")]))[0].group, "1001")
        # Unknown and spend.py's word for an unknown cost both mean not known.
        self.assertIsNone(pta.read_pairs(self.write_pairs([dict(good, loop_cost_usd="Unknown")]))[0].loop_cost_usd)
        self.assertIsNone(pta.read_pairs(self.write_pairs([dict(good, loop_cost_usd=None)]))[0].loop_cost_usd)
        # Blank lines are skipped.
        path = self.folder / "blank.jsonl"
        path.write_text("\n" + json.dumps(good) + "\n\n", encoding="utf-8")
        self.assertEqual(len(pta.read_pairs(path)), 1)
        # Lines end at "\n", with or without "\r", the same on every platform; a line break
        # character inside a JSON string does not end a line.
        lines = [dict(good, group="g\u2028h"), dict(good, question_id=1002)]
        with path.open("w", encoding="utf-8", newline="") as handle:
            handle.write("".join(json.dumps(line, ensure_ascii=False) + "\r\n" for line in lines))
        self.assertEqual([pair.group for pair in pta.read_pairs(path)], ["g\u2028h", "1001"])
        bad = {
            "a field that is not a pairs field": dict(good, title="SYNTHETIC"),
            "no loop_status": as_line(make_pair(1001), loop_status="drop"),
            "round true": dict(good, round=True),
            "round 0": dict(good, round=0),
            "a question id as text": dict(good, question_id="1001"),
            "a type the read-out does not know": dict(good, qtype="conditional"),
            "a resolution the read-out does not know": dict(good, resolution="pending"),
            "p over 1": dict(good, p_loop=1.5),
            "p as text": dict(good, p_live="0.5"),
            "live_posted as text": dict(good, live_posted="yes"),
            "a status the read-out does not know": dict(good, loop_status="done"),
            "a negative cost": dict(good, loop_cost_usd="-1"),
            "a cost as a number": dict(good, loop_cost_usd=0.6),
            "a cost with an exponent": dict(good, loop_cost_usd="1e3"),
            "negative seconds": dict(good, loop_seconds=-1),
            "a fingerprint that is not hex": dict(good, loop_fingerprint="SYNTHETIC-fp"),
            "a resolved, completed pair with no p_loop": dict(good, p_loop=None),
            "an annulled question with a forecast": dict(good, resolution="annulled"),
            "an empty group": dict(good, group=""),
        }
        for name, line in bad.items():
            with self.subTest(name):
                with self.assertRaises(pta.ReadOutError) as caught:
                    pta.read_pairs(self.write_pairs([good, line]))
                self.assertNotIsInstance(caught.exception, pta.UnresolvedRefused)
                self.assertTrue(str(caught.exception).startswith("pairs line 2"), str(caught.exception))
        for name, text in {"not JSON": "{round: 1", "a JSON list": "[1, 2]", "NaN": '{"round": NaN}'}.items():
            with self.subTest(name):
                path.write_text(text + "\n", encoding="utf-8")
                with self.assertRaises(pta.ReadOutError):
                    pta.read_pairs(path)
        with self.assertRaises(pta.ReadOutError) as caught:
            pta.read_pairs(self.write_pairs([good, good]))
        self.assertIn("round 1, question 1001 is given twice", str(caught.exception))
        # The same question in two rounds is two pairs.
        self.assertEqual(len(pta.read_pairs(self.write_pairs([good, dict(good, round=2)]))), 2)
        with self.assertRaises(pta.ReadOutError):
            pta.read_pairs(self.folder / "missing.jsonl")

    def test_each_type_flows_from_p_values_to_the_mean(self):
        # The hand-worked p values of test_p_at_outcome_each_type_by_hand, one question of each type.
        worked = [
            ("binary", 0.6, 0.75, 22.314355131421),
            ("multiple_choice", 0.3, 0.5, 51.082562376599),
            ("numeric", 0.25, 0.5, 34.657359027997),
            ("discrete", 0.25, 0.0625, -69.314718055995),
            ("date", 0.25, 0.5, 34.657359027997),
        ]
        lines = [
            as_line(make_pair(1001 + i, qtype=qtype, p_live=p_live, p_loop=p_loop))
            for i, (qtype, p_live, p_loop, _) in enumerate(worked)
        ]
        result = pta.read_out(pta.read_pairs(self.write_pairs(lines)))
        # (c) the mean of the five hand-worked gains: +14.679.
        self.assertAlmostEqual(result.mean_gain, sum(gain for *_, gain in worked) / 5, places=9)
        self.assertAlmostEqual(result.mean_gain, 14.679383501600, places=9)
        self.assertEqual((result.n_pairs, result.verdict), (5, "OPEN"))

    def test_round_pooling(self):
        # The same 20 posts in both rounds: each round is OPEN alone, and pooled they are 40 groups.
        first, table = singletons(FORTY[:20], round_no=1)
        second, more = singletons(FORTY[20:], round_no=2)
        table.update(more)
        with gains_from(table):
            result = pta.read_out_rounds(second + first)
        self.assertEqual(list(result), ["round 1", "round 2", "pooled"])
        for name in ("round 1", "round 2"):
            self.assertEqual(result[name].verdict, "OPEN", name)
            self.assertIn("20 resolved pairs, under 40", result[name].reasons)
        pooled = result["pooled"]
        self.assertEqual((pooled.rounds, pooled.n_pairs, pooled.n_groups), ((1, 2), 40, 40))
        # (c) the 40 gains in the same order as test_pass_rule, so the same draws.
        self.assertEqual((pooled.mean_gain, pooled.two_sided_95, pooled.verdict), (4.125, (2.375, 5.9), "PASS"))
        self.assertEqual(result["round 1"].rounds, (1,))

    def test_same_result_twice_for_the_same_seed(self):
        lines = []
        for i, (p_live, p_loop) in enumerate([(0.5, 0.6), (0.4, 0.3), (0.7, 0.8), (0.2, 0.25)] * 12):
            lines.append(as_line(make_pair(1001 + i, post_id=1001 + i // 2, p_live=p_live, p_loop=p_loop)))
        path = self.write_pairs(lines)
        pairs = pta.read_pairs(path)
        once, twice = pta.read_out(pairs), pta.read_out(pairs)
        self.assertEqual(once, twice)
        # The order of the lines does not change a draw.
        self.assertEqual(pta.read_out(list(reversed(pairs))), once)
        self.assertEqual(self.run_main(["--pairs", str(path)]), self.run_main(["--pairs", str(path)]))
        self.assertEqual(once.n_groups, 24)

    def test_gate_setting(self):
        self.assertEqual(pta.gate_from_env({}), "two_sided_95")
        self.assertEqual(pta.gate_from_env({pta.GATE_ENV: ""}), "two_sided_95")
        self.assertEqual(pta.gate_from_env({pta.GATE_ENV: "one_sided_80"}), "one_sided_80")
        self.assertEqual(pta.gate_from_env({pta.GATE_ENV: " One_Sided_80 "}), "one_sided_80")
        for value in ("one_sided_90", "two-sided", "95"):
            with self.subTest(value), self.assertRaises(pta.GateSettingError):
                pta.gate_from_env({pta.GATE_ENV: value})
        with self.assertRaises(pta.GateSettingError):
            pta.read_out([], gate="two-sided")
        pairs, _ = singletons(FORTY[:3])
        path = str(self.write_pairs([as_line(pair) for pair in pairs]))
        code, printed = self.run_main(["--pairs", path])
        self.assertEqual(code, 0)
        self.assertTrue(printed[0].startswith("PT-A read-out, gate two_sided_95:"), printed[0])
        code, printed = self.run_main(["--pairs", path], environ={pta.GATE_ENV: "one_sided_80"})
        self.assertTrue(printed[0].startswith("PT-A read-out, gate one_sided_80:"), printed[0])
        # The flag overrides the setting.
        code, printed = self.run_main(["--pairs", path, "--gate", "two_sided_95"], environ={pta.GATE_ENV: "one_sided_80"})
        self.assertTrue(printed[0].startswith("PT-A read-out, gate two_sided_95:"), printed[0])
        for argv, environ in ((["--gate", "one_sided_90"], {}), ([], {pta.GATE_ENV: "x"})):
            with self.subTest(argv=argv, environ=environ):
                code, printed = self.run_main(["--pairs", path, *argv], environ=environ)
                self.assertEqual(code, 1)
                self.assertEqual(len(printed), 1)
                self.assertTrue(printed[0].startswith("Stopped: "), printed)

    def test_output_has_no_site_text(self):
        site_text = "Will the SYNTHETIC index close above 100 in Paris by March"
        lines = []
        # Round 1: 10 pairs that gain, a question not yet resolved, an annulled one, one not posted and a
        # failed loop of unknown cost. Each pair's group holds text shaped like a question's.
        for i in range(10):
            pair = make_pair(1001 + i, p_live=0.5, p_loop=0.6, group=f"{site_text} {i}")
            lines.append(as_line(pair))
        lines.append(as_line(make_pair(1011, resolution="unresolved", group=site_text)))
        lines.append(as_line(make_pair(1012, resolution="annulled", group=site_text)))
        lines.append(as_line(make_pair(1013, live_posted=False, status="not_started", group=site_text)))
        lines.append(as_line(make_pair(1014, p_live=0.5, p_loop=None, status="failed", cost=None, group=site_text)))
        # Round 2: 40 pairs that lose, so FAIL. Round 3: nothing in the sample. Round 4: two pairs either
        # side of 0 at a high cost.
        lines += [as_line(make_pair(2001 + i, round_no=2, p_live=0.5, p_loop=0.4)) for i in range(40)]
        lines.append(as_line(make_pair(3001, round_no=3, live_posted=False, status="not_started")))
        lines.append(as_line(make_pair(4001, round_no=4, p_live=0.5, p_loop=0.6, cost="2.00")))
        lines.append(as_line(make_pair(4002, round_no=4, p_live=0.5, p_loop=0.4, cost="2.00")))
        path = self.write_pairs(lines)
        allowed = set(
            "PT A read out gate two_sided_ one_sided_ PASS FAIL OPEN needs the two sided one interval of mean gain "
            "above lower bound Bootstrap draws seed whole question groups drawn round rounds and pooled questions "
            "left no live post annulled or ambiguous sample loop completed failed late overrun not started due "
            "cost limit US none pairs resolved in yet to share prompt fingerprints open fail because under is "
            "completion over interval with there so at on The same numbers are file as JSON".split()
        )
        for gate in pta.GATES:
            with self.subTest(gate):
                out_path = self.folder / f"readout-{gate}.json"
                code, printed = self.run_main(["--pairs", str(path), "--gate", gate, "--out", str(out_path)])
                self.assertEqual(code, 0, printed)
                report = "\n".join(printed)
                written = out_path.read_text(encoding="utf-8")
                for text in (report, written):
                    self.assertNotIn("SYNTHETIC", text)
                    self.assertNotIn("Paris", text)
                words = re.findall(r"[0-9a-f]{12}|[A-Za-z_]+", report)
                strange = sorted({word for word in words if word not in allowed and word != FINGERPRINT})
                self.assertEqual(strange, [], report)
                self.assertEqual(printed[0].split(":")[0], f"PT-A read-out, gate {gate}")
                # Every condition the report can give is here, one block each.
                for header in ("round 1: OPEN", "round 2: FAIL", "round 3: OPEN", "round 4: OPEN",
                               "pooled (rounds 1, 2, 3 and 4): FAIL"):
                    self.assertIn(header, printed)
                document = json.loads(written)
                self.assertEqual((document["gate"], document["draws"], document["seed"]), (gate, 4000, 20261208))
                self.assertEqual(list(document["readouts"]), ["round 1", "round 2", "round 3", "round 4", "pooled"])
                self.assertEqual(document["readouts"]["round 2"]["verdict"], "FAIL")
                self.assertEqual(document["readouts"]["round 1"]["mean_cost_usd"], str(Decimal("8.10") / 12))


class FileAndModuleTests(TempFolderTestCase):
    def test_the_script_runs_the_read_out(self):
        pairs, _ = singletons(FORTY[:3])
        path = self.write_pairs([as_line(pair) for pair in pairs])
        environ = {key: value for key, value in os.environ.items() if key != pta.GATE_ENV}
        script = str(ROOT / "scripts" / "pta_readout.py")
        # The script and the module share a name. Run as documented, the script's folder is first on
        # the path, here with the top of the repository on it already, after that folder.
        self.assertEqual(Path(pta.__file__).resolve(), ROOT / "pta_readout.py")
        result = subprocess.run(
            [sys.executable, script, "--pairs", str(path)],
            capture_output=True,
            text=True,
            timeout=60,
            env=dict(environ, PYTHONPATH=str(ROOT)),
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(result.stdout.startswith("PT-A read-out, gate two_sided_95:"), result.stdout)
        self.assertIn("round 1: OPEN", result.stdout)
        result = subprocess.run(
            [sys.executable, "-I", script, "--pairs", str(self.folder / "missing.jsonl")],
            capture_output=True,
            text=True,
            timeout=60,
            env=dict(environ, **{pta.GATE_ENV: "one_sided_80"}),
        )
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertTrue(result.stdout.startswith("Stopped: "), result.stdout)

    def test_module_is_pure_standard_library(self):
        tree = ast.parse((ROOT / "pta_readout.py").read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported |= {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                imported.add((node.module or "").split(".")[0])
        self.assertLessEqual(imported, set(sys.stdlib_module_names) | {"__future__"})
        for name in ("socket", "http", "urllib", "ssl", "subprocess", "asyncio"):
            self.assertNotIn(name, imported)

    def test_new_files_have_no_em_dashes_or_key_shaped_strings(self):
        key_shaped = re.compile(r"sk-or-v1-[0-9a-f]{20,}|sk-ant-[A-Za-z0-9_-]{20,}")
        for name in ("pta_readout.py", "scripts/pta_readout.py", "tests/test_pta_readout.py"):
            text = (ROOT / name).read_bytes().decode("utf-8")
            self.assertNotIn(chr(0x2014), text, name)
            self.assertIsNone(key_shaped.search(text), name)

    def test_unknown_cost_marker_is_the_spend_records_own(self):
        import spend

        self.assertEqual(pta.UNKNOWN_COST, spend.UNKNOWN)


if __name__ == "__main__":
    unittest.main()
