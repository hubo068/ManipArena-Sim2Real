"""Temporary faults, abstention, censoring and score isolation."""
import json
import unittest
import numpy as np
from gate09 import SCENARIOS, prepare, summarize, startup


def sample(*lengths):
    n = sum(lengths)
    return dict(x=np.zeros((n, 52), "f"), start=np.zeros((n, 2), "f"),
                y=np.zeros((n, 56), "f"), sizes=np.array(lengths, dtype=int))


def scores(z, scenario):
    _, info = prepare(z, scenario)
    p, q = np.zeros((2, len(z["x"]), 56))
    q[:, 28] = .03
    result = summarize(z, info, p, q)
    json.dumps(result, allow_nan=False)
    return result


class TemporaryFaults(unittest.TestCase):
    def test_startup_blackout_blocks_even_with_future(self):
        z = sample(1, 40, 3)
        z["x"][2:, 6] = .7
        self.assertEqual(startup(z), dict(episodes=3, blocked=3, left_blocked=3, right_blocked=3))
        self.assertTrue(np.isfinite(z["x"]).all())
        self.assertTrue(np.isfinite(z["start"]).all())

    def test_causality_and_episode_reset(self):
        for scenario in SCENARIOS:
            z = sample(65, 13)
            z["y"][:] = np.nan
            z["x"][55:65, 6] = .7
            v, info = prepare(z, scenario)
            self.assertIs(v["y"], z["y"])
            for sl, n in ((slice(0, 55), 55), (slice(65, 78), 13)):
                short, expected = prepare(sample(n), scenario)
                for key in ("x", "start"):
                    np.testing.assert_array_equal(v[key][sl], short[key])
                for key in expected:
                    np.testing.assert_array_equal(info[key][sl], expected[key])

    def test_chatter_and_near(self):
        z = sample(60)
        v, info = prepare(z, "chatter")
        np.testing.assert_array_equal(np.where(info["fault"])[0], np.arange(8, 48))
        np.testing.assert_allclose(v["x"][[8, 18, 28, 38, 48, 49], 6],
                                   [.04, .06, .04, .06, .06, 0.])
        np.testing.assert_allclose(v["x"][[48, 49], 32], [0., -.06], atol=1e-7)
        self.assertFalse(z["x"].any())
        row = scores(z, "near")
        self.assertEqual(row["hard"]["request_median_ms"], 0.)
        self.assertEqual(row["smooth"]["request_median_ms"], 100.)
        self.assertEqual(row["smooth"]["weight_p95_ms"], 200.)

    def test_finite_step_and_complete_followup(self):
        # 28 origins precede t=30, so only the last episode has 10 clean origins.
        z = sample(27, 37, 38)
        z["y"][-1, 34] = .25
        a = scores(z, "step")
        for row in a.values():
            self.assertEqual(row["post_n"], 1)
            self.assertEqual(row["active_n"], 1)
        self.assertEqual(a["hard"]["request_median_ms"], 50.)
        self.assertEqual(a["smooth"]["request_p95_ms"], 150.)
        self.assertEqual(a["smooth"]["weight_median_ms"], 250.)
        self.assertEqual(a["smooth"]["weight_unrecovered_pct"], 0.)
        self.assertAlmostEqual(a["hard"]["post_xyz"], 3.)
        self.assertAlmostEqual(a["smooth"]["post_xyz"], 12.)
        self.assertAlmostEqual(a["mask"]["post_xyz"], 30.)
        self.assertIsNone(a["mask"]["request_median_ms"])

    def test_unrecovered_and_no_trigger(self):
        z = sample(50, 50, 50)
        # A residual .04 holds the smooth latch in episode 2.
        z["x"][78:100, 6] = .04
        z["x"][78, 32] = .04
        # Episode 3 has real levels that exactly cancel the injection.
        z["x"][108:128, [6, 13]] = -.10
        z["x"][108, [32, 39]] = -.10
        z["x"][128, [32, 39]] = .10
        a = scores(z, "step")["smooth"]
        self.assertEqual(a["post_n"], 3)
        self.assertEqual(a["recovery_n"], 2)
        self.assertEqual(a["request_unrecovered_pct"], 50.)
        self.assertEqual(a["weight_unrecovered_pct"], 50.)
        self.assertEqual(a["weight_p95_ms"], 250.)

    def test_empty_denominators(self):
        for scenario in SCENARIOS:
            for row in scores(sample(1, 7), scenario).values():
                self.assertIsNone(row["post_xyz"])
                self.assertIsNone(row["request_unrecovered_pct"])
                self.assertEqual(row["recovery_n"], 0)
        with self.assertRaises(ValueError):
            prepare(sample(75), "unknown")
