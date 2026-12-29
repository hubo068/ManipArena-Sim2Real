"""Synthetic gate, label isolation and counterfactual transition tests."""
import json
import unittest
import numpy as np
from gate08 import prepare, summarize, _ramp


def sample(*lengths):
    n = sum(lengths)
    return dict(x=np.zeros((n, 52), "f"), start=np.zeros((n, 2), "f"),
                y=np.zeros((n, 56), "f"), sizes=np.array(lengths, dtype=int))


class Gates(unittest.TestCase):
    def test_hysteresis_and_reset(self):
        state, w = _ramp(np.array([.05, .051, .04, .025, .025, .03,
                                    .025, .025, .025, .025, .025, .08, .04]),
                         np.array([12, 1]))
        np.testing.assert_array_equal(state, [False]+[True]*7+[False]*3+[True, False])
        np.testing.assert_allclose(w*3, [0, 1, 2, 3, 3, 3, 3, 3, 2, 1, 0, 1, 0])

    def test_timing_and_reconstruction(self):
        z = sample(60, 12)
        for scenario, indices in (("spike", [8, 28, 48, 68]),
                                  ("burst", [8, 9, 10, 48, 49, 50, 68, 69, 70])):
            v, info = prepare(z, scenario)
            np.testing.assert_array_equal(np.where(info["fault"])[0], indices)
            np.testing.assert_array_equal(v["x"], z["x"])
            self.assertIs(v["y"], z["y"])
        v, info = prepare(z, "chatter")
        np.testing.assert_allclose(v["x"][[8, 18, 28, 60], 6], [.04, .06, .04, 0])
        np.testing.assert_allclose(v["x"][[8, 18, 28, 60], 39], [.04, .02, -.02, 0])
        self.assertFalse(info["hard"][28])
        self.assertTrue(info["state"][28])
        self.assertFalse(info["state"][60])
        v, info = prepare(z, "step")
        np.testing.assert_allclose(info["smooth"][8:12]*3, [0, 1, 2, 3])
        self.assertFalse(z["x"].any())

    def test_no_lookahead_or_label_dependence(self):
        for fault in ("clean", "step", "burst", "chatter", "spike"):
            z = sample(35)
            z["x"][11:, [6, 13]] = .5
            z["y"][:] = np.nan
            v, info = prepare(z, fault)
            short, expected = prepare(sample(11), fault)
            for key in ("x", "start"):
                np.testing.assert_array_equal(v[key][:11], short[key])
            for key in expected:
                np.testing.assert_array_equal(info[key][:11], expected[key])

    def test_change_and_episode_means(self):
        z = sample(15, 1)
        z["x"][15, 0] = 10.
        z["y"][15, 34] = .25
        p, q = np.zeros((2, 16, 56))
        q[:, 35] = .03
        _, info = prepare(z, "step")
        a = summarize(z, info, p, q)
        json.dumps(a, allow_nan=False)
        self.assertEqual(a["hard"]["switches"], 1)
        self.assertAlmostEqual(a["hard"]["switch_per_k"], 1000/14)
        self.assertEqual(a["smooth"]["changes"], 3)
        self.assertAlmostEqual(a["hard"]["gate_p95"], 30.)
        self.assertAlmostEqual(a["smooth"]["gate_p95"], 10.)
        self.assertAlmostEqual(a["hard"]["mean"], 6.)
        self.assertEqual(a["smooth"]["active_episodes"], 1)
        self.assertAlmostEqual(a["smooth"]["active"], .25)
        self.assertAlmostEqual(a["smooth"]["active_xyz"], 0.)
        self.assertAlmostEqual(a["mask"]["jump_p95"], 0.)
        self.assertIsNone(a["mask"]["gate_p95"])

    def test_no_adjacent_pairs_or_events(self):
        z = sample(1, 1)
        v, info = prepare(z, "clean")
        a = summarize(v, info, z["y"], z["y"])
        for k in ("switch_per_k", "gate_p95", "jump_p95", "active", "active_xyz"):
            self.assertIsNone(a["normal"][k])
        self.assertEqual(a["hard"]["off_pct"], 0.)
        with self.assertRaises(ValueError):
            prepare(z, "future")
        with self.assertRaises(ValueError):
            summarize(z, info, z["y"][:, :14], z["y"])
