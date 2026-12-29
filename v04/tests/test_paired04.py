"""Pure synthetic tests for the V0.4 episode-paired bootstrap."""
import json
import unittest

import numpy as np
from paired04 import paired


class PairedTests(unittest.TestCase):
    def setUp(self):
        base = np.tile([100., 10., 50., 90.], (3, 1))
        self.scores = dict(ee=base - 2, aligned=base,
                           raw=base + [[-2, -1, 0, 3], [1, 1, 0, 3], [1, -3, 0, 3]],
                           switch=base.copy(), inject=base.copy())
        self.scores["switch"] = self.scores["raw"].copy()

    def test_equal_weights_ties_and_real_identity(self):
        result = paired(self.scores)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["means"], dict(ee=60.5, aligned=62.5, raw=63.,
                                               switch=63., inject=62.5))
        d = result["diffs"]
        self.assertEqual(set(d), {"raw-aligned", "aligned-ee", "raw-ee",
                                  "switch-raw", "switch-aligned", "inject-aligned"})
        self.assertEqual(d["raw-aligned"]["mean"], .5)
        self.assertEqual(d["raw-aligned"]["win_pct"], 25.)
        self.assertEqual(d["raw-aligned"]["seeds"], [0., 1.25, .25])
        self.assertEqual(d["aligned-ee"]["ci"], [2., 2.])
        self.assertEqual(d["raw-ee"]["mean"], 2.5)
        for label in ("switch-raw", "inject-aligned"):
            self.assertEqual(d[label], dict(mean=0., win_pct=0., ci=[0., 0.], seeds=[0.] * 3))

    def test_shared_bootstrap_across_chunks(self):
        # 157*257 > 32768, forcing the streaming implementation to split draws.
        rng = np.random.default_rng(1)
        scores = {k: rng.uniform(0., 100., (3, 157)) for k in self.scores}
        out = paired(scores, seed=7, reps=257)
        self.assertEqual(out, paired(scores, seed=7, reps=257))
        ix = np.random.default_rng(7).integers(157, size=(257, 157))
        for key, data in out["diffs"].items():
            a, b = key.split("-")
            draws = (scores[a][:, ix] - scores[b][:, ix]).mean(axis=(0, 2))
            np.testing.assert_allclose(data["ci"], np.percentile(draws, [2.5, 97.5]))

    def test_reject_invalid_scores_and_parameters(self):
        for invalid in (np.zeros(3), np.ones((2, 4)), np.zeros((3, 0)), np.ones((3, 5)),
                        np.ones((3, 4), complex), np.ones((3, 4), bool),
                        np.full((3, 4), np.nan), np.full((3, 4), np.inf), -np.ones((3, 4))):
            with self.assertRaises(ValueError):
                paired(dict(self.scores, raw=invalid))
        for options in (dict(reps=0), dict(reps=1.5), dict(seed=False), dict(seed=-1)):
            with self.assertRaises(ValueError):
                paired(self.scores, **options)
        with self.assertRaises(ValueError):
            paired({k: v for k, v in self.scores.items() if k != "inject"})


if __name__ == "__main__":
    unittest.main()
