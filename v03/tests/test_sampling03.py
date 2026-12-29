"""In-memory trials, independent of the simulation assets and real demonstrations."""
import json
import unittest
from types import SimpleNamespace

import numpy as np
import sampling03 as sampling


def clip(order=0, segment="early", starts=1, task="buttons", distance=1.):
    x = np.zeros((starts + 5, 28))
    x[:, 7] = np.arange(len(x)) * distance / 5000
    return SimpleNamespace(task=task, domain="new", fold="fit", s=x,
                           order=order, segment=segment)


class SamplingTests(unittest.TestCase):
    def setUp(self):
        self.fit = [clip(), clip(starts=3), clip(1), clip(2, "late", 5)]

    def test_probabilities_and_boundaries(self):
        for name, p in {
                "window": [.1, .3, .1, .5], "episode": [.25] * 4,
                "segment_order": [.125, .125, .25, .5], "order": [1/6, 1/6, 1/3, 1/3]}.items():
            plan = sampling.WindowSampler(self.fit, name)
            np.testing.assert_allclose(plan.mass, p)
            np.testing.assert_allclose(plan.per_start * [1, 3, 1, 5], p)
            ids, t = plan.draw(10000, 17)
            np.testing.assert_array_equal((ids, t), plan.draw(10000, 17))
            self.assertTrue((t >= 0).all() and (t < plan.lengths[ids]).all())
            self.assertEqual(len(set(zip(ids, t))), 10)
            np.testing.assert_allclose(np.bincount(ids) / len(ids), p, atol=.025)

    def test_rejections(self):
        for field, value in (("domain", "real"), ("fold", "check"), ("order", 11),
                             ("s", np.zeros((5, 28))), ("segment", "unknown")):
            e = clip()
            setattr(e, field, value)
            with self.assertRaises(ValueError):
                sampling.WindowSampler([e], "episode")

    def test_exact_gap(self):
        x = np.array([0., 0., 4.])
        gap = sampling._Gap(x, np.array([1., 3.]), np.array([.75, .25]))
        p = np.array([.25, .25, .50])
        self.assertAlmostEqual(gap.distance(p), 1.5)
        self.assertAlmostEqual(gap.distance(p, by_window=True), 1.0)

    def test_check_exclusion_and_references(self):
        rows = []
        for task in ("blocks", "fruit", "buttons"):
            for k in range(11 if task == "buttons" else 2):
                rows.append(clip(k, "early" if k == 0 else "late", 2, task, 10))
            real = clip(task=task, distance=2)
            real.domain, real.fold = "real", "check"
            ignored = clip(task=task)
            ignored.fold, ignored.s = "check", None
            unused = clip(task=task)
            unused.domain, unused.s = "real", None
            rows.extend([real, ignored, unused])
        out = sampling.run(rows)
        json.dumps(out, allow_nan=False)
        b = out["tasks"]["buttons"]
        self.assertEqual(b["shared_orders_between_segments"], 0)
        self.assertEqual(b["fit_windows"], 22)
        self.assertAlmostEqual(b["methods"]["segment_order"]["early_pct"], 50.)
        for metrics in b["methods"].values():
            self.assertAlmostEqual(metrics["w1_mm"], 8.)
            self.assertAlmostEqual(metrics["p95_mm"], 10.)
            self.assertAlmostEqual(metrics["draws"]["w1_mm"][1], 8.)


if __name__ == "__main__":
    unittest.main()
