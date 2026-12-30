"""Small regressions for the independent replay. No private files required."""
import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    if __package__:
        from . import science10
    else:
        import science10


@unittest.skipIf(np is None, "run scientific tests in the CPU experiment environment")
class Science(unittest.TestCase):
    def setUp(self):
        self.s = science10

    def test_split_overlap_even_when_counts_match(self):
        parts = dict(train=list(range(361)), val=list(range(361, 406)), test=list(range(406, 451)))
        self.assertEqual(self.s.split_ids(parts), parts["train"])
        parts["train"][60] = parts["val"][12]
        with self.assertRaisesRegex(ValueError, "split"):
            self.s.split_ids(parts)

    def test_intervention_detects_future_and_wrong_lag(self):
        def build(states, domain, fault=None):
            x = np.zeros((len(states), 52))
            lag = int(domain == "new" and fault != "lag")
            x[:, 14:26] = np.roll(states[:, np.r_[14:20, 21:27]], lag, axis=0)
            y = np.roll(states[:, 0], -1)
            if fault == "future":
                x[:, 0] = y
            return dict(x=x[2:], start=states[0], y=y[2:])

        self.s.causal_probe(build)
        for fault in ("lag", "future"):
            with self.assertRaisesRegex(ValueError, fault):
                self.s.causal_probe(lambda a, d: build(a, d, fault))

    def test_distinct_dynamic_metrics_and_early_response(self):
        refs = [np.zeros((1, 30, 2, 3))]*2
        traces = np.zeros((2, 2, 30, 2, 3))
        traces[:, 0, :, 0, 0] = .010
        traces[:, 1, :, 0, 0] = .012
        traces[1, 0, 4:8, :, 1] = [.02, -.02]
        traces[1, 0, 20:, 0, 0] += .003

        def replay():
            return self.s.replay(traces, [("clean", "m"), ("pulse", "m")], refs, np.ones(1))

        v = replay()
        for key, field, expected in (("clean", "mean", 10), ("clean", "follow", 2),
                                     ("pulse", "residual", 3), ("pulse", "arrival", 20)):
            self.assertAlmostEqual(v[key, "m"][field][0], expected)
        traces[1, 1, 6, 1, 0] = .001
        with self.assertRaisesRegex(ValueError, "early feedback"):
            replay()
        traces[1, 1, 6, 1, 0] = 0
        traces[1, 0, 3, 1, 0] = .001
        with self.assertRaisesRegex(ValueError, "pre-pulse"):
            replay()

    def test_bootstrap_matches_explicit_cartesian_draws(self):
        a = np.array([[.7, .3, .2], [.5, .9, .1]])
        b = np.array([[.3, .6, .2], [.2, .1, .7]])
        axes = np.random.SeedSequence(261281).spawn(2)
        weights = [self.s.weights(n, s, 91) for n, s in zip(a.shape, axes)]
        d = self.s.contrasts(a, b, *weights)
        draws = [np.random.default_rng(s).integers(n, size=(91, n)) for n, s in zip(a.shape, axes)]
        values = [(a-b)[np.ix_(i, j)].mean() for i, j in zip(*draws)]
        np.testing.assert_allclose(d["ci"], np.percentile(values, [2.5, 97.5]), atol=1e-15)
        self.assertEqual(d["better"]+d["worse"]+d["equal"], 3)
        with self.assertRaisesRegex(ValueError, "paired grid"):
            self.s.contrasts(a, b[:, :2], *weights)
