"""Training interventions, paired stream identities and no-update controls."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import fit23 as fit


class FixedAblations(unittest.TestCase):
    def test_excluded_input_and_backward_paths(self):
        for variant, lo, hi in (("wrist", 168, 312), ("history", 26, 96)):
            with self.subTest(variant=variant):
                x = torch.ones(3, 344, requires_grad=True)
                y = fit.observe(x, variant)
                expected = torch.ones_like(x)
                expected[:, lo:hi] = 0
                self.assertTrue(torch.equal(y, expected))
                y.sum().backward()
                self.assertTrue(torch.equal(x.grad, expected))
                self.assertTrue(torch.all(x == 1))
                self.assertTrue(torch.equal(fit.observe(x, "relation"), x))
                self.assertRaises(ValueError, fit.observe, x, "full")

    def test_removed_pair_preserves_individual_gradient(self):
        pred = {k: torch.ones(2, 3, 10, requires_grad=True)
                for k in ("sg", "packet", "visual", "rel")}
        truth = {k: torch.zeros_like(v) for k, v in pred.items()}
        truth["mask"] = torch.ones_like(pred["rel"])
        truth["mask"][0, :, 2:4] = 0
        truth["mask"][0, :, 8:] = 0
        full = fit.ref.losses(pred, truth)
        for key in ("history", "wrist"):
            self.assertTrue(torch.equal(fit.objective(pred, truth, key), full))
        removed = fit.objective(pred, truth, "relation")
        self.assertLess(removed.item(), full.item())
        before = torch.autograd.grad(full, tuple(pred.values()))
        after = torch.autograd.grad(removed, tuple(pred.values()))
        for a, b in zip(before[:-1], after[:-1]):
            self.assertTrue(torch.equal(a, b))
        self.assertTrue(torch.equal(before[-1][..., :8], after[-1][..., :8]))
        self.assertTrue(before[-1][..., 8:].any())
        self.assertFalse(after[-1][..., 8:].any())
        truth["rel"][..., 8:] = 42
        self.assertTrue(torch.equal(removed, fit.objective(pred, truth, "relation")))
        truth["mask"].zero_()
        self.assertTrue(torch.equal(fit.objective(pred, truth, "relation"), fit.ref.losses(pred, truth)))

    def test_real_data_and_budget(self):
        plan = fit.plans(261270)
        self.assertEqual([domain for domain, _ in plan["A"]], [0, 0])
        self.assertEqual([domain for domain, _ in plan["E"]], [1, 0])
        real = np.concatenate([ix for _, ix in plan["A"]])
        np.testing.assert_array_equal(real, fit.ref.schedule(261270, 0, 400))
        np.testing.assert_array_equal(real[:200], plan["E"][1][1])
        np.testing.assert_array_equal(plan["E"][0][1], fit.ref.schedule(261270, 1, 200))
        model = torch.nn.Identity()
        for branch, stages, real_n, sim_n in (("A", plan["A"], 102400, 0),
                                              ("R", plan["A"][:1], 51200, 0),
                                              ("E", plan["E"], 51200, 51200)):
            with self.subTest(branch=branch):
                desc = fit.describe(model, "seed", stages)
                self.assertEqual((desc["real"], desc["sim"]), (real_n, sim_n))
                self.assertEqual(desc["steps"] * 256, real_n+sim_n)
                self.assertEqual(desc["unique_real"], 12)
                self.assertEqual(desc["unique_sim"], 12 if sim_n else 0)
                baseline = dict(desc, sha="prior hash", terminal="prior weights")
                fit.paired(desc, baseline)
                for field in ("initial", "real_stream", "sim_stream", "steps"):
                    self.assertRaises(ValueError, fit.paired, desc, dict(baseline, **{field: "drift"}))

    def test_prediction_mask_and_units(self):
        seen = []

        def net(x):
            seen.append(x)
            return dict(sg=torch.ones(2, 3, 2, 7), packet=torch.ones(2, 5, 2, 7),
                        rel=torch.ones(2, 3, 10))

        x = torch.ones(2, 344)
        for variant in fit.VARIANTS:
            result = fit.predict(net, x, variant)
            self.assertTrue(torch.equal(seen[-1], fit.observe(x, variant)))
            self.assertEqual(set(result), {"sg", "packet", "rel"})
            np.testing.assert_allclose(result["rel"], .1)
            for key in ("sg", "packet"):
                np.testing.assert_allclose(result[key][0, 0, 0], [.1, .1, .1, .5, .5, .5, 1.])


if __name__ == "__main__":
    unittest.main()
