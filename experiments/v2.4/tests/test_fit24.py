"""Synthetic, no-update tests for view routing, pair supervision and gradients."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import fit24 as fit


class Tiny:
    @staticmethod
    def model86():
        return type("Planner", (), {
            "encode": nn.Linear(381, 96),
            "predict": nn.ModuleList(nn.Linear(192, 96) for _ in range(3))
        })()


class ViewTests(unittest.TestCase):
    def test_camera_routing(self):
        model = fit.MultiView(Tiny)
        x = torch.ones(2, 344, requires_grad=True)
        dual, w = model.inputs(x, "dual")
        expect = torch.ones_like(x)
        expect[:, 96:168] = 0
        expect[:, 312:] = 0
        self.assertTrue(torch.equal(dual, expect))
        self.assertEqual(w.tolist(), [[0., 1., 1.]]*2)
        dual.sum().backward()
        self.assertTrue(torch.equal(x.grad, expect))
        self.assertTrue(torch.equal(model.inputs(x, "gate")[0], x))
        self.assertRaises(ValueError, model.inputs, x, "other")

    def test_per_window_gate(self):
        model = fit.MultiView(Tiny)
        with torch.no_grad():
            model.logits.weight[0, 0] = 1.
        x = torch.ones(2, 344)
        x[1, 96] = -1.
        y, g = model.inputs(x, "semantic")
        torch.testing.assert_close(g.sum(1), torch.full((2,), 3.))
        self.assertGreater(g[0, 0], g[1, 0])
        self.assertTrue(torch.equal(y[:, 312], g[:, 0]))
        self.assertTrue(torch.equal(y[:, :96], x[:, :96]))
        x[1] = 0.
        self.assertTrue(torch.equal(y[0], model.inputs(x, "gate")[0][0]))

    def test_training_only(self):
        rows = {"real_fit_y": np.arange(192*6).reshape(192, 6), "real_fit_mask": np.zeros((192, 6))}
        self.assertRaises(ValueError, fit.labels, rows, "real_check")
        self.assertRaises(ValueError, fit.labels, rows, "real_fit")
        rows["real_fit_mask"][0, 0] = 1.
        self.assertRaises(ValueError, fit.labels, rows, "real_fit")
        rows["real_fit_mask"][0, 1] = 1.
        y = fit.labels(rows, "real_fit")
        self.assertEqual(y["sem"].abs().sum().item(), 10.)
        self.assertEqual(y["valid"].sum().item(), 2.)

    def test_auxiliary_mask(self):
        p = {key: torch.ones(2, 3, 10) for key in ("packet", "sg", "visual", "rel")}
        y = {k: torch.zeros_like(v) for k, v in p.items()}
        p["semantic"] = torch.ones(2, 6, requires_grad=True)
        y.update(mask=torch.ones_like(p["rel"]), valid=torch.zeros(2, 6), sem=torch.zeros(2, 6))
        ref = fit.ref.losses(p, y)
        for v in fit.VARIANTS:
            self.assertTrue(torch.equal(fit.objective(p, y, v), ref))
        y["valid"][0, :2] = 1.
        y["sem"][1] = 500.
        for v in ("dual", "gate"):
            self.assertTrue(torch.equal(fit.objective(p, y, v), ref))
        scored = fit.objective(p, y, "semantic")
        torch.testing.assert_close(scored, ref+.1)
        scored.backward()
        torch.testing.assert_close(p["semantic"].grad, y["valid"]*.1)

    def test_units(self):
        model = fit.MultiView(Tiny)
        x = torch.zeros(2, 344)
        values = fit.predict(model, x, "semantic")
        self.assertEqual(set(values), {"full_sg", "full_rel", "full_packet", "semantic", "gate"})
        with torch.no_grad():
            expected = model(x, "semantic")
        np.testing.assert_allclose(values["semantic"], expected["semantic"].numpy()*.1)
        np.testing.assert_allclose(values["full_packet"], expected["packet"].numpy()*fit.S)

    def test_gradient_conflict(self):
        a = (torch.tensor([1., 2.]), torch.tensor([3.]))
        self.assertAlmostEqual(fit.angle(a, a), 1.)
        self.assertAlmostEqual(fit.angle(a, [-x for x in a]), -1.)
        self.assertRaises(ValueError, fit.angle, a, [x*0 for x in a])
        model = fit.MultiView(Tiny)
        train = dict(obs=torch.ones(4, 344), sg=torch.ones(4, 3, 2, 7), packet=torch.ones(4, 5, 2, 7))
        signature = fit.bridge21.signature(model)
        self.assertLessEqual(abs(fit.conflict(model, train, "gate")), 1.)
        self.assertEqual(signature, fit.bridge21.signature(model))
        self.assertTrue(all(q.grad is None for q in model.parameters()))


if __name__ == "__main__":
    unittest.main()
