"""No-update regression cases for the split objective and gradient surgery."""
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import fit25 as fit


class Tiny:
    @staticmethod
    def model86():
        return SimpleNamespace(encode=nn.Linear(381, 96),
                               predict=nn.ModuleList(nn.Linear(192, 96) for _ in range(3)))


class MotionTests(unittest.TestCase):
    def test_shared_heads_and_no_answer_path(self):
        torch.manual_seed(7)
        ref = fit.ref.Heads(Tiny)
        torch.manual_seed(7)
        net = fit.MotionHeads(Tiny)
        x = torch.ones(4, 344)
        pred = fit.predict(net, x, "motion")
        self.assertEqual(pred["prob"].shape, (4, 3, 3))
        self.assertEqual(pred["delta"].shape, (4, 3, 6))
        with torch.no_grad():
            raw = ref(x)
            expected = net.delta(raw["hidden"]).numpy()*.1
            np.testing.assert_array_equal(pred["delta"], expected)
            net.delta.weight.fill_(42.)
            net.motion.bias.add_(10.)
            for name in fit.VARIANTS:
                out = net(x, name)
                for k in ("packet", "sg"):
                    self.assertTrue(torch.equal(raw[k], out[k]))

    def test_validity_and_threshold(self):
        y = np.zeros((192, 3, 6), np.float32)
        mask = np.zeros_like(y, dtype=bool)
        rows = {"real_fit_y": y, "real_fit_mask": mask}
        with self.assertRaises(ValueError):
            fit.labels(rows, "real_check")
        mask[0, 1, 2] = True
        self.assertRaises(ValueError, fit.labels, rows, "real_fit")
        mask[0, 1, :4] = True
        y[0, 1, :] = [7/320, 0, 8/320, 0, 10/320, 0]
        labels = fit.labels(rows, "real_fit")
        self.assertEqual(labels["valid"].sum().item(), 2)
        self.assertEqual(labels["moving"].sum().item(), 1)
        self.assertEqual(labels["moving"][0, 1].tolist(), [0., 1., 0.])
        self.assertEqual(labels["delta"][0, 1, 4].item(), 0.)

    def test_masks_and_auxiliary_gradients(self):
        p = {k: torch.ones(2, 3, 10) for k in ("sg", "packet", "rel", "visual")}
        y = {k: torch.zeros_like(x) for k, x in p.items()}
        p.update(logits=torch.zeros(2, 3, 3, requires_grad=True),
                 delta=torch.ones(2, 3, 6, requires_grad=True))
        y.update(mask=torch.ones_like(p["rel"]), valid=torch.zeros_like(p["logits"]),
                 moving=torch.zeros_like(p["logits"]), delta=torch.zeros_like(p["delta"]))
        ref = fit.ref.losses(p, y)
        for v in fit.VARIANTS:
            self.assertTrue(torch.equal(fit.objective(p, y, v), ref))
        y["valid"][0, 0, 0] = 1
        y["valid"][0, 2, 2] = 1
        self.assertTrue(torch.isfinite(fit.objective(p, y, "motion")))
        y["moving"][0, 2, 2] = 1
        self.assertTrue(torch.equal(fit.objective(p, y, "coord"), ref))
        loss = fit.objective(p, y, "joint")
        torch.testing.assert_close(loss, ref + .2*np.log(2.) + .1)
        loss.backward()
        torch.testing.assert_close(p["logits"].grad, (0.5-y["moving"])*.1*y["valid"])
        torch.testing.assert_close(p["delta"].grad, .1*y["moving"].repeat_interleave(2, -1))

    def test_vector_projection(self):
        packet = torch.tensor([2., 0.])
        goals = torch.tensor([[-1., 1.], [1., 2.], [-3., -1.]])
        offset, dot, after = fit.project(packet, goals, True)
        self.assertEqual(offset.tolist(), [4., 0.])
        self.assertEqual(dot.tolist(), [-2., 2., -6.])
        self.assertEqual(after.tolist(), [0., 2., 0.])
        for x, enabled in ((packet, False), (packet*0, True)):
            offset, dot, after = fit.project(x, goals, enabled)
            self.assertTrue(torch.equal(after, dot))
            self.assertEqual(offset.abs().sum().item(), 0.)

    def test_backward_changes_only_conflicting_encoder_component(self):
        layer = nn.Linear(1, 1, bias=False)
        net = SimpleNamespace(base=SimpleNamespace(encoder=layer))
        for v in fit.VARIANTS:
            layer.zero_grad(set_to_none=True)
            # The independent parameter must retain the unmodified gradient.
            other = torch.tensor(0., requires_grad=True)
            z = layer.weight-layer.weight.detach()+other
            p = dict(packet=z, sg=z.expand(1, 3), rel=z, visual=z,
                     logits=z, delta=z.expand(1, 2))
            y = dict(packet=z.detach()-2, sg=torch.tensor([[2., -2., 0.]]),
                     mask=z.detach(), rel=z.detach(), visual=z.detach()-2,
                     valid=z.detach(), moving=z.detach(), delta=z.detach().expand(1, 2))
            _, dot, after = fit.backward(net, p, y, v)
            np.testing.assert_allclose(dot, [-1/3, 1/3, 0])
            np.testing.assert_allclose(after, dot if v=="motion" else np.maximum(dot, 0))
            self.assertAlmostEqual(layer.weight.grad.item(), 1.2+(v!="motion")/3, places=6)
            self.assertAlmostEqual(other.grad.item(), 1.2, places=6)

    def test_reject_incomplete_or_forged_projection(self):
        dot = np.zeros((4, 200, 3))
        dot[2, 99, 2] = -1.
        rows = dict(dot=dot, after=dot.copy())
        self.assertEqual(fit.audit_steps(rows, "motion")["corrections"][2], [0, 0, 0])
        self.assertRaises(ValueError, fit.audit_steps, rows, "coord")
        rows["after"][2, 99, 2] = 0
        self.assertEqual(fit.audit_steps(rows, "joint")["corrections"][2], [0, 0, 1])
        rows["after"] = rows["after"][:-1]
        self.assertRaises(ValueError, fit.audit_steps, rows, "joint")


if __name__ == "__main__":
    unittest.main()
