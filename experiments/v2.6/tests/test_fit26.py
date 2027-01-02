"""Zero-update tests with a tiny dependency fixture. Pilot uses the pinned actor."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import fit26 as fit


class Tiny:
    @staticmethod
    def model86():
        return SimpleNamespace(encode=nn.Linear(381, 96),
                               predict=nn.ModuleList(nn.Linear(192, 96) for _ in range(3)))

    @staticmethod
    def build90(width, vision):
        assert width == 70 and vision is False
        return SimpleNamespace(action_encoder=nn.Linear(width, 192), intent_actor=TestActor())


class TestActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.out = nn.Linear(4*192, 70)

    def action_mean(self, start, intent, history):
        return self.out(torch.cat([start, intent, start*intent, history], -1))


class TestFit26(unittest.TestCase):
    def test_equal_shared_initialization(self):
        torch.manual_seed(178)
        baseline = fit.MotionHeads(Tiny)
        x = torch.randn(3, 344)
        expected = baseline(x, "motion")
        for variant in fit.VARIANTS:
            torch.manual_seed(178)
            model = fit.Model(Tiny, Tiny, variant)
            self.assertEqual(fit.bridge21.signature(model.shared()), fit.bridge21.signature(baseline))
            result = model(x, variant)
            for k in ("sg", "hidden", "rel", "visual", "logits", "delta"):
                self.assertTrue(torch.equal(result[k], expected[k]))
            self.assertEqual(result["packet"].shape, (3, 5, 2, 7))
            if variant != "actor":
                self.assertTrue(torch.equal(result["packet"], expected["packet"]))
                alt = fit.decode(baseline, x, result["rep"], result["sg"])
                self.assertTrue(torch.equal(alt, expected["packet"]))

    def test_split_gradients(self):
        for branch in fit.VARIANTS:
            p = {k: torch.zeros(2, 3, 10) for k in ("sg", "packet", "visual", "rel")}
            y = dict(p, mask=torch.ones_like(p["rel"]))
            p.update(logits=torch.zeros(2, 3, 3, requires_grad=True),
                     delta=torch.ones(2, 3, 6, requires_grad=True))
            y.update(valid=torch.zeros_like(p["logits"]), moving=torch.zeros_like(p["logits"]),
                     delta=torch.zeros_like(p["delta"]))
            self.assertEqual(fit.objective(p, y, branch).item(), 0)
            y["valid"][0, 0, 0] = 1
            y["valid"][0, 1, 2] = 1
            y["moving"][0, 1, 2] = 1
            y["moving"][1, 1, 2] = 1  # even a positive label must have validity
            loss = fit.objective(p, y, branch)
            loss.backward()
            target = (.2*np.log(2.) if branch != "reg" else 0) + (.1 if branch != "cls" else 0)
            self.assertAlmostEqual(loss.item(), target, places=6)
            if branch == "reg":
                self.assertIsNone(p["logits"].grad)
            else:
                g = .1*y["valid"]*(.5-y["moving"])
                torch.testing.assert_close(p["logits"].grad, g)
            if branch == "cls":
                self.assertIsNone(p["delta"].grad)
            else:
                g = .1*(y["valid"]*y["moving"]).repeat_interleave(2, dim=-1)
                torch.testing.assert_close(p["delta"].grad, g)

    def test_actor_inputs_and_history_order(self):
        torch.manual_seed(12)
        model = fit.Model(Tiny, Tiny, "actor")
        x = torch.randn(4, 344)
        p = model(x, "actor")
        start = model.start(p["rep"])
        goal = model.goal(p["sg"].flatten(1))
        prev = model.action_encoder(x[:, 26:96])
        raw = model.intent_actor.action_mean(start, goal-start, prev)
        torch.testing.assert_close(p["packet"].flatten(1), raw)
        modified = x.clone()
        modified[:, 96:] = 71
        # When start and goal are held fixed, the decoder has no additional
        # image path. The action history still changes the generated packet.
        same = fit.decode(model, modified, p["rep"], p["sg"])
        self.assertTrue(torch.equal(p["packet"], same))
        modified[:, 26:96] = 0
        self.assertFalse(torch.equal(p["packet"], fit.decode(model, modified, p["rep"], p["sg"])))
        p["packet"].square().mean().backward()
        for module in (model.start, model.goal, model.base.goal, model.action_encoder, model.intent_actor):
            self.assertTrue(any(z.grad is not None and z.grad.abs().sum() > 0
                                for z in module.parameters()))
        for module in (model.base.motor, model.delta, model.motion):
            self.assertTrue(all(z.grad is None for z in module.parameters()))

    def test_malformed_packet(self):
        model = fit.Model(Tiny, Tiny, "actor")
        x = torch.randn(3, 344)
        p = model(x, "actor")
        with self.assertRaises(ValueError):
            fit.decode(model, x, p["rep"], p["sg"][:, 1:])
        with self.assertRaises(ValueError):
            model(x, "reg")
        with self.assertRaises(ValueError):
            model(x[:, :-1], "actor")

    def test_archive_scaling(self):
        torch.manual_seed(359)
        model = fit.Model(Tiny, Tiny, "actor")
        x = torch.randn(5, 344)
        expected = model(x, "actor")["packet"].detach().numpy()
        stored = fit.predict(model, x, "actor")
        np.testing.assert_array_equal(stored["full_packet"], expected*[.1,.1,.1,.5,.5,.5,1.])
        self.assertEqual(stored["prob"].shape, (5, 3, 3))
        self.assertEqual(stored["delta"].shape, (5, 3, 6))


if __name__ == "__main__":
    unittest.main()
