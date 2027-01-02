"""Synthetic V2.7 checks. No optimizer and no external checkout required."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import flow
import fit27 as fit
from scope27 import NEW


class Tiny:
    @staticmethod
    def model86():
        return SimpleNamespace(encode=nn.Linear(381, 96),
                               predict=nn.ModuleList(nn.Linear(192, 96) for _ in range(3)))

    @staticmethod
    def build90(width, vision):
        assert width == 70 and vision is False
        return SimpleNamespace(action_encoder=nn.Linear(70, 192), intent_actor=ToyActor())


class ToyActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(768, 140))

    def action_mean(self, state, intent, history):
        self.inputs = (state, intent, history)
        return self.net(torch.cat([state, intent, state*intent, history], 1))[:, :70]


class TestFit27(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(932)

    def test_pose_target_only(self):
        packet = np.arange(2*5*14, dtype=float).reshape(2, 5, 2, 7)
        sg = np.full((2, 3, 2, 7), 3.)
        sg[:, 0] = packet[:, 1]
        sample = dict(packet=packet, sg=sg, rel=np.ones((2, 3, 10)), visual=np.ones((2, 3, 36)))
        expected = fit.ref.features(sample)
        y = fit.aligned_features(sample)
        for field in ("packet", "visual", "rel"):
            torch.testing.assert_close(y[field], expected[field])
        torch.testing.assert_close(y["sg"][:, [0, 2]], expected["sg"][:, [0, 2]])
        torch.testing.assert_close(y["sg"][:, 1], y["packet"][:, -1])
        self.assertTrue(np.all(sg[:, 1] == 3.))
        packet[1, 1, 1, 3] += .5
        self.assertRaises(ValueError, fit.aligned_features, sample)

    def test_independent_cuts(self):
        self.assertEqual(NEW, fit.VARIANTS)
        x = torch.randn(3, 344)
        for v in ("aligned", "nohist", "nogoal", "nostate"):
            net = fit.Model(Tiny, Tiny, v)
            pred = net(x, v)
            z, intent, history = net.intent_actor.inputs
            state = net.start(pred["rep"])
            goal = net.goal(pred["sg"].flatten(1))
            prev = net.action_encoder(x[:, 26:96])
            zero = torch.zeros_like(z)
            torch.testing.assert_close(z, zero if v == "nostate" else state)
            torch.testing.assert_close(intent, (zero if v == "nogoal" else goal)-z)
            torch.testing.assert_close(history, zero if v == "nohist" else prev)
            pred["packet"].square().mean().backward()
            for attr in ("action_encoder", "start", "goal", "intent_actor"):
                module = getattr(net, attr)
                self.assertEqual(any(p.grad is not None for p in module.parameters()),
                                 attr != fit.CUT.get(v))
            self.assertTrue(all(t.grad is not None for t in net.base.encoder.parameters()))
            # The direct mask must not remove the planner's separate pose loss.
            net.zero_grad(set_to_none=True)
            net(x, v)["sg"].square().mean().backward()
            self.assertTrue(all(t.grad is not None for t in net.base.goal.parameters()))

    def test_matched_features_and_count(self):
        net = fit.Model(Tiny, Tiny, "matched")
        sizes = fit.capacity(net)
        self.assertEqual((sizes["actor"], sizes["actor_mean"]), (3035732, 2961182))
        x = torch.randn(3, 344)
        p = net(x, "matched")
        z = net.start(p["rep"])
        intent = net.goal(p["sg"].flatten(1))-z
        history = net.action_encoder(x[:, 26:96])
        expected = net.intent_actor.net(torch.cat([z, intent, history], 1))[:, :70]
        torch.testing.assert_close(p["packet"].flatten(1), expected)
        self.assertRaises(ValueError, net, x, "aligned")

    def test_initialization(self):
        x = torch.randn(2, 344)
        torch.manual_seed(34)
        before = fit.fit26.Model(Tiny, Tiny, "actor")
        expected = before(x, "actor")
        for v in NEW:
            torch.manual_seed(34)
            net = fit.Model(Tiny, Tiny, v)
            out = net(x, v)
            for k in ("sg", "visual", "hidden", "logits", "delta", "rep", "rel"):
                torch.testing.assert_close(out[k], expected[k])
            if v == "aligned":
                self.assertEqual(fit.bridge21.signature(before), fit.bridge21.signature(net))
                torch.testing.assert_close(out["packet"], expected["packet"])


if __name__ == "__main__":
    unittest.main()
