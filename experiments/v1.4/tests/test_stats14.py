"""Only synthetic traces. Tests never inspect experiments or train models."""
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import stats14 as s


def trial(task):
    take = s.selection(task)
    grid = (len(take), 3, 6)
    p = np.zeros((*grid, 30, 2, 3))
    c = np.zeros_like(p)
    injection = np.zeros_like(p)
    signs = s.signs(task)
    offsets = np.array([[0, 0, 0], [0, 2, 0], [0, -2, 0], [0, 1, 0],
                        [2, 0, 0], [-2, 0, 0]])*.01
    injection[..., 4:8, 0, :] = signs[:, None, None, None, None]*offsets[None, None, :, None]
    injection[..., 4:8, 1, :] = -injection[..., 4:8, 0, :]
    p += injection
    p[..., 0, 0] += .003
    p[..., 0, 2] += .004
    p[:, :, 1:, 20:, 1, 1] = .012
    c[..., 0, 2] = .004
    loop = dict(pos=p, cmd=c, injection=injection, d_goal=np.zeros((len(take), 6)),
                sign=signs, real_rows=take, ik=np.zeros(grid, int),
                caps=np.zeros(grid, int), timer_ms=np.ones((*grid, 4)))
    return loop, np.zeros((len(take), 30, 2, 3))


class TestStats14(unittest.TestCase):
    def test_registry_and_signs(self):
        keys = s.expected_ids()
        self.assertEqual(len(set(keys)), 39375)
        self.assertEqual(len(keys), 39375)
        self.assertEqual(sum("_loop_" in k for k in keys), 17010)
        for task, n in s.REAL.items():
            k = s.LOOP[task]
            take = (2*np.arange(k)+1)*n//(2*k)
            np.testing.assert_array_equal(s.selection(task), take)
            frozen = np.random.default_rng([261280, n]).choice([-1, 1], n)
            np.testing.assert_array_equal(s.signs(task), frozen[take])
            self.assertNotIn(f"{task}_261270_loop_000_linear_goal_clean", keys)
            self.assertIn(f"{task}_261276_loop_{take[-1]:03d}_recover_xn20", keys)

    def test_origins_ties_and_fallback(self):
        task = "blocks"
        loop, _ = trial(task)
        orig = dict(real=np.arange(s.REAL[task]), sim=np.arange(s.SIM[task]))
        goals = dict(prior=np.array(.25))
        for dom, ix in orig.items():
            goals[dom+"_rows"] = ix
            d = np.zeros((len(ix), 6))
            goals[dom+"_p"] = np.full(len(ix), .4)
            goals[dom+"_pred"] = np.tile([-1, 1, 1, 0], (len(ix), 1))
            goals[dom+"_pred"][0] = 0
            alpha = np.full(len(ix), .5)
            alpha[0] = 0
            goals[dom+"_alpha"] = alpha
            goals[dom+"_d"] = d
            goals[dom+"_visual"] = d+.01
            goals[dom+"_fixed"] = d+.0025
            goals[dom+"_fused"] = d+.004
            goals[dom+"_gain"] = d+alpha[:, None]*.01
        s.check_origins(task, goals, loop, orig)
        for key, phrase in (("real_alpha", "decision"), ("sim_gain", "interpolation"),
                            ("sim_fixed", "constant"), ("real_fused", "fusion"),
                            ("real_visual", "cap")):
            before = goals[key].copy()
            goals[key][1] += .25
            with self.assertRaisesRegex(ValueError, phrase):
                s.check_origins(task, goals, loop, orig)
            goals[key] = before
        loop["sign"][0] *= -1
        with self.assertRaisesRegex(ValueError, "sign"):
            s.check_origins(task, goals, loop, orig)

    def test_clock_units_and_interventions(self):
        loop, truth = trial("buttons")
        z = s.outcomes("buttons", loop, truth)
        for key, clean, pulse in (("end", 5, 12), ("arrival", 0, 20), ("residual", 0, 12)):
            np.testing.assert_allclose(z[key][..., 0], clean)
            np.testing.assert_allclose(z[key][..., 1], pulse)
        np.testing.assert_allclose(z["arrival"][..., 3], 10)
        np.testing.assert_allclose(z["follow"][..., 0], 3)
        np.testing.assert_allclose(z["mean"][..., 1], (5*16+4*425**.5+12*10)/30)
        for key, t, msg in (("pos", 3, "before disturbance"), ("cmd", 7, "before feedback"),
                            ("injection", 8, "perturbation"), ("injection", 5, "perturbation")):
            before = loop[key].copy()
            loop[key][2, 2, 1, t, 1, 1] -= .01
            with self.assertRaisesRegex(ValueError, msg):
                s.outcomes("buttons", loop, truth)
            loop[key] = before

    def test_shard_projection_and_corruption(self):
        task, seed = "blocks", s.SEEDS[0]
        with patch.dict(s.REAL, blocks=4), patch.dict(s.SIM, blocks=3), patch.dict(s.LOOP, blocks=2):
            goals = dict(real=np.arange(20).reshape(4, 5), sim=np.arange(20, 35).reshape(3, 5))
            trials = dict(mean=np.arange(35, 71).reshape(2, 3, 6))
            rows = [dict(id=key, status="ok", score=i, run_id=s.RUN, input_sha256="synthetic")
                    for i, key in enumerate(s.ids(task, seed))]

            def audit():
                content = "".join(map(s.dump, rows)).encode()
                path = Mock()
                path.read_bytes.return_value = content
                exp = dict(input_sha256="synthetic", min_score=0, max_score=100)
                self.assertEqual(s.audit_rows(path, exp, task, seed, goals, trials), content)

            audit()
            rows[-1]["score"] -= 1
            with self.assertRaisesRegex(ValueError, "independent"):
                audit()
            rows[-1] = rows[-2]
            with self.assertRaisesRegex(ValueError, "membership"):
                audit()
            rows.pop()
            with self.assertRaisesRegex(ValueError, "membership"):
                audit()

    def test_historical_linear_reproduction(self):
        task = "fruit"
        loop, ref = trial(task)
        old = np.zeros((s.REAL[task], 18, 2, 30, 2, 3))
        old[s.selection(task), :2, 0] = loop["pos"][:, 0, :2]
        old[s.selection(task), :2, 1] = loop["cmd"][:, 0, :2]
        modes = [(case, "linear_goal") for case in ("clean", "pulse")]
        with patch.object(s.previous, "archive"), patch.object(
                np, "load", side_effect=lambda *a, **k: nullcontext(dict(traces=old))):
            s.archive(task, 261270, {}, modes, ref, loop)
            loop["cmd"][-1, 0, 1, -1, 0, 2] += .002
            with self.assertRaisesRegex(ValueError, "D linear replay"):
                s.archive(task, 261270, {}, modes, ref, loop)

    def test_gain_diagnostics(self):
        errors = np.zeros((1, 3, 5))
        errors[..., 0] = [5, 5, 7]
        errors[..., 4] = [5, 6, 4]
        alphas = np.array([[0., .25, 1.]])
        pred = np.array([[[-1., -1., -1., 0.], [2, 0, 0, 0], [0, 0, 0, 3]]])
        g = s.gains(errors, alphas, pred)
        self.assertEqual(g["hist"], [1, 1, 0, 0, 1])
        self.assertEqual((g["chosen"], g["wins"]), (2, 1))
        self.assertAlmostEqual(g["mean_pred"], 5/3)
        self.assertAlmostEqual(g["mean_true"], 2/3)
        self.assertEqual(g["mae"], 1.)

    def test_paired_means_within_trajectory(self):
        goals = {d: np.zeros((7, n, 5)) for d, n in (("real", 5), ("sim", 4))}
        for values in goals.values():
            values[..., 2] = 5.
            values[..., 3] = 1.
            values[..., 4] = 2.
        arrays = {key: np.full((7, 3, 3, 6), 5.) for key in ("mean", "residual")}
        arrays["mean"][:, :, 2, 0] -= 2
        arrays["mean"][:, :, 1, 0] += 1
        arrays["residual"][:, :, 2, 1:] += np.arange(1, 6)
        arrays["residual"][:, :, 1, 0] += 5
        pairs = json.loads(s.dump(s.infer(goals, arrays)))
        self.assertEqual(len(pairs), 20)
        self.assertEqual(pairs["gain_d"]["diff"], 2)
        self.assertEqual(pairs["sim_gain_fixed"]["diff"], -3)
        self.assertEqual(pairs["gain_fused"]["diff"], 1)
        self.assertEqual(pairs["tracking_loss"]["diff"], -3)
        self.assertEqual(pairs["tracking"]["seed_win"], 7)
        self.assertEqual(pairs["loss_xn20"]["diff"], 5)
        self.assertEqual(pairs["recovery"]["worse"], 3)
        np.testing.assert_allclose(pairs["loss"]["ci"], [3., 3.], atol=1e-12, rtol=0.)


if __name__ == "__main__":
    unittest.main()
