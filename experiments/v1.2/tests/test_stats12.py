"""Synthetic V1.2 probes. No model fitting, recording access or simulation."""
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import stats12 as s


def trial(task):
    n = s.REAL[task]
    p = np.zeros((n, 2, 2, 30, 2, 3))
    c = np.zeros_like(p)
    signs = np.random.default_rng([261280, n]).choice([-1, 1], n)
    p[..., 0, 0] = .003
    p[..., 0, 2] = .004
    p[:, :, 1, 7, :, 1] = signs[:, None, None]*np.array([.02, -.02])
    p[:, :, 1, 20:, 1, 1] = signs[:, None, None]*-.012
    c[..., 0, 2] = .004
    take = s.selection(task)
    grid = (len(take), 3, 3, 2)

    def expand(x):
        return np.broadcast_to(x[take, :1][:, None], (*grid, 30, 2, 3)).copy()

    loop = dict(pos=expand(p), cmd=expand(c), baseline_pos=p[0], baseline_cmd=c[0],
                d_goal=np.zeros((len(take), 6)), sign=signs[take], real_rows=take,
                goals=np.zeros((len(take), 3, 6)), ik=np.zeros(grid, int),
                caps=np.zeros(grid, int), timer_ms=np.ones((*grid, 4)))
    return loop, p, c, np.zeros((n, 30, 2, 3))


class TestStats12(unittest.TestCase):
    def test_registry_and_signs(self):
        keys = s.expected_ids()
        self.assertEqual(len(set(keys)), 34902)
        self.assertEqual(len(keys), 34902)
        self.assertEqual(sum("_loop_" in k for k in keys), 17010)
        for task, n in s.REAL.items():
            k = s.LOOP[task]
            take = (2*np.arange(k)+1)*n//(2*k)
            np.testing.assert_array_equal(s.selection(task), take)
            frozen = np.random.default_rng([261280, n]).choice([-1, 1], n)
            np.testing.assert_array_equal(s.signs(task), frozen[take])
            self.assertNotIn(f"{task}_261270_loop_000_single_linear_goal_clean", keys)
            self.assertIn(f"{task}_261276_loop_{take[-1]:03d}_object_matched_pulse", keys)

    def test_grid_origins_units_and_causality(self):
        task = "blocks"
        loop, _, _, ref = trial(task)
        orig = dict(real=np.arange(s.REAL[task]), sim=np.arange(s.SIM[task]))
        goals = {d+"_rows": v for d, v in orig.items()}
        goals.update({d+"_"+src: np.zeros((len(v), 6)) for d, v in orig.items() for src in s.SOURCES})
        s.check_origins(task, goals, loop, orig)
        loop["sign"][0] *= -1
        with self.assertRaisesRegex(ValueError, "sign"):
            s.check_origins(task, goals, loop, orig)
        loop["sign"][0] *= -1
        loop["goals"][0, 0, 1] += .001
        with self.assertRaisesRegex(ValueError, "pairing"):
            s.check_origins(task, goals, loop, orig)
        goals["sim_multi"][0, 0] = .051
        with self.assertRaisesRegex(ValueError, "cap"):
            s.check_origins(task, goals, loop, orig)
        truth = ref[s.selection(task)]
        z = s.outcomes(task, loop, truth, 1)
        for key, clean, pulse in (("end", 5, 12), ("arrival", 0, 20), ("residual", 0, 12)):
            np.testing.assert_allclose(z[key][..., 0], clean)
            np.testing.assert_allclose(z[key][..., 1], pulse)
        np.testing.assert_allclose(z["follow"][..., 0], 3)
        np.testing.assert_allclose(z["mean"][..., 1], (5*19+425**.5+12*10)/30)
        loop["pos"][1, 1, 2, 1, 3, 1, 2] += .03
        with self.assertRaisesRegex(ValueError, "before disturbance"):
            s.outcomes(task, loop, truth, 1)
        loop["cmd"][2, 2, 1, 1, 7, 0, 1] += .005
        with self.assertRaisesRegex(ValueError, "before feedback"):
            s.outcomes(task, loop, truth, 2)

    def test_registry_projection_and_tampering(self):
        task, seed = "blocks", s.SEEDS[0]
        with patch.dict(s.REAL, blocks=4), patch.dict(s.SIM, blocks=3), patch.dict(s.LOOP, blocks=2):
            goals = dict(real=np.arange(16).reshape(4, 4), sim=np.arange(16, 28).reshape(3, 4))
            scores = np.arange(28, 64).reshape(2, 3, 3, 2)
            trials = {src: dict(mean=scores[:, j]) for j, src in enumerate(s.VISION)}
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

    def test_archive_and_first_packet(self):
        task = "blocks"
        n = s.REAL[task]
        loop, p, c, ref = trial(task)
        val = s.old.outcomes(p, c, ref, s.distance)
        modes = [(k, m) for k, names in s.read(s.V10/"configs/v10.json")["cases"].items()
                 for m in names]
        old = np.zeros((n, 18, 2, 30, 2, 3))
        records = []
        for i in range(n):
            for h, (case, mode) in enumerate(modes):
                record = dict(id=f"blocks_261270_{i:03d}_{case}_{mode}")
                if case in s.CASES and mode in s.old.CONTROLS:
                    j, k = s.old.CONTROLS.index(mode), s.CASES.index(case)
                    old[i, h] = np.stack([p[i, j, k], c[i, j, k]])
                    record.update({name: x[i, j, k] for name, x in val.items()})
                    record.update(timer=[.2]*4, caps=1, ik=i % 30, goal=0.)
                records.append(record)
        stub = Mock()
        stub.read_bytes.return_value = "".join(map(s.dump, records)).encode()
        summary = dict(shards={"blocks_261270.done.json": "synthetic"})
        receipt = dict(n=n*18, mujoco="3.2.7", trace="synthetic", file="synthetic")
        with patch.object(s, "pinned", return_value=stub), patch.object(s, "read", return_value=receipt), \
                patch.object(np, "load", return_value=nullcontext(dict(traces=old))):
            replay = s.archive(task, 261270, summary, modes, ref, loop)
            np.testing.assert_allclose(val["mean"][s.selection(task)], replay["mean"])
            np.testing.assert_array_equal(replay["ik"][:, 0, 0], s.selection(task) % 30)
            self.assertEqual(replay["timer"].shape, (s.LOOP[task], 2, 2, 4))
            loop["pos"][-1, 1, 2, 0, 7, 1, 2] += .003
            with self.assertRaisesRegex(ValueError, "first packet"):
                s.archive(task, 261270, summary, modes, ref, loop)

    def test_equal_weight_and_negative_results(self):
        goals = {d: np.zeros((7, n, 4)) for d, n in (("real", 5), ("sim", 4))}
        goals["real"][:, :, 2] = np.arange(5)
        arrays = {src: {key: np.full((7, 3, 3, 2), 5.) for key in ("mean", "residual")}
                  for src in s.VISION}
        arrays["single"]["mean"][:, :, 2, 0] -= 2
        arrays["object"]["mean"][:, :, 2, 0] += 5
        arrays["multi"]["residual"][:, :, 2, 1] -= 3
        out = s.infer(goals, arrays)
        self.assertGreater(out["multi"]["ci"][0], 0)
        self.assertEqual(out["multi"]["worse"], 4)
        self.assertEqual(out["multi"]["equal"], 1)
        self.assertEqual(out["matching"]["diff"], 1)
        self.assertEqual(out["matching"]["worse"], 3)
        self.assertEqual(out["interaction_object"]["diff"], 7)
        self.assertEqual(out["interaction_recovery_multi"]["diff"], -3)
        self.assertEqual(out["recovery"]["seed_win"], 7)
        np.testing.assert_allclose(json.loads(s.dump(out))["recovery"]["ci"], [-1., -1.],
                                   atol=1e-12, rtol=0.)


if __name__ == "__main__":
    unittest.main()
