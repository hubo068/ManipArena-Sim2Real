"""Offline numerical and tamper probes. These tests never open a dataset or device."""
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import stats11 as s


def traces(n):
    pos = np.zeros((n, 2, 2, 30, 2, 3))
    cmd = np.zeros_like(pos)
    signs = np.random.default_rng([261280, n]).choice([-1, 1], n)
    pos[..., 0, 0] = .003
    pos[..., 0, 2] = .004
    pos[:, :, 1, 7, :, 1] = signs[:, None, None]*np.array([.02, -.02])
    pos[:, :, 1, 20:, 1, 1] = signs[:, None, None]*-.012
    cmd[..., 0, 2] = .004
    return pos, cmd, np.zeros((n, 30, 2, 3))


class TestStats11(unittest.TestCase):
    def test_grid(self):
        keys = s.expected_ids()
        self.assertEqual(len(keys), 30667)
        self.assertEqual(len(set(keys)), 30667)
        self.assertEqual(sum("_loop_" in k for k in keys), 17248)
        self.assertEqual(keys[0], "blocks_261270_goal_real_000_d")
        self.assertEqual(keys[-1], "buttons_261276_loop_106_vision_guided_pulse")

    def test_units_and_measures(self):
        p, c, ref = traces(6)
        for fn in (s.distance, s.independent):
            values = s.outcomes(p, c, ref, fn)
            for key, clean, pulse in (("end", 5, 12), ("arrival", 0, 20), ("residual", 0, 12)):
                np.testing.assert_allclose(values[key][..., 0], clean)
                np.testing.assert_allclose(values[key][..., 1], pulse)
            np.testing.assert_allclose(values["follow"][..., 0], 3)
            np.testing.assert_allclose(values["mean"][..., 1], (5*19+425**.5+12*10)/30)
        p[:, :, 1, 3, 0, 0] += .002
        with self.assertRaisesRegex(ValueError, "motion before pulse"):
            s.outcomes(p, c, ref, s.distance)
        p, c, ref = traces(6)
        c[0, 1, 1, 7, 0, 1] += .002
        with self.assertRaisesRegex(ValueError, "first feedback"):
            s.outcomes(p, c, ref, s.independent)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            s.outcomes(p[..., :-1, :, :], c, ref, s.independent)

    def test_order_and_corruption(self):
        task, seed = "blocks", s.SEEDS[0]
        with patch.dict(s.REAL, blocks=2), patch.dict(s.SIM, blocks=3):
            goals = dict(real=np.arange(6).reshape(2, 3), sim=np.arange(6, 15).reshape(3, 3))
            scores = np.arange(15, 31).reshape(2, 2, 2, 2)
            trials = {src: dict(mean=scores[:, j]) for j, src in enumerate(s.SOURCES[1:])}
            rows = [dict(id=key, status="ok", score=i, run_id=s.RUN, input_sha256="synthetic")
                    for i, key in enumerate(s.ids(task, seed))]
            def audit():
                content = "".join(map(s.dump, rows)).encode()
                file = Mock()
                file.read_bytes.return_value = content
                exp = dict(input_sha256="synthetic", min_score=0, max_score=100)
                self.assertEqual(s.audit_rows(file, exp, task, seed, goals, trials), content)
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
        n = 4
        pos, cmd, ref = traces(n)
        val = s.outcomes(pos, cmd, ref, s.distance)
        modes = [(k, m) for k, names in s.read(s.V10/"configs/v10.json")["cases"].items()
                 for m in names]
        old = np.zeros((n, 18, 2, 30, 2, 3))
        records = []
        for i in range(n):
            for h, (case, mode) in enumerate(modes):
                record = dict(id=f"blocks_261270_{i:03d}_{case}_{mode}")
                if case in s.CASES and mode in s.CONTROLS:
                    j, k = s.CONTROLS.index(mode), s.CASES.index(case)
                    old[i, h] = np.stack([pos[i, j, k], cmd[i, j, k]])
                    record.update({name: x[i, j, k] for name, x in val.items()})
                    record.update(timer=[.2]*4, caps=1, ik=2, goal=0.)
                records.append(record)
        stub = Mock()
        stub.read_bytes.return_value = "".join(map(s.dump, records)).encode()
        summary = dict(shards={"blocks_261270.done.json": "synthetic"})
        receipt = dict(n=n*18, mujoco="3.2.7", trace="synthetic", file="synthetic")
        loop = dict(pos=np.stack([pos]*2, 1), cmd=np.stack([cmd]*2, 1),
                    baseline_pos=pos[0], baseline_cmd=cmd[0], d_goal=np.zeros((n, 6)))
        with patch.object(s, "pinned", return_value=stub), patch.object(s, "read", return_value=receipt), \
                patch.object(np, "load", return_value=nullcontext(dict(traces=old))):
            replay = s.archive("blocks", 261270, summary, modes, ref, loop)
            np.testing.assert_allclose(val["mean"], replay["mean"])
            self.assertEqual(replay["timer"].shape, (n, 2, 2, 4))
            loop["pos"][-1, 1, 0, 0, 7, 1, 2] += .003
            with self.assertRaisesRegex(ValueError, "first packet"):
                s.archive("blocks", 261270, summary, modes, ref, loop)

    def test_crossed_grid_and_nonbenefit(self):
        goals = {d: np.zeros((7, n, 3)) for d, n in (("real", 5), ("sim", 4))}
        goals["real"][:, :, 2] = np.arange(5)
        arrays = {src: {key: np.full((7, 5, 2, 2), 5.) for key in ("mean", "residual")}
                  for src in s.SOURCES}
        arrays["state"]["mean"][:, :, 1, 0] -= 2
        arrays["vision"]["mean"][:, :, 1, 0] += np.arange(5)
        arrays["vision"]["residual"][:, :, 1, 1] -= 1
        result, layers = s.infer(goals, arrays)
        self.assertEqual(len(result), 23)
        self.assertGreater(result["tracking"]["ci"][0], 0)
        self.assertEqual(result["tracking"]["worse"], 4)
        self.assertEqual(result["tracking"]["equal"], 1)
        self.assertEqual(result["interaction"]["diff"], 4)
        self.assertEqual(result["interaction_recovery"]["diff"], -1)
        self.assertEqual(result["recovery"]["seed_win"], 7)
        self.assertEqual(layers["low_n"], 3)
        self.assertEqual(layers["tracking_high"], 3.5)
        np.testing.assert_allclose(json.loads(s.dump(result))["recovery"]["ci"], [-1., -1.],
                                   atol=1e-12, rtol=0.)


if __name__ == "__main__":
    unittest.main()
