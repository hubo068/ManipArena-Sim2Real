"""Synthetic data only. Run from the Sim V0.1 root with unittest discovery."""
from dataclasses import replace
import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation

from src.adapter import (Calibration, Stream, check_absolute_packet, convert, grid,
                         observations, resample, split_native)


def calibration():
    # Synthetic values deliberately differ by arm, including jaw direction.
    identity = np.tile(np.eye(4), (2, 1, 1))
    return Calibration("synthetic", "state", identity, identity.copy(),
                       [-1., 4.], [1., 1.], "absolute")


class Frames(unittest.TestCase):
    def test_native_layouts_and_boundaries(self):
        for name, n, right in (("real56_7x6", 56, 35), ("sim28", 28, 21)):
            x = np.arange(n)
            d = split_native(x, layout=name)
            assert_allclose(d["ee"], x[:14])
            assert_allclose(d["joints_raw"], [x[14:20], x[right:right+6]])
            assert_allclose(np.sort(np.concatenate([a.ravel() for a in d.values()])), x)
            if name == "sim28":
                assert_allclose(d["joints_jaw_raw"], [20, 27])
            else:
                assert_allclose(d["joints_jaw_raw"], [20, 41])
                assert_allclose(d["velocity_jaw_raw"], [27, 48])
                assert_allclose(d["current_jaw_raw"], [34, 55])
            with self.assertRaises(ValueError):
                split_native(x, layout="ee14")
        self.assertEqual(set(split_native(np.zeros(14), layout="ee14")), {"ee"})
        u = split_native(np.zeros((5, 56)), layout="real56_tail_unverified")
        self.assertEqual(set(u), {"ee", "unmapped_raw"})
        self.assertEqual(u["unmapped_raw"].shape, (5, 42))
        with self.assertRaises(ValueError):
            split_native(np.arange(56), layout="real56")

    def test_jaws_and_order(self):
        c = calibration()
        poses = np.zeros((3, 14))
        poses[:, [6, 13]] = [[-1., 4.], [0., 2.5], [1., 1.]]
        poses[:, [0, 7]] = [1., 2.]
        mapped = convert(poses, c, channel="state")
        assert_allclose(mapped[:, [6, 13]], [[0., 0.], [.5, .5], [1., 1.]])
        assert_allclose(mapped[:, :6], poses[:, :6])
        assert_allclose(mapped[:, 7:13], poses[:, 7:13])
        assert_allclose(convert(mapped, c, channel="state", inverse=True), poses)

    def test_base_and_tool_direction(self):
        c = replace(calibration(), channel="action")
        c.model_from_base[0, :3, :3] = Rotation.from_euler("z", np.pi/2).as_matrix()
        c.model_from_base[0, 0, 3] = 3.
        c.reported_from_tcp[0, 0, 3] = .1
        x = np.zeros(14)
        x[[0, 5, 13]] = [2., np.pi/2, 4.]
        y = convert(x, c, channel="action")
        assert_allclose(y[:3], [2.9, 2., 0.], atol=1e-12)
        assert_allclose(y[7:], np.zeros(7), atol=1e-12)
        assert_allclose(convert(y, c, channel="action", inverse=True), x, atol=1e-12)

    def test_relative_rotation_order(self):
        home = np.zeros((2, 6))
        home[0, [0, 3]] = [.5, .4]
        x = np.zeros(14)
        x[[0, 5, 13]] = [.02, .7, 1.]
        c = replace(calibration(), convention="world_delta", home=home)
        y = convert(x, c, channel="state")
        assert_allclose(y[:6], [.52, 0., 0., .4, 0., .7], atol=1e-12)
        assert_allclose(convert(y, c, channel="state", inverse=True), x, atol=1e-12)

    def test_reject_invalid_calibration_and_inputs(self):
        c = calibration()
        x = np.zeros(14)
        x[13] = 4.
        mirror = c.model_from_base.copy()
        mirror[1, 1, 1] = -1.
        for invalid in (None, replace(c, reference=""), replace(c, channel="action"),
                        replace(c, jaw_open=c.jaw_closed), replace(c, model_from_base=mirror),
                        replace(c, reported_from_tcp=None), replace(c, convention="world_delta")):
            with self.assertRaises(ValueError):
                convert(x, invalid, channel="state")
        for invalid in (np.zeros(56), np.zeros(14), np.full(14, np.nan)):
            with self.assertRaises(ValueError):
                convert(invalid, c, channel="state")


class Causality(unittest.TestCase):
    def setUp(self):
        self.data = {k: Stream("ep1", [0., .05, .10], [0., .05, .10], ["a", "b", "c"])
                     for k in ("state", "front", "left", "right")}

    def align(self, ticks, skew=.06, age=.08):
        return observations(self.data, "ep1", .20, ticks, max_age_s=age, max_skew_s=skew)

    def test_arrival_and_late_frame(self):
        self.data["left"] = replace(self.data["left"], available_s=[0., .18, .10])
        early, mid, late = self.align([.06, .10, .20])
        self.assertEqual(early.items["state"], "b")
        self.assertEqual(early.items["left"], "a")
        self.assertEqual(mid.items["left"], "c")
        self.assertIsNone(late.items)
        self.assertIsNone(self.align([.06], skew=.02)[0].items)
        self.assertEqual(self.align([.19], age=.10)[0].items["left"], "c")

    def test_neither_future_nor_action(self):
        self.assertIsNone(self.align([-.1])[0].items)
        with self.assertRaises(ValueError):
            self.align([.201])
        self.data["action"] = self.data["state"]
        with self.assertRaises(ValueError):
            self.align([.1])

    def test_invalid_clocks_and_episode(self):
        for update in (dict(episode="ep0"), dict(capture_s=[0., 0., .1]),
                       dict(available_s=[0., .01, .1]), dict(available_s=[0., .1, np.nan])):
            self.data["left"] = replace(self.data["front"], **update)
            with self.assertRaises(ValueError):
                self.align([.03])
        self.data["left"] = Stream("ep1", [], [], [])
        self.assertIsNone(self.align([.08])[0].items)

    def test_asof_both_rates(self):
        for src, dst in ((20, 30), (30, 20)):
            ticks = np.arange(5) / src
            tracks = {k: Stream("ep1", ticks, ticks, list(ticks)) for k in self.data}
            rows = observations(tracks, "ep1", .1, grid(2, dst), max_age_s=.051, max_skew_s=0.)
            for row in rows:
                self.assertEqual(row.items["state"], max(t for t in ticks if t <= row.time_s))


class Time(unittest.TestCase):
    def test_no_padding_or_double_interpolation(self):
        packet = np.zeros((5, 14))
        cfg = dict(ee_pose_normalize=False, action_horizon=5, action_chunk_length=5,
                   interpolation_multiplier=1, pos_gain=1., rot_gain=1.)
        check_absolute_packet(packet, cfg)
        for key, default in (("action_horizon", 32), ("action_chunk_length", 16),
                             ("interpolation_multiplier", 2), ("ee_pose_normalize", True)):
            with self.assertRaises(ValueError):
                check_absolute_packet(packet, dict(cfg, **{key: default}))
        with self.assertRaises(ValueError):
            check_absolute_packet(packet[:-1], cfg)

    def test_physical_time(self):
        for src, dst, n_out in ((20, 30, 7), (30, 20, 3)):
            tp, tq = grid(5, src), grid(n_out, dst)
            y = np.zeros((5, 14))
            y[:, [0, 6, 7, 13]] = tp[:, None] * np.array([1., 2., -1., 3.])
            q = resample(np.zeros(14), y, tp, tq, jaw_mode="linear")
            assert_allclose(q[:, [0, 6, 7, 13]], tq[:, None] * [1., 2., -1., 3.])
            with self.assertRaises(ValueError):
                resample(np.zeros(14), y, tp, grid(n_out+1, dst), jaw_mode="linear")
        self.assertAlmostEqual(grid(5, 30)[-1] / grid(5, 20)[-1], 2./3.)

    def test_rotation_branch_and_discrete_jaw(self):
        x, y = np.zeros(14), np.zeros((1, 14))
        x[5] = np.deg2rad(179.)
        y[0, [5, 6]] = [np.deg2rad(-179.), 1.]
        values = resample(x, y, [.05], [.025, .05], jaw_mode="hold")
        self.assertAlmostEqual(abs(values[0, 5]), np.pi)
        assert_allclose(values[:, 6], [0., 1.])

    def test_invalid_horizon_and_delay(self):
        x, y = np.zeros(14), np.zeros((5, 14))
        for invalid in ([0.], [.02, .02], grid(7, 30, elapsed_s=.020), [.3]):
            with self.assertRaises(ValueError):
                resample(x, y, grid(5, 20), invalid, jaw_mode="linear")
        with self.assertRaises(ValueError):
            resample(x, y, grid(5, 20), [.02], jaw_mode="unknown")
        with self.assertRaises(ValueError):
            grid(1, 0)


if __name__ == "__main__":
    unittest.main()
