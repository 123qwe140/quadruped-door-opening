"""Run from the project environment, offline."""

import unittest
import numpy as np
import mujoco as mj
from scene import OBS, read_config, validate, model
from simulation import Lab
from vision import observe, locate, errors
from dataclasses import replace


def centered():
    return Lab(dict(read_config(), start_yaw_deg=0.0, start_lateral_m=0.0))


def play(l):
    l.begin()
    for _ in range(16000):
        l.step()
        if l.paused:
            break


class SceneTest(unittest.TestCase):
    def test_inputs(self):
        c = read_config()
        for bad in [
            None,
            {},
            dict(c, handle_height_m=1020),
            dict(c, start_distance_m=float("nan")),
            dict(c, other_leaf_open_deg=True),
        ]:
            with self.assertRaises(ValueError):
                validate(bad)
        _, d = model(dict(c, handle_height_m=1.08))
        self.assertAlmostEqual(d.site("spindle").xpos[2], 1.08)

    def test_grasp(self):
        l = centered()
        m, d = l.m, l.d
        for site in ["spindle", "grasp"]:
            self.assertAlmostEqual(d.site(site).xpos[2], 1.020)
        np.testing.assert_allclose(
            -d.cam("wrist").xmat.reshape(3, 3)[:, 2], [1, 0, 0], atol=1e-5
        )
        l.begin()
        stages = set()
        for i in range(16000):
            l.step()
            stages.add(l.mode)
            if i % 50 == 0 and l.mode in ("drive", "settle"):
                np.testing.assert_allclose(d.qpos[-10:-4], OBS, atol=0.001)
            if l.paused:
                break
        self.assertEqual(stages, {"turn", "slide", "drive", "settle", "reach", "hold"})
        self.assertEqual(l.touches, l.p.fingers)
        self.assertGreaterEqual(l.both, 200)
        self.assertFalse(any(d.warning.number))
        self.assertLess(abs(d.qpos[-2]), 0.001)
        print(
            f"t={d.time:.3f}s, continuous dual contact {l.both} ms, x={d.qpos[0]:.4f}m"
        )
        frozen = d.qpos.copy()
        l.step(1)
        np.testing.assert_array_equal(d.qpos, frozen)
        l.paused = False
        for i in range(1000):
            l.step()
        self.assertGreaterEqual(l.both, 1200)
        l.reset()
        np.testing.assert_array_equal(l.d.qpos, m.key("ready").qpos)

    def test_no_contact(self):
        l = centered()
        g = l.m.geom("grip")
        g.contype[0] = g.conaffinity[0] = 0
        play(l)
        self.assertEqual(l.mode, "stop")
        self.assertIn("未稳定接触", l.reason)
        self.assertFalse(l.touches)

    def test_flat_passage(self):
        l = Lab(
            dict(
                read_config(),
                start_lateral_m=-0.535,
                start_distance_m=0.98,
                start_yaw_deg=0.0,
            )
        )
        m, d = l.m, l.d
        self.assertEqual(np.sum(m.geom_type == mj.mjtGeom.mjGEOM_PLANE), 1)
        self.assertAlmostEqual(d.geom("ground").xpos[2], 0.0)
        heights = []
        for _ in range(11000):
            l.step(1)
            if abs(d.qpos[0]) < 0.72:
                heights.append(d.qpos[2])
                self.assertEqual(
                    {
                        b if a == l.p.floor else a
                        for a, b in d.contact.geom
                        if l.p.floor in (a, b)
                    },
                    l.p.tyres,
                )
        self.assertGreater(d.qpos[0], 1.2)
        self.assertFalse(l.reason)
        self.assertLess(np.ptp(heights), 0.001)
        print(
            f"Open lane x=-0.980 to {d.qpos[0]:.3f} m, base z range at door {np.ptp(heights) * 1000:.3f} mm"
        )

    def test_controls(self):
        l = centered()
        for sign in (1, -1):
            l.reset()
            for _ in range(1200):
                l.step(turn=sign * 0.32)
            self.assertGreater(sign * l.p.pose(l.d)[2], 0.08)
            l.begin()
            self.assertTrue(l.paused)
            self.assertIn("站位", l.reason)
        l.reset()
        for _ in range(6000):
            l.step(1)
        self.assertTrue(l.paused)
        self.assertIn("碰撞", l.reason)
        l.reset()
        l.begin()
        l.change("drive")
        l.elapsed = 15
        l.step()
        self.assertTrue(l.paused)
        self.assertIn("超时", l.reason)

    def test_vision(self):
        l = Lab()
        l.reset(30.0, -0.15)
        frame = observe(l.d)
        point, n = locate(l.d, frame)
        np.testing.assert_allclose(
            errors(l.d, point, n), [-np.pi / 6, 0.15, 0.79], atol=1e-7
        )
        # Prove the command uses the observation by shifting the target 25 mm.
        shifted = replace(
            frame,
            point=frame.point
            + l.d.cam("wrist").xmat.reshape(3, 3).T @ [0, 0.025, 0] * [1, -1, -1],
        )
        l.sensor = lambda d: shifted
        l.begin()
        l.step()
        self.assertAlmostEqual(l.side, 0.175, places=6)
        l.reset(180, 0)
        self.assertIsNone(observe(l.d))
        l.sensor = observe
        l.begin()
        l.step()
        self.assertEqual(l.status, "搜索把手")
        l.elapsed = 26
        l.step()
        self.assertTrue(l.paused)
        self.assertIn("超时", l.reason)

    def test_faults(self):
        l = Lab()
        for reason, bad in [
            ("丢失", lambda f: None),
            ("法向", lambda f: replace(f, outward=-f.outward)),
            ("过期", lambda f: replace(f, stamp=f.stamp - 0.05)),
            ("过期", lambda f: replace(f, stamp=f.stamp + 0.1)),
            ("数据", lambda f: replace(f, point=[0, float("nan"), 1])),
            ("跳变", lambda f: replace(f, point=f.point + [0.12, 0, 0])),
        ]:
            l.reset(30.0, -0.15)
            l.sensor = observe
            l.begin()
            l.step()
            l.sensor = lambda d: bad(observe(d))
            for _ in range(22):
                l.step()
            self.assertEqual(l.mode, "stop")
            self.assertIn(reason, l.reason)
            self.assertTrue(l.paused)
            t = l.d.time
            l.begin()
            l.step()
            self.assertEqual(l.d.time, t)
            np.testing.assert_allclose(l.d.ctrl[l.p.arm], OBS, atol=1e-7)

    def test_recheck_before_arm(self):
        l = centered()
        l.begin()
        for _ in range(8000):
            l.step()
            if l.mode == "settle" and l.stable > 420:
                break
        self.assertEqual(l.mode, "settle")
        l.sensor = lambda d: None
        for _ in range(50):
            l.step()
        self.assertIn("丢失", l.reason)
        np.testing.assert_allclose(l.d.ctrl[l.p.arm], OBS, atol=1e-7)

    def test_repeat_frame(self):
        l = centered()
        frame = observe(l.d)
        l.sensor = lambda d: frame
        l.begin()
        for _ in range(21):
            l.step()
        self.assertTrue(l.paused)
        self.assertRegex(l.reason, "过期|重复")

    def test_invalid_start(self):
        l = Lab()
        old = l.d
        for a, b in [(90, -0.54), (181, 0), (0, float("inf"))]:
            with self.assertRaises(ValueError):
                l.reset(a, b)
            self.assertIs(l.d, old)
        l.reset(30.0, -0.15)
        l.begin()
        for _ in range(600):
            l.step()
        l.paused = True
        q = l.d.qpos.copy()
        l.step()
        np.testing.assert_array_equal(q, l.d.qpos)
        l.reset(0.0, 0.0)
        self.assertEqual(l.mode, "free")
        self.assertEqual(l.d.time, 0)
        self.assertIsNone(l.target)


if __name__ == "__main__":
    unittest.main(verbosity=2)
