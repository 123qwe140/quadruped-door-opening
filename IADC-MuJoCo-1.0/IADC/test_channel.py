"""Transport, motion response and stop interlocks for the simulated camera."""

import math
import unittest
from dataclasses import replace

import numpy as np
from simulation import Lab, OBS
from vision import Observation, extrinsics, observe
from channel import Profile, DELAY, MIXED, OUTAGE


class VisionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.l = Lab()

    def prepare(self, profile):
        l = self.l
        l.profile = profile
        l.reset(30.0, -0.15)
        l.sensor = observe
        l.begin()
        return l

    def test_invalid_profile(self):
        for bad in [
            dict(loss=1.1),
            dict(seed=-1),
            dict(delay_ms=10),
            dict(sigma_deg=float("nan")),
            dict(sigma_mm=-1),
        ]:
            with self.assertRaises(ValueError):
                Profile(**bad)

    def test_delay_and_pause(self):
        l = self.prepare(replace(DELAY, jitter_ms=0))
        for _ in range(60):
            l.step()
        self.assertIsNone(l.target)
        self.assertEqual(l.channel.accepted, 0)
        l.paused = True
        for _ in range(100):
            l.step()
        self.assertEqual(l.channel.sent, 3)
        l.paused = False
        l.step()
        self.assertEqual(l.channel.accepted, 1)
        self.assertEqual(l.channel.age_ms, 60)
        self.assertEqual(l.last_stamp, 0.0)
        l.reset()
        self.assertEqual(l.channel.sent, 0)
        self.assertFalse(l.channel.queue)
        self.assertIsNone(l.target)

    def test_loss_deadline(self):
        l = self.prepare(replace(DELAY, loss=1))
        for _ in range(160):
            l.step()
        self.assertEqual(l.mode, "turn")
        self.assertEqual(l.steps.desired, (0.0, 0.0, 0.0))
        l.step()
        self.assertEqual(l.channel.age_ms, 160)
        self.assertIn("断流", l.reason)
        self.assertTrue(l.paused)
        np.testing.assert_allclose(l.d.ctrl[l.p.arm], OBS, atol=1e-7)

    def test_gap_recovery(self):
        l = self.prepare(replace(DELAY, jitter_ms=0, delay_ms=0))
        l.step()
        l.channel.cut = True
        for _ in range(120):
            l.step()
        self.assertTrue(l.waiting)
        self.assertEqual(l.stable, 0)
        self.assertEqual(l.channel.accepted, 1)
        l.channel.cut = False
        for _ in range(20):
            l.step()
        self.assertFalse(l.waiting)
        self.assertEqual(l.channel.accepted, 2)
        self.assertFalse(l.paused)

    def test_excess_delay(self):
        l = self.prepare(replace(DELAY, jitter_ms=0, delay_ms=120))
        for _ in range(121):
            l.step()
        self.assertIn("超时", l.reason)
        self.assertIsNone(l.target)

    def test_out_of_order(self):
        l = self.prepare(DELAY)
        for _ in range(1200):
            prev = l.last_stamp
            l.step()
            self.assertGreaterEqual(l.last_stamp, prev)
        self.assertGreater(l.channel.late, 0)
        self.assertEqual(l.channel.sent, 60)
        self.assertFalse(l.paused)
        np.testing.assert_allclose(l.target, l.d.site("grasp").xpos, atol=1e-7)

    def test_corrupt_delivery(self):
        l = self.prepare(replace(DELAY, jitter_ms=0))
        l.sensor = lambda d: replace(observe(d), point=np.array([np.nan, 0, 1]))
        for _ in range(60):
            l.step()
        self.assertFalse(l.paused)
        l.step()
        self.assertTrue(l.paused)
        self.assertIn("异常", l.reason)

    def test_bad_shape_is_not_broadcast(self):
        l = self.prepare(replace(DELAY, jitter_ms=0))
        l.sensor = lambda d: replace(observe(d), point=np.ones(1))
        for _ in range(60):
            l.step()
        self.assertFalse(l.paused)
        l.step()
        self.assertIn("格式", l.reason)

    def test_no_stale_grasp(self):
        l = self.prepare(OUTAGE)
        for _ in range(30000):
            l.step()
            if l.paused:
                break
        self.assertTrue(l.channel.cut)
        self.assertIn("断流", l.reason)
        self.assertEqual(l.mode, "stop")
        self.assertEqual(l.both, 0)
        np.testing.assert_allclose(l.d.ctrl[l.p.arm], OBS, atol=1e-7)

    def test_visual_response_during_slide(self):
        # Same dynamics, seed and input until 4 s. Change only one observation
        # component. The controller may respond only after packet delivery.
        def run(sign, normal):
            l = self.prepare(MIXED)

            def source(d):
                f = observe(d)
                if d.time < 3.9999 or f is None:
                    return f
                _, R = extrinsics(d)
                if not normal:
                    return replace(f, point=f.point + R.T @ [0, sign * 0.016, 0])
                t = sign * 0.018
                c, s = math.cos(t), math.sin(t)
                rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
                return Observation(d.time, f.point, R.T @ rotation @ (R @ f.outward))

            l.sensor = source
            for i in range(4201):
                l.step()
                if i == 4020:
                    self.assertEqual(l.mode, "slide")
                    self.assertGreater(np.linalg.norm(l.d.qvel[:6]), 0.05)
                    before = l.steps.desired
            self.assertEqual(l.mode, "slide")
            return before, l.steps.desired

        for normal in (False, True):
            first, minus = run(-1, normal)
            second, plus = run(1, normal)
            self.assertEqual(first, second)
            axis = int(normal)
            self.assertGreater(plus[axis] - minus[axis], 0.015)
            print("yaw" if normal else "lateral", minus[axis], plus[axis])


if __name__ == "__main__":
    unittest.main(verbosity=2)
