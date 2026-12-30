"""Offline handoff, contact and failure cases, isolated from user points."""

from tempfile import TemporaryDirectory
import unittest
import numpy as np
from simulation import Lab
from channel import PROFILES
from pendant import Pendant, READY


class ParkedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lab = Lab(profile=PROFILES["混合"])
        l = cls.lab
        l.reset(30, -0.15, 1.58)
        l.begin(teach=True)
        for _ in range(60000):
            l.step()
            if l.paused or l.mode == "parked":
                break
        if l.mode != "parked":
            raise AssertionError(l.status)
        cls.tmp = TemporaryDirectory()
        cls.restore = Pendant(l, cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.restore.execute(self.lab, "reset")
        self.a = Pendant(self.lab, temp.name)

    def run_motion(self, n):
        for _ in range(n):
            self.a.advance(self.lab)
            if self.lab.reason:
                self.fail(self.lab.reason)

    def test_no_drive(self):
        l = self.lab
        np.testing.assert_allclose(self.a.goal, READY, atol=0.01)
        self.assertTrue(l.ready_wheels)
        self.assertGreaterEqual(l.stable, 450)
        pos = l.park_pose[:3].copy()
        for _ in range(400):
            l.step(1.0, 0.32)
        self.assertEqual(l.speed, 0)
        self.assertLess(np.linalg.norm(l.d.qpos[:3] - pos), 1e-5)
        self.assertEqual(l.mode, "parked")

    def test_parking_fault(self):
        l = self.lab
        l.d.eq_active[l.m.equality("parking").id] = False
        self.a.advance(l)
        self.assertIn("驻车偏移", l.reason)
        self.a.execute(l, "record")
        self.assertFalse(self.a.teach.points)
        self.assertTrue(l.paused)

    def test_single_finger_rejected(self):
        a, l = self.a, self.lab
        for i, x in [
            (0, 0.4),
            (2, -52.6),
            (4, -20.7),
            (1, 78.3),
            (0, 0.3),
            (2, -74.8),
            (1, 98.2),
        ]:
            steps = int(abs(a.goal[i] - x) / 0.03) + 400
            a.set(i, x)
            self.run_motion(steps)
        self.assertEqual(len(l.touches), 1)
        a.execute(l, "record")
        self.assertFalse(a.teach.points)
        self.assertIn("双指", a.teach.message)

    def test_replay_misses_object(self):
        a, l = self.a, self.lab
        self.run_motion(300)
        a.execute(l, "record")
        t = a.teach
        # Inject a valid closure request at a pose which cannot touch the lever.
        t.points["P001"].update(gap_mm=17.5, grip_command_mm=8.0)
        a.execute(l, "play")
        self.run_motion(6100)
        self.assertFalse(t.playing)
        self.assertFalse(l.touches)
        self.assertIn("未通过", t.message)

    def test_invalid_command(self):
        a, l = self.a, self.lab
        self.run_motion(300)
        a.execute(l, "record")
        t = a.teach
        self.assertNotIn("grip_command_mm", t.points["P001"])
        for x in [-1.0, 101.0, True, float("nan")]:
            t.points["P001"]["grip_command_mm"] = x
            with self.assertRaises(ValueError):
                t.validate(t.data)

    def test_outage_no_handoff(self):
        l = Lab(profile=PROFILES["断流"])
        l.reset(0.0, 0.0, 1.58)
        l.begin(teach=True)
        for _ in range(60000):
            l.step()
            if l.paused:
                break
        self.assertIn("断流", l.reason)
        self.assertIsNone(l.park_pose)
        self.assertFalse(l.d.eq_active[l.m.equality("parking").id])
        np.testing.assert_allclose(
            np.degrees(l.d.ctrl[l.p.arm]), READY[:-1], atol=0.001
        )
