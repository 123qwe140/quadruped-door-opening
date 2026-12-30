"""Headless checks of IADC controls, persistence and simulation interlocks."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np

from simulation import Lab
from channel import PROFILES
from pendant import Pendant, READY
from placement import Placement


class StudioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lab = Lab(profile=PROFILES["混合"])

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.lab.reset(30, -0.15, 1.58)
        self.layout = Placement(self.lab, self.folder / "起点.json")
        self.arm = Pendant(self.lab, self.folder)

    def test_pose_commit(self):
        l, p = self.lab, self.layout
        for tag in ("near", "front", "far"):
            p.action(tag, l)
            self.assertTrue(p.apply(l))
            self.assertFalse(p.path.exists())
            self.assertAlmostEqual(l.d.qpos[0], -p.values[0])
        d = l.d
        for invalid in (
            [1.58, -0.54, 90],
            [0.94, 0, 0],
            [1.7, 0, 181],
            [1.7, float("nan"), 0],
        ):
            p.values = invalid
            self.assertFalse(p.apply(l, True))
            self.assertIs(l.d, d)
            self.assertFalse(p.path.exists())

    def test_protect_pose(self):
        p = self.layout
        other = Placement(self.lab, p.path)
        p.values = [1.7, 0, 0]
        self.assertTrue(p.apply(self.lab, True))
        d = self.lab.d
        self.assertFalse(other.apply(self.lab, True))
        self.assertIs(d, self.lab.d)
        self.assertEqual(p.path.read_bytes(), p.raw)
        p.path.write_bytes(b'{"wrong":100}')
        other = Placement(self.lab, p.path)
        self.assertTrue(other.invalid)
        self.assertFalse(other.apply(self.lab, True))
        self.assertEqual(p.path.read_bytes(), b'{"wrong":100}')

    def test_limits_and_motion(self):
        l, a = self.lab, self.arm
        for i, (lo, hi) in enumerate(a.limits):
            a.selected = i
            a.adjust(-30)
            self.assertAlmostEqual(a.goal[i], lo, delta=0.051)
            a.adjust(720)
            self.assertAlmostEqual(a.goal[i], hi, delta=0.051)
        a.reset(l)
        self.assertTrue(a.ready(l.d))
        a.execute(l, "axis0+")
        for _ in range(10):
            a.advance(l)
        self.assertAlmostEqual(l.d.time, 0.010)
        self.assertAlmostEqual(np.degrees(a.command[0]), 0.3)
        a.execute(l, "record")
        self.assertFalse(a.teach.points)
        a.execute(l, "stop")
        self.assertLess(a.goal[0], 1.0)
        a.execute(l, "reset")
        for _ in range(300):
            a.advance(l)
        self.assertTrue(a.ready(l.d))

    def test_world_jog(self):
        a, l = self.arm, self.lab
        for axis in range(6):
            for sign in "+-":
                a.reset(l)
                a.execute(l, f"jog{axis}{sign}")
                self.assertIn("已更新", a.teach.message)
                self.assertFalse(np.allclose(a.goal, READY))
        a.reset(l)
        goal = a.goal.copy()
        a.execute(l, "5")
        a.execute(l, "jog5+")
        self.assertIn("未找到", a.teach.message)
        np.testing.assert_array_equal(a.goal, goal)

    def test_concurrent_teaching(self):
        l, a = self.lab, self.arm
        old = Pendant(l, self.folder)
        for panel in (a, old):
            for _ in range(200):
                panel.advance(l)
            panel.execute(l, "record")
        self.assertEqual(len(a.teach.points), 1)
        self.assertIn("另一窗口", old.teach.message)
        self.assertEqual(a.teach.raw, a.teach.path.read_bytes())

    def test_fault_stops_replay(self):
        l, a = self.lab, self.arm
        for _ in range(200):
            a.advance(l)
        a.execute(l, "record")
        a.execute(l, "play")
        self.assertTrue(a.teach.playing)
        l.d.qpos[2] = 0.4
        a.advance(l)
        self.assertTrue(l.reason)
        self.assertFalse(a.teach.playing)
        a.execute(l, "play")
        self.assertFalse(a.teach.playing)
        a.execute(l, "reset")
        self.assertTrue(a.ready(l.d))
        self.assertFalse(l.reason)

    def test_alignment_custom_start(self):
        p, l = self.layout, self.lab
        p.values = [1.70, -0.15, 25.0]
        self.assertTrue(p.apply(l))
        l.begin()
        for _ in range(62000):
            l.step()
            if l.paused:
                break
        self.assertEqual(l.mode, "hold", l.status)
        self.assertGreaterEqual(l.both, 200)
