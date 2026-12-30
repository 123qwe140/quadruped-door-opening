"""IADC teaching shares the mobile physics instance, never a second mj_step."""

from dataclasses import dataclass
from grasp_teaching import GraspTeaching
from pathlib import Path
import numpy as np
from console import Surface, ACCENT, SUB, PANEL, BG, TEAL, WARN, FG, Cartesian, jog, hit
from manual import Manual
from equipment import Rig, DEFAULT
from scene import OBS


@dataclass(frozen=True)
class LocalRig(Rig):
    folder: Path = Path(".")

    @property
    def library(self):
        return self.folder / "点位与轨迹.json"

    @property
    def signature(self):
        return "iadc-v1-" + DEFAULT.signature

    @property
    def legacy(self):
        return False


READY = np.r_[np.degrees(OBS), 58.0]


class Pendant(Manual):
    def __init__(self, lab, folder):
        super().__init__(lab.m, lab.d, LocalRig(folder=Path(folder)))
        self.folder = Path(folder)
        self.normal = self.teach
        self.focus = None
        self.xyz = Cartesian()
        self.xyz.step = 1
        self.increment = 1.0
        self.boxes = []
        self.settled = 0
        if lab.mode == "parked":
            self.reset(lab)

    def reset(self, lab):
        self.teach.queue = []
        self.focus = None
        if lab.mode == "parked":
            self.teach = GraspTeaching(self, lab, self.folder)
        else:
            self.teach = self.normal
        self.hold(lab.d)
        self.settled = 0
        self.cache = None

    def ready(self, d):
        return (
            np.allclose(self.goal, READY, atol=0.001)
            and np.max(abs(d.qpos[self.qidx] - np.r_[OBS, 0.029, -0.029])) < 0.001
            and np.max(abs(self.target - self.command)) < 1e-6
        )

    def advance(self, l):
        if l.paused:
            return
        t = self.teach
        if t.playing:
            t.tick(l.d)
        self.command += np.clip(self.target - self.command, -self.speed, self.speed)
        l.d.ctrl[self.ids] = self.command
        l.step()
        if l.reason:
            self.focus = None
            t.stop(l.d, l.reason)
            self.settled = 0
            return
        e = abs(self.actual(l.d) - self.goal)
        gap_ok = e[-1] <= 0.5
        if l.mode == "parked" and l.touches:
            gap_ok = t.confirmed() and self.goal[-1] <= self.actual(l.d)[-1] + 0.5
        self.settled = (
            self.settled + 1
            if max(e[:-1]) <= 0.2
            and gap_ok
            and np.max(abs(self.command - self.target)) < 1e-6
            else 0
        )

    def execute(self, l, cmd):
        if not cmd:
            return
        t = self.teach
        if cmd == "reset":
            if l.park_checkpoint is not None:
                t.queue = []
                l.restart_parked()
                self.hold(l.d)
                self.settled = 0
                t.message = "已恢复驻车时的观测姿态"
                return
            if l.reason:
                l.reset()
                self.reset(l)
            else:
                t.stop(l.d)
                for i, v in enumerate(READY):
                    self.set(i, v)
            self.settled = 0
            t.message = "返回观测姿态，点位保留"
            l.paused = False
            return
        if l.reason:
            return
        if cmd == "pause":
            l.paused = not l.paused
            return
        if cmd == "stop":
            t.stop(l.d)
            self.settled = 0
            return
        if t.playing:
            return
        if cmd in ("play", "goto"):
            if l.mode == "parked" and l.touches:
                t.message = "请按 R 恢复驻车观测姿态再回放"
                return
            t.start(l.d, cmd == "goto")
            if t.playing:
                self.settled = 0
                l.paused = False
        elif cmd == "latest":
            t.track = max(0, len(t.tracks) - 1)
        elif cmd.startswith("jog"):
            t.message = jog(
                l.m,
                l.d,
                self,
                int(cmd[3]),
                self.xyz.step * (1 if cmd[-1] == "+" else -1),
            )
            self.settled = 0
        elif cmd.isdecimal():
            self.xyz.step = int(cmd)
        elif cmd.startswith("scale"):
            self.increment = float(cmd[5:])
        elif cmd.startswith("axis"):
            self.selected = int(cmd[4])
            self.nudge(self.increment * (1 if cmd[-1] == "+" else -1))
            self.settled = 0
        elif cmd == "record" and l.mode == "parked" and l.touches and not t.confirmed():
            t.message = "请等双指稳定接触把手后再按 P"
        elif cmd == "record" and self.settled < 60:
            t.message = "请等待关节和夹爪到位，再按 P"
        else:
            before = len(t.points)
            t.edit(cmd, l.d)
            if len(t.points) > before and l.touches:
                t.message = f"已保存夹持点 P{len(t.points):03}，双指接触"

    def cursor(self, d, inc):
        t = self.teach
        if t.draft and not t.playing:
            t.edit("row:" + str(max(0, min(t.cursor + inc, len(t.draft) - 1))), d)

    def commit(self):
        if self.focus is None:
            return
        i = self.focus
        lo, hi = self.limits[i]
        try:
            value = float(self.input)
            if not lo <= value <= hi:
                raise ValueError
        except ValueError:
            self.teach.message = f"范围 {lo:.1f} 到 {hi:.1f}，Esc 取消"
            return
        self.set(i, value)
        self.focus = None
        self.settled = 0
        self.teach.message = "目标已更新，稳定后按 P 保存"

    def adjust(self, x):
        lo, hi = self.limits[self.selected]
        v = lo + (hi - lo) * np.clip((x - 64) / 226, 0, 1)
        self.set(self.selected, round(v, 1))
        self.settled = 0

    def press(self, l, page, x, y, h):
        if page == "track":
            return self.click(x, y, h)
        if page == "tcp":
            return hit(self.xyz.boxes, x, y)
        cmd = hit(self.boxes, x, y)
        if cmd or self.teach.playing or l.reason:
            return cmd
        pitch = (h - 218) / 7
        i = int((y - 86) // pitch)
        if 0 <= i < 7:
            self.selected = i
            if 132 <= x <= 231 and abs(y - (86 + (i + 0.24) * pitch)) <= 12:
                self.focus = i
                self.input = ""
                self.teach.message = "输入目标值，回车确认，Esc 取消"
                return
            if abs(y - (86 + (i + 0.68) * pitch)) < 14 and 54 < x < 300:
                self.dragging = True
                self.adjust(x)

    def render(self, l, page, h):
        if page == "track":
            return self.draw(l.d, h, l.paused)
        if page == "tcp":
            return self.xyz.draw(l.m, l.d, self, h, l.paused)
        s = Surface(354, h)
        s.label(16, 24, "关节调节", 19)
        s.label(110, 24, "步长", 13, SUB)
        for i, k in enumerate((0.1, 1, 5)):
            active = k == self.increment
            s.button(
                155 + 63 * i,
                9,
                56,
                30,
                str(k),
                "scale" + str(k),
                TEAL if active else PANEL,
                ACCENT if active else FG,
            )
        s.label(17, 63, "轴  /  名称", 13, SUB)
        s.label(220, 63, "点击输入目标", 13, ACCENT, "rm")
        s.label(330, 63, "反馈", 13, WARN, "rm")
        pitch = (h - 218) / 7
        actual = self.actual(l.d)
        for i, label in enumerate(self.labels):
            y = 86 + i * pitch
            s.p.rounded_rectangle(
                (12, y, 342, y + pitch - 4),
                7,
                fill=TEAL if i == self.selected else PANEL,
            )
            s.label(24, y + 0.24 * pitch, f"J{i + 1}" if i < 6 else "G", 15, ACCENT)
            s.label(58, y + 0.24 * pitch, label, 14)
            for x, value, color in [
                (220, self.goal[i], ACCENT),
                (330, actual[i], WARN),
            ]:
                s.label(
                    x,
                    y + 0.24 * pitch,
                    self.input + "│"
                    if x == 220 and self.focus == i
                    else f"{value:z.1f}" + ("°" if i < 6 else " mm"),
                    14,
                    color,
                    "rm",
                )
            yy = y + 0.68 * pitch
            for x, op in [(21, "-"), (302, "+")]:
                s.button(x, yy - 12, 32, 24, op, f"axis{i}{op}", "#324d66", FG, 17)
            lo, hi = self.limits[i]
            xx = 64 + 226 * (self.goal[i] - lo) / (hi - lo)
            s.p.line((64, yy, 290, yy), fill="#425a71", width=4)
            s.p.line((64, yy, xx, yy), fill=ACCENT, width=4)
            s.p.ellipse((xx - 6, yy - 6, xx + 6, yy + 6), fill=FG)
        s.label(
            16,
            h - 111,
            l.reason or ("已暂停，空格继续" if l.paused else self.teach.message),
            13,
            WARN,
        )
        s.button(14, h - 88, 158, 34, "保存点位   P", "record", ACCENT, BG)
        s.button(181, h - 88, 158, 34, "点位与轨迹   T", "tab", TEAL, ACCENT)
        s.button(14, h - 45, 158, 33, "恢复观测   R", "reset")
        s.button(181, h - 45, 158, 33, "停止运动   X", "stop")
        pixels, self.boxes = s.done()
        return pixels
