"""IADC starting pose editor. The door and obstacles remain in lab coordinates."""

import json
import math
import os
import tempfile
from copy import copy
from pathlib import Path

from scene import BOUNDS, grip_y, validate, read_config
from teaching import library_lock
from console import Surface, ACCENT, BG, SUB, TEAL, WARN, FG, PANEL

FIELDS = ("start_distance_m", "start_lateral_m", "start_yaw_deg")
UNITS = (1000, 1000, 1)


class Placement:
    def __init__(self, lab, path):
        self.path = Path(path)
        self.raw = None
        self.invalid = False
        self.load(lab)
        try:
            if self.path.exists():
                self.raw = self.path.read_bytes()
                data = json.loads(self.raw)
                if not isinstance(data, dict) or set(data) != set(FIELDS):
                    raise ValueError("起点文件格式错误")
                lab.reset(**self.args([data[k] for k in FIELDS]))
                self.load(lab)
        except (ValueError, TypeError, OSError, OverflowError):
            self.invalid = True
            self.message = "上次起点不可用，已保护原件"

    @staticmethod
    def args(v):
        return dict(distance=v[0], lateral=v[1], yaw=v[2])

    def load(self, lab):
        self.c = lab.config
        self.values = [self.c[k] for k in FIELDS]
        self.focus = None
        self.drag = None
        self.message = "拖动机身选位置，拖动橙色圆点转向"

    @property
    def dirty(self):
        return self.focus is not None or any(
            self.c[k] != v for k, v in zip(FIELDS, self.values)
        )

    def save(self):
        if self.invalid:
            raise ValueError("起点文件无效，已保护原件")
        path = self.path
        path.parent.mkdir(parents=True, exist_ok=True)
        buf = json.dumps(
            dict(zip(FIELDS, self.values)), allow_nan=False, indent=2
        ).encode()
        with library_lock(path.with_suffix(".lock")):
            if (path.read_bytes() if path.exists() else None) != self.raw:
                raise ValueError("另一窗口已改起点，请重开")
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
                tmp = Path(f.name)
            try:
                tmp.write_bytes(buf)
                os.replace(tmp, path)
            finally:
                tmp.unlink(missing_ok=True)
        self.raw = buf

    def commit(self):
        if self.focus is None:
            return True
        i = self.focus
        try:
            v = float(self.input) / UNITS[i]
            lo, hi = BOUNDS[FIELDS[i]]
            if not lo <= v <= hi:
                raise ValueError
        except (ValueError, OverflowError):
            self.message = "数值超出范围，Esc 可取消输入"
            return False
        self.values[i] = v
        self.focus = None
        self.message = "待应用，当前仿真尚未改变"
        return True

    def apply(self, lab, persist=False):
        if not self.commit():
            return False
        try:
            candidate = copy(lab)
            candidate.reset(**self.args(self.values))
            if persist:
                self.save()
        except (ValueError, OSError) as e:
            self.message = (
                str(e)[:20] if isinstance(e, ValueError) else "保存失败，保留原站位"
            )
            return False
        lab.__dict__.update(candidate.__dict__)
        self.load(lab)
        return True

    def action(self, cmd, lab):
        if cmd == "undo":
            self.load(lab)
            return
        if cmd == "defaults":
            try:
                cfg = read_config()
                validate(cfg)
                self.values = [cfg[k] for k in FIELDS]
            except (ValueError, OSError):
                self.message = "无法读取默认配置，原站位保留"
                return
            self.focus = None
            self.message = "配置起点待应用"
            return
        if not cmd or not self.commit():
            return
        if cmd in ("near", "front", "far"):
            self.values = list(
                {
                    "near": (1.15, 0.0, 0.0),
                    "front": (1.58, 0.0, 0.0),
                    "far": (2.2, 0.2, -35.0),
                }[cmd]
            )
        elif cmd.startswith("field"):
            self.focus = int(cmd[-1])
            self.input = ""
            self.message = "输入数值，回车确认，Esc 撤销"
            return
        elif cmd.startswith("step"):
            i = int(cmd[4])
            v = self.values[i] + (0.05, 0.05, 5)[i] * (1 if cmd[-1] == "+" else -1)
            lo, hi = BOUNDS[FIELDS[i]]
            self.values[i] = round(min(hi, max(lo, v)), 6)
        self.message = "待应用，当前仿真尚未改变"

    def panel(self, h):
        s = Surface(354, h)
        s.label(16, 26, "起点布置", 20)
        s.label(338, 26, "门口平地   /   俯视", 13, SUB, "rm")
        for i, label in enumerate(
            ("距门中心面   /   mm", "相对握点横偏   /   mm", "底盘偏航   /   °")
        ):
            top = 61 + i * 86
            s.label(16, top, label, 14, FG)
            lo, hi = BOUNDS[FIELDS[i]]
            s.label(338, top, f"{lo * UNITS[i]:g}  ~  {hi * UNITS[i]:g}", 12, SUB, "rm")
            s.button(16, top + 15, 52, 41, "−", f"step{i}-", n=20)
            s.button(286, top + 15, 52, 41, "+", f"step{i}+", n=20)
            active = i == self.focus
            s.button(
                76,
                top + 15,
                202,
                41,
                self.input + "│" if active else f"{self.values[i] * UNITS[i]:g}",
                f"field{i}",
                TEAL if active else PANEL,
                ACCENT,
                17,
            )
        s.label(16, 327, "起点预设", 14, SUB)
        for i, (label, cmd) in enumerate(
            [("近门", "near"), ("正对", "front"), ("远侧斜向", "far")]
        ):
            s.button(16 + 110 * i, 345, 102, 34, label, cmd)
        s.label(16, 410, "朝向与横偏均以左为正，右为负", 14)
        s.label(16, 437, "单击数值输入，右键可指定朝向", 13, SUB)
        s.label(16, 464, "应用会复位狗臂，已存点位保留", 13, SUB)
        s.label(16, h - 136, self.message, 14, WARN)
        s.button(16, h - 111, 156, 39, "恢复默认", "defaults")
        s.button(182, h - 111, 156, 39, "撤销修改", "undo")
        s.button(16, h - 60, 156, 44, "本次应用", "apply", TEAL, ACCENT)
        s.button(182, h - 60, 156, 44, "保存并应用", "savepose", ACCENT, BG)
        return s.done()

    def project(self, x, y):
        return self.cx - y * self.scale, self.cy - x * self.scale

    def body(self):
        return self.project(-self.values[0], grip_y(self.c) + self.values[1])

    def pointer(self, x, y, right=False, start=False):
        if not self.commit():
            return
        u, v = self.body()
        if start:
            self.drag = (
                "angle" if right or math.dist((x, y), self.handle) < 20 else "body"
            )
        if self.drag == "angle":
            self.values[2] = round(math.degrees(math.atan2(u - x, v - y)), 1)
        elif self.drag == "body":
            self.values[0] = round(max(0.95, min(2.65, (y - self.cy) / self.scale)), 3)
            self.values[1] = round(
                max(-0.54, min(0.46, (self.cx - x) / self.scale - grip_y(self.c))), 3
            )
        self.message = "待应用，当前仿真尚未改变"

    def draw(self, w, h):
        s = Surface(w, h)
        p = s.p
        self.cx, self.cy = w * 0.5, 75
        self.scale = min((h - 115) / 3.36, (w - 64) / 3.9)
        sc = self.scale
        xy = self.project

        def rect(x1, y1, x2, y2, color):
            a, b = xy(x1, y1)
            c, d = xy(x2, y2)
            p.rectangle((min(a, c), min(b, d), max(a, c), max(b, d)), fill=color)

        for k in range(-10, 11):
            p.line([xy(0.23, k * 0.25), xy(-3.35, k * 0.25)], fill="#1e3245")
        for k in range(14):
            p.line([xy(-k * 0.25, -2.5), xy(-k * 0.25, 2.5)], fill="#1e3245")
        a = self.c["leaf_width_m"] + 0.004
        for sign in [-1, 1]:
            rect(-0.08, sign * a, 0.08, sign * 3, "#718997")
        rect(0, -a, -3.4, -a - 0.12, "#526878")
        rect(-1.84, -a - 0.083, -1.38, -a + 0.204, "#994748")
        rect(-2.08, 1.28, -1.06, 1.98, "#645749")
        rect(-0.025, 0.004, 0.025, a, "#c6d9e3")
        angle = math.radians(self.c["other_leaf_open_deg"])
        p.line(
            [xy(0, -a), xy(a * math.sin(angle), -a + a * math.cos(angle))],
            fill="#c6d9e3",
            width=5,
        )
        gy = grip_y(self.c)
        rect(-2.65, gy - 0.54, -0.95, gy + 0.46, "#153a44")
        for k in range(-9, 10):
            if gy - 0.54 < k * 0.25 < gy + 0.46:
                p.line([xy(-2.65, k * 0.25), xy(-0.95, k * 0.25)], fill="#1c4852")
        for k in range(4, 11):
            p.line([xy(-k * 0.25, gy - 0.54), xy(-k * 0.25, gy + 0.46)], fill="#1c4852")
        for i in range(14):
            p.line(
                [xy(-0.08 - i * 0.22, gy), xy(-0.19 - i * 0.22, gy)],
                fill=ACCENT,
                width=2,
            )
        u, v = xy(-0.08, gy)
        p.ellipse((u - 6, v - 6, u + 6, v + 6), fill=ACCENT)
        s.label(u - 14, v + 12, "把手", 13, ACCENT, "rm")
        s.label(18, 25, "可选起点区域    /    网格 250 mm", 14, SUB)
        s.label(w - 18, 25, "前方 ↑", 14, FG, "rm")
        u, v = self.body()
        t = math.radians(self.values[2])

        def local(x, y):
            return u - sc * (x * math.sin(t) + y * math.cos(t)), v - sc * (
                x * math.cos(t) - y * math.sin(t)
            )

        def shape(x, y, l, b, color):
            p.polygon(
                [
                    local(x + l * i, y + b * j)
                    for i, j in [(-1, -1), (-1, 1), (1, 1), (1, -1)]
                ],
                fill=color,
            )

        for i in (-1, 1):
            for j in (-1, 1):
                shape(i * 0.33, j * 0.235, 0.118, 0.052, "#6a8ca4")
        shape(0, 0, 0.45, 0.16, "#88bcde")
        shape(0.29, 0, 0.15, 0.15, "#bdedfc")
        shape(0.07, 0, 0.13, 0.1, "#294c61")
        self.handle = local(0.62, 0)
        p.line([(u, v), self.handle], fill=WARN, width=4)
        x, y = self.handle
        p.ellipse((x - 10, y - 10, x + 10, y + 10), fill=WARN)
        s.label(18, h - 22, "图形仅示意占地，应用时用整机模型检查初始接触", 13, SUB)
        return s.done()[0]
