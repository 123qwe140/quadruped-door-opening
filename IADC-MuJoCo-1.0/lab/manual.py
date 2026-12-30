"""Direct control of simulated position servos. Internal units rad, m; UI deg, mm."""

import os
from functools import lru_cache

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from equipment import DEFAULT
from teaching import Teaching

LABELS = (
    "底座旋转",
    "肩部俯仰",
    "肘部弯曲",
    "前臂旋转",
    "手腕俯仰",
    "末端旋转",
    "夹爪开度",
)


def default_font():
    if os.name == "nt":
        folder = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "Fonts")
        for name in ("msyh.ttc", "simhei.ttf", "Deng.ttf", "simsun.ttc"):
            path = os.path.join(folder, name)
            if os.path.isfile(path):
                return path
        return "msyh.ttc"
    return "/System/Library/Fonts/STHeiti Medium.ttc"


FONT = os.getenv("LAB_FONT") or default_font()


@lru_cache(None)
def font(n):
    return ImageFont.truetype(FONT, n)


class Manual:
    width = 354

    def __init__(self, m, d, rig=DEFAULT):
        self.rig = rig
        self.demo = rig.legacy
        self.factors = np.asarray(rig.info("tool")["factors"])
        self.ids = np.array(
            [j for j in range(m.nu) if m.actuator(j).name.startswith("servo_")]
        )
        self.axes = m.actuator_trnid[self.ids, 0].copy()
        self.dof = len(self.axes) - len(self.factors)
        self.labels = tuple(rig.info("arm").get("labels", LABELS[:-1])) + (LABELS[-1],)
        if self.dof != len(self.labels) - 1:
            raise ValueError("关节标签与自由度不匹配")
        self.qidx = m.jnt_qposadr[self.axes]
        bounds = m.actuator_ctrlrange[self.ids]
        fingers = np.sort(bounds[self.dof :] * 1000 / self.factors[:, None], axis=1)
        self.limits = np.vstack(
            [np.degrees(bounds[: self.dof]), [max(fingers[:, 0]), min(fingers[:, 1])]]
        )
        self.speed = (
            m.opt.timestep
            * np.r_[np.radians([30.0] * self.dof), abs(self.factors) * 0.05]
        )
        self.selected = 0
        self.dragging = False
        self.cache = None
        self.hold(d)
        self.teach = Teaching(self) if rig.legacy else Teaching(self, rig.library)

    def actual(self, d):
        q = d.qpos[self.qidx]
        return np.r_[
            np.degrees(q[: self.dof]), np.mean(q[self.dof :] / self.factors) * 1000
        ]

    def hold(self, d):
        self.goal = np.clip(self.actual(d), *self.limits.T)
        self.command = d.ctrl[self.ids].copy()
        self.target = self.command.copy()
        self.dragging = False
        for i, v in enumerate(self.goal):
            self.set(i, v)

    def set(self, i, v):
        self.goal[i] = float(np.clip(v, *self.limits[i]))
        if i < self.dof:
            self.target[i] = np.radians(self.goal[i])
        else:
            self.target[self.dof :] = self.goal[-1] * self.factors / 1000

    def nudge(self, delta):
        i = self.selected
        self.set(i, round(float(self.goal[i]), 1) + delta)

    def step(self, m, d):
        if self.teach.playing:
            self.teach.tick(d)
        self.command += np.clip(self.target - self.command, -self.speed, self.speed)
        d.ctrl[self.ids] = self.command
        mj.mj_step(m, d)

    def mark(self, scn, d):
        if self.selected >= self.dof or scn.ngeom >= scn.maxgeom:
            return
        j = self.axes[self.selected]
        pos = d.xanchor[j]
        axis = d.xaxis[j]
        g = scn.geoms[scn.ngeom]
        typ = mj.mjtGeom.mjGEOM_ARROW
        mj.mjv_initGeom(
            g,
            typ,
            np.zeros(3),
            pos,
            np.eye(3).ravel(),
            np.array([0.12, 1.0, 0.8, 1.0], dtype=np.float32),
        )
        mj.mjv_connector(g, typ, 0.009, pos - 0.105 * axis, pos + 0.14 * axis)
        scn.ngeom += 1

    def pitch(self, h):
        return (h - 245) / len(self.labels)

    def slide(self, x):
        lo, hi = self.limits[self.selected]
        self.set(
            self.selected,
            round(lo + (hi - lo) * np.clip((x - 65) / (self.width - 130), 0, 1), 1),
        )

    def click(self, x, y, h):
        cmd = self.tools(h, False, hit=(x, y))
        if cmd or self.teach.editing or self.teach.playing:
            return cmd
        step = self.pitch(h)
        i = int((y - 93) // step)
        if 0 <= i < len(self.labels) and 14 <= x < self.width - 14:
            self.selected = i
            if abs(y - (93 + i * step + step * 0.68)) <= 14:
                if x <= 53:
                    self.nudge(-1)
                elif x >= self.width - 53:
                    self.nudge(1)
                elif 56 <= x <= self.width - 56:
                    self.dragging = True
                    self.slide(x)
        return None

    def tools(self, h, paused, canvas=None, hit=None):
        t = self.teach
        result = None
        if canvas:
            p, text = canvas
        else:

            def text(*args):
                pass

        mint = "#59ebce"
        ink = "#101b29"
        sub = "#adc0d5"
        white = "#eef5fa"

        def button(
            x, x1, y, label, cmd, fill="#2d455c", color=white, height=30, size=14
        ):
            nonlocal result
            if hit and x <= hit[0] <= x1 and abs(y - hit[1]) <= height / 2:
                result = cmd
            if t.playing and cmd not in ("pause", "stop", "reset"):
                color = "#7c91a6"
                if not cmd.startswith("row:"):
                    fill = "#1b2b3e"
            if canvas:
                p.rounded_rectangle(
                    (x, y - height / 2, x1, y + height / 2), 6, fill=fill
                )
                text((x + x1) / 2, y, label, size, color, "mm")

        text(17, 26, "轨迹编排" if t.editing else "关节控制", 20)
        if not t.playing:
            button(
                177,
                339,
                26,
                "返回关节调节   T"
                if t.editing
                else f"点位与轨迹  ·  {len(t.draft)}    T",
                "tab",
                "#20434b",
                mint,
                34,
            )
        else:
            text(336, 26, "已暂停" if paused else "仿真回放中", 15, mint, "rm")
        if paused and not t.playing:
            text(161, 26, "已暂停", 12, "#ffc477", "rm")
        if t.editing:

            def picker(y, title, items, idx, tag, one, two):
                text(17, y, title, 14, sub)
                button(82, 111, y, "‹", tag + "-")
                text(143, y, list(items)[idx] if items else "—", 14, white, "mm")
                button(175, 204, y, "›", tag + "+")
                button(211, 271, y, one[0], one[1])
                button(278, 339, y, two[0], two[1], "#20434b", mint)

            picker(
                78,
                "点位库",
                t.points,
                t.point,
                "point",
                ("前往", "goto"),
                ("追加", "append"),
            )
            if t.points:
                item = list(t.points.values())[t.point]
                text(
                    18,
                    115,
                    f"J1–{self.dof}   "
                    + "   ".join(f"{v:.1f}" for v in item["angles_deg"][:3])
                    + "   /   "
                    + "   ".join(f"{v:.1f}" for v in item["angles_deg"][3:]),
                    12,
                    sub,
                )
                text(18, 137, f"开度 {item['gap_mm']:.1f} mm", 13, sub)
            text(18, 174, f"当前轨迹   /   {len(t.draft)} 步", 16)
            button(224, 338, 174, "新建轨迹", "new")
            count = max(1, (h - 448) // 36)
            first = max(0, min(t.cursor - count // 2, len(t.draft) - count))
            for r, item in enumerate(t.draft[first : first + count]):
                i = first + r
                y = 211 + 36 * r
                active = i == t.cursor
                button(
                    15,
                    339,
                    y,
                    "",
                    "row:" + str(i),
                    "#20434b" if active else "#1b2b3e",
                    height=32,
                )
                text(26, y, f"{i + 1:02}", 13, sub)
                text(69, y, item["point"], 15, mint if active else white)
                text(153, y, f"{t.points[item['point']]['gap_mm']:.1f} mm", 13)
                text(325, y, f"停留 {item['hold_s']:.1f} s", 13, sub, "rm")
            if not t.draft:
                text(177, 225, "按 P 保存当前姿态，或从点位库追加", 14, sub, "mm")
            button(15, 83, h - 231, "上移", "up")
            button(90, 158, h - 231, "下移", "down")
            button(165, 233, h - 231, "移出", "remove")
            button(240, 285, h - 231, "−0.5s", "shorter")
            button(292, 339, h - 231, "+0.5s", "longer")
            picker(
                h - 181,
                "轨迹库",
                t.tracks,
                t.track,
                "track",
                ("载入", "load"),
                ("最新", "latest"),
            )
        text(
            177,
            h - 135,
            t.message,
            14,
            "#ffc477",
            "mm",
        )
        if t.playing:
            button(
                15,
                170,
                h - 89,
                "继续  空格" if paused else "暂停  空格",
                "pause",
                height=39,
            )
            button(179, 339, h - 89, "停止回放   X", "stop", "#923f3e", height=39)
        else:
            button(15, 170, h - 89, "保存点位   P", "record", mint, ink, 39, 15)
            button(
                179, 339, h - 89, "播放轨迹   Enter", "play", "#20434b", mint, 39, 15
            )
        if t.editing:
            button(15, 170, h - 38, "恢复准备位   R", "reset", height=38)
            button(179, 339, h - 38, "保存轨迹", "save", mint, ink, 38, 15)
        else:
            button(15, 170, h - 38, "恢复准备位   R", "reset", height=38)
            button(
                179,
                339,
                h - 38,
                "自动演示   M" if self.demo else "设备配置   D",
                "demo" if self.demo else "devices",
                height=38,
            )
        if t.playing and result not in ("pause", "stop", "reset"):
            return None
        return result

    def draw(self, d, h, paused):
        actual = self.actual(d).round(1)
        t = self.teach
        state = (
            h,
            paused,
            t.editing,
            t.cursor,
            t.track,
            t.point,
            t.message,
            t.playing,
            id(t.data),
            self.selected,
            tuple(self.goal.round(1)),
            tuple(actual),
        )
        if state == self.cache:
            return self.pixels
        w = self.width
        bg = "#101b29"
        pad = "#1b2b3e"
        fg = "#eef5fa"
        sub = "#adc0d5"
        mint = "#59ebce"
        amber = "#ffc477"
        im = Image.new("RGB", (w, h), bg)
        p = ImageDraw.Draw(im)

        def text(x, y, s, n=14, color=fg, align="lm"):
            p.text((x, y), s, fill=color, font=font(n), anchor=align)

        def button(x0, x1, y, label, color=fg, fill="#2d455c", height=28):
            p.rounded_rectangle((x0, y - height / 2, x1, y + height / 2), 6, fill=fill)
            text((x1 + x0) / 2, y, label, 16, color, "mm")

        self.tools(h, paused, canvas=(p, text))
        if t.editing:
            self.cache = state
            self.pixels = np.ascontiguousarray(np.asarray(im)[::-1]).reshape(-1, 1)
            return self.pixels
        text(19, 67, "选择一行", 14, sub)
        text(216, 67, "目标", 14, mint, "rm")
        text(w - 26, 67, "反馈", 14, amber, "rm")
        ph = self.pitch(h)
        for i, name in enumerate(self.labels):
            y = 93 + i * ph
            active = i == self.selected
            p.rounded_rectangle(
                (13, y, w - 13, y + ph - 5),
                8,
                fill="#173941" if active else pad,
                outline=mint if active else None,
                width=2,
            )
            line = y + 0.245 * ph
            text(
                25,
                line,
                "J" + str(i + 1) if i < self.dof else "G",
                16,
                mint if active else fg,
            )
            text(60, line, name, 14)
            unit = "°" if i < self.dof else " mm"
            text(216, line, f"{self.goal[i]:.1f}" + unit, 15, mint, "rm")
            text(w - 26, line, f"{actual[i]:z.1f}" + unit, 15, amber, "rm")
            yy = y + ph * 0.68
            button(23, 52, yy, "−", height=24)
            button(w - 52, w - 23, yy, "+", height=24)
            lo, hi = self.limits[i]

            def px(v, lo=lo, hi=hi):
                return 65 + int((w - 130) * np.clip((v - lo) / (hi - lo), 0, 1))

            p.line((65, yy, w - 65, yy), fill="#425a71", width=4)
            p.line((65, yy, px(self.goal[i]), yy), fill=mint, width=4)
            x = px(self.goal[i])
            p.ellipse((x - 6, yy - 6, x + 6, yy + 6), fill=fg)
        self.cache = state
        self.pixels = np.ascontiguousarray(np.asarray(im)[::-1]).reshape(-1, 1)
        return self.pixels
