"""Native GLFW/MuJoCo sidebar for device selection and local TCP jogs."""

from dataclasses import replace
from functools import lru_cache

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from door_reference import PULL
from equipment import BOUNDS, CAT, DEFAULT
from manual import font

BG = "#101b29"
PANEL = "#1b2b3e"
SUB = "#a9bfd2"
FG = "#eef5fa"
ACCENT = "#59ebce"
WARN = "#ffc477"
TEAL = "#1a4047"
HEAD = 58
TABS = ["设备配置", "关节调节", "末端示教", "点位轨迹", "协同过门", "驾驶导航"]


class Surface:
    def __init__(self, w, h):
        self.image = Image.new("RGB", (w, h), BG)
        self.p = ImageDraw.Draw(self.image)
        self.hits = []

    def label(self, x, y, string, n=14, color=FG, anchor="lm"):
        self.p.text((x, y), string, fill=color, font=font(n), anchor=anchor)

    def button(self, x, y, w, h, txt, action, fill=PANEL, fg=FG, n=14):
        rect = (x, y, x + w, y + h)
        self.p.rounded_rectangle(rect, 7, fill=fill)
        self.label(x + w / 2, y + h / 2, txt, n, fg, "mm")
        if action:
            self.hits.append((rect, action))

    def done(self):
        return np.ascontiguousarray(np.asarray(self.image)[::-1]).reshape(
            -1, 1
        ), self.hits


def hit(boxes, x, y):
    for (l, t, r, b), cmd in reversed(boxes):
        if l <= x <= r and t <= y <= b:
            return cmd
    return None


def door_buttons(s, width):
    """A stable pair of targets, also used on the feedback console."""
    x = 12
    s.p.rounded_rectangle((x, 8, x + 158, 49), 10, fill="#091521")
    for i, (name, title) in enumerate((("push", "推门"), ("pull", "拉门"))):
        active = PULL == bool(i)
        s.button(
            x + 3 + 77 * i,
            11,
            75,
            35,
            title,
            "door:" + name,
            ACCENT if active else "#091521",
            BG if active else SUB,
            16,
        )
    if width >= 218:
        s.label(181, 29, "切换 B", 12, SUB)


@lru_cache(maxsize=6)
def header(width, title, tab):
    s = Surface(width, HEAD)
    s.p.rectangle((0, HEAD - 2, width, HEAD - 1), fill="#263b50")
    door_buttons(s, width - 612)
    available = width - 612 - 247
    compact = " · ".join(k.strip() for k in title.split("/"))
    if s.p.textlength(compact, font=font(13)) <= available:
        s.label(241, 29, compact, 13, SUB)
    else:
        s.label(241, 29, "离线仿真", 13, SUB)
    for i, name in enumerate(TABS):
        s.button(
            width - 612 + 100 * i,
            10,
            94,
            37,
            name,
            "tab" + str(i),
            TEAL if tab == i else BG,
            ACCENT if tab == i else SUB,
            15,
        )
    return s.done()


def robot_contacts(m, d):
    seen = set()
    for c in d.contact:
        bodies = [m.body(m.geom_bodyid[g]).name for g in c.geom]
        if not any(b.startswith("arm_") for b in bodies):
            continue
        if all(b.startswith("arm_gripper_link") for b in bodies):
            continue
        seen.add(tuple(b.removeprefix("arm_") for b in bodies))
    return sorted(seen)


class Devices:
    def __init__(self, rig):
        self.current = rig
        self.pending = rig
        self.menu = None
        self.message = ""
        self.boxes = []
        self.cache = None

    def click(self, x, y):
        cmd = hit(self.boxes, x, y)
        if self.menu:
            if cmd and cmd.startswith("pick:"):
                self.pending = replace(self.pending, **{self.menu: cmd[5:]})
            self.menu = None
            self.message = ""
            return
        self.message = ""
        if cmd in CAT:
            self.menu = cmd
        elif cmd == "default":
            self.pending = DEFAULT
        elif cmd == "cancel":
            self.pending = self.current
        elif cmd == "apply":
            return cmd
        elif cmd and cmd.startswith("offset"):
            i = int(cmd[-2])
            a = list(self.pending.mount)
            a[i] = int(np.clip(a[i] + (5 if cmd[-1] == "+" else -5), *BOUNDS[i]))
            self.pending = replace(self.pending, mount=tuple(a))

    def draw(self, h):
        key = (self.current, self.pending, self.menu, self.message, h)
        if key == self.cache:
            return self.buf
        self.cache = key
        s = Surface(354, h)
        s.label(18, 27, "设备配置", 21)
        is_new = self.current != self.pending
        s.label(
            336,
            27,
            "待应用" if is_new else "当前组合",
            14,
            WARN if is_new else ACCENT,
            "rm",
        )
        rows = {}
        for i, (k, title) in enumerate(zip(CAT, ["机器狗", "机械臂", "夹爪"])):
            top = 55 + 89 * i
            rows[k] = top
            v = self.pending.info(k)
            s.button(15, top, 324, 78, "", k, TEAL if self.menu == k else PANEL)
            s.label(29, top + 23, title, 14, SUB)
            s.label(
                105,
                top + 23,
                v["name"],
                17,
                ACCENT if getattr(self.pending, k) != getattr(self.current, k) else FG,
            )
            s.label(105, top + 53, v["note"], 13, SUB)
            s.p.polygon(
                [(308, top + 34), (322, top + 34), (315, top + 41)], fill=ACCENT
            )
        s.label(19, 344, "安装位置", 16)
        s.label(335, 344, "机身坐标系", 13, SUB, "rm")
        pitch = min(47, (h - 482) / 4)
        for i, k in enumerate(["X   前后", "Y   左右", "Z   高度", "偏航角"]):
            y = 365 + i * pitch
            s.label(23, y + 15, k, 14, SUB)
            s.button(130, y, 38, 30, "−", f"offset{i}-")
            s.label(
                232,
                y + 15,
                str(self.pending.mount[i]) + (" mm" if i < 3 else "°"),
                15,
                FG,
                "mm",
            )
            s.button(296, y, 38, 30, "+", f"offset{i}+")
        s.label(
            177,
            h - 99,
            self.message
            or (
                "切换将恢复准备位，并切换示教库"
                if is_new
                else "固定站位  ·  本地仿真  ·  不连接设备"
            ),
            13,
            WARN if is_new or self.message else SUB,
            "mm",
        )
        s.button(15, h - 72, 93, 45, "默认组合", "default")
        s.button(115, h - 72, 71, 45, "撤销", "cancel")
        s.button(
            193,
            h - 72,
            146,
            45,
            "应用组合" if is_new else "进入关节调节",
            "apply",
            ACCENT,
            BG,
            15,
        )
        if self.menu:
            top = rows[self.menu] + 70
            items = CAT[self.menu]
            s.p.rounded_rectangle(
                (10, top, 344, top + len(items) * 62 + 12),
                9,
                fill="#253f53",
                outline=ACCENT,
                width=1,
            )
            for i, (id_, v) in enumerate(items.items()):
                y = top + 6 + i * 62
                active = id_ == getattr(self.pending, self.menu)
                s.button(
                    16, y, 322, 59, "", "pick:" + id_, TEAL if active else "#253f53"
                )
                s.label(30, y + 17, v["name"], 16, ACCENT if active else FG)
                s.label(30, y + 41, v["note"], 13, SUB)
                if active:
                    s.label(321, y + 28, "已选", 13, ACCENT, "rm")
        self.buf, self.boxes = s.done()
        return self.buf


def jog(m, d, p, axis, amount):
    """Solve small world-frame displacements with all 6 Cartesian components constrained."""
    scratch = mj.MjData(m)
    scratch.qpos[:] = d.qpos
    n = p.dof
    ids = p.qidx[:n]
    cols = m.jnt_dofadr[p.axes[:n]]
    scratch.qpos[ids] = np.radians(p.goal[:n])
    mj.mj_forward(m, scratch)
    site = scratch.site("tcp")
    pos = site.xpos.copy()
    rotation = site.xmat.copy().reshape(3, 3)
    if axis < 3:
        pos[axis] += amount / 1000
    else:
        change = np.zeros(9)
        q = np.empty(4)
        mj.mju_axisAngle2Quat(q, np.eye(3)[axis - 3], np.radians(amount))
        mj.mju_quat2Mat(change, q)
        rotation = change.reshape(3, 3) @ rotation
    jp = np.zeros((3, m.nv))
    jr = np.zeros_like(jp)
    for _ in range(50):
        r = rotation @ site.xmat.reshape(3, 3).T
        skew = 0.5 * (r - r.T)
        err = np.r_[pos - site.xpos, skew[2, 1], skew[0, 2], skew[1, 0]]
        if np.linalg.norm(err) < 2e-6 and np.trace(r) > 2.99999:
            angles = np.degrees(scratch.qpos[ids])
            if np.max(abs(angles - p.goal[:n])) > 30:
                break
            if robot_contacts(m, scratch):
                return "目标姿态存在接触，未执行"
            for i, val in enumerate(angles):
                p.set(i, val)
            return "已更新关节目标，反馈稳定后可保存"
        mj.mj_jacSite(m, scratch, jp, jr, site.id)
        jac = np.vstack([jp, jr])[:, cols]
        dq = np.linalg.solve(jac.T @ jac + np.eye(n) * 1e-5, jac.T @ err)
        scratch.qpos[ids] = np.clip(
            scratch.qpos[ids] + np.clip(dq, -0.08, 0.08), *np.radians(p.limits[:n]).T
        )
        mj.mj_forward(m, scratch)
    return "未找到限位内的局部解，请减小步长"


class Cartesian:
    def __init__(self):
        self.step = 5
        self.boxes = []
        self.cache = None

    def draw(self, m, d, p, h, paused):
        site = d.site("tcp")
        q = np.zeros(4)
        mj.mju_mat2Quat(q, site.xmat)
        pos = site.xpos * 1000
        dist = np.linalg.norm(site.xpos - d.site("grasp").xpos) * 1000
        contacts = robot_contacts(m, d)
        key = (
            h,
            self.step,
            tuple(pos.round(1)),
            tuple(q.round(3)),
            round(dist, 1),
            contacts,
            paused,
            p.teach.message,
        )
        if self.cache == key:
            return self.buf
        self.cache = key
        s = Surface(354, h)
        s.label(18, 28, "末端示教", 20)
        s.label(334, 28, "世界坐标系", 14, SUB, "rm")
        s.label(18, 75, "TCP 位置  /  mm", 15, ACCENT)
        for i, name in enumerate("XYZ"):
            s.label(18 + 110 * i, 108, f"{name}  {pos[i]:.1f}", 15)
        s.label(18, 150, "姿态四元数  /  w x y z", 14, SUB)
        s.label(18, 179, "   ".join(f"{v:.3f}" for v in q), 15)
        s.label(18, 224, "点动步长", 15)
        for i, v in enumerate((1, 5, 10)):
            s.button(
                132 + 70 * i,
                207,
                62,
                32,
                str(v),
                str(v),
                ACCENT if self.step == v else PANEL,
                BG if self.step == v else FG,
            )
        pitch = min(52, (h - 422) / 6)
        for i, title in enumerate(
            ("X   前后", "Y   左右", "Z   上下", "RX  绕 X", "RY  绕 Y", "RZ  绕 Z")
        ):
            y = 259 + i * pitch
            s.label(19, y + 14, title, 14, SUB)
            for k, sign in enumerate("-+"):
                s.button(
                    130 + 107 * k,
                    y,
                    98,
                    29,
                    f"{sign} {self.step}" + (" mm" if i < 3 else "°"),
                    f"jog{i}{sign}",
                )
        s.label(18, h - 143, f"距握点  {dist:.1f} mm", 14, ACCENT)
        s.label(
            18,
            h - 112,
            "接触  " + (" / ".join(contacts[0]) if contacts else "无臂部接触"),
            13,
            SUB,
        )
        s.label(
            177,
            h - 83,
            "已暂停 · 空格继续" if paused else p.teach.message,
            13,
            WARN,
            "mm",
        )
        s.button(15, h - 60, 156, 42, "恢复准备位   R", "reset")
        s.button(180, h - 60, 159, 42, "保存点位   P", "record", ACCENT, BG)
        self.buf, self.boxes = s.done()
        return self.buf


@lru_cache(maxsize=12)
def telemetry(w, stage, state, door, lever, gap):
    bar = Surface(w, 42)
    bar.p.ellipse((16, 17, 24, 25), fill=ACCENT if state != "暂停" else WARN)
    bar.label(35, 21, stage + "    " + state, 14, FG)
    for i, (key, val) in enumerate(
        (("门角", door + "°"), ("把手", lever + "°"), ("开度", gap + " mm"))
    ):
        x = w - 352 + 114 * i
        bar.label(x, 21, key, 13, SUB)
        bar.label(x + 36, 21, val, 14, ACCENT)
    return bar.done()[0]
