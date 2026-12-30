"""IADC native viewer. Run via the companion .command launcher."""

import argparse
import time
from pathlib import Path
import glfw
import mujoco as mj
import numpy as np
from simulation import Lab
from studio import Studio, TOP
from tempfile import TemporaryDirectory
from channel import PROFILES
from dataclasses import replace
from console import Surface, hit, BG, TEAL, ACCENT, SUB, FG, PANEL, WARN

SIDE = 268
VIEWS = ("入口全景", "门后反看", "把手近景", "腕部相机", "俯视对正")


class Visual:
    views = VIEWS

    def __init__(self, win):
        self.w = win
        self.preset = "混合"
        self.seed = 42
        self.lab = Lab(profile=PROFILES[self.preset])
        self.pending = 0.0
        self.ctx = mj.MjrContext(self.lab.m, mj.mjtFontScale.mjFONTSCALE_150.value)
        self.scn = mj.MjvScene(self.lab.m, maxgeom=2500)
        self.opt = mj.MjvOption()
        self.opt.geomgroup[3] = 0
        self.cam = mj.MjvCamera()
        self.view(0)
        self.drag = None
        self.hits = []
        glfw.set_mouse_button_callback(win, self.click)
        glfw.set_key_callback(win, self.key)
        glfw.set_cursor_pos_callback(win, self.move)
        glfw.set_scroll_callback(win, self.zoom)
        glfw.set_window_focus_callback(win, self.focus)

    def view(self, index):
        self.index = index
        self.set_camera(self.cam, index)

    def set_camera(self, cam, index):
        x, y, z = self.lab.d.site("grasp").xpos
        if index == 3:
            cam.type = mj.mjtCamera.mjCAMERA_FIXED
            cam.fixedcamid = self.lab.m.camera("wrist").id
            return
        cam.type = mj.mjtCamera.mjCAMERA_FREE
        pos, dist, az, el = [
            ((-0.82, 0.06, 0.99), 4.32, -35, -11),
            ((0, 0.05, 1.12), 3.78, 165, -12),
            ((x - 0.044, y, z), 0.49, 52, 5),
            None,
            ((-1.15, 0.12, 0.4), 3.9, 0, -89.9),
        ][index]
        cam.lookat[:] = pos
        cam.distance = dist
        cam.azimuth = az
        cam.elevation = el

    def action(self, cmd):
        l = self.lab
        if (
            cmd in ("angle-", "angle+", "offset-", "offset+", "center", "left", "right")
            and l.mode == "free"
        ):
            a = l.config["start_yaw_deg"]
            y = l.config["start_lateral_m"]
            a, y = {
                "center": (0.0, 0.0),
                "left": (-30.0, 0.15),
                "right": (30.0, -0.15),
                "angle-": ((a + 165) % 360 - 180, y),
                "angle+": ((a + 195) % 360 - 180, y),
                "offset-": (a, round(y - 0.05, 4)),
                "offset+": (a, round(y + 0.05, 4)),
            }[cmd]
            try:
                l.reset(a, y)
            except ValueError:
                l.status = "起点不可用，已保留原位"
                l.paused = True
        elif cmd in ("vision", "seed") and l.mode == "free":
            if cmd == "vision":
                names = list(PROFILES)
                self.preset = names[(names.index(self.preset) + 1) % len(names)]
            else:
                self.seed = (self.seed + 1) % 1000
            profile = PROFILES[self.preset]
            l.profile = replace(profile, seed=self.seed) if profile else None
            l.reset()
        elif cmd in VIEWS:
            self.view(VIEWS.index(cmd))
        elif cmd in ("begin", "teach"):
            l.begin(teach=cmd == "teach")
        elif cmd == "reset":
            l.reset()
        elif cmd == "pause" and not l.reason:
            l.paused = not l.paused
        elif cmd == "abort":
            l.fail("已中止，请复位")
        elif cmd == "exit":
            glfw.set_window_should_close(self.w, True)

    def key(self, w, key, code, act, mods):
        if act != glfw.PRESS:
            return
        if glfw.KEY_1 <= key <= glfw.KEY_5:
            self.view(key - glfw.KEY_1)
        else:
            self.action(
                {
                    glfw.KEY_ESCAPE: "exit",
                    glfw.KEY_R: "reset",
                    glfw.KEY_SPACE: "pause",
                    glfw.KEY_G: "begin",
                    glfw.KEY_H: "teach",
                    glfw.KEY_V: "vision",
                    glfw.KEY_N: "seed",
                    glfw.KEY_X: "abort",
                }.get(key)
            )

    def mouse(self, x, y):
        w, h = glfw.get_window_size(self.w)
        fw, fh = glfw.get_framebuffer_size(self.w)
        return x * fw / max(w, 1), y * fh / max(h, 1), fw - SIDE

    def press(self, x, y, button):
        x, y, sw = self.mouse(x, y)
        if x >= sw:
            if button == glfw.MOUSE_BUTTON_LEFT:
                self.action(hit(self.hits, x - sw, y))
        elif self.index != 3:
            self.drag = (x, y, button)

    def click(self, w, button, act, mods):
        self.drag = None
        if act == glfw.PRESS:
            self.press(*glfw.get_cursor_pos(w), button)

    def move(self, w, x, y):
        if not self.drag or self.index == 3:
            return
        u, v, b = self.drag
        x, y, sw = self.mouse(x, y)
        self.drag = x, y, b
        action = (
            mj.mjtMouse.mjMOUSE_ROTATE_V
            if b == glfw.MOUSE_BUTTON_LEFT
            else mj.mjtMouse.mjMOUSE_MOVE_V
        )
        h = max(1, glfw.get_framebuffer_size(w)[1])
        mj.mjv_moveCamera(self.lab.m, action, (x - u) / h, (y - v) / h, self.cam)

    def zoom(self, w, dx, dy):
        if self.index != 3:
            self.cam.distance = np.clip(self.cam.distance * np.exp(-0.09 * dy), 0.15, 7)

    def focus(self, w, focused):
        if not focused:
            self.drag = None
            self.lab.paused = True

    def panel(self, h):
        s = Surface(SIDE, h)
        l = self.lab
        x, y, yaw = l.p.pose(l.d)
        free = l.mode == "free"
        s.label(
            14,
            23,
            "对正后示教" if l.teach_after_stop else "自动抓取演示",
            20,
        )
        s.button(
            13,
            39,
            145,
            26,
            f"V   视觉 · {self.preset}",
            "vision" if free else None,
            TEAL,
            ACCENT if free else FG,
            13,
        )
        s.button(
            164,
            39,
            91,
            26,
            f"N   种子 {self.seed}",
            "seed" if free else None,
            PANEL,
            FG if free else SUB,
            12,
        )
        s.p.rounded_rectangle((12, 72, 256, 193), 10, fill=TEAL)
        if free:
            s.label(22, 88, "起点设置" if free else "初始站位", 14, ACCENT)
            s.label(246, 88, "左正  /  右负", 12, SUB, "rm")
            for i, (name, value, cmd) in enumerate(
                [
                    ("朝向", f"{l.config['start_yaw_deg']:+.1f}°", "angle"),
                    ("横偏", f"{l.config['start_lateral_m'] * 1000:+.0f} mm", "offset"),
                ]
            ):
                top = 104 + i * 38
                s.label(22, top + 16, name, 14, SUB)
                s.label(137, top + 16, value, 14, FG, "rm")
                for k, sign in enumerate(("-", "+")):
                    s.button(
                        153 + 49 * k,
                        top,
                        44,
                        32,
                        sign,
                        cmd + sign if free else None,
                        PANEL,
                        ACCENT if free else SUB,
                        17,
                    )
            for i, (name, cmd) in enumerate(
                zip(("左侧起步", "正对", "右侧起步"), ("left", "center", "right"))
            ):
                s.button(
                    13 + i * 83,
                    200,
                    76,
                    30,
                    name,
                    cmd if free else None,
                    PANEL,
                    FG if free else SUB,
                    13,
                )
        else:
            ch = l.channel
            s.label(22, 93, "视觉反馈   /   50 Hz", 14, ACCENT)
            age = "—" if not ch or ch.capture < 0 else f"{ch.age_ms} ms"
            if not ch:
                age = "0 ms"
            rate = f"{ch.dropped} / {ch.sent}" if ch else "0"
            state = (
                "待采集"
                if not l.total
                else "已锁定"
                if l.mode in ("reach", "hold", "parked")
                else "已中止"
                if l.reason
                else "等待新帧"
                if l.waiting
                else "搜索中"
                if l.target is None
                else "更新中"
            )
            for i, (k, v) in enumerate(
                [
                    ("状态", state),
                    (
                        "锁定帧龄"
                        if l.mode in ("reach", "hold", "parked")
                        else "最近帧龄",
                        age,
                    ),
                    ("丢帧 / 采样", rate),
                ]
            ):
                s.label(22, 119 + i * 28, k, 13, SUB)
                s.label(246, 119 + i * 28, v, 14, FG, "rm")
            s.label(
                14,
                216,
                f"起点    {l.config['start_yaw_deg']:+.1f}°    /    {l.config['start_lateral_m'] * 1000:+.0f} mm",
                14,
                SUB,
            )
        s.label(14, 255, "运动反馈", 14, SUB)
        s.label(252, 255, f"{l.d.time:.1f} s", 14, SUB, "rm")
        state = (
            "已暂停"
            if l.paused and not l.reason and l.status != "起点不可用，已保留原位"
            else l.status
        )
        if l.mode == "hold" and l.paused:
            state = "双指接触，已暂停"
        s.label(14, 282, state, 17, WARN if l.paused else ACCENT)
        values = [
            ("底盘偏航", f"{np.degrees(yaw):+.2f}°"),
            (
                "估计横向剩余"
                if l.mode not in ("reach", "hold", "parked")
                else "停稳估计偏差",
                "—" if l.side is None else f"{l.side * 1000:+.1f} mm",
            ),
            ("夹爪接触", f"{len(l.touches)} / 2"),
        ]
        for i, (k, v) in enumerate(values):
            s.label(14, 312 + 24 * i, k, 14, SUB)
            s.label(252, 312 + 24 * i, v, 14, FG, "rm")
        if free:
            s.button(13, 383, 117, 39, "G  自动演示", "begin", ACCENT, BG, 14)
            s.button(138, 383, 117, 39, "H  对正后示教", "teach", TEAL, ACCENT, 14)
        elif l.mode == "parked":
            s.button(
                13, 383, 242, 39, "F3   返回驻车示教", "resume_teach", ACCENT, BG, 16
            )
        else:
            running = l.mode not in ("stop", "hold")
            s.button(
                13,
                383,
                242,
                39,
                "X    中止演示" if running else "复位后可重试",
                "abort" if running else None,
                TEAL,
                FG,
                16,
            )
        s.button(
            13,
            430,
            117,
            32,
            "空格   " + ("继续" if l.paused else "暂停"),
            "pause" if not l.reason else None,
            PANEL,
            SUB if l.reason else FG,
        )
        s.button(138, 430, 117, 32, "R    复位", "reset")
        s.p.rounded_rectangle((12, 478, 256, 603), 10, fill=PANEL)
        s.label(23, 498, "模拟视觉", 14, ACCENT)
        s.label(245, 498, self.preset, 13, WARN if self.preset == "断流" else FG, "rm")
        p = l.profile
        noise = f"{p.sigma_mm:g} mm  /  {p.sigma_deg:g}°" if p else "无"
        latency = f"{p.delay_ms} ± {p.jitter_ms} ms" if p else "0 ms"
        loss = f"{p.loss:.0%}" if p else "0%"
        for i, (label, val) in enumerate(
            (("位置 / 法向", noise), ("延迟", latency), ("丢帧率", loss))
        ):
            s.label(23, 527 + i * 27, label, 13, SUB)
            s.label(245, 527 + i * 27, val, 13, FG, "rm")
        s.label(
            14,
            625,
            "驻车中    R 返回起点"
            if l.mode == "parked"
            else "停稳后自动进入关节调节"
            if l.teach_after_stop and not l.reason
            else "W / S 前后    A / D 转向    X 中止",
            13,
            SUB,
        )
        if h > 680:
            s.label(
                14,
                656,
                "V 切换扰动   N 换种子" if free else "模拟视觉设置已锁定",
                13,
                SUB,
            )
        if h > 720:
            s.label(
                14,
                h - 24,
                "停稳复核时模拟断流"
                if self.preset == "断流"
                else "B2-W   +   PiPER-L   /   离线仿真",
                13,
                WARN if self.preset == "断流" else ACCENT,
            )
        return s.done()

    def render_scene(self, area, h, l):
        mj.mjv_updateScene(
            l.m, l.d, self.opt, None, self.cam, mj.mjtCatBit.mjCAT_ALL, self.scn
        )
        if self.index == 4 and l.target is not None:
            # Measured handle axis and base heading, drawn only on the overview.
            def mark(start, end, kind, color):
                g = self.scn.geoms[self.scn.ngeom]
                mj.mjv_initGeom(
                    g,
                    kind,
                    np.zeros(3),
                    np.zeros(3),
                    np.eye(3).ravel(),
                    np.array(color, dtype=np.float32),
                )
                mj.mjv_connector(g, kind, 0.012, start, end)
                self.scn.ngeom += 1

            pos = np.r_[l.target[:2], 0.025]
            mark(
                pos,
                pos - np.r_[l.forward * 2.5, 0.0],
                mj.mjtGeom.mjGEOM_CAPSULE,
                [0.04, 0.86, 0.69, 1],
            )
            base = np.r_[l.d.qpos[:2], 0.066]
            yaw = l.p.pose(l.d)[2]
            direction = np.array([np.cos(yaw), np.sin(yaw), 0.0])
            tail = base + direction * 0.4
            end = base + direction * min(1.14, np.linalg.norm(pos - base) - 0.07)
            mark(tail, end, mj.mjtGeom.mjGEOM_CAPSULE, [1, 0.48, 0.02, 1])
            for sign in (-1, 1):
                tip = (
                    end
                    - 0.08 * direction
                    + sign * 0.045 * np.array([-direction[1], direction[0], 0.0])
                )
                mark(end, tip, mj.mjtGeom.mjGEOM_CAPSULE, [1, 0.48, 0.02, 1])
        if self.page == "arm":
            self.arm.mark(self.scn, l.d)
        mj.mjr_render(mj.MjrRect(0, 0, area, h), self.scn, self.ctx)

    def run(self):
        prev = time.monotonic()
        self.pending = 0.0
        self.draw()
        print("IADC 离线场景已打开", flush=True)
        while not glfw.window_should_close(self.w):
            glfw.poll_events()
            if glfw.window_should_close(self.w):
                break
            now = time.monotonic()
            delta = min(now - prev, 0.06)
            prev = now

            def held(key):
                return int(glfw.get_key(self.w, key) == glfw.PRESS)

            v = held(glfw.KEY_W) - held(glfw.KEY_S)
            turn = 0.32 * (held(glfw.KEY_A) - held(glfw.KEY_D))
            self.advance(delta, v, turn)
            self.draw()
            glfw.wait_events_timeout(
                0.12 if self.lab.paused else max(0.001, 0.03 - (time.monotonic() - now))
            )

    def check(self, out):
        out.mkdir(exist_ok=True, parents=True)
        self.draw()

        def push(cmd):
            camera = cmd in VIEWS or cmd in ("follow", "inset")
            boxes = self.camera_hits if camera else self.hits
            a, b, c, d = next(rect for rect, key in boxes if key == cmd)
            w, h = glfw.get_window_size(self.w)
            fw, fh = glfw.get_framebuffer_size(self.w)
            self.press(
                ((0 if camera else fw - SIDE) + (a + c) / 2) * w / fw,
                (TOP + (b + d) / 2) * h / fh,
                glfw.MOUSE_BUTTON_LEFT,
            )

        self.key(self.w, glfw.KEY_N, 0, glfw.PRESS, 0)
        assert self.lab.profile.seed == 43
        self.seed = 42
        for name in ["理想", "噪声", "延迟", "丢帧", "断流", "混合"]:
            push("vision")
            assert self.preset == name and self.lab.profile == PROFILES[name]
            self.draw()
        for i, v in enumerate(VIEWS):
            push(v)
            self.draw(out / f"view{i + 1}.png")
            assert self.index == i
        for cmd in [
            "left",
            "angle+",
            "offset-",
            "angle-",
            "offset+",
            "center",
            "right",
        ]:
            push(cmd)
            self.draw()
        assert (
            self.lab.config["start_yaw_deg"] == 30
            and self.lab.config["start_lateral_m"] == -0.15
        )
        push(VIEWS[0])
        self.press(100, 175, glfw.MOUSE_BUTTON_LEFT)
        self.move(self.w, 150, 175)
        assert self.cam.azimuth != -35
        self.zoom(self.w, 0, 1)
        assert self.cam.distance < 4.32
        self.drag = None
        self.key(self.w, glfw.KEY_SPACE, 0, glfw.PRESS, 0)
        assert self.lab.paused
        push("begin")
        push("follow")
        self.draw()
        assert self.follow and self.index == 4
        for i in range(62000):
            self.lab.step()
            if i == 200:
                self.key(self.w, glfw.KEY_V, 0, glfw.PRESS, 0)
                assert self.preset == "混合"
            if i == 700:
                d = self.lab.d
                before = (
                    d.time,
                    d.qpos.tobytes(),
                    d.ctrl.tobytes(),
                    self.lab.ticks,
                    self.lab.mode,
                )
                push(VIEWS[3])
                self.draw(out / "moving-wrist.png")
                assert self.index == 3 and not self.follow
                push("inset")
                self.draw()
                assert self.inset_box is None
                push("inset")
                push("follow")
                self.draw(out / "turning.png")
                assert self.index == 4 and self.follow
                assert before == (
                    d.time,
                    d.qpos.tobytes(),
                    d.ctrl.tobytes(),
                    self.lab.ticks,
                    self.lab.mode,
                )
            if self.lab.mode == "drive" and self.lab.elapsed == 0:
                self.draw(out / "aligned.png")
            if self.lab.mode == "slide" and self.lab.elapsed == 0:
                self.draw(out / "slide.png")
            if self.lab.mode == "reach" and self.lab.elapsed == 0:
                self.draw()
                assert self.follow and self.index == 0
                push(VIEWS[3])
                self.draw(out / "parked.png")
            if self.lab.paused:
                break
        assert self.lab.mode == "hold", self.lab.status
        push(VIEWS[2])
        self.draw(out / "contact.png")
        push("reset")
        assert self.lab.mode == "free" and self.lab.d.time == 0
        self.draw()
        push("begin")
        self.lab.step()
        self.draw()
        push("abort")
        assert self.lab.mode == "stop" and self.lab.paused
        push("reset")
        self.draw()
        for _ in range(5):
            push("vision")
        assert self.preset == "断流"
        push("center")
        push("begin")
        for i in range(62000):
            self.lab.step()
            if self.lab.paused:
                break
        assert self.lab.mode == "stop" and "断流" in self.lab.reason
        push(VIEWS[0])
        self.draw(out / "outage.png")
        push("reset")
        self.focus(self.w, False)
        assert self.lab.paused
        from check_studio import exercise

        self.lab.paused = False
        exercise(self, out)
        self.key(self.w, glfw.KEY_ESCAPE, 0, glfw.PRESS, 0)
        assert glfw.window_should_close(self.w)
        print("GLFW 界面回归通过")


class Viewer(Studio, Visual):
    pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-ui", type=Path)
    args = parser.parse_args()
    if not glfw.init():
        raise RuntimeError("GLFW 初始化失败")
    win = viewer = None
    try:
        glfw.window_hint(glfw.COCOA_RETINA_FRAMEBUFFER, glfw.FALSE)
        if args.check_ui:
            glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
        size = glfw.get_video_mode(glfw.get_primary_monitor()).size
        win = glfw.create_window(
            min(1240, size.width - 40),
            min(830, max(702, size.height - 90)),
            "IADC   /   MuJoCo    ·    实验室抓取仿真",
            None,
            None,
        )
        if not win:
            raise RuntimeError("无法创建窗口")
        glfw.set_window_size_limits(win, 970, 702, glfw.DONT_CARE, glfw.DONT_CARE)
        glfw.make_context_current(win)
        glfw.swap_interval(1)
        glfw.poll_events()
        if args.check_ui:
            with TemporaryDirectory() as folder:
                viewer = Viewer(win, Path(folder))
                viewer.check(args.check_ui)
        else:
            viewer = Viewer(win)
            viewer.run()
    finally:
        if viewer:
            viewer.ctx.free()
        if win:
            glfw.destroy_window(win)
        glfw.terminate()


if __name__ == "__main__":
    main()
