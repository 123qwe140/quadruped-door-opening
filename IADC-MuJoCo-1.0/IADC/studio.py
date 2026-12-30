"""Native tabs for the single IADC robot. One command source per physics step."""

from copy import copy
import glfw
import mujoco as mj
import numpy as np
from PIL import Image
from console import Surface, hit, ACCENT, SUB, TEAL, BG, WARN, FG
from placement import Placement
from pendant import Pendant
from equipment import RECORDS

TOP = 52
CAM = 46
PAGES = (
    ("auto", "演示与视觉"),
    ("map", "起点布置"),
    ("arm", "关节调节"),
    ("tcp", "末端微调"),
    ("track", "点位轨迹"),
)
ARM = ("arm", "tcp", "track")


class Studio:
    def __init__(self, w, folder=None):
        super().__init__(w)
        folder = RECORDS / "IADC" if folder is None else folder
        self.layout = Placement(self.lab, folder / "起点.json")
        self.arm = Pendant(self.lab, folder)
        self.page = "auto"
        self.notice = self.layout.message if self.layout.invalid else ""
        self.tabs = []
        self.rate = 1.0
        self.map_hits = []
        self.camera_hits = []
        self.inset = True
        self.external = 0
        self.inset_box = None
        self.second_cam = mj.MjvCamera()
        self.follow = False
        self.map_preview = False
        self.preview_key = None
        self.preview = None

    @property
    def side(self):
        return 268 if self.page == "auto" else 354

    def select(self, page):
        if page == self.page:
            return
        l = self.lab
        t = self.arm.teach
        self.notice = ""
        if t.playing:
            self.notice = "回放中，请先按 X 停止"
            return
        if self.page == "map" and self.layout.dirty:
            self.layout.message = "请先应用或撤销修改"
            return
        if l.mode == "parked" and page == "map":
            self.notice = "驻车中，请先回视觉抓取页按 R 返回起点"
            return
        if l.mode not in ("free", "parked"):
            self.notice = (
                "按 R 复位后可切换页面"
                if l.paused or l.reason
                else "自动运行中，按 X 中止后复位"
            )
            return
        if self.page == "auto" and np.linalg.norm(l.d.qvel[:6]) > 0.025:
            self.notice = "请松开驾驶键，等底盘停稳"
            return
        if self.page in ARM and page not in ARM and not self.arm.ready(l.d):
            self.notice = "请按 R 恢复观测姿态，等到位后再切换"
            return
        if page == "map":
            self.layout.load(l)
        if page in ARM and self.page not in ARM and l.mode != "parked":
            self.arm.reset(l)
            self.rate = 1.0
        self.arm.focus = None
        self.arm.dragging = False
        self.layout.drag = None
        self.drag = None
        self.hits = []
        t.editing = page == "track"
        self.page = page
        self.map_preview = False
        self.preview_key = None
        self.inset_box = None
        self.camera_hits = []

    def action(self, cmd):
        if not cmd:
            return
        self.notice = ""
        l = self.lab
        if cmd == "exit":
            return super().action(cmd)
        if cmd in self.views:
            return self.choose_camera(cmd)
        if self.page == "auto":
            if cmd == "resume_teach" and l.mode == "parked":
                return self.select("arm")
            if l.mode == "parked" and cmd not in ("reset", "pause"):
                self.notice = "驻车中，F3 回示教页，R 返回起点"
                return
            if (
                cmd in ("begin", "teach")
                and l.mode == "free"
                and not self.arm.ready(l.d)
            ):
                self.notice = "请先按 R 恢复观测姿态"
                return
            old = l.d
            super().action(cmd)
            if old is not l.d:
                self.arm.reset(l)
        elif self.page == "map":
            if cmd in ("apply", "savepose"):
                if self.layout.apply(l, cmd == "savepose"):
                    self.arm.reset(l)
                    self.select("auto")
                    self.notice = "已保存起点" if cmd == "savepose" else "已应用起点"
            else:
                self.layout.action(cmd, l)
        elif cmd == "tab":
            self.select("arm" if self.page == "track" else "track")
        elif cmd in ("play", "goto") and not l.reason:
            self.select("track")
            self.arm.execute(l, cmd)
        else:
            self.arm.execute(l, cmd)

    def choose_camera(self, cmd):
        # Display-only inputs do not touch the simulator or its playback clock.
        self.drag = None
        self.arm.dragging = False
        self.layout.drag = None
        self.inset_box = None
        if cmd == "map2d":
            self.map_preview = False
        elif cmd == "inset":
            self.inset = not self.inset
        elif cmd == "follow":
            self.follow = not self.follow
            self.follow_stage()
        elif cmd in self.views:
            self.follow = False
            self.map_preview = self.page == "map"
            self.view(self.views.index(cmd))

    def follow_stage(self):
        if not self.follow or self.page == "map":
            return
        l = self.lab
        if l.mode in ("turn", "slide", "drive"):
            wanted = 4
        elif l.mode == "settle":
            wanted = 3
        elif l.mode in ("hold", "reach"):
            wanted = 2 if l.mode == "hold" or l.elapsed >= 1.8 else 0
        elif self.page in ARM:
            wanted = (
                2
                if np.linalg.norm(l.d.site("tcp").xpos - l.d.site("grasp").xpos) < 0.24
                else 0
            )
        elif l.mode == "stop":
            return
        else:
            wanted = 0
        if self.index != wanted:
            self.view(wanted)

    def camera_strip(self, width):
        strip = Surface(width, CAM)
        is_map = self.page == "map"
        showing_map = is_map and not self.map_preview
        names = ["1  全景", "2  门后", "3  把手", "4  腕部", "5  俯视"]
        items = list(zip(self.views, names))
        items.append(("map2d", "0  布置图") if is_map else ("follow", "6  跟随"))
        if not is_map:
            items.append(("inset", "C  双画面"))
        span = (width - 20) / len(items)
        for i, (cmd, label) in enumerate(items):
            on = (
                (i == self.index and not showing_map)
                or (cmd == "inset" and self.inset)
                or (cmd == "follow" and self.follow)
                or (cmd == "map2d" and showing_map)
            )
            strip.button(
                int(10 + i * span),
                5,
                int(span) - 5,
                33,
                label,
                cmd,
                TEAL if on else BG,
                ACCENT if on else SUB,
                14,
            )
        return strip.done()

    def draw_inset(self, l, area, h, pixels):
        self.inset_box = None
        if not self.inset or self.page == "map" or area < 450 or h < 355:
            return
        width = min(264, area // 4)
        height = width * 3 // 4
        x = area - width - 14
        y = h - height - 38
        other = self.external if self.index == 3 else 3
        self.set_camera(self.second_cam, other)
        mj.mjr_rectangle(
            mj.MjrRect(x - 2, y - 2, width + 4, height + 28), 0.09, 0.18, 0.24, 1
        )
        mj.mjv_updateScene(
            l.m, l.d, self.opt, None, self.second_cam, mj.mjtCatBit.mjCAT_ALL, self.scn
        )
        mj.mjr_render(mj.MjrRect(x, y, width, height), self.scn, self.ctx)
        label = Surface(width, 24)
        label.label(8, 12, self.views[other], 12, ACCENT)
        label.label(width - 8, 12, "点击切换", 12, SUB, "rm")
        pixels(label.done()[0], x, y + height, width, 24)
        self.inset_box = (x, CAM + 14, x + width, CAM + 38 + height, other)

    def map_scene(self):
        key = tuple(self.layout.values)
        if self.preview_key != key:
            self.preview_key = key
            self.preview = copy(self.lab)
            try:
                self.preview.reset(**self.layout.args(key))
            except ValueError:
                self.preview = None
        return self.preview

    def key(self, w, key, code, act, mods):
        if act not in (glfw.PRESS, glfw.REPEAT):
            return
        layout = (
            self.layout
            if self.page == "map"
            else self.arm
            if self.page == "arm"
            else None
        )
        if layout is self.arm and key in (glfw.KEY_X, glfw.KEY_R, glfw.KEY_SPACE):
            layout.focus = None
        if layout is not None and layout.focus is not None:
            if key in (glfw.KEY_ENTER, glfw.KEY_KP_ENTER):
                layout.commit()
            elif key == glfw.KEY_ESCAPE:
                layout.focus = None
                if layout is self.arm:
                    layout.teach.message = "已取消输入"
                else:
                    layout.message = "已取消输入"
            elif key == glfw.KEY_BACKSPACE:
                layout.input = layout.input[:-1]
            else:
                if glfw.KEY_0 <= key <= glfw.KEY_9:
                    char = chr(key)
                elif glfw.KEY_KP_0 <= key <= glfw.KEY_KP_9:
                    char = str(key - glfw.KEY_KP_0)
                elif key in (glfw.KEY_MINUS, glfw.KEY_KP_SUBTRACT):
                    char = "-"
                elif key in (glfw.KEY_PERIOD, glfw.KEY_KP_DECIMAL):
                    char = "."
                else:
                    return
                if len(layout.input) < 10:
                    layout.input += char
            return
        if act == glfw.PRESS:
            if glfw.KEY_1 <= key <= glfw.KEY_5:
                return self.choose_camera(self.views[key - glfw.KEY_1])
            if self.page == "map" and key == glfw.KEY_0:
                return self.choose_camera("map2d")
            if self.page != "map" and key in (glfw.KEY_6, glfw.KEY_C):
                return self.choose_camera("follow" if key == glfw.KEY_6 else "inset")
        if glfw.KEY_F1 <= key <= glfw.KEY_F5 and act == glfw.PRESS:
            return self.select(PAGES[key - glfw.KEY_F1][0])
        if self.page == "auto" or key == glfw.KEY_ESCAPE:
            return super().key(w, key, code, act, mods)
        if self.page == "map":
            if act == glfw.PRESS and key in (glfw.KEY_ENTER, glfw.KEY_KP_ENTER):
                self.action("apply")
            return
        arm = self.arm
        if not arm.teach.playing and not self.lab.reason:
            if key in (glfw.KEY_UP, glfw.KEY_DOWN):
                inc = 1 if key == glfw.KEY_DOWN else -1
                if self.page == "arm":
                    arm.selected = (arm.selected + inc) % 7
                if self.page == "track":
                    arm.cursor(self.lab.d, inc)
            if self.page == "arm" and key in (glfw.KEY_LEFT, glfw.KEY_RIGHT):
                arm.nudge(
                    (1 if key == glfw.KEY_RIGHT else -1)
                    * (0.1 if mods & glfw.MOD_SHIFT else arm.increment)
                )
                arm.settled = 0
        if act == glfw.PRESS:
            if key == glfw.KEY_S:
                self.rate = 0.25 if self.rate == 1 else 1.0
            self.action(
                {
                    glfw.KEY_R: "reset",
                    glfw.KEY_T: "tab",
                    glfw.KEY_P: "record",
                    glfw.KEY_SPACE: "pause",
                    glfw.KEY_ENTER: "play",
                    glfw.KEY_KP_ENTER: "play",
                    glfw.KEY_X: "stop",
                }.get(key)
            )

    def mouse(self, x, y):
        u, v, _ = super().mouse(x, y)
        return u, v - TOP, glfw.get_framebuffer_size(self.w)[0] - self.side

    def press(self, x, y, button):
        u, v, sw = self.mouse(x, y)
        left = button == glfw.MOUSE_BUTTON_LEFT
        if u < sw and 0 <= v < CAM:
            if left:
                self.choose_camera(hit(self.camera_hits, u, v))
            return
        if self.inset_box and left:
            x1, y1, x2, y2, index = self.inset_box
            if x1 <= u <= x2 and y1 <= v <= y2:
                self.choose_camera(self.views[index])
                return
        if self.arm.focus is not None:
            self.arm.focus = None
            self.arm.teach.message = "已取消输入"
        if v < 0:
            cmd = hit(self.tabs, u, v + TOP)
            if left and cmd:
                self.select(cmd)
            return
        self.notice = ""
        if self.page == "auto":
            return super().press(x, y, button)
        if self.page == "map":
            if u >= sw:
                if left:
                    self.action(hit(self.map_hits, u - sw, v))
            elif self.map_preview:
                if self.index != 3:
                    self.drag = u, v, button
            elif hasattr(self.layout, "scale"):
                self.layout.pointer(u, v - CAM, not left, True)
            return
        if u >= sw:
            if left:
                h = glfw.get_framebuffer_size(self.w)[1] - TOP
                self.action(self.arm.press(self.lab, self.page, u - sw, v, h))
        elif self.index != 3:
            self.drag = u, v, button

    def click(self, w, button, act, mods):
        self.arm.dragging = False
        self.layout.drag = None
        super().click(w, button, act, mods)

    def move(self, w, x, y):
        u, v, sw = self.mouse(x, y)
        if self.page == "map" and not self.map_preview:
            if self.layout.drag:
                self.layout.pointer(u, v - CAM)
        elif self.arm.dragging and self.page == "arm" and not self.lab.reason:
            self.arm.adjust(u - sw)
        else:
            super().move(w, x, y)

    def zoom(self, w, dx, dy):
        x, y, sw = self.mouse(*glfw.get_cursor_pos(w))
        if self.page == "map" and not self.map_preview:
            return
        if self.page == "track" and x >= sw and dy:
            self.arm.cursor(self.lab.d, -1 if dy > 0 else 1)
        else:
            super().zoom(w, dx, dy)

    def focus(self, w, focused):
        if not focused:
            self.arm.focus = None
            self.layout.drag = None
            self.arm.dragging = False
        super().focus(w, focused)

    def advance(self, dt, forward=0, turn=0):
        if self.page == "map" or self.lab.paused:
            self.pending = 0.0
            return
        manual = self.page in ARM
        self.pending += dt * (self.rate if manual else 1.0)
        while self.pending >= 0.001:
            if manual:
                self.arm.advance(self.lab)
            else:
                was_parked = self.lab.mode == "parked"
                self.lab.step(forward, turn)
                if self.lab.mode == "parked" and not was_parked:
                    self.arm.reset(self.lab)
                    self.rate = 1.0
                    self.select("arm")
                    self.pending = 0.0
                    break
            self.pending -= 0.001
            if self.lab.paused:
                self.pending = 0.0
                break

    def draw(self, path=None):
        w, fh = glfw.get_framebuffer_size(self.w)
        h = fh - TOP
        area = w - self.side
        if h < 100 or area < 100:
            return
        l = self.lab

        def pixels(buf, x, y, width, height):
            rect = mj.MjrRect(x, y, width, height)
            mj.mjr_rectangle(rect, 0.06, 0.1, 0.16, 1)
            mj.mjr_drawPixels(buf, None, rect, self.ctx)

        scene_h = h - CAM
        self.follow_stage()
        if self.index != 3:
            self.external = self.index
        strip, self.camera_hits = self.camera_strip(area)
        self.inset_box = None
        if self.page == "map":
            preview = self.map_scene() if self.map_preview else None
            if preview is not None:
                self.render_scene(area, scene_h, preview)
                tag = Surface(area, 32)
                tag.label(
                    14, 16, "起点预览   /   按 0 返回布置图，应用后生效", 13, ACCENT
                )
                pixels(tag.done()[0], 0, 0, area, 32)
            else:
                if self.map_preview:
                    self.map_preview = False
                    self.layout.message = "起点干涉，已返回布置图"
                    strip, self.camera_hits = self.camera_strip(area)
                pixels(self.layout.draw(area, scene_h), 0, 0, area, scene_h)
            panel, self.map_hits = self.layout.panel(h)
        else:
            self.render_scene(area, scene_h, l)
            self.draw_inset(l, area, scene_h, pixels)
            if self.page == "auto":
                panel, self.hits = self.panel(h)
            else:
                panel = self.arm.render(l, self.page, h)
        pixels(strip, 0, scene_h, area, CAM)
        pixels(panel, area, 0, self.side, h)
        top = Surface(w, TOP)
        top.label(
            17,
            25,
            "IADC   /   驻车示教" if l.mode == "parked" else "IADC    /    门把手实验",
            17,
            ACCENT if l.mode == "parked" else FG,
        )
        bw = min(142, (w - 234) // 5)
        for i, (key, name) in enumerate(PAGES):
            active = key == self.page
            top.button(
                w - (5 - i) * bw - 8,
                8,
                bw - 6,
                36,
                f"F{i + 1}   {name}",
                key,
                TEAL if active else BG,
                ACCENT if active else SUB,
                15,
            )
        buf, self.tabs = top.done()
        pixels(buf, 0, h, w, TOP)
        if self.notice or self.page in ARM:
            bar = Surface(area, 36)
            msg = self.notice or l.reason
            if not msg:
                xyz = "   ".join(
                    f"{k} {v * 1000:.0f}" for k, v in zip("XYZ", l.d.site("tcp").xpos)
                )
                msg = f"末端   {xyz} mm     /     {'已暂停' if l.paused else f'{self.rate:g}×'}     /     空格 暂停    S 变速    X 停止"
                if l.mode == "parked":
                    state = "已暂停" if l.paused else f"{self.rate:g}×"
                    contact = (
                        "双指已夹持"
                        if l.both >= 200
                        else f"把手接触 {len(l.touches)}/2"
                    )
                    msg = f"驻车偏移 {l.shift * 1000:.3f} mm    /    {contact}    /    {state}    /    3 近景    P 记点    R 恢复驻车位"
            bar.label(
                14,
                18,
                msg,
                13,
                WARN
                if self.notice or l.reason
                else ACCENT
                if l.mode == "parked"
                else SUB,
            )
            pixels(bar.done()[0], 0, 0, area, 36)
        if path:
            arr = np.empty((fh, w, 3), dtype=np.uint8)
            mj.mjr_readPixels(arr, None, mj.MjrRect(0, 0, w, fh), self.ctx)
            assert np.array_equal(arr[scene_h:h, :area], strip.reshape(CAM, area, 3))
            assert np.array_equal(arr[:h, area:], panel.reshape(h, self.side, 3))
            assert np.array_equal(arr[h:], buf.reshape(TOP, w, 3))
            Image.fromarray(arr[::-1]).save(path)
        glfw.swap_buffers(self.w)
