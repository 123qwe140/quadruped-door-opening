"""Input-path checks in a hidden GLFW window and isolated data directory."""

from copy import copy
import math
import glfw
import numpy as np
from studio import TOP, CAM
from placement import Placement
from pendant import Pendant, READY


def exercise(v, out):
    l = v.lab
    a = v.arm
    t = a.teach
    w, h = glfw.get_window_size(v.w)
    fw, fh = glfw.get_framebuffer_size(v.w)
    H = fh - TOP

    def click(x, y, right=False):
        v.press(
            x * w / fw,
            y * h / fh,
            glfw.MOUSE_BUTTON_RIGHT if right else glfw.MOUSE_BUTTON_LEFT,
        )

    def press(boxes, cmd, offset=None):
        left, top, r, b = next(rect for rect, action in boxes if action == cmd)
        x, y = (fw - v.side, TOP) if offset is None else offset
        click(x + (left + r) / 2, y + (top + b) / 2)

    def tab(name):
        press(v.tabs, name, (0, 0))
        assert v.page == name, (name, v.page, v.notice)
        v.draw()

    def key(k):
        v.key(v.w, k, 0, glfw.PRESS, 0)

    def run(seconds):
        v.advance(seconds, 1.0, 0.32)
        assert not l.reason, l.reason

    v.draw()
    tab("map")
    x, y = v.layout.project(-1.8, 0.20)
    click(x, y + TOP + CAM)
    v.click(v.w, glfw.MOUSE_BUTTON_LEFT, glfw.RELEASE, 0)
    assert v.layout.values[0] == 1.8
    click(x, y + TOP + CAM)
    nx, ny = v.layout.project(-1.9, 0.25)
    v.move(v.w, nx * w / fw, (ny + TOP + CAM) * h / fh)
    v.click(v.w, glfw.MOUSE_BUTTON_LEFT, glfw.RELEASE, 0)
    assert v.layout.values[0] == 1.9
    u, r = v.layout.body()
    click(u + 100, r + TOP + CAM, True)
    v.click(v.w, glfw.MOUSE_BUTTON_RIGHT, glfw.RELEASE, 0)
    assert v.layout.values[2] == -90.0
    press(v.tabs, "auto", (0, 0))
    assert v.page == "map"
    press(v.map_hits, "undo")
    assert v.layout.values[1:] == [0.0, 0.0]
    press(v.map_hits, "defaults")
    press(v.map_hits, "field0")
    for ch in "1700":
        key(ord(ch))
    key(glfw.KEY_ENTER)
    assert v.layout.values[0] == 1.7
    press(v.map_hits, "field1")
    for ch in "-150":
        key(ord(ch))
    key(glfw.KEY_ENTER)
    assert v.layout.values[1] == -0.15
    press(v.map_hits, "step2-")
    v.draw(out / "map.png")
    live = l.d
    press(v.camera_hits, v.views[4], (0, TOP))
    v.draw(out / "preview.png")
    assert v.map_preview and v.preview.d.qpos[0] == -1.7 and l.d is live
    key(glfw.KEY_0)
    v.draw()
    assert not v.map_preview and v.layout.dirty
    key(glfw.KEY_1)
    press(v.map_hits, "savepose")
    assert v.page == "auto" and l.d.qpos[0] == -1.7
    assert math.isclose(l.p.pose(l.d)[2], math.radians(25))
    assert Placement(copy(l), v.layout.path).values == [1.7, -0.15, 25.0]
    v.draw()
    tab("arm")
    run(0.3)
    assert not t.points
    key(glfw.KEY_P)
    assert len(t.points) == 1, t.message
    start = l.d.qpos[:3].copy()
    for i in range(7):
        press(a.boxes, f"axis{i}+")
        run(0.35)
        assert abs(a.actual(l.d)[i] - READY[i] - 1) < 0.1
    assert np.linalg.norm(l.d.qpos[:3] - start) < 0.003
    v.draw(out / "joints.png")
    press(a.boxes, "record")
    assert len(t.points) == 2, t.message
    click(fw - v.side + 177, TOP + 86 + 0.68 * ((H - 218) / 7))
    assert a.dragging
    v.move(v.w, (fw - v.side + 185) * w / fw, (TOP + 120) * h / fh)
    v.click(v.w, glfw.MOUSE_BUTTON_LEFT, glfw.RELEASE, 0)
    assert not a.dragging and a.goal[0] > 5
    key(glfw.KEY_P)
    assert len(t.points) == 2
    run(0.6)
    press(v.tabs, "auto", (0, 0))
    assert v.page == "arm"
    key(glfw.KEY_R)
    run(1.0)
    assert a.ready(l.d)
    tab("tcp")
    press(a.xyz.boxes, "1")
    press(a.xyz.boxes, "jog0+")
    assert "已更新" in t.message, t.message
    run(0.8)
    v.draw(out / "tcp.png")
    press(a.xyz.boxes, "record")
    assert len(t.points) == 3, t.message
    tab("track")

    def track(x, y):
        click(fw - v.side + x, TOP + y)

    track(40, H - 231)
    track(320, H - 231)
    assert t.draft[1] == {"point": "P003", "hold_s": 1.0}
    track(270, H - 38)
    assert len(t.tracks) == 1, t.message
    v.draw(out / "tracks.png")
    key(glfw.KEY_ENTER)
    run(0.18)
    assert t.playing
    press(v.tabs, "arm", (0, 0))
    assert v.page == "track"
    key(glfw.KEY_SPACE)
    time = l.d.time
    run(0.3)
    assert time == l.d.time
    key(glfw.KEY_X)
    assert not t.playing
    key(glfw.KEY_ENTER)
    run(6.0)
    assert not t.playing and "完成" in t.message, t.message
    np.testing.assert_allclose(a.actual(l.d), READY + 1, atol=0.1)
    other = Pendant(l, t.path.parent)
    assert len(other.teach.points) == 3 and other.teach.tracks == t.tracks
    key(glfw.KEY_R)
    run(1.0)
    tab("auto")
    press(v.hits, "reset")
    assert l.d.qpos[0] == -1.7 and not l.reason
    key(glfw.KEY_G)
    assert l.mode == "turn"
    key(glfw.KEY_F3)
    assert v.page == "auto"
    key(glfw.KEY_X)
    key(glfw.KEY_R)
    assert l.mode == "free"
    print(
        "起点地图、角度输入、全轴与夹爪、点动、记录、轨迹编排与实际回放通过", flush=True
    )

    v.draw()
    tab("map")
    press(v.map_hits, "defaults")
    press(v.map_hits, "apply")
    assert v.preset == "断流"
    key(glfw.KEY_V)
    assert v.preset == "混合"
    v.draw()
    press(v.hits, "teach")
    assert l.mode == "turn"
    data = l.d
    v.advance(60.0)
    assert l.d is data and l.mode == "parked" and v.page == "arm", (v.page, l.status)
    assert a.ready(l.d)
    g = a.teach
    assert not g.points and g.path != t.path
    pos = l.d.qpos[:7].copy()
    run(0.5)
    v.draw(out / "handoff.png")

    def enter(i, value):
        click(fw - v.side + 181, TOP + 86 + (i + 0.24) * ((H - 218) / 7))
        assert a.focus == i
        for c in str(value):
            key(ord(c))
        key(glfw.KEY_ENTER)

    click(fw - v.side + 181, TOP + 86 + 0.24 * ((H - 218) / 7))
    key(glfw.KEY_2)
    press(v.camera_hits, v.views[2], (0, TOP))
    v.draw()
    assert a.focus == 0 and a.input == "2" and v.index == 2
    key(glfw.KEY_ESCAPE)
    enter(0, 999)
    assert a.focus == 0 and abs(a.goal[0]) < 0.01
    key(glfw.KEY_ESCAPE)
    assert not glfw.window_should_close(v.w)
    for i, x, wait in [(0, 0.4, 0.3), (2, -52.6, 1.7), (4, -20.7, 2.6), (1, 78.3, 1.3)]:
        enter(i, x)
        run(wait)
        assert abs(a.actual(l.d)[i] - x) < 0.1
    key(glfw.KEY_P)
    assert len(g.points) == 1, g.message
    tab("tcp")
    press(a.xyz.boxes, "10")
    for _ in range(12):
        press(a.xyz.boxes, "jog0+")
        assert "已更新" in g.message, g.message
        run(0.28)
    key(glfw.KEY_P)
    assert len(g.points) == 2 and not l.touches
    tab("arm")
    key(glfw.KEY_3)
    enter(6, 8)
    run(0.96)
    key(glfw.KEY_P)
    assert len(g.points) == 2
    run(0.64)
    key(glfw.KEY_P)
    assert len(g.points) == 3 and g.confirmed(), g.message
    assert g.points["P003"]["grip_command_mm"] == 8 and g.points["P003"]["gap_mm"] > 16
    v.draw(out / "grasp.png")
    tab("track")
    track(270, H - 38)
    assert len(g.tracks) == 1, g.message
    key(glfw.KEY_ENTER)
    assert not g.playing
    key(glfw.KEY_R)
    np.testing.assert_array_equal(l.d.qpos[:7], pos)
    track(270, 174)
    assert not g.draft
    track(270, H - 181)
    assert len(g.draft) == 3
    key(glfw.KEY_ENTER)
    run(0.6)
    assert g.playing
    v.draw()
    before = (l.d.time, l.d.qpos.tobytes(), l.d.ctrl.tobytes(), g.index, g.since, g.raw)
    for target in [3, 2]:
        x1, y1, x2, y2, index = v.inset_box
        click((x1 + x2) / 2, TOP + (y1 + y2) / 2)
        v.draw()
        assert v.index == target and g.playing
    key(glfw.KEY_C)
    v.draw()
    assert v.inset_box is None
    key(glfw.KEY_C)
    key(glfw.KEY_6)
    v.draw(out / "playing.png")
    assert v.follow and v.index == 0
    assert before == (
        l.d.time,
        l.d.qpos.tobytes(),
        l.d.ctrl.tobytes(),
        g.index,
        g.since,
        g.raw,
    )
    run(10.4)
    v.draw()
    assert v.index == 2
    key(glfw.KEY_1)
    assert not g.playing and g.confirmed() and "回放完成" in g.message, g.message
    v.draw(out / "replayed.png")
    again = Pendant(l, t.path.parent)
    assert again.teach.points == g.points and again.teach.tracks == g.tracks
    print(f"最大驻车偏移 {l.peak_shift * 1000:.5f} mm", flush=True)
    assert l.peak_shift < 0.00001 and l.turn_error < 0.0001
    print(
        "驻车后逐轴输入、末端靠近、双指示教、归档载入、回放复核通过", l.both, flush=True
    )
    key(glfw.KEY_R)
    run(0.3)
    tab("auto")
    key(glfw.KEY_G)
    assert l.mode == "parked"
    key(glfw.KEY_F3)
    assert v.page == "arm" and a.teach is g
    tab("auto")
    key(glfw.KEY_R)
    assert l.mode == "free" and a.teach is t and len(t.points) == 3
    assert not l.d.eq_active[l.m.equality("parking").id]
