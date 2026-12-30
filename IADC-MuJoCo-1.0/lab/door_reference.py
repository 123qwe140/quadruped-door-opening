"""Shared nominal path in the original door frame. No MuJoCo or ROS imports."""

import json
import math
import os
from pathlib import Path

import numpy as np

SETTINGS = json.loads(Path(__file__).resolve().with_name("settings.json").read_text())
HX, HY = SETTINGS["door_hinge_xy_m"]
HZ = SETTINGS["handle_z_m"]
HEIGHT = 0.113 + 0.7 * math.cos(SETTINGS["stance_thigh_rad"])
LANE = 0.165
START = -0.78
STOP = 0.035
END = 2.47
MODE = os.environ.get("DOOR_MODE", "push")
if MODE not in ("push", "pull"):
    raise ValueError("DOOR_MODE 必须为 push 或 pull")
PULL = MODE == "pull"
SWEEP_END = HX + (0.025 if PULL else 0.925)
RETRACT = 22.4 if PULL else 22.60
TOTAL = 32.0 if PULL else 28.0


def smooth(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


def mix(a, b, u):
    return a + (b - a) * smooth(u)


def touch(a, r=0.74, depth=0):
    return np.array(
        [
            HX + r * math.sin(a) - (0.02 - depth) * math.cos(a),
            HY - r * math.cos(a) - (0.02 - depth) * math.sin(a),
            1.105,
        ]
    )


def route(a):
    return float(
        np.interp(
            a,
            [0, 25, 50, 65, 75, 83, 90, 93],
            [STOP, 0.175, 0.35, 0.53, 0.705, 0.89, 1.1, 1.215],
        )
    )


def push_angle_deg(t):
    """Nominal opening angle during PUSH. Used only as a reference, never a state write."""
    return 2.4 + 90.6 * smooth((t - 12.1) / 9)


def target(t):
    # Nominal position setpoints for the wheel controller and arm task.
    x = STOP
    # Navigation hands off at 3.45 s with closed jaws. Ramp from that pose.
    gap = 54 * (smooth((t - 3.45) / 0.30) if PULL else smooth(t / 1.4))
    handle = np.array([HX - 0.044, HY - 0.70, HZ])
    pre = handle - [0.115, 0, 0]
    down = handle - [0, 0.014, 0.058]
    advance = down + [0.101, 0, 0]
    returned = handle + [0.124, 0.002, 0]
    back = returned - [0.128, 0, 0]
    low = touch(0) - [0.045, 0, 0]
    point = None
    if t < 3.8:
        x = mix(START, STOP, t / 3.45)
        stage = "驶向操作位"
    elif t < 5.4:
        point = pre
        stage = "对准把手"
    elif t < 6.4:
        point = mix(pre, handle, t - 5.4)
        stage = "进入把手"
    elif t < 7:
        point = handle
        gap = mix(54, 16, (t - 6.4) / 0.5)
        stage = "夹持"
    elif t < 8.2:
        point = mix(handle, down, (t - 7) / 1.1)
        gap = 16
        stage = "下压把手"
    elif PULL:
        return pull_target(t)
    elif t < 9.25:
        point = mix(down, advance, (t - 8.2) / 1.05)
        gap = 16
        stage = "推开门缝"
    elif t < 9.95:
        point = mix(advance, returned, (t - 9.25) / 0.7)
        gap = 16
        stage = "把手回正"
    elif t < 10.25:
        point = returned
        gap = mix(16, 62, (t - 9.95) / 0.25)
        stage = "松爪"
    elif t < 10.7:
        point = mix(returned, back, (t - 10.25) / 0.45)
        gap = 62
        stage = "退出把手"
    elif t < 11.35:
        point = mix(back, low, (t - 10.7) / 0.65)
        gap = mix(62, 2, (t - 10.7) / 0.65)
        stage = "换到推门位"
    elif t < 12.1:
        point = mix(low, touch(math.radians(2.4)), (t - 11.35) / 0.75)
        gap = 2
        stage = "接近门板"
    elif t < 21.1:
        deg = push_angle_deg(t)
        x = route((deg - 2.4) * 93 / 90.6)
        point = touch(math.radians(deg), 0.74 + 0.082 * smooth((deg - 65) / 28))
        gap = 2
        stage = "臂狗协同推门"
    else:
        x = mix(route(93), END, (t - 21.1) / 2.5)
        point = touch(math.radians(93), 0.822)
        gap = 2
        stage = "保持门开度"
        if t >= 22.08:
            point = mix(
                point, np.array([x - 0.048, LANE + 0.20, 1.214]), (t - 22.08) / 0.52
            )
            stage = "撤离门板"
        if t >= 22.60:
            stage = "收臂通过" if t < 24 else "停车等待回闭"
    return x, point, gap, stage


def reference(t):
    x, point, gap, stage = target(t)
    speed = (target(t + 0.005)[0] - target(t - 0.005)[0]) / 0.01
    return x, speed, point, gap, stage


# Pull-side trajectory in the same door frame. The return spring and damping
# come exclusively from settings.json, as on the push side.
RELEASE = 12.12
TRANSFER_END = 16.30
SUPPORT_GAP_MM = 15.5
PULL_J2_PEAK_NM = 32.0  # Acceptance threshold on measured torque only.
PULL_J1_PEAK_RAD_S = 3.8  # Acceptance criterion, never a command clamp.
PULL_CLEARANCE_M = {"arm_door": 0.015, "chassis_door": 0.020}
OPEN_DEG = 92.0
CATCH = 0.895  # seconds from commanding release
GRIP_END = RELEASE + 0.18
PANEL_START = RELEASE + 0.70


def retreat(t):
    # Keep the approach to the wheel dead band. Decelerate before the wrist
    # nears full reach, then take the final step back as it rounds the edge.
    u = max(0.0, t - 8.45)
    v0, v = 0.825 / 3.2, 0.132
    if u < 0.35:
        return STOP - v0 * u * u / 0.70
    if t < 10.05:
        return STOP - v0 * (u - 0.175)
    x0 = STOP - v0 * (1.60 - 0.175)
    u = t - 10.05
    if u < 0.52:
        return x0 - v0 * u + (v0 - v) * u * u / 1.04
    x1 = x0 - (v0 - v) * 0.26
    end = (x1 + 0.79) / v + 0.25
    if u < end - 0.5:
        return x1 - v * u
    return -0.79 + v * max(0.0, end - u) ** 2


def leaf_point(deg, r, side, height):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([HX - r * s + side * c, HY - r * c - side * s, height])


def preload(t):
    # Take up elastic deflection as the lever returns under the closer load.
    return 0.75 * (smooth((t - 8.85) / 0.70) - smooth((t - 10.05) / 1.50))


def tool_angle(t):
    u = max(0.0, t - 8.2)
    return 16 * (u * u / 1.4 if u < 0.7 else u - 0.35) + preload(t)


def draw_angle(t):
    # Physical opening reference, separate from the small lead of the tool.
    return tool_angle(t) - preload(t) - 2.0 * smooth((t - 9.2) / 3)


def draw_orientation(t):
    a = tool_angle(t)
    return (
        math.radians(-20 + 10 * smooth((a - 20) / 33)),
        math.radians(10 * smooth((a - 31) / 28)),
        math.radians(31 * (1 - smooth((t - 8.90) / 0.8))),
    )


def draw_handle(t):
    yaw, pitch, lever = draw_orientation(t)
    a = tool_angle(t)
    press = 1 - smooth((t - 8.90) / 0.8)
    u = np.array(
        [
            math.cos(yaw) * math.cos(pitch),
            math.sin(yaw) * math.cos(pitch),
            math.sin(pitch),
        ]
    )
    at_grip = leaf_point(
        a,
        0.8 - 0.1 * math.cos(lever),
        -0.06,
        HZ - 0.1 * math.sin(lever) - 0.002 * press,
    )
    initial = leaf_point(a, 0.7 + 0.014 * press, -0.044, HZ - 0.058 * press)
    point = mix(initial, at_grip + 0.016 * u, (t - 8.2) / 0.8)
    # Recenter the lever between the pads as the vehicle takes up load.
    point[2] += 0.010 * (smooth((t - 8.2) / 0.35) - smooth((t - 8.65) / 0.8))
    return point


def free_return(u):
    # Nominal damped free response during the brief release. This predicts
    # the intercept point only. Actual opening and contacts gate progress.
    return math.exp(-0.964 * u) * (
        55.1 * math.cos(0.714 * u) + 94.0 * math.sin(0.714 * u)
    )


def steady_angle_deg(t):
    # The fingers move on a circle outside the back face, offset to account
    # for their thickness and the deflection at the tip during braking.
    return intercept_angle(t) - 1.7 * (1 - smooth((t - 14.0) / 2.5))


def intercept_angle(t):
    # Meet the closing leaf in its direction of travel and brake it before
    # opening from the reverse side. Ease off for the last 0.84 s.
    h = max(0.0, t - RELEASE - CATCH)
    s = min(0.39, h)
    angle = free_return(CATCH - 0.045) + s * (-13 + 24 * s / 0.78)
    h -= s
    left = (OPEN_DEG - angle) / 11 - 0.42
    if h < left:
        return angle + 11 * h
    return OPEN_DEG - 11 * max(0.0, 0.84 - (h - left)) ** 2 / 1.68


def side_offset(u):
    # Redistribute the sideways motion around the instant J5 crosses zero.
    # This compact correction and its first two derivatives vanish at both
    # ends, so the release and the passive-leaf intercept are unchanged.
    # Clear the spindle during withdrawal, before the cross-door sweep.
    withdrawal = smooth((u - 0.052) / 0.092) - smooth((u - 0.18) / 0.125)
    center = u - 0.440
    envelope = max(0.0, 1 - (center / 0.300) ** 2) ** 3
    return (
        -0.055
        - 0.093 * smooth((u - 0.05) / 0.20)
        + 0.249 * smooth((u - 0.225) / 0.495)
        - 0.425 * center * envelope
        - 0.007 * withdrawal
        - 0.051 * smooth((u - 0.735) / 0.220)
    )


def pull_target(t):
    x = retreat(t)
    u = t - RELEASE
    if u < 0:
        stage = (
            "握持后退拉门"
            if t < 8.9
            else "后退并回正把手"
            if t < 9.7
            else "随门转腕后拉"
        )
        return x, draw_handle(t), mix(16, 6, (t - 8.2) / 0.28), stage
    if u < CATCH:
        # Delay radial extension until withdrawal has unloaded J2. Finish
        # it before the wrist pitches down across the free edge. Keep
        # the same intercept radius (0.884 m) and final height.
        r = mix(0.7, 0.985, (u - 0.116) / 0.386) - 0.101 * smooth((u - 0.625) / 0.24)
        z = mix(1.305, 1.095, (u - 0.235) / 0.445)
        tool = leaf_point(free_return(u - 0.045), r, side_offset(u), z)
        point = mix(draw_handle(t), tool, (u - 0.036) / 0.118)
        gap = mix(6, 69, u / 0.09) - 55 * smooth((u - 0.28) / 0.27)
        stage = "松爪退出" if u < 0.30 else "绕过自由边" if u < 0.71 else "换到门后"
        return x, point, gap, stage
    if t < 18.5:
        a = intercept_angle(t)
        r = mix(0.884, 0.855, (a - 52) / 28)
        s = mix(side_offset(CATCH), 0.022, (a - 43) / 44) - 0.007 * (
            smooth((a - 52) / 18) - smooth((a - 80) / 12)
        )
        z = mix(1.095, 1.105, (a - 50) / 22)
        # After reaching the reverse side, open 1.5 mm farther to
        # preserve inward finger travel through panel contact.
        gap = mix(14, SUPPORT_GAP_MM, (u - CATCH) / 0.65)
        return x, leaf_point(a, r, s, z), gap, "反面接门"
    x = mix(-0.79, END, (t - 18.5) / 7.7)
    # Maintain a long moment arm to avoid saturating the shoulder during transit.
    point = leaf_point(OPEN_DEG, mix(0.855, 0.62, (x + 0.79) / 1.25), 0.022, 1.105)
    stage = "撑门前进"
    if t >= 21.65:
        point = mix(point, np.array([x - 0.048, LANE + 0.2, 1.214]), (t - 21.65) / 0.75)
        stage = (
            "撤离门板" if t < RETRACT else "收臂通过" if t < 26.2 else "停车等待回闭"
        )
    return x, point, mix(SUPPORT_GAP_MM, 2, (t - 21.85) / 0.55), stage
