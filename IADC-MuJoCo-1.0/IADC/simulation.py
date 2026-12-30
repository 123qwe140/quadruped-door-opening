"""Controls the local physics model only. No network or driver interfaces."""

from copy import copy
import math
import mujoco as mj
from vision import observe, locate, errors
from gait import Steps
from channel import Channel
import numpy as np
from scene import OBS, model, read_config, reset, validate, grip_y
from passage import aim, Passage


def smooth(u):
    u = min(1, max(0, u))
    return u * u * (3 - 2 * u)


class Lab:
    def __init__(self, config=None, profile=None):
        self.profile = profile
        self.config = read_config() if config is None else config
        self.m, self.d = model(self.config)
        self.sensor = observe
        self.reset()

    def reset(self, yaw=None, lateral=None, distance=None):
        c = dict(self.config)
        if distance is not None:
            c["start_distance_m"] = distance
        if yaw is not None:
            c["start_yaw_deg"] = yaw
        if lateral is not None:
            c["start_lateral_m"] = lateral
        validate(c)
        # Build a fresh initial state. Never overwrite the running base pose.
        d = mj.MjData(self.m)
        reset(self.m, d)
        a = math.radians(c["start_yaw_deg"]) / 2
        d.qpos[0] = -c["start_distance_m"]
        d.qpos[1] = grip_y(c) + c["start_lateral_m"]
        d.qpos[3:7] = [math.cos(a), 0, 0, math.sin(a)]
        mj.mj_forward(self.m, d)
        if any(self.m.geom("ground").id not in pair for pair in d.contact.geom):
            raise ValueError("起点干涉，请换位置")
        self.config = c
        self.d = d
        self.p = Passage(self.m, self.d)
        self.mode = "free"
        self.status = "观测就绪"
        self.elapsed = 0
        self.speed = 0.0
        self.touches = set()
        self.both = 0
        self.paused = False
        self.reason = ""
        self.steps = Steps(self.p)
        self.channel = Channel(self.profile) if self.profile is not None else None
        self.park_since = None
        self.waiting = False
        self.target = self.forward = None
        self.yaw = self.side = self.range = None
        self.total = self.stable = self.ticks = 0
        self.last_stamp = -1.0
        self.ready_wheels = False
        self.air_ms = 0
        self.retries = 0
        self.origin_range = None
        self.teach_after_stop = False
        self.park_pose = None
        self.park_checkpoint = None
        self.peak_shift = 0.0
        self.shift = 0.0
        self.turn_error = 0.0

    def fail(self, reason):
        self.reason = reason
        self.status = reason
        self.mode = "stop"
        self.paused = True

    def begin(self, teach=False):
        if self.mode != "free":
            return
        if np.linalg.norm(self.d.qvel[:6]) > 0.025:
            return self.fail("站位未稳，请复位")
        self.paused = False
        self.teach_after_stop = teach
        self.change("turn")

    def change(self, mode):
        self.mode = mode
        self.elapsed = 0
        self.stable = 0
        self.status = {
            "turn": "搜索把手",
            "slide": "横向对正",
            "drive": "直行接近",
            "settle": "停稳复核",
            "reach": "伸至预抓位",
        }[mode]
        if self.mode != "reach":
            self.park_since = None
        self.origin_range = self.range
        self.braking = 0
        self.pulse = 0
        self.anchor = self.d.qpos[:2].copy()
        self.drift = np.zeros(2)

    def sample(self):
        d = self.d
        if self.mode == "turn":
            R = d.body("base_link").xmat.reshape(3, 3)[:2, :2]
            self.drift = np.clip(
                1.8 * (R.T @ (self.anchor - d.qpos[:2])), -0.065, 0.065
            )
        self.waiting = False
        if self.channel is not None:
            ch = self.channel
            try:
                result = ch.poll(d, self.sensor)
            except (TypeError, ValueError, OSError, RuntimeError) as exc:
                return self.fail(
                    str(exc) if isinstance(exc, ValueError) else "视觉输入异常"
                )
            if ch.capture < 0 or ch.age_ms > 100:
                self.waiting = True
                self.steps.command(0.0, 0.0)
                self.stable = 0
                self.park_since = None
                return
            if result is None:
                self.steps.command(self.drift[1], 0.44)
                return
            target, forward = result
            self.last_stamp = ch.capture
        else:
            try:
                frame = self.sensor(d)
            except (TypeError, ValueError, OSError, RuntimeError):
                return self.fail("视觉输入异常")
            if frame is None:
                if self.target is None and self.mode == "turn":
                    self.steps.command(self.drift[1], 0.44)
                    return
                return self.fail("视觉丢失，请复位")
            try:
                target, forward = locate(d, frame)
                if frame.stamp <= self.last_stamp:
                    raise ValueError("视觉帧重复")
                self.last_stamp = frame.stamp
                if self.target is not None and (
                    np.linalg.norm(target - self.target) > 0.035
                    or np.linalg.norm(forward - self.forward) > 0.07
                ):
                    raise ValueError("视觉跳变")
            except (TypeError, ValueError) as exc:
                return self.fail(
                    str(exc) if isinstance(exc, ValueError) else "视觉数据异常"
                )
        self.target, self.forward = target, forward
        self.yaw, self.side, self.range = errors(d, target, forward)
        if self.range < -0.075:
            return self.fail("距离过近，请复位")
        if self.mode not in ("turn", "slide"):
            return
        turning = self.mode == "turn"
        if turning:
            self.status = "朝向对正"
        e = self.yaw
        if self.channel:
            centered = abs(e) < 0.007 and (turning or abs(self.side) < 0.0045)
        else:
            centered = abs(e) < 0.009 and (turning or abs(self.side) < 0.006)
        vs = self.drift[1] if turning else np.clip(2.3 * self.side, -0.105, 0.105)
        ws = np.clip(3.5 * e + 0.38 * vs, -0.44, 0.44)
        # Let the legs settle before issuing another correction. A transient
        # threshold crossing in swing is not evidence of a stable pose.
        # A short correction must complete a diagonal support exchange.
        if (
            self.channel
            and not turning
            and not centered
            and not self.pulse
            and not self.braking
            and self.steps.lift < 0.1
        ):
            self.pulse = 22
        if self.pulse:
            self.pulse -= 1
        elif centered:
            self.braking = 24
        if self.braking:
            self.braking -= 1
            self.steps.command(0.0, 0.0)
        else:
            self.steps.command(vs, ws)
        stopped = (
            self.steps.lift < 0.01
            and np.linalg.norm(d.qvel[:6]) < 0.018
            and self.ready_wheels
        )
        if not (centered and stopped):
            self.stable = 0
        elif self.channel is None or self.channel.fresh:
            self.stable += 1
        if self.stable >= 7:
            self.p.stand = self.steps.neutral
            self.change("slide" if turning else "drive")

    def navigate(self):
        d = self.d
        self.total += 1
        if self.elapsed > (26 if self.mode == "turn" else 15) or self.total > 55000:
            return self.fail("对正超时，请复位")
        if self.ticks % 20 == 0:
            self.sample()
            if self.paused:
                return
        self.ticks += 1
        if self.mode in ("turn", "slide"):
            correction = (
                self.drift[0]
                if self.mode == "turn"
                else np.clip(1.6 * (self.range - self.origin_range), -0.06, 0.06)
            )
            return self.steps.advance(self.p, correction)
        if self.waiting:
            return 0.0, 0.0
        if self.mode == "drive":
            if abs(self.range) < 0.003 and (not self.channel or self.channel.fresh):
                self.change("settle")
            return np.clip(self.range * 2.0, -0.09, 0.22), 0.0
        if self.elapsed > 2:
            return self.fail("未停稳，请复位")
        speed = np.linalg.norm(d.qvel[:6])
        self.stable = self.stable + 1 if speed < 0.012 and self.ready_wheels else 0
        if self.channel and self.stable < 450:
            self.park_since = None
        if self.stable >= 450 and self.ticks % 20 == 1:
            if self.channel:
                if self.park_since is None:
                    self.park_since = d.time
                    self.status = "停稳后重新测量"
                    if self.profile.blackout:
                        self.channel.cut = True
                result = self.channel.parked(self.park_since)
                if result is None:
                    return 0.0, 0.0
                self.target, self.forward = result
                self.yaw, self.side, self.range = errors(d, self.target, self.forward)
            if (
                abs(self.range) > 0.01
                or abs(self.yaw) > (0.009 if self.channel else 0.012)
                or abs(self.side) > (0.0065 if self.channel else 0.009)
            ):
                if self.retries >= 2:
                    return self.fail("停靠偏差，请复位")
                self.retries += 1
                self.change("turn")
            else:
                if self.teach_after_stop:
                    self.park()
                else:
                    self.change("reach")
        return 0.0, 0.0

    def park(self):
        # The solver attaches the base to its measured pose. No qpos correction.
        anchor = self.m.body("park_anchor").mocapid[0]
        self.park_pose = self.d.qpos[:7].copy()
        self.d.mocap_pos[anchor] = self.park_pose[:3]
        self.d.mocap_quat[anchor] = self.park_pose[3:]
        self.d.eq_active[self.m.equality("parking").id] = True
        self.speed = 0.0
        self.mode = "parked"
        self.status = "已停稳，等待手动示教"

    def restart_parked(self):
        # Explicit offline reset only. Do not use this to control drift.
        if self.park_checkpoint is None:
            raise ValueError("没有停稳记录")
        self.d = copy(self.park_checkpoint)
        self.mode = "parked"
        self.status = "已停稳，等待手动示教"
        self.reason = ""
        self.paused = False
        self.touches.clear()
        self.both = self.air_ms = 0
        self.ready_wheels = True
        self.shift = float(np.linalg.norm(self.d.qpos[:3] - self.park_pose[:3]))
        self.turn_error = 0.0
        self.elapsed = 0.0

    def arm(self, t):
        d, p = self.d, self.p
        a = d.body("base_link").xmat.reshape(3, 3)
        target = a.T @ (self.target - d.body("arm_link2").xpos)
        target[0] += 0.016 - 0.12 * (1 - smooth((t - 2) / 1.35))
        try:
            q = OBS + (aim(*target) - OBS) * smooth(t / 2)
        except ValueError:
            self.fail("超出臂展，请复位")
            return
        if not np.all((q >= p.lower) & (q <= p.upper)):
            self.fail("关节超限，请复位")
            return
        d.ctrl[p.arm] = q
        gap = 0.029 - 0.025 * smooth((t - 3.55) / 1.0)
        d.ctrl[p.finger] = gap, -gap
        self.status = "伸至预抓位" if t < 2 else "靠近把手" if t < 3.55 else "合拢夹爪"

    def step(self, forward=0.0, turn=0.0):
        if self.paused:
            return
        m, d, p = self.m, self.d, self.p
        self.elapsed += m.opt.timestep
        v = diff = 0.0
        if self.mode == "free":
            v = 0.23 * forward
            diff = -0.716 * turn - 0.099 * max(-1, min(1, turn / 0.032))
            self.status = "手动驾驶" if v or diff else "观测就绪"
        elif self.mode in ("turn", "slide", "drive", "settle"):
            cmd = self.navigate()
            if self.paused:
                return
            v, diff = cmd
        elif self.mode == "reach":
            self.arm(self.elapsed)
            if self.paused:
                return
        self.speed += max(-0.0005, min(0.0005, v - self.speed))
        p.drive(m, d, self.speed, diff)
        if any(d.warning.number) or not np.isfinite(d.qpos).all():
            return self.fail("求解异常，请复位")
        self.touches.clear()
        support = set()
        for a, b in d.contact.geom:
            if p.floor in (a, b) and (a in p.tyres or b in p.tyres):
                support.add(a if b == p.floor else b)
                continue
            if (
                self.mode in ("reach", "hold", "parked")
                and p.grip in (a, b)
                and (a in p.fingers or b in p.fingers)
            ):
                self.touches.add(b if a == p.grip else a)
            elif a in p.robot or b in p.robot:
                return self.fail("发生碰撞，请复位")
        self.ready_wheels = support == p.tyres
        self.air_ms = 0 if support else self.air_ms + 1
        if self.air_ms >= 10 or d.qpos[2] < 0.45 or d.body("base_link").xmat[8] < 0.95:
            return self.fail("支撑异常，请复位")
        if self.mode == "parked":
            self.shift = float(np.linalg.norm(d.qpos[:3] - self.park_pose[:3]))
            self.peak_shift = max(self.peak_shift, self.shift)
            self.turn_error = 2 * np.arccos(
                np.clip(abs(d.qpos[3:7] @ self.park_pose[3:]), 0.0, 1.0)
            )
            if (
                not d.eq_active[m.equality("parking").id]
                or self.shift > 0.001
                or self.turn_error > np.radians(0.1)
            ):
                return self.fail("驻车偏移，请复位")
        if self.mode in ("reach", "hold", "parked"):
            yaw, side, distance = errors(d, self.target, self.forward)
            if (
                not self.ready_wheels
                or abs(side) > 0.015
                or abs(yaw) > 0.018
                or abs(distance) > 0.015
                or np.linalg.norm(d.qvel[:3]) > 0.04
            ):
                return self.fail("底盘偏移，请复位")
        if self.mode == "parked" and self.park_checkpoint is None:
            self.park_checkpoint = copy(d)
        self.both = self.both + 1 if len(self.touches) == 2 else 0
        if self.mode == "reach" and self.elapsed > 4.8:
            if self.both < 200:
                return self.fail("未稳定接触，请复位")
            self.status = "保持双指接触"
            self.mode = "hold"
            self.paused = True
        if self.mode == "hold" and not self.both:
            self.fail("接触丢失，请复位")
